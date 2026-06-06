import requests
import time
import logging
from typing import List, Dict, Optional
import pandas as pd
from tqdm import tqdm
from src.config import CONFIG, get_github_token, RAW_DATA_DIR
from src.utils import save_json

logger = logging.getLogger(__name__)

class GitHubDataCollector:
    def __init__(self):
        self.token = get_github_token()
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json"
        }
        self.base_url = "https://api.github.com"
        self.timeout = CONFIG['github']['request_timeout']
        self.max_retries = CONFIG['github']['max_retries']
        self.min_stars = CONFIG['github']['min_stars']
        self.readme_max_chars = CONFIG['github']['readme_max_chars']

    def check_rate_limit(self):
        url = f"{self.base_url}/rate_limit"
        try:
            response = requests.get(url, headers=self.headers, timeout=self.timeout)
            if response.status_code == 200:
                data = response.json()
                remaining = data['resources']['core']['remaining']
                reset_time = data['resources']['core']['reset']
                logger.info(f"[Rate Limit] Remaining: {remaining}, Reset at: {time.ctime(reset_time)}")
                return remaining
        except Exception as e:
            logger.warning(f"[Rate Limit] Failed to check: {e}")
        return None

    def make_request(self, url: str, params: Optional[Dict] = None) -> Optional[Dict]:
        for attempt in range(self.max_retries):
            try:
                response = requests.get(url, headers=self.headers, params=params, timeout=self.timeout)

                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 403:
                    logger.warning(f"[API] Rate limit hit, waiting 60 seconds...")
                    time.sleep(60)
                elif response.status_code == 404:
                    logger.warning(f"[API] Resource not found: {url}")
                    return None
                else:
                    logger.warning(f"[API] Status {response.status_code} for {url}")

            except requests.exceptions.Timeout:
                logger.warning(f"[API] Timeout on attempt {attempt + 1}/{self.max_retries}")
            except Exception as e:
                logger.warning(f"[API] Error on attempt {attempt + 1}/{self.max_retries}: {e}")

            if attempt < self.max_retries - 1:
                time.sleep(2 ** attempt)

        return None

    def search_repositories(self, query: str, max_results: int = 50) -> List[Dict]:
        repos = []
        page = 1
        per_page = 30

        while len(repos) < max_results:
            url = f"{self.base_url}/search/repositories"
            params = {
                'q': f'{query} stars:>={self.min_stars} language:english',
                'sort': 'stars',
                'order': 'desc',
                'per_page': per_page,
                'page': page
            }

            data = self.make_request(url, params)
            if not data or 'items' not in data:
                break

            items = data['items']
            if not items:
                break

            repos.extend(items)
            logger.info(f"[Search] Query '{query}': fetched {len(items)} repos (total: {len(repos)})")

            if len(items) < per_page:
                break

            page += 1
            time.sleep(2)

        return repos[:max_results]

    def get_readme(self, owner: str, repo: str) -> Optional[str]:
        url = f"{self.base_url}/repos/{owner}/{repo}/readme"
        data = self.make_request(url)

        if data and 'content' in data:
            try:
                import base64
                content = base64.b64decode(data['content']).decode('utf-8', errors='ignore')
                return content[:self.readme_max_chars]
            except Exception as e:
                logger.warning(f"[README] Failed to decode for {owner}/{repo}: {e}")

        return None

    def get_repository_details(self, owner: str, repo: str) -> Optional[Dict]:
        url = f"{self.base_url}/repos/{owner}/{repo}"
        return self.make_request(url)

    def collect_repositories_for_label(self, label: str, keywords: List[str], target_count: int) -> List[Dict]:
        logger.info(f"[Data Collection] Searching repositories for {label}")

        all_repos = []
        seen_ids = set()

        for keyword in keywords:
            repos = self.search_repositories(keyword, max_results=target_count)

            for repo in repos:
                repo_id = repo['id']
                if repo_id not in seen_ids:
                    seen_ids.add(repo_id)
                    all_repos.append({
                        'repo': repo,
                        'keyword': keyword,
                        'initial_category': label
                    })

            time.sleep(2)

        logger.info(f"[Data Collection] Found {len(all_repos)} unique repositories for {label}")
        return all_repos[:target_count]

    def enrich_repository_data(self, repo_data: Dict) -> Dict:
        repo = repo_data['repo']
        owner = repo['owner']['login']
        name = repo['name']

        details = self.get_repository_details(owner, name)
        if details:
            repo = details

        readme_text = self.get_readme(owner, name)
        if readme_text:
            logger.info(f"[Data Collection] Fetched README for {owner}/{name}")

        enriched = {
            'repo_id': repo['id'],
            'name': repo['name'],
            'full_name': repo['full_name'],
            'description': repo.get('description', ''),
            'readme_text': readme_text or '',
            'topics': repo.get('topics', []),
            'language': repo.get('language', ''),
            'stars': repo.get('stargazers_count', 0),
            'forks': repo.get('forks_count', 0),
            'watchers': repo.get('watchers_count', 0),
            'updated_at': repo.get('updated_at', ''),
            'created_at': repo.get('created_at', ''),
            'url': repo.get('url', ''),
            'html_url': repo.get('html_url', ''),
            'search_keyword': repo_data['keyword'],
            'initial_category': repo_data['initial_category']
        }

        return enriched

    def collect_all_data(self) -> List[Dict]:
        logger.info("[Data Collection] Starting GitHub data collection")
        self.check_rate_limit()

        labels = CONFIG['labels']
        search_keywords = CONFIG['search_keywords']
        repos_per_label = CONFIG['github']['repos_per_label']

        all_repositories = []

        for label in labels:
            keywords = search_keywords.get(label, [])
            repos = self.collect_repositories_for_label(label, keywords, repos_per_label)

            for repo_data in tqdm(repos, desc=f"Enriching {label}"):
                enriched = self.enrich_repository_data(repo_data)
                all_repositories.append(enriched)
                time.sleep(1)

        logger.info(f"[Data Collection] Total repositories collected: {len(all_repositories)}")

        seen_ids = set()
        unique_repos = []
        for repo in all_repositories:
            if repo['repo_id'] not in seen_ids:
                seen_ids.add(repo['repo_id'])
                unique_repos.append(repo)

        logger.info(f"[Data Collection] Unique repositories after deduplication: {len(unique_repos)}")

        return unique_repos

def collect_data():
    collector = GitHubDataCollector()
    repositories = collector.collect_all_data()

    output_json = RAW_DATA_DIR / "repositories.json"
    save_json(repositories, output_json)
    logger.info(f"[Data Collection] Saved to {output_json}")

    df = pd.DataFrame(repositories)
    output_csv = RAW_DATA_DIR / "repositories_preview.csv"
    df.to_csv(output_csv, index=False)
    logger.info(f"[Data Collection] Saved preview to {output_csv}")

    return repositories

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    collect_data()
