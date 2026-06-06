# Contributing to GitHub Learning Resource Recommender

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## 🚀 Getting Started

1. **Fork the repository**
2. **Clone your fork**
   ```bash
   git clone https://github.com/yourusername/github-learning-resource-recommender.git
   cd github-learning-resource-recommender
   ```
3. **Create a branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 💡 How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- Clear title and description
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, etc.)
- Error messages or screenshots

### Suggesting Enhancements

For feature requests:
- Use a clear, descriptive title
- Provide detailed description of the proposed feature
- Explain why this feature would be useful
- Include examples or mockups if applicable

### Pull Requests

1. **Write clean code**
   - Follow PEP 8 style guide
   - Add comments for complex logic
   - Write descriptive variable names

2. **Test your changes**
   ```bash
   pytest tests/
   ```

3. **Update documentation**
   - Update README.md if needed
   - Add docstrings to new functions
   - Update config.yaml comments

4. **Commit with clear messages**
   ```bash
   git commit -m "feat: add XYZ feature"
   git commit -m "fix: resolve ABC bug"
   git commit -m "docs: update installation guide"
   ```

5. **Push and create PR**
   ```bash
   git push origin feature/your-feature-name
   ```

## 🧪 Testing

Run tests before submitting:

```bash
# All tests
pytest tests/

# Specific test file
pytest tests/test_preprocessing.py

# With coverage
pytest --cov=src tests/
```

## 📝 Code Style

- Follow PEP 8
- Maximum line length: 100 characters
- Use type hints where possible
- Add docstrings to all functions

Example:
```python
def process_data(input_data: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """
    Process input data by applying threshold filtering.
    
    Args:
        input_data: Input DataFrame to process
        threshold: Filtering threshold (default: 0.5)
        
    Returns:
        Processed DataFrame
    """
    # Implementation
    return processed_data
```

## 🎯 Areas for Contribution

### High Priority
- [ ] Add more search keywords for better data coverage
- [ ] Implement additional GNN architectures (GAT, GCN)
- [ ] Add user feedback mechanism
- [ ] Improve Chinese language support

### Medium Priority
- [ ] Add API endpoint for programmatic access
- [ ] Implement caching for faster recommendations
- [ ] Add more visualization options
- [ ] Improve test coverage

### Documentation
- [ ] Add tutorial notebooks
- [ ] Create video demonstrations
- [ ] Translate documentation to other languages
- [ ] Add API reference documentation

## 🔍 Code Review Process

All submissions require review. We'll:
1. Check code quality and style
2. Verify tests pass
3. Review documentation
4. Test functionality
5. Provide feedback or approve

## 📜 Commit Message Guidelines

Use conventional commits:

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `style:` Code style changes (formatting, etc.)
- `refactor:` Code refactoring
- `test:` Adding or updating tests
- `chore:` Maintenance tasks

Examples:
```bash
feat: add CodeBERT embeddings support
fix: resolve NaN in feature matrix
docs: update installation instructions
refactor: simplify graph building logic
```

## ❓ Questions?

Feel free to:
- Open a discussion on GitHub
- Create an issue with the "question" label
- Contact the maintainers

## 🙏 Thank You!

Your contributions make this project better for everyone. We appreciate your time and effort!
