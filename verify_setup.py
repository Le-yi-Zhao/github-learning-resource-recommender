#!/usr/bin/env python3
"""
Project structure verification script
"""

import sys
from pathlib import Path

def check_project_structure():
    print("Checking project structure...")

    required_files = [
        "README.md",
        "requirements.txt",
        ".env.example",
        "config.yaml",
        "app.py",
        "scripts/run_all.py",
        "scripts/collect_data.py",
        "scripts/build_graph.py",
        "scripts/train.py",
        "scripts/evaluate.py",
        "src/__init__.py",
        "src/config.py",
        "src/utils.py",
        "src/data_collection.py",
        "src/preprocessing.py",
        "src/weak_labeling.py",
        "src/feature_engineering.py",
        "src/graph_builder.py",
        "src/dataset.py",
        "src/model.py",
        "src/train_gnn.py",
        "src/baselines.py",
        "src/recommender.py",
        "src/evaluation.py",
        "tests/test_weak_labeling.py",
        "tests/test_graph_builder.py",
        "tests/test_recommender.py"
    ]

    required_dirs = [
        "data/raw",
        "data/processed",
        "data/cache",
        "outputs/metrics",
        "outputs/models",
        "outputs/figures",
        "outputs/recommendations"
    ]

    missing_files = []
    missing_dirs = []

    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)

    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            missing_dirs.append(dir_path)

    if missing_files:
        print("\n❌ Missing files:")
        for f in missing_files:
            print(f"  - {f}")

    if missing_dirs:
        print("\n❌ Missing directories:")
        for d in missing_dirs:
            print(f"  - {d}")

    if not missing_files and not missing_dirs:
        print("\n✅ All required files and directories are present!")
        return True
    else:
        return False

def check_imports():
    print("\nChecking Python imports...")

    try:
        import yaml
        import requests
        import pandas
        import numpy
        import sklearn
        import networkx
        import matplotlib
        import streamlit
        import tqdm
        import torch
        print("✅ All required packages are importable!")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("\nPlease run: pip install -r requirements.txt")
        return False

def check_env():
    print("\nChecking environment configuration...")

    if Path(".env").exists():
        print("✅ .env file exists")
        with open(".env") as f:
            content = f.read()
            if "GITHUB_TOKEN" in content and "your_github_token_here" not in content:
                print("✅ GitHub token appears to be configured")
                return True
            else:
                print("⚠️  GitHub token not configured in .env")
                print("   Please edit .env and add your GitHub token")
                return False
    else:
        print("⚠️  .env file not found")
        print("   Please copy .env.example to .env and add your GitHub token")
        return False

if __name__ == "__main__":
    print("="*60)
    print("GitHub Learning Resource Recommender - Setup Verification")
    print("="*60)

    structure_ok = check_project_structure()
    imports_ok = check_imports()
    env_ok = check_env()

    print("\n" + "="*60)
    if structure_ok and imports_ok:
        print("✅ Project setup is complete!")
        print("\nNext steps:")
        if not env_ok:
            print("1. Configure your GitHub token in .env")
            print("2. Run: python scripts/run_all.py")
        else:
            print("1. Run: python scripts/run_all.py")
            print("2. Run: streamlit run app.py")
    else:
        print("❌ Setup incomplete. Please fix the issues above.")
        sys.exit(1)
    print("="*60)
