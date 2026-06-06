#!/usr/bin/env python3
"""
监控数据采集进度
"""
import time
import os
from pathlib import Path

log_file = "/tmp/claude-0/-root-autodl-tmp/e3463e11-4139-4909-a209-06c0c6165e42/tasks/belactdyy.output"
data_file = Path("/root/autodl-tmp/离散final/github-learning-resource-recommender/data/raw/repositories.json")

print("=" * 60)
print("GitHub 数据采集进度监控")
print("=" * 60)
print()

# 检查日志文件
if os.path.exists(log_file):
    with open(log_file, 'r') as f:
        lines = f.readlines()

    # 查找最新的进度信息
    print("📊 最新采集日志 (最后30行):")
    print("-" * 60)
    for line in lines[-30:]:
        print(line.rstrip())
    print()

# 检查数据文件
if data_file.exists():
    import json
    with open(data_file, 'r') as f:
        data = json.load(f)

    print()
    print("=" * 60)
    print(f"✅ 已采集仓库数量: {len(data)}")

    # 统计各类别数量
    from collections import Counter
    categories = Counter([repo.get('initial_category', 'Unknown') for repo in data])
    print()
    print("📈 各类别分布:")
    for cat, count in categories.items():
        print(f"  - {cat}: {count}")

    print("=" * 60)
else:
    print("⏳ 数据文件尚未生成，采集进行中...")

print()
print("💡 提示:")
print("  - 目标: 1200个仓库")
print("  - 预计时间: 30-60分钟")
print("  - 运行此脚本查看实时进度: python monitor_progress.py")
