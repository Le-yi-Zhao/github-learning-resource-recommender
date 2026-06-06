#!/usr/bin/env python3
"""
监控训练进度
"""
import os
from pathlib import Path

log_file = "/tmp/claude-0/-root-autodl-tmp/e3463e11-4139-4909-a209-06c0c6165e42/tasks/by4apxs8q.output"
training_log = Path("/root/autodl-tmp/离散final/github-learning-resource-recommender/training.log")

print("=" * 70)
print("🚀 完整流程运行进度监控")
print("=" * 70)
print()

# 检查日志文件
if os.path.exists(log_file):
    with open(log_file, 'r') as f:
        lines = f.readlines()

    # 查找关键步骤
    steps_completed = []
    current_step = None

    for line in lines:
        if "[INFO] ============" in line:
            continue
        if "Step 1: Data Collection" in line:
            steps_completed.append("✅ Step 1: 数据采集")
        elif "Step 2: Data Preprocessing" in line:
            steps_completed.append("✅ Step 2: 数据预处理")
            current_step = "数据预处理"
        elif "Step 3: Weak Label Generation" in line:
            steps_completed.append("✅ Step 3: 弱标签生成")
            current_step = "弱标签生成"
        elif "Step 4: Feature Engineering" in line:
            steps_completed.append("✅ Step 4: 特征工程")
            current_step = "特征工程"
        elif "Step 5: Graph Construction" in line:
            steps_completed.append("✅ Step 5: 图构建")
            current_step = "图构建"
        elif "Step 6: Creating Train/Val/Test Splits" in line:
            steps_completed.append("✅ Step 6: 数据划分")
            current_step = "数据划分"
        elif "Step 7: Training GraphSAGE Model" in line:
            steps_completed.append("✅ Step 7: 模型训练")
            current_step = "模型训练"
        elif "Step 8: Running Baseline Methods" in line:
            steps_completed.append("✅ Step 8: 基线方法")
            current_step = "基线方法"
        elif "Step 9: Generating GNN Recommendations" in line:
            steps_completed.append("✅ Step 9: 生成推荐")
            current_step = "生成推荐"
        elif "Step 10: Evaluation" in line:
            steps_completed.append("✅ Step 10: 评价指标")
            current_step = "评价指标"
        elif "Pipeline completed successfully" in line:
            current_step = "✅ 全部完成！"

    print("📊 已完成步骤:")
    print("-" * 70)
    for step in steps_completed:
        print(f"  {step}")

    if current_step and current_step != "✅ 全部完成！":
        print()
        print(f"🔄 当前步骤: {current_step}")
    elif current_step == "✅ 全部完成！":
        print()
        print("🎉 " + current_step)

    print()
    print("📝 最新日志 (最后20行):")
    print("-" * 70)
    for line in lines[-20:]:
        print(line.rstrip())

else:
    print("⏳ 日志文件尚未生成，程序启动中...")

print()
print("=" * 70)
print("💡 提示:")
print("  - 总步骤: 10步")
print("  - 预计时间: 30-40分钟")
print("  - 实时监控: python monitor_training.py")
print("  - 查看详细日志: tail -f training.log")
print("=" * 70)
