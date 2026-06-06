"""
生成项目演示的可视化图表
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import json
from pathlib import Path

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

# 创建输出目录
output_dir = Path("outputs/presentation")
output_dir.mkdir(exist_ok=True)

print("📊 开始生成可视化图表...")

# ============================================================
# 1. 性能对比柱状图
# ============================================================
print("1. 生成性能对比图...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('模型性能对比：133样本 vs 1087样本', fontsize=16, fontweight='bold')

# 1.1 整体指标对比
ax1 = axes[0, 0]
metrics = ['准确率', 'Macro F1']
small_data = [0.80, 0.722]
large_data = [0.787, 0.790]
x = np.arange(len(metrics))
width = 0.35

bars1 = ax1.bar(x - width/2, small_data, width, label='133样本', alpha=0.8)
bars2 = ax1.bar(x + width/2, large_data, width, label='1087样本', alpha=0.8)

ax1.set_ylabel('分数', fontsize=12)
ax1.set_title('整体性能指标', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(metrics)
ax1.legend()
ax1.set_ylim([0, 1])
ax1.grid(axis='y', alpha=0.3)

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10)

# 1.2 各类别F1对比
ax2 = axes[0, 1]
categories = ['Algorithms', 'Data Structures', 'Machine Learning']
small_f1 = [0.842, 0.500, 0.824]
large_f1 = [0.779, 0.806, 0.785]
x = np.arange(len(categories))

bars1 = ax2.bar(x - width/2, small_f1, width, label='133样本', alpha=0.8)
bars2 = ax2.bar(x + width/2, large_f1, width, label='1087样本', alpha=0.8)

ax2.set_ylabel('F1分数', fontsize=12)
ax2.set_title('各类别F1分数对比', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(categories, rotation=15, ha='right')
ax2.legend()
ax2.set_ylim([0, 1])
ax2.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)

# 1.3 推荐性能对比
ax3 = axes[1, 0]
methods = ['Keyword', 'TF-IDF', 'GNN']
small_prec = [0.65, 0.733, 0.733]
large_prec = [0.683, 0.683, 0.733]
x = np.arange(len(methods))

bars1 = ax3.bar(x - width/2, small_prec, width, label='133样本', alpha=0.8)
bars2 = ax3.bar(x + width/2, large_prec, width, label='1087样本', alpha=0.8)

ax3.set_ylabel('Precision@5', fontsize=12)
ax3.set_title('推荐方法性能对比', fontsize=13, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(methods)
ax3.legend()
ax3.set_ylim([0, 1])
ax3.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10)

# 1.4 Data Structures详细对比
ax4 = axes[1, 1]
ds_metrics = ['Precision', 'Recall', 'F1']
small_ds = [1.0, 0.333, 0.500]
large_ds = [0.906, 0.725, 0.806]
x = np.arange(len(ds_metrics))

bars1 = ax4.bar(x - width/2, small_ds, width, label='133样本', alpha=0.8)
bars2 = ax4.bar(x + width/2, large_ds, width, label='1087样本', alpha=0.8)

ax4.set_ylabel('分数', fontsize=12)
ax4.set_title('Data Structures性能突破', fontsize=13, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(ds_metrics)
ax4.legend()
ax4.set_ylim([0, 1.1])
ax4.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig(output_dir / '1_performance_comparison.png', dpi=300, bbox_inches='tight')
print(f"   ✓ 保存: {output_dir / '1_performance_comparison.png'}")
plt.close()

# ============================================================
# 2. 数据规模增长可视化
# ============================================================
print("2. 生成数据规模增长图...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('数据规模增长对比', fontsize=16, fontweight='bold')

# 2.1 仓库数量
ax1 = axes[0]
categories = ['Data\nStructures', 'Algorithms', 'Machine\nLearning']
small = [40, 47, 46]
large = [400, 338, 360]

x = np.arange(len(categories))
width = 0.35

bars1 = ax1.bar(x - width/2, small, width, label='133样本', alpha=0.8, color='skyblue')
bars2 = ax1.bar(x + width/2, large, width, label='1087样本', alpha=0.8, color='coral')

ax1.set_ylabel('仓库数量', fontsize=12)
ax1.set_title('各类别仓库数量', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(categories)
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10)

# 2.2 图结构规模
ax2 = axes[1]
structure = ['节点数', '边数', '特征维度']
small = [843, 2169, 3713]
large = [4339, 19764, 6255]

# 归一化显示
small_norm = [s / max(small) for s in small]
large_norm = [l / max(large) for l in large]

x = np.arange(len(structure))
bars1 = ax2.bar(x - width/2, small_norm, width, label='133样本', alpha=0.8, color='lightgreen')
bars2 = ax2.bar(x + width/2, large_norm, width, label='1087样本', alpha=0.8, color='salmon')

ax2.set_ylabel('归一化值', fontsize=12)
ax2.set_title('图结构规模（归一化）', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(structure)
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

# 添加实际数值
for i, (s, l) in enumerate(zip(small, large)):
    ax2.text(i - width/2, small_norm[i] + 0.02, f'{s}', ha='center', fontsize=9)
    ax2.text(i + width/2, large_norm[i] + 0.02, f'{l}', ha='center', fontsize=9)

# 2.3 增长倍数
ax3 = axes[2]
metrics = ['总样本', '节点数', '边数', '特征维度']
growth = [8.2, 5.1, 9.1, 1.7]

bars = ax3.barh(metrics, growth, alpha=0.8, color='mediumseagreen')
ax3.set_xlabel('增长倍数', fontsize=12)
ax3.set_title('数据规模增长倍数', fontsize=13, fontweight='bold')
ax3.grid(axis='x', alpha=0.3)

for i, (bar, val) in enumerate(zip(bars, growth)):
    ax3.text(val + 0.2, i, f'{val:.1f}x', va='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / '2_data_scale_growth.png', dpi=300, bbox_inches='tight')
print(f"   ✓ 保存: {output_dir / '2_data_scale_growth.png'}")
plt.close()

# ============================================================
# 3. 训练过程可视化
# ============================================================
print("3. 生成训练过程图...")

# 读取训练日志
try:
    train_log = pd.read_csv('outputs/metrics/training_log.csv')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('模型训练过程', fontsize=16, fontweight='bold')

    # 3.1 损失曲线
    ax1 = axes[0]
    ax1.plot(train_log['epoch'], train_log['train_loss'],
             marker='o', label='训练损失', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('损失值', fontsize=12)
    ax1.set_title('训练损失变化', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 3.2 F1曲线
    ax2 = axes[1]
    ax2.plot(train_log['epoch'], train_log['train_f1'],
             marker='o', label='训练F1', linewidth=2, markersize=4)
    ax2.plot(train_log['epoch'], train_log['val_f1'],
             marker='s', label='验证F1', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('F1分数', fontsize=12)
    ax2.set_title('F1分数变化', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 标记最佳点
    best_idx = train_log['val_f1'].idxmax()
    best_epoch = train_log.loc[best_idx, 'epoch']
    best_f1 = train_log.loc[best_idx, 'val_f1']
    ax2.scatter([best_epoch], [best_f1], color='red', s=100, zorder=5)
    ax2.annotate(f'Best: {best_f1:.3f}\nEpoch {int(best_epoch)}',
                xy=(best_epoch, best_f1), xytext=(best_epoch + 10, best_f1 - 0.1),
                fontsize=10, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
                arrowprops=dict(arrowstyle='->', color='red'))

    plt.tight_layout()
    plt.savefig(output_dir / '3_training_process.png', dpi=300, bbox_inches='tight')
    print(f"   ✓ 保存: {output_dir / '3_training_process.png'}")
    plt.close()
except Exception as e:
    print(f"   ⚠ 训练日志读取失败: {e}")

# ============================================================
# 4. 类别分布饼图
# ============================================================
print("4. 生成类别分布图...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('数据集类别分布', fontsize=16, fontweight='bold')

# 4.1 133样本分布
ax1 = axes[0]
labels1 = ['Data Structures\n(40)', 'Algorithms\n(47)', 'Machine Learning\n(46)']
sizes1 = [40, 47, 46]
colors1 = ['#ff9999', '#66b3ff', '#99ff99']
explode1 = (0.1, 0, 0)

ax1.pie(sizes1, explode=explode1, labels=labels1, colors=colors1,
        autopct='%1.1f%%', shadow=True, startangle=90, textprops={'fontsize': 11})
ax1.set_title('133样本分布\n(不平衡)', fontsize=13, fontweight='bold')

# 4.2 1087样本分布
ax2 = axes[1]
labels2 = ['Data Structures\n(400)', 'Algorithms\n(338)', 'Machine Learning\n(360)']
sizes2 = [400, 338, 360]
colors2 = ['#ff9999', '#66b3ff', '#99ff99']
explode2 = (0.05, 0, 0)

ax2.pie(sizes2, explode=explode2, labels=labels2, colors=colors2,
        autopct='%1.1f%%', shadow=True, startangle=90, textprops={'fontsize': 11})
ax2.set_title('1087样本分布\n(更平衡)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / '4_category_distribution.png', dpi=300, bbox_inches='tight')
print(f"   ✓ 保存: {output_dir / '4_category_distribution.png'}")
plt.close()

# ============================================================
# 5. 改进热力图
# ============================================================
print("5. 生成改进热力图...")

fig, ax = plt.subplots(figsize=(10, 6))

# 改进数据 (百分比)
improvements = np.array([
    [-7.5, 61.1, -4.7],   # F1变化
    [-13.8, -9.4, 12.5],  # Precision变化
    [0.4, 117.7, -18.6],  # Recall变化
])

categories = ['Algorithms', 'Data Structures', 'Machine Learning']
metrics = ['F1变化%', 'Precision变化%', 'Recall变化%']

# 创建热力图
im = ax.imshow(improvements, cmap='RdYlGn', aspect='auto', vmin=-50, vmax=120)

# 设置刻度
ax.set_xticks(np.arange(len(categories)))
ax.set_yticks(np.arange(len(metrics)))
ax.set_xticklabels(categories, fontsize=12)
ax.set_yticklabels(metrics, fontsize=12)

# 添加数值
for i in range(len(metrics)):
    for j in range(len(categories)):
        text = ax.text(j, i, f'{improvements[i, j]:.1f}%',
                      ha="center", va="center", color="black",
                      fontsize=12, fontweight='bold')

ax.set_title('各类别各指标改进幅度 (133→1087样本)', fontsize=14, fontweight='bold', pad=20)
fig.colorbar(im, ax=ax, label='改进百分比')

plt.tight_layout()
plt.savefig(output_dir / '5_improvement_heatmap.png', dpi=300, bbox_inches='tight')
print(f"   ✓ 保存: {output_dir / '5_improvement_heatmap.png'}")
plt.close()

# ============================================================
# 6. 架构图（文本版）
# ============================================================
print("6. 生成系统架构图...")

fig, ax = plt.subplots(figsize=(12, 8))
ax.axis('off')

# 使用matplotlib绘制流程图
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

boxes = [
    # (x, y, width, height, text, color)
    (0.5, 8, 2, 0.8, 'GitHub API\n数据采集', '#FFB6C1'),
    (3, 8, 2, 0.8, '数据预处理\n去重/清洗', '#87CEEB'),
    (5.5, 8, 2, 0.8, '弱标签生成\n关键词匹配', '#98FB98'),

    (1.75, 6.5, 2.5, 0.8, 'TF-IDF特征\n(6255维)', '#FFE4B5'),
    (4.75, 6.5, 2.5, 0.8, '元数据特征\nStars/Forks/等', '#DDA0DD'),

    (2.5, 5, 3, 0.8, '异构图构建\n4339节点/19764边', '#F0E68C'),

    (1, 3.5, 2, 0.8, 'GraphSAGE\n图神经网络', '#FFA07A'),
    (3.5, 3.5, 2, 0.8, 'TF-IDF\n基线方法', '#20B2AA'),
    (6, 3.5, 2, 0.8, 'Keyword\n基线方法', '#778899'),

    (3, 2, 3, 0.8, '推荐结果融合', '#9370DB'),

    (3, 0.5, 3, 0.8, 'Streamlit\nWeb界面', '#FF6347'),
]

for x, y, w, h, text, color in boxes:
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                         edgecolor='black', facecolor=color, linewidth=2)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
           fontsize=10, fontweight='bold', multialignment='center')

# 添加箭头
arrows = [
    (1.5, 7.2, 3, 7.2),
    (4, 7.2, 5.5, 7.2),
    (3, 6.5, 3, 5.8),
    (6, 6.5, 6, 5.8),
    (4, 5, 2, 4.3),
    (4, 5, 4.5, 4.3),
    (4, 5, 7, 4.3),
    (2, 2.8, 4, 2.8),
    (5.5, 2.8, 5, 2.8),
    (7, 2.8, 6, 2.8),
    (4.5, 2, 4.5, 1.3),
]

for x1, y1, x2, y2 in arrows:
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->', mutation_scale=20,
                           linewidth=2, color='black')
    ax.add_patch(arrow)

ax.set_xlim(0, 8.5)
ax.set_ylim(0, 9)
ax.set_title('GitHub学习资源推荐系统架构', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(output_dir / '6_system_architecture.png', dpi=300, bbox_inches='tight')
print(f"   ✓ 保存: {output_dir / '6_system_architecture.png'}")
plt.close()

print("\n✅ 所有可视化图表生成完成！")
print(f"📁 保存位置: {output_dir.absolute()}")
print("\n生成的图表:")
print("  1. 1_performance_comparison.png - 性能对比")
print("  2. 2_data_scale_growth.png - 数据规模增长")
print("  3. 3_training_process.png - 训练过程")
print("  4. 4_category_distribution.png - 类别分布")
print("  5. 5_improvement_heatmap.png - 改进热力图")
print("  6. 6_system_architecture.png - 系统架构")
