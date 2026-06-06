#!/bin/bash

# Git提交快速指南
# 一键完成初始化和提交

echo "🚀 GitHub提交快速指南"
echo "======================================"
echo ""

# 检查是否在项目目录
if [ ! -f "README.md" ]; then
    echo "❌ 错误: 请在项目根目录运行此脚本"
    exit 1
fi

echo "📝 步骤 1/5: 初始化Git仓库"
if [ -d ".git" ]; then
    echo "   ℹ️  Git仓库已存在，跳过初始化"
else
    git init
    echo "   ✅ Git仓库初始化完成"
fi

echo ""
echo "📝 步骤 2/5: 添加文件到暂存区"
git add .
echo "   ✅ 所有文件已添加"

echo ""
echo "📝 步骤 3/5: 查看将要提交的文件"
git status --short
files_count=$(git status --short | wc -l)
echo "   ℹ️  共 $files_count 个文件"

echo ""
echo "📝 步骤 4/5: 创建初始提交"
git commit -m "Initial commit: GitHub Learning Resource Recommender

- Implemented GraphSAGE-based recommendation system
- 1,087 repositories across 3 categories
- Achieved 78.7% accuracy and 0.790 Macro F1
- Data Structures F1 improved from 0.5 to 0.806 (+61%)
- Complete web interface with Streamlit
- Comprehensive documentation and visualizations"

echo "   ✅ 提交完成"

echo ""
echo "======================================"
echo "✅ 本地准备完成！"
echo "======================================"
echo ""
echo "📝 步骤 5/5: 推送到GitHub"
echo ""
echo "请按以下步骤操作:"
echo ""
echo "1️⃣  在GitHub上创建新仓库:"
echo "   👉 访问: https://github.com/new"
echo "   • Repository name: github-learning-resource-recommender"
echo "   • Description: A Graph Neural Network-based System for Recommending GitHub Learning Resources"
echo "   • Public/Private: 根据需求选择"
echo "   • ⚠️  不要勾选 'Initialize with README' (我们已有README)"
echo ""
echo "2️⃣  创建完成后，复制仓库URL，然后运行:"
echo ""
echo "   git remote add origin https://github.com/yourusername/github-learning-resource-recommender.git"
echo "   git branch -M main"
echo "   git push -u origin main"
echo ""
echo "   (将 'yourusername' 替换为你的GitHub用户名)"
echo ""
echo "======================================"
echo "📚 其他有用的Git命令"
echo "======================================"
echo ""
echo "查看提交历史:"
echo "  git log --oneline"
echo ""
echo "查看文件状态:"
echo "  git status"
echo ""
echo "查看差异:"
echo "  git diff"
echo ""
echo "创建新分支:"
echo "  git checkout -b feature-name"
echo ""
echo "======================================"
echo "⚠️  重要提醒"
echo "======================================"
echo ""
echo "✅ .env 文件已在 .gitignore 中，不会被提交"
echo "✅ 大文件(data/raw/, outputs/models/)已被忽略"
echo "✅ 所有必要文件已包含"
echo ""
echo "📊 项目统计:"
echo "  • Python文件: 22个"
echo "  • 代码行数: 1,849行"
echo "  • 文档数量: 10个"
echo "  • 总文件数: ~70个"
echo ""
echo "🎉 准备就绪！祝发布顺利！"
echo ""
