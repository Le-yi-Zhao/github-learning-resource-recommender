#!/bin/bash

# GitHub提交准备脚本
# 用于清理项目并准备提交到GitHub

echo "=========================================="
echo "GitHub 提交准备脚本"
echo "=========================================="
echo ""

# 1. 清理临时文件和日志
echo "📝 步骤 1: 清理临时文件..."
rm -f *.log
rm -f training*.log
rm -f data_collection.log
rm -rf __pycache__
find . -type d -name "__pycache__" -exec rm -r {} + 2>/dev/null
find . -type f -name "*.pyc" -delete
echo "   ✓ 临时文件已清理"

# 2. 检查必要文件
echo ""
echo "📋 步骤 2: 检查必要文件..."

required_files=(
    "README.md"
    "LICENSE"
    "requirements.txt"
    "config.yaml"
    ".gitignore"
    ".env.example"
    "CONTRIBUTING.md"
)

all_exist=true
for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "   ✓ $file"
    else
        echo "   ✗ $file (缺失)"
        all_exist=false
    fi
done

if [ "$all_exist" = false ]; then
    echo ""
    echo "⚠️  有必要文件缺失，请先创建这些文件"
    exit 1
fi

# 3. 检查目录结构
echo ""
echo "📁 步骤 3: 检查目录结构..."

required_dirs=(
    "src"
    "scripts"
    "tests"
    "data/raw"
    "data/processed"
    "outputs/models"
    "outputs/metrics"
    "outputs/figures"
    "outputs/recommendations"
)

for dir in "${required_dirs[@]}"; do
    if [ -d "$dir" ]; then
        echo "   ✓ $dir/"
    else
        echo "   ✗ $dir/ (缺失)"
        mkdir -p "$dir"
        touch "$dir/.gitkeep"
        echo "      → 已创建"
    fi
done

# 4. 检查 .env 文件
echo ""
echo "🔐 步骤 4: 检查环境变量..."
if [ -f ".env" ]; then
    echo "   ⚠️  .env 文件存在"
    echo "      请确保 .env 在 .gitignore 中（已包含）"
    echo "      不要将 .env 提交到 GitHub！"
else
    echo "   ✓ 未找到 .env 文件"
fi

# 5. 生成项目统计
echo ""
echo "📊 步骤 5: 项目统计..."

# 统计代码行数
echo ""
echo "   代码统计:"
echo "   ----------------------------------------"
python_files=$(find src scripts tests -name "*.py" 2>/dev/null | wc -l)
python_lines=$(find src scripts tests -name "*.py" -exec wc -l {} + 2>/dev/null | tail -1 | awk '{print $1}')
echo "   Python 文件: $python_files 个"
echo "   代码行数: $python_lines 行"

# 统计文件数
echo ""
echo "   文件统计:"
echo "   ----------------------------------------"
echo "   总文件数: $(find . -type f | wc -l)"
echo "   Python 文件: $(find . -name "*.py" | wc -l)"
echo "   Markdown 文档: $(find . -name "*.md" | wc -l)"
echo "   YAML 配置: $(find . -name "*.yaml" -o -name "*.yml" | wc -l)"

# 6. Git 状态检查
echo ""
echo "🔍 步骤 6: Git 状态..."
if [ -d ".git" ]; then
    echo "   ✓ Git 仓库已初始化"
    echo ""
    echo "   当前分支: $(git branch --show-current 2>/dev/null || echo '未知')"
    echo "   未跟踪文件数: $(git status --porcelain 2>/dev/null | grep '^??' | wc -l)"
    echo "   已修改文件数: $(git status --porcelain 2>/dev/null | grep '^ M' | wc -l)"
else
    echo "   ⚠️  Git 仓库未初始化"
    echo ""
    read -p "   是否初始化 Git 仓库? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        git init
        echo "   ✓ Git 仓库已初始化"
    fi
fi

# 7. 提供下一步建议
echo ""
echo "=========================================="
echo "✅ 准备完成！"
echo "=========================================="
echo ""
echo "📝 下一步操作:"
echo ""
echo "1. 初始化 Git 仓库（如果还没有）:"
echo "   git init"
echo ""
echo "2. 添加所有文件:"
echo "   git add ."
echo ""
echo "3. 创建初始提交:"
echo "   git commit -m 'Initial commit: GitHub Learning Resource Recommender'"
echo ""
echo "4. 在 GitHub 上创建新仓库，然后:"
echo "   git remote add origin https://github.com/yourusername/repo-name.git"
echo "   git branch -M main"
echo "   git push -u origin main"
echo ""
echo "⚠️  重要提醒:"
echo "   • 确保 .env 文件不会被提交（已在 .gitignore 中）"
echo "   • 大文件（data/raw/, outputs/models/）已被忽略"
echo "   • 检查 README.md 中的个人信息并更新"
echo ""
echo "📚 文档位置:"
echo "   • README.md - 项目主页"
echo "   • CONTRIBUTING.md - 贡献指南"
echo "   • 使用指南.md - 详细使用说明"
echo "   • 数据扩展最终报告.md - 性能分析"
echo ""
