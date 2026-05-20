# NotebookLM Watermark Remover

一个通用的去水印 Skill，专门去除 NotebookLM 演示文稿 PDF 右下角的文字水印，支持复杂背景的智能修复。

## 快速开始
```bash
# 1. 安装系统依赖 poppler (以 Mac 为例)
brew install poppler

# 2. 安装 Python 依赖
pip install -r requirements.txt

# 3. 运行去水印
python remove_watermark.py --input test.pdf --output ./output_images
```
