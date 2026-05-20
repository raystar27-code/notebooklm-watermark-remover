# PDF 水印移除技能 (PDF Watermark Remover Skill)

主要是用于精准、无痕地去除 NotebookLM 生成的演示文稿当中的右下角 "notebooklm" 水印。处理速度经过优化以确保极其精准，将 PDF 转换为图片后进行像素级处理并保存。

## 运行前提条件
1. 系统必须安装 `poppler` (PDF转图片工具):
   - macOS: `brew install poppler`
   - Linux (Debian/Ubuntu): `sudo apt-get install poppler-utils`
2. 安装了 Python 3.8+，并已安装依赖:
   `pip install -r requirements.txt`

## 调用规约与接口
Agent 或用户可以在终端中执行 `remove_watermark.py` 脚本：

```bash
python remove_watermark.py --input <pdf路径> --output <输出目录> --dpi [dpi值, 默认200]
```

### 期望输出
在 `<输出目录>` 下生成以 `page_001.png`, `page_002.png` 命名的干净无水印图像序列帧。
