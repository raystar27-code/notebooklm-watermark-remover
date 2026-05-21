# NotebookLM Watermark Remover

一个通用的去水印 Skill，专门去除 NotebookLM 演示文稿 PDF 右下角的文字与半透明圆角矩形水印。

底层依托 **黄金双效 Mask 策略**（高斯-Canny 边缘合并与自适应降噪字迹）以及 **LaMa (Resolution-robust Large Mask Inpainting) 深度学习修复引擎**，能够理解并无损重建极其高频复杂的背景纹理（如桌面沙粒感、格点微纹、渐变网孔等），实现肉眼难以察觉的商业级无痕修复。

## 快速开始

### 1. 安装系统依赖 poppler (以 Mac 为例)
```bash
brew install poppler
```

### 2. 安装 Python 依赖
建议使用虚拟环境，然后运行：
```bash
pip install -r requirements.txt
```
> [!NOTE]
> 首次运行去水印脚本时，模型会自动下载深度学习权重文件 `big-lama.pt`（约几十MB），该文件会缓存在系统家目录下（如 `~/.cache/`），根据网络情况，首次加载可能需要 1~2 分钟。

### 3. 运行去水印
```bash
python remove_watermark.py --input test.pdf --output ./output_images --dpi 200
```
运行完成后，`./output_images` 文件夹中将生成去水印后的高清 PNG 帧序列（以 `page_001.png`, `page_002.png` 命名）。

