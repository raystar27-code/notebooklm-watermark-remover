# PDF 水印移除技能 (PDF Watermark Remover Skill)

主要是用于精准、无痕地去除 NotebookLM 生成的演示文稿当中的右下角 "notebooklm" 水印。本 Skill 采用了 **黄金双效 Mask 策略** 与 **LaMa (Resolution-robust Large Mask Inpainting) 深度学习修复引擎**，能够实现商业级无痕水印清除，完美保留背景的高频桌面网纹与纸张颗粒感。

## 运行前提条件
1. **系统依赖 `poppler`** (用于将 PDF 转换为高清图片):
   - macOS: `brew install poppler`
   - Linux (Debian/Ubuntu): `sudo apt-get install poppler-utils`
   - Windows: 下载 `poppler` 编译包并将其 `bin` 路径加入系统环境变量 `PATH`。

2. **Python 环境与库依赖**:
   - Python 3.8+
   - 已安装依赖: `pip install -r requirements.txt`
   > [!NOTE]
   > 运行前需要自动联网下载 LaMa 深度学习模型权重文件 (`big-lama.pt`)，模型会被自动下载并缓存在系统家目录下的 `.cache` 文件夹中。首次运行或加载可能需要 1~2 分钟。

## 水印定位与修复核心原理
1. **黄金双效 Mask 策略**:
   - **精确 X 轴锁定**：通过对右下角 ROI (最后 12% 宽度, 最后 8% 高度) 的连通域进行多字符水平线聚类，通过评分制剔除噪点，精确定位水印真实的左右和上下边界。
   - **Canny 边框捕捉**：对 ROI 进行高斯模糊平滑噪点，使用 Canny 提取水印圆角长方形边框和阴影轮廓，进行中度膨胀。
   - **降噪实心笔画**：大 C 值自适应阈值过滤掉半透明背景，只提取内部黑色字体笔画，并进行连通域面积清洗，只保留文字主笔画并进行膨胀。
   - **双效合并**：对边框掩膜与笔画掩膜进行按位或 (`bitwise_or`) 合并，生成极其紧凑、精准的像素笔画级 Mask。
2. **LaMa 深度学习修复**:
   - 相比于传统 OpenCV Telea 扩散算法在背景产生“平滑模糊补丁”，LaMa 使用快速傅里叶卷积 (FFC) 拥有全局感受野，能够读懂周围图像的复杂背景纹理（如细密格点、木质纹理），并在受污区域重建出与周围完美一致的高频图案，实现完全隐形的商业级去水印效果。

## 调用规约与接口
可以直接在终端执行 `remove_watermark.py` 脚本：

```bash
python remove_watermark.py --input <pdf路径> --output <输出目录> --dpi [dpi值, 默认200]
```

### 期望输出
在指定的 `<输出目录>` 下生成以 `page_001.png`, `page_002.png` 命名的干净、无损、去水印的高清图像序列。

