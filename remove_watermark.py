import cv2
import numpy as np

def get_watermark_mask(img: np.ndarray) -> np.ndarray:
    """
    通过自适应阈值分割和连通域几何过滤器，精准提取右下角 notebooklm 水印的笔画，生成 Mask。
    """
    height, width = img.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    # 1. 截取右下角的感兴趣区域 (ROI: 最后 12% 宽度, 最后 8% 高度)
    roi_w = int(width * 0.12)
    roi_h = int(height * 0.08)
    roi_x = width - roi_w
    roi_y = height - roi_h
    roi = img[roi_y:height, roi_x:width]

    # 2. 灰度化处理
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # 3. 自适应阈值分割：提取细节笔画并处理不同亮度的背景
    # 使用大 block 尺寸 (31)，高斯均值微调参数 (C=3)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 3
    )

    # 4. 连通域几何分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    
    # 动态阈值范围（基于图像高度调整，以适应不同 DPI 的 PDF）
    min_h = max(4, int(height * 0.005))
    max_h = int(height * 0.03)
    min_w = 2
    max_w = int(width * 0.02)
    min_area = max(5, int(height * 0.01))
    max_area = int(height * width * 0.0002)

    candidate_mask = np.zeros_like(thresh)
    valid_char_count = 0

    for i in range(1, num_labels):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        aspect_ratio = float(w) / h

        # 几何筛选条件
        if (min_h <= h <= max_h) and (min_w <= w <= max_w) and (min_area <= area <= max_area) and (0.15 <= aspect_ratio <= 2.2):
            candidate_mask[labels == i] = 255
            valid_char_count += 1

    # 5. 安全机制：如果检测到的类似字符小于 4 个，说明右下角没有水印（例如空白页或已裁切页）
    # 直接返回全黑的空 Mask，避免误伤背景
    if valid_char_count < 4:
        return mask

    # 6. 形态学膨胀：对笔画进行膨胀，使其刚好完全盖住文字
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated_roi_mask = cv2.dilate(candidate_mask, kernel, iterations=4)

    # 7. 贴回全局 Mask 的右下角
    mask[roi_y:height, roi_x:width] = dilated_roi_mask
    return mask

def inpaint_watermark(img: np.ndarray) -> np.ndarray:
    """
    检测输入图像中的 notebooklm 水印，并应用 Telea 算法对其进行无痕智能修复。
    """
    # 1. 获得极精准笔画掩膜
    mask = get_watermark_mask(img)

    # 2. 如果 Mask 全为 0，说明未检测到水印，直接返回原图
    if cv2.countNonZero(mask) == 0:
        return img

    # 3. 使用 OpenCV Telea 快速行进修补算法，修补半径设为 3
    restored = cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return restored


import argparse
import os
import sys
import pdf2image
from pdf2image import convert_from_path
from pdf2image.exceptions import PDFInfoNotInstalledError

def process_pdf(pdf_path: str, output_dir: str, dpi: int = 200):
    """
    将输入的 PDF 转换为高清图片，然后逐页去除 "notebooklm" 水印并保存至输出目录。
    """
    if not os.path.exists(pdf_path):
        print(f"Error: 找不到指定的 PDF 文件：{pdf_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] 正在转换 PDF: {pdf_path} (DPI={dpi}) ...")

    # 1. PDF 转换为图片序列，加入 poppler 的异常捕获
    try:
        pages = pdf2image.convert_from_path(pdf_path, dpi=dpi)
    except PDFInfoNotInstalledError:
        print("\n[!] 错误: 检测到系统缺少 poppler 依赖包！", file=sys.stderr)
        print("这是一个 PDF 处理依赖，需要安装后才能正常运行此 Skill。", file=sys.stderr)
        print("【安装指引】", file=sys.stderr)
        print("  - macOS (推荐): 运行 'brew install poppler'", file=sys.stderr)
        print("  - Linux (Debian/Ubuntu): 运行 'sudo apt-get install poppler-utils'", file=sys.stderr)
        print("  - Windows: 请下载 poppler 并在系统环境变量 PATH 中添加其 bin 目录。", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: 转换 PDF 失败: {str(e)}", file=sys.stderr)
        sys.exit(1)

    total_pages = len(pages)
    print(f"[+] PDF 转换成功。共计 {total_pages} 页，开始进行水印精准去除...")

    # 2. 遍历处理每一页
    for idx, page in enumerate(pages):
        page_num = idx + 1
        # 将 PIL 转换为 OpenCV BGR 格式
        img_bgr = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)

        # 去除水印
        clean_img = inpaint_watermark(img_bgr)

        # 保存图片
        output_filename = f"page_{page_num:03d}.png"
        output_path = os.path.join(output_dir, output_filename)
        cv2.imwrite(output_path, clean_img)

        print(f"  -> [{page_num}/{total_pages}] 已完成并保存至 {output_filename}")

    print(f"\n[✓] 恭喜！所有页面处理完毕。输出的干净图片保存在：{output_dir}")

if __name__ == "__main__":
    # 仅当作为脚本直接运行时解析命令行参数
    parser = argparse.ArgumentParser(description="NotebookLM PDF 去水印 Skill 执行脚本")
    parser.add_argument("--input", "-i", required=True, help="输入的 PDF 演示文稿路径")
    parser.add_argument("--output", "-o", required=True, help="去除水印后的图片输出文件夹路径")
    parser.add_argument("--dpi", "-d", type=int, default=200, help="PDF 渲染的 DPI 像素密度 (默认 200)")

    args = parser.parse_args()
    process_pdf(args.input, args.output, args.dpi)


