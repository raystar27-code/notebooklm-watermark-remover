import numpy as np
import cv2
import pytest

# 导入模块
from remove_watermark import inpaint_watermark

def test_inpaint_watermark_should_restore_clean_background():
    # 1. 模拟生成原始的干净渐变背景
    height, width = 1125, 2000
    clean_img = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        clean_img[y, :, :] = int(180 + 50 * (y / height))

    # 2. 复制一份，绘制文字水印
    polluted_img = clean_img.copy()
    text_x = 1800
    text_y = 1080
    cv2.putText(polluted_img, "notebooklm", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2, cv2.LINE_AA)

    # 3. 运行去水印
    restored_img = inpaint_watermark(polluted_img)

    # 4. 验证修复后的图片，水印区域的均方误差 (MSE) 应该极其小，与原始干净的背景几乎一致
    # 我们取水印中心区域 of ROI 进行对比
    roi_clean = clean_img[text_y - 20 : text_y + 10, text_x : text_x + 150]
    roi_restored = restored_img[text_y - 20 : text_y + 10, text_x : text_x + 150]

    mse = np.mean((roi_clean.astype(float) - roi_restored.astype(float)) ** 2)
    # 完美修复通常 MSE 会小于 5.0，肉眼完全看不出任何差异
    assert mse < 5.0
