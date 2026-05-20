import numpy as np
import cv2
import pytest

# 导入将要实现的模块
from remove_watermark import get_watermark_mask

def test_mask_generator_should_extract_watermark():
    # 1. 模拟生成一张 2000x1125 像素的幻灯片图像（背景为浅灰色渐变色）
    height, width = 1125, 2000
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        img[y, :, :] = int(200 + 40 * (y / height)) # 渐变背景

    # 2. 在右下角绘制淡灰色的 "notebooklm" 水印文字
    # 水印在宽度的最后 12%（即 1760-2000），高度的最后 8%（即 1035-1125）
    text_x = 1800
    text_y = 1080
    cv2.putText(img, "notebooklm", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (180, 180, 180), 2, cv2.LINE_AA)

    # 3. 运行掩膜提取器
    mask = get_watermark_mask(img)

    # 4. 验证 Mask 应为二值化图且尺寸匹配
    assert mask.shape == (height, width)
    assert mask.dtype == np.uint8

    # 5. 验证在水印文字的中心像素位置，Mask 值必须为 255 (即需要修补区域)
    # 并且在图片的其他左上角等大片区域，Mask 值必须为 0
    assert mask[text_y - 5, text_x + 10] == 255
    assert mask[100, 100] == 0
