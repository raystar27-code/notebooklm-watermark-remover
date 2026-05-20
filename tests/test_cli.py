import os
import tempfile
import numpy as np
from PIL import Image
import pytest
from remove_watermark import process_pdf

def test_process_pdf_integration(monkeypatch):
    # 1. 模拟 convert_from_path 以免在没有 poppler 依赖时跑 CI 挂掉
    # 创建模拟 of PIL Image 作为页对象
    mock_image = Image.fromarray(np.uint8(np.zeros((1125, 2000, 3))))
    
    def mock_convert_from_path(pdf_path, dpi=200):
        return [mock_image, mock_image] # 模拟 2 页 PDF
        
    import pdf2image
    monkeypatch.setattr(pdf2image, "convert_from_path", mock_convert_from_path)

    # 2. 创建临时输出目录
    with tempfile.TemporaryDirectory() as temp_dir:
        # 3. 运行 process_pdf 全流程（传递一个假的 pdf 路径，因为我们 Mock 了读取逻辑）
        # 我们先在临时目录建个虚拟的 pdf 文件，骗过 os.path.exists 检测
        dummy_pdf = os.path.join(temp_dir, "test.pdf")
        with open(dummy_pdf, "w") as f:
            f.write("%PDF-1.4 mock")

        process_pdf(dummy_pdf, temp_dir, dpi=100)

        # 4. 验证是否生成了两张去水印的 png 图片
        assert os.path.exists(os.path.join(temp_dir, "page_001.png"))
        assert os.path.exists(os.path.join(temp_dir, "page_002.png"))
