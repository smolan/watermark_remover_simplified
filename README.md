# Watermark Remover

一个基于OCR文本检测和LaMa图像修复技术的水印移除工具。该项目能够自动检测图像中的文本水印，并使用先进的图像修复技术将其移除。

## 🌟 功能特点

- **智能文本检测**: 使用EasyOCR进行中英文文本检测，准确识别水印区域
- **高质量图像修复**: 基于LaMa模型进行图像修复，保持图像质量
- **自动尺寸适配**: 支持不同尺寸的图像输入，自动进行缩放和填充处理
- **GPU加速支持**: 支持CUDA加速，提高处理速度
- **批量处理能力**: 可扩展支持批量图像处理

## 📦 安装指南

### 环境要求

- Python 3.8+
- PyTorch 1.9+
- CUDA 11.0+ (可选，用于GPU加速)

### 安装步骤

1. 克隆仓库
```bash
git clone https://github.com/your-username/watermark-remover.git
cd watermark-remover
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

3. 下载模型文件
```bash
# 确保models目录存在
mkdir -p models
# 下载LaMa模型（约200MB）
#"https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
#放在models目录下

## 🚀 快速开始

### 基本使用

```python
from watermark_remover import remove_watermark_with_lama

# 处理单张图像
result = remove_watermark_with_lama('input_image.png')
```

### 命令行使用

```bash
python watermark_remover.py
```

### 完整示例

```python
import cv2
from watermark_remover import remove_watermark_with_lama

# 处理图像并保存结果
input_path = 'test.png'
output_path = 'result.png'

result = remove_watermark_with_lama(input_path)
if result is not None:
    cv2.imwrite(output_path, result)
    print(f"水印移除完成！结果保存为: {output_path}")
else:
    print("处理失败，请检查输入图像和模型文件")
```

MIT License

Copyright (c) 2024 Watermark Remover Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
