import cv2
import numpy as np
import torch
import os
import traceback
import easyocr
from lama_model import LaMa

# 设置EasyOCR模型存储目录
EASY_OCR_MODEL_DIR = os.path.join(os.getcwd(), 'models', 'easy_ocr_models')
os.makedirs(EASY_OCR_MODEL_DIR, exist_ok=True)

def resize_and_pad(image, target_size=(512, 512), fill_color=(127, 127, 127)):
    """
    将图像缩放到短边对齐目标尺寸，只在右边和下边补齐不足部分
    
    :param image: 输入图像 (H, W, C) BGR numpy数组
    :param target_size: 目标尺寸 (width, height)，短边将对齐此尺寸
    :param pad_color: 填充颜色 BGR格式
    :return: 处理后的图像, 缩放比例, 填充信息 (right_pad, bottom_pad), 原始尺寸
    """
    orig_h, orig_w = image.shape[:2]  # 原始高、宽
    target_w, target_h = target_size  # 目标宽、高
    
    # 计算缩放比例（短边对齐目标尺寸）
    scale_w = target_w / orig_w
    scale_h = target_h / orig_h
    scale = min(scale_w, scale_h)  # 取较小的缩放比例，保证短边对齐
    
    # 计算缩放后的尺寸
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    
    # 缩放图像
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # 只在右边和下边计算填充量（左边和上边不填充）
    right_pad = target_w - new_w  # 右边补齐宽度
    bottom_pad = target_h - new_h  # 下边补齐高度
    
    # 构建补齐后的图像（左边和上边保持0填充，只在右边和下边填充）
    if len(image.shape) == 3:
        padded = np.full((target_h, target_w, 3), fill_color, dtype=np.uint8)
    else:  # 灰度图（mask）
        padded = np.full((target_h, target_w), fill_color[0], dtype=np.uint8)
    
    # 将缩放后的图像放在左上角，右边和下边自动填充
    padded[0:new_h, 0:new_w] = resized
    
    return padded, scale, (right_pad, bottom_pad), (orig_h, orig_w)

def unpad_and_resize(original_image, scaled_mask, result_padded, scale, padding_info, orig_size):
    """
    移除右边和下边的补齐区域，缩放回原始尺寸，并将修复结果与原始图像混合
    
    :param original_image: 原始输入图像 (H, W, C) BGR numpy数组
    :param scaled_mask: 缩放后的mask图像 (H, W) 0-255 numpy数组
    :param result_padded: 修复后的带补齐区域的图像
    :param scale: 之前的缩放比例
    :param padding_info: 填充信息 (right_pad, bottom_pad)
    :param orig_size: 原始图像尺寸 (orig_h, orig_w)
    :return: 还原后的原始尺寸图像
    """
    orig_h, orig_w = orig_size
    right_pad, bottom_pad = padding_info
    
    # 移除右边和下边的补齐区域
    h, w = result_padded.shape[:2]
    result_cropped = result_padded[0:h-bottom_pad, 0:w-right_pad]  # 只裁剪右边和下边
    
    # 缩放回原始尺寸
    result_orig = cv2.resize(result_cropped, (orig_w, orig_h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(scaled_mask, (orig_w, orig_h), interpolation=cv2.INTER_AREA)
    
    # 确保mask是浮点类型并归一化到0-1范围
    mask = mask.astype(np.float32) / 255.0
    
    # 将单通道mask扩展为3通道，以便与彩色图像进行广播
    if len(mask.shape) == 2:
        mask = mask[:, :, np.newaxis]  # 添加通道维度
        mask = np.repeat(mask, 3, axis=2)  # 复制到3个通道
    
    # 确保所有数组都是浮点类型以进行混合操作
    result_orig = result_orig.astype(np.float32)
    original_image = original_image.astype(np.float32)
    
    # 混合修复结果和原始图像：在mask区域使用修复结果，其他区域使用原始图像
    final_result = original_image * mask + result_orig * (1 - mask)
    
    # 转换回uint8类型
    final_result = np.clip(final_result, 0, 255).astype(np.uint8)
    
    return final_result

def detect_text_boxes_easy_ocr(scaled_image):
    """对缩放后的图像进行文本检测，返回相对于缩放后图像的文本框"""
    try:
        # 初始化EasyOCR reader，设置中文和英文识别，启用GPU加速
        # 配置模型存储目录，避免重复下载
        print("正在初始化EasyOCR...")
        reader = easyocr.Reader(
            lang_list=['ch_sim', 'en'], 
            gpu=True,
            model_storage_directory=EASY_OCR_MODEL_DIR,
            download_enabled=True  # 允许下载模型（如果需要）
        )
        
        # 在readtext方法中使用detail=0参数来简化输出，获取文本框位置信息
        # 如果需要更精细的控制，可以使用paragraph=False
        result = reader.readtext(scaled_image, detail=0)
        
        boxes = []
        
        # 检查结果是否有效
        if not result or not isinstance(result, list) or len(result) == 0:
            print("警告: EasyOCR未返回有效结果")
            return boxes
        
        # 重新读取文本框位置信息（detail=1是默认值，包含完整信息）
        full_result = reader.readtext(scaled_image, detail=1)
        
        # 解析EasyOCR的输出格式
        # EasyOCR的结果格式: [([[x1,y1], [x2,y2], [x3,y3], [x4,y4]], '文本内容', 置信度), ...]
        for detection in full_result:
            if len(detection) > 0:
                # 提取四边形坐标
                box_points = np.array(detection[0], dtype=np.int32)
                boxes.append(box_points)
                
        if not boxes:
            print("警告: 未检测到任何文本框")
        else:
            print(f"检测到{len(boxes)}个文本框")
        
        return boxes
        
    except Exception as e:
        print(f"EasyOCR检测过程中发生错误: {e}")
        print("请检查网络连接或确保模型文件已正确下载到本地")
        traceback.print_exc()
        return []

def generate_mask_from_boxes(image_shape, boxes):
    """基于文本框生成mask（缩放后图像尺寸）"""
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    for box in boxes:
        cv2.fillPoly(mask, [box], 255)
    return mask

def remove_watermark_with_lama(image_path, target_lama_size=(512, 512), fill_color=(127, 127, 127)):
    try:
        # 1. 加载原始图像并统一缩放处理（只在右边和下边补齐）
        original_image = cv2.imread(image_path)
        if original_image is None:
            raise FileNotFoundError(f"无法加载图像: {image_path}")

        # 缩放并补齐（只在右边和下边）
        scaled_image, scale, padding_info, orig_size = resize_and_pad(
            original_image, 
            target_size=target_lama_size, 
            fill_color=fill_color
        )
        orig_h, orig_w = orig_size
        print(f"原始尺寸: {orig_w}x{orig_h}，缩放后尺寸: {scaled_image.shape[1]}x{scaled_image.shape[0]}")
        print(f"补齐信息: 右边{padding_info[0]}px，下边{padding_info[1]}px")

        # 2. 对缩放后的图像进行文本检测
        print("检测文本区域...")
        text_boxes = detect_text_boxes_easy_ocr(scaled_image)
        if not text_boxes:
            print("未检测到文本，无需修复")
            return original_image

        # 生成缩放后图像的mask
        scaled_mask = generate_mask_from_boxes(scaled_image.shape, text_boxes)
        cv2.imwrite('scaled_mask.png', scaled_mask)
        print("已保存缩放后的mask: scaled_mask.png")

        # 3. 初始化LaMa模型
        print(f"加载LaMa模型（设备: {'cuda' if torch.cuda.is_available() else 'cpu'}）...")
        lama = LaMa(device='cuda' if torch.cuda.is_available() else 'cpu')

        # 4. 转换格式并修复
        print("开始修复...")
        result_pil = lama.forward(scaled_image, scaled_mask)

        # 5. 还原到原始尺寸（先移除右边和下边补齐，再缩放）
        result_padded = result_pil
        final_result = unpad_and_resize(original_image,scaled_mask,result_padded, scale, padding_info, orig_size)
        
        return final_result

    except Exception as e:
        print(f"处理错误: {e}")
        traceback.print_exc()
        return None

def main():
    input_image_path = 'test.png'
    output_image_path = 'result_image.png'
    target_size = (512, 512)  # 可根据需求调整目标尺寸

    print("--- 开始处理 ---")
    final_result = remove_watermark_with_lama(input_image_path, target_size)
    
    if final_result is not None:
        # 确保保存的图像是正确的BGR格式
        cv2.imwrite(output_image_path, final_result)
        print(f"修复完成，结果保存为: {output_image_path}")
    else:
        print("处理失败")

if __name__ == '__main__':
    main()