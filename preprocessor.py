# 修改图片加载和处理部分，添加灰度图处理
import cv2
import numpy as np
from PIL import Image


def load_grayscale_image(image_path, target_size=(48, 48)):
    """
    专门处理 48x48 灰度图
    """
    # 方法1：使用 OpenCV
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        # 确保尺寸为 48x48
        img = cv2.resize(img, target_size)
        # 归一化到 [0, 1]
        img = img / 255.0
        # 添加通道维度 (H, W, 1)
        img = np.expand_dims(img, axis=-1)
        return img

    # 方法2：使用 PIL
    img = Image.open(image_path).convert('L')
    img = img.resize(target_size)
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=-1)
    return img