import os
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd
import cv2
import numpy as np
import torch.nn.functional as F
class EmotionDataset(Dataset):
    def __init__(self, root_dir, transform=None, mode='train'):
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode

        # 情感标签映射
        self.emotion_map = {
            'Angry': 0, 'Fear': 1, 'Happy': 2,
            'Sad': 3, 'Surprise': 4, 'Neutral': 5
        }

        self.image_paths = []
        self.labels = []

        if mode == 'train':
            # 遍历每个情感文件夹
            for emotion_folder, label in self.emotion_map.items():
                folder_path = os.path.join(root_dir, emotion_folder)
                if os.path.exists(folder_path):
                    for img_name in os.listdir(folder_path):
                        if img_name.endswith(('.png', '.jpg', '.jpeg')):
                            self.image_paths.append(
                                os.path.join(folder_path, img_name)
                            )
                            self.labels.append(label)

        elif mode == 'test':
            # 测试集只有图片，没有标签
            for img_name in os.listdir(root_dir):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(
                        os.path.join(root_dir, img_name)
                    )
                    self.labels.append(-1)  # 测试集标签为-1

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # 加载灰度图
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (48, 48))

        # 转换为 [C, H, W] 格式
        #img = np.expand_dims(img, axis=0)  # 1x48x48
        img = img.astype(np.float32) / 255.0

        if self.transform:
            img = self.transform(img)

        return img, label, os.path.basename(img_path)  # 返回文件名用于测试集预测