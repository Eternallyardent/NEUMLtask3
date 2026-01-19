# 修改模型的第一层，适应单通道输入
import torch
import torch.nn as nn
import torch.nn.functional as F  # <--- 这行是你这次报错缺少的

class EmotionCNN(nn.Module):
    def __init__(self, num_classes=6):  # 修改为6个类别
        super(EmotionCNN, self).__init__()

        # 输入通道改为1（灰度图）
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        # 计算全连接层输入大小
        # 输入: 1x48x48 -> conv/pool 后的大小
        self.fc1 = nn.Linear(128 * 6 * 6, 512)  # 48x48 经过3次pool变成6x6
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 6)  # 6个情感类别

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        x = x.view(x.size(0), -1)  # 展平
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x