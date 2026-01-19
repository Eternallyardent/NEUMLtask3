import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
import os

# 添加项目路径
sys.path.append('src')

from models.cnn import EmotionCNN
from utils.datasets import EmotionDataset
from torchvision import transforms


def train_model():
    # 1. 参数设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_epochs = 50
    batch_size = 32
    learning_rate = 0.001

    # 2. 设置绝对路径 (关键修改)
    # 使用 r'' 原始字符串，防止 Windows 反斜杠转义问题
    # 注意：路径只写到 train 这一层，不要写到 Angry，否则只能读取到一种表情
    data_path = r'C:\Users\Administer\Desktop\face_classification-master\datasets\train'

    # 数据转换
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    print(f"正在从以下路径加载数据: {data_path}")

    # 3. 加载数据集
    try:
        train_dataset = EmotionDataset(
            root_dir=data_path,  # 这里传入修改后的绝对路径
            transform=transform,
            mode='train'
        )
    except Exception as e:
        print(f"初始化数据集出错: {e}")
        return

    # 4. 检查是否成功读取到数据 (调试用)
    data_count = len(train_dataset)
    print(f"成功加载图片数量: {data_count}")

    if data_count == 0:
        print("错误：未找到图片！请检查路径下是否包含 [Angry, Fear, Happy...] 等子文件夹。")
        return

    # 5. 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        # Windows 系统下建议先设为 0，防止报错 "BrokenPipeError"
        # 如果设为 0 运行正常，可以尝试改为 2 或 4 加速
        num_workers=0
    )

    # 初始化模型 (确保分类数 num_classes 与你的表情种类数量一致，你列出了6种)
    model = EmotionCNN(num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("开始训练...")

    # 6. 训练循环
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for i, (images, labels, _) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if (i + 1) % 10 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], '
                      f'Loss: {loss.item():.4f}')

        # 防止除以零错误
        if len(train_loader) > 0:
            avg_loss = running_loss / len(train_loader)
        else:
            avg_loss = 0

        epoch_acc = 100 * correct / total if total > 0 else 0
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_loss:.4f}, '
              f'Accuracy: {epoch_acc:.2f}%')

    # 保存模型
    torch.save(model.state_dict(), 'emotion_model.pth')
    print('模型保存完成!')


if __name__ == '__main__':
    train_model()