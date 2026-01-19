import torch
import numpy as np
import pandas as pd
import os
from torch.utils.data import DataLoader
import sys
from torchvision import transforms

sys.path.append('src')
from models.cnn import EmotionCNN
from utils.datasets import EmotionDataset


def predict_test_set():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 修改 1: 动态获取绝对路径 ---
    # 获取当前脚本(src目录)的绝对路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 获取项目根目录 (src的上一级)
    project_root = os.path.dirname(current_dir)
    # 拼接出正确的数据集路径
    data_path = os.path.join(project_root, 'datasets', 'test')

    print(f"正在读取测试集路径: {data_path}")

    # 再次检查路径是否存在
    if not os.path.exists(data_path):
        print(f"错误: 路径不存在 -> {data_path}")
        return
    # -------------------------------

    # 加载模型
    model = EmotionCNN(num_classes=6).to(device)

    # --- 顺便修复那个 FutureWarning 警告 ---
    # 加上 weights_only=False (或者是 True，取决于你的 pytorch 版本需求，旧版本无需此参数，新版本建议加上消除警告)
    # 如果报错 TypeError，请把 weights_only=False 删掉即可
    try:
        model.load_state_dict(torch.load('emotion_model.pth', map_location=device, weights_only=False))
    except TypeError:
        # 如果 PyTorch 版本较低不支持 weights_only 参数，则使用旧方式
        model.load_state_dict(torch.load('emotion_model.pth', map_location=device))

    model.eval()

    # 加载测试集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    test_dataset = EmotionDataset(
        root_dir=data_path,  # 使用上面获取的绝对路径
        transform=transform,
        mode='test'
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0  # --- 修改 2: Windows下建议改为0，防止多进程报错 ---
    )

    # 预测
    predictions = []
    image_ids = []

    print("开始预测...")
    with torch.no_grad():
        for images, _, filenames in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            predictions.extend(predicted.cpu().numpy())

            # 提取文件名（不带扩展名）
            for fname in filenames:
                img_id = os.path.splitext(fname)[0]
                image_ids.append(img_id)

    # 创建提交文件
    submission_df = pd.DataFrame({
        'image_id': image_ids,
        'label': predictions
    })

    # 保存为CSV
    submission_df.to_csv('submission.csv', index=False)
    print(f"预测完成! 共 {len(predictions)} 张图片")
    print("CSV文件已保存为: submission.csv")

    # 显示前几行
    print(submission_df.head())

if __name__ == '__main__':
    predict_test_set()