# check_dataset.py
import os
import glob


def check_dataset_structure():
    # 检查训练集路径
    train_path = "datasets/train"

    if not os.path.exists(train_path):
        print(f"错误: 训练集路径不存在: {train_path}")
        return

    print("检查训练集结构...")
    emotion_folders = ['Angry', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    for emotion in emotion_folders:
        folder_path = os.path.join(train_path, emotion)
        if os.path.exists(folder_path):
            # 统计图片数量
            image_count = len([f for f in os.listdir(folder_path)
                               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
            print(f"  {emotion}: {image_count} 张图片")
        else:
            print(f"  警告: 文件夹不存在: {emotion}")


if __name__ == "__main__":
    check_dataset_structure()