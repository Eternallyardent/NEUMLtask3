# emotion_test_fixed_v2.py
import os
import numpy as np
import cv2
import pandas as pd
from tensorflow.keras.models import load_model


def check_paths():
    """检查路径是否正确"""
    print("检查路径...")

    # 修正后的路径
    MODEL_PATH = r"C:\Users\Administer\Desktop\face_classification-master\trained_models\emotion_models\simple_CNN.985-0.66.hdf5"
    TEST_DATA_PATH = r"C:\Users\Administer\Desktop\face_classification-master\datasets\test"
    OUTPUT_CSV = "submission.csv"

    print(f"模型路径: {MODEL_PATH}")
    print(f"测试数据路径: {TEST_DATA_PATH}")
    print(f"输出文件: {OUTPUT_CSV}")

    # 检查模型文件是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 错误: 模型文件不存在!")
        return None, None, None

    print(f"✅ 模型文件存在")

    # 检查测试数据目录
    if not os.path.exists(TEST_DATA_PATH):
        print(f"❌ 错误: 测试数据目录不存在!")
        return None, None, None

    print(f"✅ 测试数据目录存在")

    return MODEL_PATH, TEST_DATA_PATH, OUTPUT_CSV


def load_emotion_model(model_path):
    """加载情感识别模型"""
    print(f"\n加载模型: {os.path.basename(model_path)}")

    try:
        model = load_model(model_path)
        print("✅ 模型加载成功!")

        # 显示模型信息
        print(f"模型输入形状: {model.input_shape}")
        print(f"模型输出形状: {model.output_shape}")

        return model

    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return None


def predict_emotions_fixed(model, test_data_path, output_csv):
    """使用模型预测情感（修正版，适配64x64输入）"""
    print(f"\n开始预测测试集中的图片...")

    # 模型信息
    input_shape = model.input_shape
    target_size = (input_shape[1], input_shape[2])  # 获取模型期望的输入尺寸 (64, 64)
    num_classes = model.output_shape[1]  # 获取输出类别数 (7)

    print(f"模型期望输入尺寸: {target_size}")
    print(f"模型输出类别数: {num_classes}")

    # 根据模型输出类别数定义情感标签映射
    if num_classes == 7:
        # FER2013数据集的7类情感标签
        emotion_labels_7 = {
            0: '愤怒(Angry)',
            1: '厌恶(Disgust)',
            2: '恐惧(Fear)',
            3: '快乐(Happy)',
            4: '悲伤(Sad)',
            5: '惊讶(Surprise)',
            6: '中性(Neutral)'
        }
        emotion_labels = emotion_labels_7
        print("使用7类情感标签 (FER2013标准)")
    else:
        # 默认6类情感标签
        emotion_labels_6 = {
            0: '愤怒(Angry)',
            1: '恐惧(Fear)',
            2: '快乐(Happy)',
            3: '悲伤(Sad)',
            4: '惊讶(Surprise)',
            5: '中性(Neutral)'
        }
        emotion_labels = emotion_labels_6
        print("使用6类情感标签")

    # 获取测试图片
    image_files = []
    for filename in os.listdir(test_data_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_files.append(filename)

    if not image_files:
        print("❌ 没有找到测试图片!")
        return

    print(f"找到 {len(image_files)} 张测试图片")

    results = []
    success_count = 0
    error_count = 0

    for i, filename in enumerate(image_files):
        img_path = os.path.join(test_data_path, filename)

        try:
            # 加载图片（灰度图）
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"无法读取图片")

            # 调整尺寸到模型期望的尺寸 (64x64)
            img = cv2.resize(img, target_size)

            # 归一化
            img = img.astype('float32') / 255.0

            # 调整形状: (height, width) -> (1, height, width, 1)
            img = img.reshape(1, target_size[0], target_size[1], 1)

            # 预测
            predictions = model.predict(img, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = np.max(predictions[0])

            # 获取图片ID（去掉扩展名）
            image_id = filename

            # 如果需要将7类映射到6类（去除Disgust类别）
            if num_classes == 7:
                # 将7类映射到6类：Disgust(1) -> Angry(0)，其他类别顺延
                if predicted_class == 1:  # Disgust映射到Angry
                    final_label = 0
                elif predicted_class > 1:  # 其他类别减1
                    final_label = predicted_class - 1
                else:  # Angry保持不变
                    final_label = predicted_class
            else:
                final_label = predicted_class

            results.append({
                'image_id': image_id,
                'label_original': predicted_class,  # 原始预测标签
                'label_final': final_label,  # 最终标签（6类）
                'confidence': confidence,
                'emotion_original': emotion_labels.get(predicted_class, f'未知({predicted_class})'),
                'emotion_final': emotion_labels.get(final_label,
                                                    f'未知({final_label})') if num_classes == 6 else f'映射({final_label})'
            })

            success_count += 1

            # 显示进度
            if (i + 1) % 100 == 0 or (i + 1) == len(image_files):
                print(f"已处理 {i + 1}/{len(image_files)} 张图片 (成功: {success_count}, 失败: {error_count})")

        except Exception as e:
            print(f"处理图片 {filename} 时出错: {e}")
            error_count += 1

            # 出错时使用默认标签
            image_id = os.path.splitext(filename)[0]
            results.append({
                'image_id': image_id,
                'label_original': 5,  # 中性
                'label_final': 5,  # 中性
                'confidence': 0.0,
                'emotion_original': '错误默认',
                'emotion_final': '错误默认'
            })

    # 保存结果到CSV
    if results:
        # 创建DataFrame
        df = pd.DataFrame(results)

        # 只保留提交需要的列（使用最终的6类标签）
        submission_df = df[['image_id', 'label_final']]
        submission_df = submission_df.rename(columns={'label_final': 'label'})

        # 按image_id排序
        submission_df = submission_df.sort_values('image_id')

        # 保存为CSV
        submission_df.to_csv(output_csv, index=False)

        print(f"\n✅ 预测完成!")
        print(f"成功处理: {success_count} 张图片")
        print(f"处理失败: {error_count} 张图片")
        print(f"结果保存到: {output_csv}")

        # 显示统计信息
        print(f"\n最终标签分布 (6类):")
        final_labels = [0, 1, 2, 3, 4, 5]  # 6类情感
        emotion_names_6 = ['愤怒', '恐惧', '快乐', '悲伤', '惊讶', '中性']

        for label, name in zip(final_labels, emotion_names_6):
            count = (submission_df['label'] == label).sum()
            if count > 0:
                percentage = 100 * count / len(submission_df)
                print(f"  {name}({label}): {count} 张 ({percentage:.1f}%)")

        # 如果模型是7类，也显示原始分布
        if num_classes == 7:
            print(f"\n原始预测分布 (7类):")
            original_counts = df['label_original'].value_counts().sort_index()
            for label, count in original_counts.items():
                emotion_name = emotion_labels.get(label, f'未知({label})')
                percentage = 100 * count / len(df)
                print(f"  {emotion_name}: {count} 张 ({percentage:.1f}%)")

        # 显示前10行结果
        print(f"\n前10行结果:")
        print(submission_df.head(10))

        return df
    else:
        print("❌ 没有成功预测任何图片!")
        return None


def main():
    """主函数"""
    print("=" * 60)
    print("面部情感识别测试 (修正版 - 适配64x64输入)")
    print("=" * 60)

    # 1. 检查路径
    model_path, test_data_path, output_csv = check_paths()
    if model_path is None:
        return

    # 2. 加载模型
    model = load_emotion_model(model_path)
    if model is None:
        return

    # 3. 进行预测
    results = predict_emotions_fixed(model, test_data_path, output_csv)

    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()