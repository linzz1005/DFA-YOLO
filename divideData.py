import os
import random
from shutil import copy2
from sklearn.model_selection import train_test_split


def split_yolo_dataset(image_dir, label_dir, output_dir, ratios=(0.7, 0.2, 0.1)):
    """
    划分 YOLO 数据集为训练集、验证集和测试集
    :param image_dir: 原始图片目录（如 `dataset/images`）
    :param label_dir: 原始标签目录（如 `dataset/labels`）
    :param output_dir: 输出目录（自动创建 `train/val/test` 子目录）
    :param ratios: (train_ratio, val_ratio, test_ratio)
    """
    # 创建输出目录
    for subset in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, 'images', subset), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels', subset), exist_ok=True)

    # 获取所有图片文件（确保是 JPG/PNG）
    images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    random.shuffle(images)  # 打乱顺序

    # 第一次划分：训练集 vs 临时集（验证+测试）
    train, temp = train_test_split(images, train_size=ratios[0])
    # 第二次划分：验证集 vs 测试集
    val, test = train_test_split(temp, test_size=ratios[2] / (ratios[1] + ratios[2]))

    # 复制文件到目标目录
    for subset, files in zip(['train', 'val', 'test'], [train, val, test]):
        for img in files:
            # 复制图片
            src_img = os.path.join(image_dir, img)
            dst_img = os.path.join(output_dir, 'images', subset, img)
            copy2(src_img, dst_img)

            # 复制标签（YOLO 格式是 .txt）
            label = os.path.splitext(img)[0] + '.txt'
            src_label = os.path.join(label_dir, label)
            if os.path.exists(src_label):
                dst_label = os.path.join(output_dir, 'labels', subset, label)
                copy2(src_label, dst_label)

    print(f"✅ 划分完成！\n"
          f"训练集: {len(train)} 张\n"
          f"验证集: {len(val)} 张\n"
          f"测试集: {len(test)} 张")


# 使用示例
split_yolo_dataset(
    image_dir="ultralytics/models/yolo/obb/datasets/multiple_data_new/images",  # 原始图片目录
    label_dir="ultralytics/models/yolo/obb/datasets/multiple_data_new/labels",  # 原始标签目录
    output_dir="ultralytics/models/yolo/obb/datasets/split_multiple_data_new",  # 输出目录（自动创建）
    ratios=(0.7, 0.2, 0.1)  # 70%训练 / 20%验证 / 10%测试
)