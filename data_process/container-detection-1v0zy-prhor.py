import os
import cv2
import numpy as np
from pathlib import Path


def process_segmentation_dataset():
    """
    处理分割数据集:
    1. 找出所有label为0的数据
    2. 计算分割多边形的外接矩形框
    3. 裁切并保存到not_damage目录（所有数据放在同一目录，无train/val/test子目录）
    """
    base_dir = Path("datasets/container-detection-1v0zy-prhor/roboflow")
    output_dir = Path("datasets/container-detection-1v0zy-prhor/not_damage")
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = ["train", "test", "valid"]

    total_processed = 0

    for split in splits:
        label_dir = base_dir / split / "labels"
        image_dir = base_dir / split / "images"

        if not label_dir.exists():
            print(f"目录不存在: {label_dir}")
            continue

        print(f"\n正在处理 {split} 集...")
        split_count = 0

        for label_file in label_dir.glob("*.txt"):
            # 读取label文件
            with open(label_file, 'r') as f:
                lines = f.readlines()

            # 查找对应的图像文件
            image_name = label_file.stem + ".jpg"
            image_path = image_dir / image_name

            if not image_path.exists():
                print(f"警告: 图像文件不存在: {image_path}")
                continue

            # 读取图像
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"警告: 无法读取图像: {image_path}")
                continue

            height, width = image.shape[:2]

            # 处理每个标注对象
            for idx, line in enumerate(lines):
                parts = line.strip().split()
                if not parts:
                    continue

                class_id = parts[0]

                # 只处理class_id为0的对象
                if class_id != '0':
                    continue

                # 提取分割多边形坐标 (归一化坐标)
                coords = [float(x) for x in parts[1:]]

                # 将归一化坐标转换为像素坐标
                points = []
                for i in range(0, len(coords), 2):
                    x = int(coords[i] * width)
                    y = int(coords[i + 1] * height)
                    points.append([x, y])

                points = np.array(points)

                # 计算外接矩形框
                x_min = int(points[:, 0].min())
                y_min = int(points[:, 1].min())
                x_max = int(points[:, 0].max())
                y_max = int(points[:, 1].max())

                # 确保坐标在图像范围内
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(width, x_max)
                y_max = min(height, y_max)

                # 裁切图像
                cropped = image[y_min:y_max, x_min:x_max]

                # 保存裁切后的图像，文件名含split以区分来源
                output_name = f"{split}_{label_file.stem}_obj{idx}.jpg"
                output_path = output_dir / output_name
                cv2.imwrite(str(output_path), cropped)

                split_count += 1
                total_processed += 1

        print(f"{split} 集处理完成: 裁切了 {split_count} 个对象")

    print(f"\n总计处理: {total_processed} 个class 0的对象")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    process_segmentation_dataset()
