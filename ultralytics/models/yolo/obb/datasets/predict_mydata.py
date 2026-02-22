from ultralytics import YOLO
from pathlib import Path
import yaml
import tqdm
import cv2
import json
import torch


class FixedOBBPredictor:
    def __init__(self, model_path, dataset_yaml, output_root="runs/predict"):
        self.model = YOLO(model_path)
        self.dataset_yaml = dataset_yaml
        self.output_root = Path(output_root)

        with open(dataset_yaml) as f:
            self.data_cfg = yaml.safe_load(f)
        self.class_names = self.data_cfg['names']
        self._create_dirs()

    def _create_dirs(self):
        for split in ['train', 'val', 'test']:
            if split in self.data_cfg:
                (self.output_root / split / 'labels').mkdir(parents=True, exist_ok=True)
                (self.output_root / split / 'visualizations').mkdir(exist_ok=True)

    def predict_all_splits(self, splits=['val', 'test']):
        for split in splits:
            if split not in self.data_cfg:
                print(f"⚠️ 跳过未定义的 {split} 集")
                continue

            print(f"\n🔍 预测 {split} 集...")
            self._predict_split(split)

    def _predict_split(self, split):
        image_dir = Path(self.data_cfg['path']) / self.data_cfg[split]
        image_files = list(image_dir.glob("*.*"))

        for img_file in tqdm.tqdm(image_files, desc=f"处理 {split} 集"):
            results = self.model.predict(
                source=str(img_file),
                conf=0.25,
                iou=0.6,
                imgsz=1024,
                save=False
            )
            result = results[0]
            stem = img_file.stem

            # 保存标签
            self._save_obb_labels(result, split, stem)

            # 保存可视化
            vis_path = self.output_root / split / 'visualizations' / img_file.name
            cv2.imwrite(str(vis_path), result.plot())

    def _save_obb_labels(self, result, split, stem):
        """正确处理OBB对象并保存标签"""
        label_path = self.output_root / split / 'labels' / f"{stem}.txt"

        if result.obb is not None:
            with open(label_path, 'w') as f:
                # 正确获取OBB数据
                obb_data = result.obb.data.cpu().numpy()  # 转换为numpy数组
                for det in obb_data:
                    cls_id = int(det[5])
                    x, y, w, h, angle, conf = det[:6]
                    f.write(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {angle:.6f} {conf:.6f}\n")


if __name__ == "__main__":
    predictor = FixedOBBPredictor(
        model_path=r"D:\ultralytics-main\ultralytics\models\yolo\obb\datasets\runs\obb\yolov8n_obb_cpu2\weights\best.pt",
        dataset_yaml=r"D:\ultralytics-main\ultralytics\cfg\datasets\split_mul_dataset.yaml",
        output_root="runs/predict_fixed_mul"
    )

    predictor.predict_all_splits()