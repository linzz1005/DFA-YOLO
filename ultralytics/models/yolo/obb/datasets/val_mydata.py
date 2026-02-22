from ultralytics import YOLO
from pathlib import Path
import torch


def validate_obb_dataset():
    # 1. 模型路径配置
    custom_weight = Path(r"D:\ultralytics-main\ultralytics\models\yolo\obb\datasets\runs\obb\yolov8n_obb_cpu2\weights\best.pt")
    weight_path = str(custom_weight)

    # 2. 初始化模型（不再需要手动fuse）
    model = YOLO(weight_path)

    # 3. 直接使用val方法验证
    metrics = model.val(
        data="split_mul_dataset.yaml",
        batch=16,
        imgsz=1024,
        device="cuda" if torch.cuda.is_available() else "cpu",
        conf=0.25,
        iou=0.6,
        name="obb_validation"
    )

    # 4. 打印结果
    print("\n=== 验证结果 ===")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    validate_obb_dataset()