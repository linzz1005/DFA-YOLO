from ultralytics.models.yolo.obb import OBBTrainer
import torch

def train_yolo_obb():
    # 配置设备
    USE_GPU = True  # ⭐️ 手动切换这里 ⭐️
    DEVICE = "0" if USE_GPU and torch.cuda.is_available() else "cpu"
    print(f"Selected device: {'GPU' if DEVICE != 'cpu' else 'CPU'}")

    # 训练参数
    train_args = {
        "model": "yolo11-obb.yaml",
        "data": "ultralytics/cfg/datasets/split_single_data_new.yaml",
        "epochs": 100,
        "imgsz": 1024,
        "batch": 8 if DEVICE == "cpu" else 16,  # CPU时减小batch
        "device": DEVICE,
        "name": f"yolo11n_obb_{'gpu' if DEVICE != 'cpu' else 'cpu'}",
        "pretrained": False,  # 不使用预训练权重
    }

    try:
        trainer = OBBTrainer(overrides=train_args)
        trainer.train()
    except Exception as e:
        print(f"Training failed: {e}")
        if "CUDA out of memory" in str(e):
            print("Try reducing batch size or using CPU.")

if __name__ == "__main__":
    train_yolo_obb()