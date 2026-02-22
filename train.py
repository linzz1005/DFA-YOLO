import sys
import os
import yaml
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

current_file_path = Path(__file__).resolve()
ancestor_directory = current_file_path.parents[2]
sys.path.insert(0, str(ancestor_directory))  # 必须转成str

from ultralytics import YOLO

sys.path.pop(0)

# 加载剪枝后的模型权重文件
teacher_model_path = r"ultralytics/cfg/models/11/yolo11-obb.yaml"
student_model_path = "ultralytics/cfg/models/11/yolo11-obb.yaml"
# student_model_path = r"./train_di_cwd/weights/last.pt"
model_s = YOLO(student_model_path)
model_t = YOLO(teacher_model_path)

distillation = model_t.model  # None
loss_type = "at"  # mgd, cwd, skd, at, atm, pkd, dkd, qf

with open('./setting.yaml') as f:
    overrides = yaml.safe_load(f.read())

if __name__ == '__main__':
    # import os

    # os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    model_s.train(distillation=distillation, loss_type=loss_type, **overrides)