#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv11-OBB 跨数据集特征蒸馏训练脚本（保持YOLO原生日志与文件输出）

- 教师模型与学生模型可使用不同数据集
- 仅注入蒸馏损失，不修改YOLO训练/验证逻辑
- 使用forward hook抓取多尺度特征进行MSE特征蒸馏
"""

import os
import sys
import yaml
import time
import torch
import tempfile
from pathlib import Path
from typing import List, Optional

# ========== 可按需修改的路径 ==========
# 将工程根目录加入 sys.path（根据你的工程放置位置决定是否需要）
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# 使用你本地改名后的 ultralytics 包，避免与 pip 版冲突
from ultralytics_distill.models.yolo.obb import OBBTrainer
from ultralytics_distill.utils import SETTINGS
from ultralytics_distill import YOLO
# ====================================


# -----------------------------
# 工具：注册前向 Hook 抽取特征
# -----------------------------
class FeatureTap:
    """
    通过 forward hook 抓取模型中间层特征，不改模型源码。
    支持按模块名或按索引选择要抓取的层。
    """
    def __init__(self,
                 model: torch.nn.Module,
                 layer_names: Optional[List[str]] = None,
                 layer_indexes: Optional[List[int]] = None):
        self.model = model
        self.layer_names = layer_names or []
        self.layer_indexes = layer_indexes or []
        self.handles = []
        self.features = []

        self._modules_list = list(model.modules())  # 便于按索引访问

        # 选择目标层：优先按名字匹配，其次按索引
        target_modules = []

        if self.layer_names:
            name_to_module = dict(model.named_modules())
            for n in self.layer_names:
                if n in name_to_module:
                    target_modules.append(name_to_module[n])

        if self.layer_indexes:
            for i in self.layer_indexes:
                if 0 <= i < len(self._modules_list):
                    target_modules.append(self._modules_list[i])

        # 若未显式指定层，则自动启发式选择最后若干个金字塔特征层（常见为 C2f/SPPF/Conv）
        if not target_modules:
            for m in self._modules_list:
                cname = m.__class__.__name__
                if cname in {"C2f", "SPPF", "Bottleneck", "Conv", "Conv2d"}:
                    target_modules.append(m)
            # 取末尾的3~4层，基本能覆盖 P3/P4/P5
            target_modules = target_modules[-4:]

        # 注册 hook
        for m in target_modules:
            handle = m.register_forward_hook(self._hook_fn)
            self.handles.append(handle)

    def _hook_fn(self, module, inp, out):
        # out 可能是tuple/list，尽量取张量
        if isinstance(out, (list, tuple)):
            # 取第一个张量输出
            for t in out:
                if torch.is_tensor(t):
                    self.features.append(t)
                    break
        elif torch.is_tensor(out):
            self.features.append(out)

    def clear(self):
        self.features = []

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ---------------------------------------
# 跨数据集特征蒸馏（仅替换 trainer.loss）
# ---------------------------------------
class CrossDatasetFeatureKD:
    def __init__(self,
                 teacher_model_path: str,
                 alpha: float = 0.3,
                 temperature: float = 5.0,  # 预留，不使用logit蒸馏
                 feature_layer_names: Optional[List[str]] = None,
                 feature_layer_indexes: Optional[List[int]] = None,
                 verbose: bool = True,
                 device: Optional[torch.device] = None):
        """
        仅特征蒸馏（MSE），保持YOLO默认训练与验证流程。
        """
        self.teacher_model_path = teacher_model_path
        self.alpha = alpha
        self.temperature = temperature
        self.verbose = verbose
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载教师模型（权重）
        if self.verbose:
            print(f"[KD] 加载教师模型: {teacher_model_path}")
        self.teacher = YOLO(teacher_model_path).model.to(self.device).eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        # Hook：教师 & 学生
        self.teacher_tap = FeatureTap(self.teacher,
                                      layer_names=feature_layer_names,
                                      layer_indexes=feature_layer_indexes)
        self.student_tap: Optional[FeatureTap] = None  # 训练时基于 trainer.model 初始化

        # 存一份层选择（用于学生侧 hook）
        self._feature_layer_names = feature_layer_names
        self._feature_layer_indexes = feature_layer_indexes

    @staticmethod
    def _mse_feature_loss(student_feats: List[torch.Tensor], teacher_feats: List[torch.Tensor]) -> torch.Tensor:
        if not student_feats or not teacher_feats:
            return torch.tensor(0.0, device=student_feats[0].device if student_feats else 'cpu')

        n = min(len(student_feats), len(teacher_feats))
        loss = 0.0
        for i in range(n):
            s, t = student_feats[i], teacher_feats[i]
            # 对齐通道/空间（若不一致则做简单插值/1x1对齐可扩展，这里先简单插值）
            if s.shape[-2:] != t.shape[-2:]:
                t = torch.nn.functional.interpolate(t, size=s.shape[-2:], mode='bilinear', align_corners=False)
            if s.shape[1] != t.shape[1]:
                # 简单通道截断/补零对齐（更优雅的可用1x1卷积对齐，这里保持无侵入）
                c = min(s.shape[1], t.shape[1])
                s = s[:, :c]
                t = t[:, :c]
            loss = loss + torch.nn.functional.mse_loss(s, t.detach())
        return loss / n

    def setup(self, trainer) -> bool:
        """
        仅替换 trainer.loss，不改 validator/train 流程。
        """
        if self.verbose:
            print("[KD] 安装特征蒸馏（只替换loss，保持YOLO原生日志与验证）")

        # 给学生模型注册特征 hook
        self.student_tap = FeatureTap(trainer.model,
                                      layer_names=self._feature_layer_names,
                                      layer_indexes=self._feature_layer_indexes)

        # 保存原始 loss
        original_loss_fn = trainer.loss

        def kd_loss_fn(preds, batch):
            """
            preds: 学生预测（来自 trainer.model(images)）
            batch: dict，包含 batch['img']、labels 等
            """
            # 先算学生原始损失
            student_loss = original_loss_fn(preds, batch)

            # 清空上一次抓到的特征
            self.teacher_tap.clear()
            self.student_tap.clear()

            imgs = batch["img"].to(self.device, non_blocking=True)

            # 教师前向（抓取教师特征）
            with torch.no_grad():
                _ = self.teacher(imgs)

            # 学生特征已经在外层 forward 时通过 hook 捕获到了（本次 preds 对应的那一次）
            teacher_feats = self.teacher_tap.features
            student_feats = self.student_tap.features

            kd_feat_loss = self._mse_feature_loss(student_feats, teacher_feats)

            total = student_loss + self.alpha * kd_feat_loss

            if self.verbose and (not torch.isinf(total)) and (not torch.isnan(total)):
                # 打印频率别太高：每若干步打印一次可自行控制，这里简单限制
                if (getattr(kd_loss_fn, "_last_print_t", 0) + 3.0) < time.time():
                    print(f"[KD] stu_loss={float(student_loss):.4f}  "
                          f"kd_feat={float(kd_feat_loss):.4f}  "
                          f"alpha={self.alpha:.3f}  total={float(total):.4f}")
                    kd_loss_fn._last_print_t = time.time()

            return total

        trainer.loss = kd_loss_fn
        return True

    def close(self):
        self.teacher_tap.close()
        if self.student_tap:
            self.student_tap.close()
        del self.teacher
        torch.cuda.empty_cache()
        if self.verbose:
            print("[KD] 已释放教师模型与hook资源")


# -----------------------------
# 训练主流程（保持YOLO原生日志）
# -----------------------------
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    print("\n===== 开始训练学生模型（跨数据集 + 特征蒸馏） =====\n")

    # 让 YOLO 按当前工作目录查数据
    current_dir = os.getcwd()
    SETTINGS['datasets_dir'] = current_dir
    os.environ['YOLO_DATASETS_DIR'] = current_dir

    device = get_device()
    print(f"使用设备: {device}")

    # --------- 可按需调整的蒸馏与数据配置 ----------
    TEACHER_WEIGHTS = "ultralytics_distill/models/yolo/obb/runs/obb/teacher_model15/weights/best.pt"
    STUDENT_MODEL_CFG = "ultralytics_distill/cfg/models/11/yolo11-obb.yaml"

    # 学生数据集
    student_data_dict = {
        "path": "ultralytics_distill/models/yolo/obb/datasets/split_multiple_dataset",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "stomata"}
    }

    #  可指定要抓取的特征层（两种方式二选一：按名字或按索引）
    #   - 推荐先试 layer_names（当你清楚模块命名时）
    #   - 否则用 layer_indexes（根据 model.modules() 顺序，末尾若干层通常是金字塔特征）
    FEATURE_LAYER_NAMES: List[str] = []      # 例：["model.10", "model.13", "model.16"]
    FEATURE_LAYER_INDEXES: List[int] = []    # 例：[150, 170, 190]（根据实际模型而定）

    KD_ALPHA = 0.3  # 特征蒸馏权重，建议 0.2 ~ 0.5
    # ---------------------------------------------

    # 写临时 data.yaml（也可以直接给定 yaml 路径）
    tmp_data = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False)
    yaml.safe_dump(student_data_dict, tmp_data, allow_unicode=True)
    tmp_data.close()
    data_yaml_path = tmp_data.name
    print(f"创建学生数据集配置: {data_yaml_path}")

    train_overrides = {
        "model": STUDENT_MODEL_CFG,
        "data": data_yaml_path,
        "epochs": 150,
        "imgsz": 1024,
        "batch": 16 if device.type == "cuda" else 8,
        "device": device.type,
        "name": "student_model_distilled_featKD",
        "project": "runs/obb-distill",
        "pretrained": True,
        "patience": 30,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "weight_decay": 0.0005,
        "warmup_epochs": 3,
        "label_smoothing": 0.1,
        "cache": False,
        # 保持YOLO默认的日志/图像/CSV输出
    }

    # 初始化 Trainer（不改默认 validator）
    print("初始化 OBBTrainer ...")
    trainer = OBBTrainer(overrides=train_overrides)
    print("训练器初始化成功。")

    # 安装特征蒸馏（只改 loss）
    print("安装跨数据集特征蒸馏 ...")
    kdistill = CrossDatasetFeatureKD(
        teacher_model_path=TEACHER_WEIGHTS,
        alpha=KD_ALPHA,
        temperature=5.0,
        feature_layer_names=FEATURE_LAYER_NAMES,
        feature_layer_indexes=FEATURE_LAYER_INDEXES,
        verbose=True,
        device=device
    )
    kdistill.setup(trainer)

    # 启动训练（将自动：每个epoch进行验证并记录 P/R/mAP 到 results.csv）
    print("\n 开始训练（保持YOLO原生日志输出）...\n")
    trainer.train()

    # 释放KD资源
    kdistill.close()

    # 输出保存路径
    run_dir = os.path.join(train_overrides["project"], train_overrides["name"])
    print("\n 训练完成！")
    print(f" 结果目录: {run_dir}")
    print(f" 最佳权重: {os.path.join(run_dir, 'weights', 'best.pt')}")
    print(" 日志/曲线/CSV 已按 YOLO 默认方式保存（results.csv、results.png、PR_curve.png、confusion_matrix.png 等）。")


if __name__ == "__main__":
    main()