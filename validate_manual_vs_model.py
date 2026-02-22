"""
验证脚本：对比人工标注与DFA-YOLO模型预测

依赖安装：
pip install shapely

说明：
- 使用IoU匹配算法确保人工标注和模型预测的气孔一一对应
- 只比较IoU >= 0.5的匹配气孔对的尺寸
- 气孔计数仍然是图像级别的比较
"""

import os
import random
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import json

# 检查shapely是否安装
try:
    from shapely.geometry import Polygon
    SHAPELY_AVAILABLE = True
except ImportError:
    print("Warning: shapely not installed. IoU matching will not work properly.")
    print("Please install: pip install shapely")
    SHAPELY_AVAILABLE = False

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

class ManualVsModelValidator:
    def __init__(self, 
                 single_dataset_path="ultralytics/models/yolo/obb/datasets/split_single_data_new",
                 multi_dataset_path="ultralytics/models/yolo/obb/datasets/split_multiple_data_new",
                 model_path="runs/obb/train/weights/best.pt",
                 num_samples_single=10,
                 num_samples_multi=15,
                 random_seed=42):
        """
        初始化验证器
        
        Args:
            single_dataset_path: 单气孔数据集路径
            multi_dataset_path: 多气孔数据集路径
            model_path: 训练好的模型权重路径
            num_samples_single: 从单气孔数据集选择的样本数量
            num_samples_multi: 从多气孔数据集选择的样本数量
            random_seed: 随机种子，确保可重复性
        """
        self.single_dataset_path = Path(single_dataset_path)
        self.multi_dataset_path = Path(multi_dataset_path)
        self.model_path = model_path
        self.num_samples_single = num_samples_single
        self.num_samples_multi = num_samples_multi
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # 加载模型
        print(f"Loading model from {model_path}...")
        self.model = YOLO(model_path)
        
        # 存储结果 - 分别存储单气孔和多气孔的结果
        self.results = {
            'single': {
                'manual_counts': [],
                'model_counts': [],
                'manual_major_axes': [],
                'model_major_axes': [],
                'manual_minor_axes': [],
                'model_minor_axes': [],
                'image_names': []
            },
            'multi': {
                'manual_counts': [],
                'model_counts': [],
                'manual_major_axes': [],
                'model_major_axes': [],
                'manual_minor_axes': [],
                'model_minor_axes': [],
                'image_names': []
            },
            'combined': {
                'manual_counts': [],
                'model_counts': [],
                'manual_major_axes': [],
                'model_major_axes': [],
                'manual_minor_axes': [],
                'model_minor_axes': [],
                'image_names': []
            }
        }
    
    def parse_obb_label(self, label_path):
        """
        解析OBB标签文件（8点格式：class_id x1 y1 x2 y2 x3 y3 x4 y4）
        
        Returns:
            list: [(class_id, cx, cy, w, h, angle), ...]
        """
        if not os.path.exists(label_path):
            return []
        
        annotations = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 9:  # class_id + 8个坐标点
                    class_id = int(parts[0])
                    # 提取8个点的坐标
                    points = np.array([float(x) for x in parts[1:9]]).reshape(4, 2)
                    
                    # 计算中心点
                    cx = points[:, 0].mean()
                    cy = points[:, 1].mean()
                    
                    # 计算宽度和高度（使用边长）
                    # 边1: point0 -> point1
                    edge1 = np.linalg.norm(points[1] - points[0])
                    # 边2: point1 -> point2
                    edge2 = np.linalg.norm(points[2] - points[1])
                    
                    # 宽度和高度
                    w = max(edge1, edge2)
                    h = min(edge1, edge2)
                    
                    # 计算旋转角度（使用较长边的方向）
                    if edge1 > edge2:
                        angle = np.arctan2(points[1][1] - points[0][1], 
                                          points[1][0] - points[0][0])
                    else:
                        angle = np.arctan2(points[2][1] - points[1][1], 
                                          points[2][0] - points[1][0])
                    
                    annotations.append((class_id, cx, cy, w, h, angle))
        return annotations
    
    def calculate_obb_dimensions(self, w, h, angle):
        """
        计算OBB的长轴和短轴（像素单位）
        
        Args:
            w, h: 归一化的宽度和高度
            angle: 旋转角度（弧度）
            
        Returns:
            major_axis, minor_axis: 长轴和短轴长度
        """
        # 长轴是max(w, h)，短轴是min(w, h)
        major_axis = max(w, h)
        minor_axis = min(w, h)
        return major_axis, minor_axis
    
    def calculate_obb_iou(self, obb1, obb2):
        """
        计算两个OBB之间的IoU
        
        Args:
            obb1, obb2: (cx, cy, w, h, angle) 格式的OBB
            
        Returns:
            float: IoU值
        """
        if not SHAPELY_AVAILABLE:
            print("Error: shapely is required for IoU calculation")
            return 0.0
        
        import cv2
        from shapely.geometry import Polygon
        
        cx1, cy1, w1, h1, angle1 = obb1
        cx2, cy2, w2, h2, angle2 = obb2
        
        # 转换为OpenCV的RotatedRect格式 (center, size, angle_degrees)
        rect1 = ((cx1, cy1), (w1, h1), np.degrees(angle1))
        rect2 = ((cx2, cy2), (w2, h2), np.degrees(angle2))
        
        # 获取旋转矩形的4个顶点
        box1 = cv2.boxPoints(rect1)
        box2 = cv2.boxPoints(rect2)
        
        # 计算交集
        try:
            poly1 = Polygon(box1)
            poly2 = Polygon(box2)
            
            if not poly1.is_valid or not poly2.is_valid:
                return 0.0
            
            intersection = poly1.intersection(poly2).area
            union = poly1.union(poly2).area
            
            if union == 0:
                return 0.0
            
            iou = intersection / union
            return iou
        except Exception as e:
            # 如果计算失败，返回0
            print(f"Warning: IoU calculation failed: {e}")
            return 0.0
    
    def match_obbs_by_iou(self, manual_obbs, model_obbs, iou_threshold=0.5):
        """
        使用IoU匹配人工标注和模型预测的OBB
        
        Args:
            manual_obbs: 人工标注的OBB列表 [(cx, cy, w, h, angle), ...]
            model_obbs: 模型预测的OBB列表 [(cx, cy, w, h, angle), ...]
            iou_threshold: IoU阈值，大于此值认为是匹配
            
        Returns:
            list: 匹配的OBB对 [(manual_obb, model_obb), ...]
        """
        matched_pairs = []
        used_model_indices = set()
        
        # 对每个人工标注的OBB，找到IoU最大的模型预测OBB
        for manual_obb in manual_obbs:
            best_iou = 0.0
            best_model_idx = -1
            
            for model_idx, model_obb in enumerate(model_obbs):
                if model_idx in used_model_indices:
                    continue
                
                iou = self.calculate_obb_iou(manual_obb, model_obb)
                
                if iou > best_iou and iou >= iou_threshold:
                    best_iou = iou
                    best_model_idx = model_idx
            
            # 如果找到匹配，添加到结果中
            if best_model_idx >= 0:
                matched_pairs.append((manual_obb, model_obbs[best_model_idx]))
                used_model_indices.add(best_model_idx)
        
        return matched_pairs
    
    def select_test_images(self, dataset_type='multi'):
        """
        从测试集随机选择图像
        
        Args:
            dataset_type: 'single' 或 'multi'
            
        Returns:
            list: 选中的图像路径列表
        """
        if dataset_type == 'single':
            test_images_dir = self.single_dataset_path / "images" / "test"
            num_samples = self.num_samples_single
        else:
            test_images_dir = self.multi_dataset_path / "images" / "test"
            num_samples = self.num_samples_multi
        
        if not test_images_dir.exists():
            raise FileNotFoundError(f"Test images directory not found: {test_images_dir}")
        
        # 获取所有测试图像
        all_images = list(test_images_dir.glob("*.jpg")) + \
                     list(test_images_dir.glob("*.png")) + \
                     list(test_images_dir.glob("*.jpeg"))
        
        if len(all_images) < num_samples:
            print(f"Warning: Only {len(all_images)} images available in {dataset_type} dataset, using all of them.")
            return all_images
        
        # 随机选择
        selected_images = random.sample(all_images, num_samples)
        print(f"Selected {len(selected_images)} images from {dataset_type}-stomata test set.")
        return selected_images
    
    def process_manual_annotations(self, image_path):
        """
        处理人工标注（ground truth）
        
        Returns:
            dict: {'count': int, 'obbs': list of (cx, cy, w, h, angle)}
        """
        # 获取对应的标签文件（Windows路径兼容）
        label_path = str(image_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")
        label_path = label_path.replace(".jpg", ".txt").replace(".png", ".txt").replace(".jpeg", ".txt")
        
        annotations = self.parse_obb_label(label_path)
        
        if not annotations:
            return {'count': 0, 'obbs': []}
        
        # 读取图像尺寸（用于反归一化）
        img = cv2.imread(str(image_path))
        img_h, img_w = img.shape[:2]
        
        obbs = []
        
        for ann in annotations:
            class_id, cx, cy, w, h, angle = ann
            # 反归一化到像素坐标
            cx_pixel = cx * img_w
            cy_pixel = cy * img_h
            w_pixel = w * img_w
            h_pixel = h * img_h
            
            obbs.append((cx_pixel, cy_pixel, w_pixel, h_pixel, angle))
        
        return {
            'count': len(annotations),
            'obbs': obbs
        }
    
    def process_model_predictions(self, image_path, conf_threshold=0.25):
        """
        处理模型预测
        
        Returns:
            dict: {'count': int, 'obbs': list of (cx, cy, w, h, angle)}
        """
        # 使用模型预测
        results = self.model.predict(str(image_path), conf=conf_threshold, verbose=False)
        
        if len(results) == 0 or results[0].obb is None:
            return {'count': 0, 'obbs': []}
        
        obb = results[0].obb
        
        if len(obb) == 0:
            return {'count': 0, 'obbs': []}
        
        obbs = []
        
        # 提取OBB信息（已经是像素坐标）
        for i in range(len(obb)):
            # obb.xywhr: [cx, cy, w, h, rotation]
            xywhr = obb.xywhr[i].cpu().numpy()
            cx, cy, w, h, angle = xywhr
            
            obbs.append((cx, cy, w, h, angle))
        
        return {
            'count': len(obb),
            'obbs': obbs
        }
    
    def run_validation(self):
        """
        运行完整的验证流程
        """
        print("\n" + "="*60)
        print("Starting Manual vs Model Validation")
        print("="*60 + "\n")
        
        # 处理单气孔数据集（如果需要）
        if self.num_samples_single > 0:
            print("\n" + "-"*60)
            print("Processing Single-Stomata Dataset")
            print("-"*60)
            selected_images_single = self.select_test_images('single')
            self._process_images(selected_images_single, 'single')
        
        # 处理多气孔数据集
        print("\n" + "-"*60)
        print("Processing Multi-Stomata Dataset")
        print("-"*60)
        selected_images_multi = self.select_test_images('multi')
        self._process_images(selected_images_multi, 'multi')
        
        # 合并结果（如果两个数据集都使用）
        if self.num_samples_single > 0:
            self.results['combined']['manual_counts'] = (
                self.results['single']['manual_counts'] + 
                self.results['multi']['manual_counts']
            )
            self.results['combined']['model_counts'] = (
                self.results['single']['model_counts'] + 
                self.results['multi']['model_counts']
            )
            self.results['combined']['manual_major_axes'] = (
                self.results['single']['manual_major_axes'] + 
                self.results['multi']['manual_major_axes']
            )
            self.results['combined']['model_major_axes'] = (
                self.results['single']['model_major_axes'] + 
                self.results['multi']['model_major_axes']
            )
            self.results['combined']['manual_minor_axes'] = (
                self.results['single']['manual_minor_axes'] + 
                self.results['multi']['manual_minor_axes']
            )
            self.results['combined']['model_minor_axes'] = (
                self.results['single']['model_minor_axes'] + 
                self.results['multi']['model_minor_axes']
            )
            self.results['combined']['image_names'] = (
                self.results['single']['image_names'] + 
                self.results['multi']['image_names']
            )
        
        print("\n" + "="*60)
        print("Validation Complete!")
        print("="*60 + "\n")
    
    def _process_images(self, selected_images, dataset_type):
        """
        处理一组图像
        
        Args:
            selected_images: 图像路径列表
            dataset_type: 'single' 或 'multi'
        """
        for idx, image_path in enumerate(selected_images, 1):
            print(f"Processing {idx}/{len(selected_images)}: {image_path.name}")
            
            # 人工标注
            manual_data = self.process_manual_annotations(image_path)
            
            # 模型预测
            model_data = self.process_model_predictions(image_path)
            
            # 存储气孔计数结果
            self.results[dataset_type]['image_names'].append(image_path.name)
            self.results[dataset_type]['manual_counts'].append(manual_data['count'])
            self.results[dataset_type]['model_counts'].append(model_data['count'])
            
            print(f"  Manual: {manual_data['count']} stomata")
            print(f"  Model:  {model_data['count']} stomata")
            
            # 使用IoU匹配气孔，只比较匹配上的气孔对
            if manual_data['obbs'] and model_data['obbs']:
                matched_pairs = self.match_obbs_by_iou(
                    manual_data['obbs'], 
                    model_data['obbs'], 
                    iou_threshold=0.5
                )
                
                print(f"  Matched: {len(matched_pairs)} stomata pairs (IoU >= 0.5)")
                
                # 对匹配上的气孔对，计算尺寸
                for manual_obb, model_obb in matched_pairs:
                    # manual_obb: (cx, cy, w, h, angle)
                    _, _, w_manual, h_manual, angle_manual = manual_obb
                    _, _, w_model, h_model, angle_model = model_obb
                    
                    # 计算长轴和短轴
                    major_manual, minor_manual = self.calculate_obb_dimensions(
                        w_manual, h_manual, angle_manual
                    )
                    major_model, minor_model = self.calculate_obb_dimensions(
                        w_model, h_model, angle_model
                    )
                    
                    # 存储匹配的气孔对的尺寸
                    self.results[dataset_type]['manual_major_axes'].append(major_manual)
                    self.results[dataset_type]['model_major_axes'].append(major_model)
                    self.results[dataset_type]['manual_minor_axes'].append(minor_manual)
                    self.results[dataset_type]['model_minor_axes'].append(minor_model)
    
    def calculate_statistics(self, dataset_type='combined'):
        """
        计算统计指标
        
        Args:
            dataset_type: 'single', 'multi', 或 'combined'
            
        Returns:
            dict: 包含所有统计指标的字典
        """
        stats = {}
        
        # 气孔计数统计
        manual_counts = np.array(self.results[dataset_type]['manual_counts'])
        model_counts = np.array(self.results[dataset_type]['model_counts'])
        
        if len(manual_counts) > 0:
            stats['count'] = {
                'r2': r2_score(manual_counts, model_counts),
                'rmse': np.sqrt(mean_squared_error(manual_counts, model_counts)),
                'mae': mean_absolute_error(manual_counts, model_counts),
                'correlation': pearsonr(manual_counts, model_counts)[0],
                'p_value': pearsonr(manual_counts, model_counts)[1]
            }
        
        # 长轴统计
        if self.results[dataset_type]['manual_major_axes'] and self.results[dataset_type]['model_major_axes']:
            # 确保长度相同（应该已经相同，因为是匹配的气孔对）
            assert len(self.results[dataset_type]['manual_major_axes']) == len(self.results[dataset_type]['model_major_axes']), \
                "Manual and model major axes should have the same length after matching"
            
            manual_major = np.array(self.results[dataset_type]['manual_major_axes'])
            model_major = np.array(self.results[dataset_type]['model_major_axes'])
            
            stats['major_axis'] = {
                'r2': r2_score(manual_major, model_major),
                'rmse': np.sqrt(mean_squared_error(manual_major, model_major)),
                'mae': mean_absolute_error(manual_major, model_major),
                'correlation': pearsonr(manual_major, model_major)[0],
                'p_value': pearsonr(manual_major, model_major)[1],
                'num_matched': len(manual_major)
            }
        
        # 短轴统计
        if self.results[dataset_type]['manual_minor_axes'] and self.results[dataset_type]['model_minor_axes']:
            # 确保长度相同
            assert len(self.results[dataset_type]['manual_minor_axes']) == len(self.results[dataset_type]['model_minor_axes']), \
                "Manual and model minor axes should have the same length after matching"
            
            manual_minor = np.array(self.results[dataset_type]['manual_minor_axes'])
            model_minor = np.array(self.results[dataset_type]['model_minor_axes'])
            
            stats['minor_axis'] = {
                'r2': r2_score(manual_minor, model_minor),
                'rmse': np.sqrt(mean_squared_error(manual_minor, model_minor)),
                'mae': mean_absolute_error(manual_minor, model_minor),
                'correlation': pearsonr(manual_minor, model_minor)[0],
                'p_value': pearsonr(manual_minor, model_minor)[1],
                'num_matched': len(manual_minor)
            }
        
        return stats
    
    def print_statistics(self, stats_single, stats_multi, stats_combined):
        """
        打印统计结果
        """
        print("\n" + "="*60)
        print("STATISTICAL RESULTS")
        print("="*60 + "\n")
        
        # 打印合并结果
        print("COMBINED (Single + Multi-Stomata):")
        print("-" * 60)
        self._print_stats_section(stats_combined)
        
        # 打印单气孔结果
        print("\n\nSINGLE-STOMATA ONLY:")
        print("-" * 60)
        self._print_stats_section(stats_single)
        
        # 打印多气孔结果
        print("\n\nMULTI-STOMATA ONLY:")
        print("-" * 60)
        self._print_stats_section(stats_multi)
        
        print("\n" + "="*60 + "\n")
    
    def _print_stats_section(self, stats):
        """打印单个统计部分"""
        if 'count' in stats:
            print("1. Stomatal Count:")
            print(f"   R² = {stats['count']['r2']:.4f}")
            print(f"   RMSE = {stats['count']['rmse']:.2f} stomata")
            print(f"   MAE = {stats['count']['mae']:.2f} stomata")
            print(f"   Correlation = {stats['count']['correlation']:.4f}")
            print(f"   P-value = {stats['count']['p_value']:.2e}")
        
        if 'major_axis' in stats:
            print("\n2. Major Axis Length (IoU-matched stomata pairs):")
            print(f"   Matched pairs = {stats['major_axis']['num_matched']}")
            print(f"   R² = {stats['major_axis']['r2']:.4f}")
            print(f"   RMSE = {stats['major_axis']['rmse']:.2f} pixels")
            print(f"   MAE = {stats['major_axis']['mae']:.2f} pixels")
            print(f"   Correlation = {stats['major_axis']['correlation']:.4f}")
        
        if 'minor_axis' in stats:
            print("\n3. Minor Axis Length (IoU-matched stomata pairs):")
            print(f"   Matched pairs = {stats['minor_axis']['num_matched']}")
            print(f"   R² = {stats['minor_axis']['r2']:.4f}")
            print(f"   RMSE = {stats['minor_axis']['rmse']:.2f} pixels")
            print(f"   MAE = {stats['minor_axis']['mae']:.2f} pixels")
            print(f"   Correlation = {stats['minor_axis']['correlation']:.4f}")
    
    def plot_correlation(self, stats, dataset_type='multi', output_dir="validation_results"):
        """
        绘制相关性散点图（分别生成三张独立的图）
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置全局字体为Times New Roman
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 14
        plt.rcParams['axes.labelsize'] = 14
        plt.rcParams['xtick.labelsize'] = 14  # 坐标轴数字字体大小
        plt.rcParams['ytick.labelsize'] = 14  # 坐标轴数字字体大小
        plt.rcParams['legend.fontsize'] = 14  # 图例字体大小（与坐标轴数字一致）
        
        # 学术配色方案
        scatter_color = '#2E86AB'  # 深蓝色（更学术）
        fitted_color = '#A23B72'   # 深紫红色（更高级）
        identity_color = '#333333' # 深灰色（更专业）
        
        # 1. 气孔计数 - 单独生成
        fig, ax = plt.subplots(1, 1, figsize=(6, 5), dpi=300)
        
        manual_counts = np.array(self.results[dataset_type]['manual_counts'])
        model_counts = np.array(self.results[dataset_type]['model_counts'])
        
        ax.scatter(manual_counts, model_counts, alpha=0.7, s=120, 
                  color=scatter_color, edgecolors='white', linewidth=1.5)
        
        # 拟合线
        z = np.polyfit(manual_counts, model_counts, 1)
        p = np.poly1d(z)
        x_line = np.linspace(manual_counts.min(), manual_counts.max(), 100)
        ax.plot(x_line, p(x_line), color=fitted_color, linewidth=2.5, label='Fitted line')
        
        # y=x参考线
        max_val = max(manual_counts.max(), model_counts.max())
        min_val = min(manual_counts.min(), model_counts.min())
        ax.plot([min_val, max_val], [min_val, max_val], color=identity_color, 
               linestyle='--', linewidth=2, label='y=x', alpha=0.7)
        
        ax.set_xlabel('Manual Count', fontsize=14, fontweight='bold', family='Times New Roman')
        ax.set_ylabel('DFA-YOLO Count', fontsize=14, fontweight='bold', family='Times New Roman')
        ax.set_title('(a) Stomatal Count', fontsize=16, fontweight='bold', family='Times New Roman')
        ax.legend(fontsize=14, loc='lower right', frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.2, linestyle=':', linewidth=0.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        output_path_a = os.path.join(output_dir, 'Fig8a_Stomatal_Count.png')
        plt.savefig(output_path_a, dpi=300, bbox_inches='tight')
        print(f"Fig 8(a) saved to: {output_path_a}")
        plt.close()
        
        # 2. 长轴长度 - 单独生成
        if 'major_axis' in stats and self.results[dataset_type]['manual_major_axes']:
            fig, ax = plt.subplots(1, 1, figsize=(6, 5), dpi=300)
            
            manual_major = np.array(self.results[dataset_type]['manual_major_axes'])
            model_major = np.array(self.results[dataset_type]['model_major_axes'])
            
            ax.scatter(manual_major, model_major, alpha=0.7, s=80, 
                      color=scatter_color, edgecolors='white', linewidth=1)
            
            z = np.polyfit(manual_major, model_major, 1)
            p = np.poly1d(z)
            x_line = np.linspace(manual_major.min(), manual_major.max(), 100)
            ax.plot(x_line, p(x_line), color=fitted_color, linewidth=2.5, label='Fitted line')
            
            max_val = max(manual_major.max(), model_major.max())
            min_val = min(manual_major.min(), model_major.min())
            ax.plot([min_val, max_val], [min_val, max_val], color=identity_color,
                   linestyle='--', linewidth=2, label='y=x', alpha=0.7)
            
            ax.set_xlabel('Manual Major Axis (pixels)', fontsize=14, fontweight='bold', family='Times New Roman')
            ax.set_ylabel('DFA-YOLO Major Axis (pixels)', fontsize=14, fontweight='bold', family='Times New Roman')
            ax.set_title('(b) Major Axis Length', fontsize=16, fontweight='bold', family='Times New Roman')
            ax.legend(fontsize=14, loc='lower right', frameon=True, fancybox=True, shadow=True)
            ax.grid(True, alpha=0.2, linestyle=':', linewidth=0.8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            plt.tight_layout()
            output_path_b = os.path.join(output_dir, 'Fig8b_Major_Axis.png')
            plt.savefig(output_path_b, dpi=300, bbox_inches='tight')
            print(f"Fig 8(b) saved to: {output_path_b}")
            plt.close()
        
        # 3. 短轴长度 - 单独生成
        if 'minor_axis' in stats and self.results[dataset_type]['manual_minor_axes']:
            fig, ax = plt.subplots(1, 1, figsize=(6, 5), dpi=300)
            
            manual_minor = np.array(self.results[dataset_type]['manual_minor_axes'])
            model_minor = np.array(self.results[dataset_type]['model_minor_axes'])
            
            ax.scatter(manual_minor, model_minor, alpha=0.7, s=80,
                      color=scatter_color, edgecolors='white', linewidth=1)
            
            z = np.polyfit(manual_minor, model_minor, 1)
            p = np.poly1d(z)
            x_line = np.linspace(manual_minor.min(), manual_minor.max(), 100)
            ax.plot(x_line, p(x_line), color=fitted_color, linewidth=2.5, label='Fitted line')
            
            max_val = max(manual_minor.max(), model_minor.max())
            min_val = min(manual_minor.min(), model_minor.min())
            ax.plot([min_val, max_val], [min_val, max_val], color=identity_color,
                   linestyle='--', linewidth=2, label='y=x', alpha=0.7)
            
            ax.set_xlabel('Manual Minor Axis (pixels)', fontsize=14, fontweight='bold', family='Times New Roman')
            ax.set_ylabel('DFA-YOLO Minor Axis (pixels)', fontsize=14, fontweight='bold', family='Times New Roman')
            ax.set_title('(c) Minor Axis Length', fontsize=16, fontweight='bold', family='Times New Roman')
            ax.legend(fontsize=14, loc='lower right', frameon=True, fancybox=True, shadow=True)
            ax.grid(True, alpha=0.2, linestyle=':', linewidth=0.8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            plt.tight_layout()
            output_path_c = os.path.join(output_dir, 'Fig8c_Minor_Axis.png')
            plt.savefig(output_path_c, dpi=300, bbox_inches='tight')
            print(f"Fig 8(c) saved to: {output_path_c}")
            plt.close()
        
        print(f"\nAll correlation plots saved to: {output_dir}")
    
    def save_results(self, stats_single, stats_multi, stats_combined, output_dir="validation_results"):
        """
        保存结果到JSON文件
        """
        os.makedirs(output_dir, exist_ok=True)
        
        output_data = {
            'statistics': {
                'combined': stats_combined,
                'single_stomata': stats_single,
                'multi_stomata': stats_multi
            },
            'raw_data': {
                'combined': {
                    'image_names': self.results['combined']['image_names'],
                    'manual_counts': self.results['combined']['manual_counts'],
                    'model_counts': self.results['combined']['model_counts'],
                    'num_samples': len(self.results['combined']['image_names'])
                },
                'single_stomata': {
                    'image_names': self.results['single']['image_names'],
                    'manual_counts': self.results['single']['manual_counts'],
                    'model_counts': self.results['single']['model_counts'],
                    'num_samples': len(self.results['single']['image_names'])
                },
                'multi_stomata': {
                    'image_names': self.results['multi']['image_names'],
                    'manual_counts': self.results['multi']['manual_counts'],
                    'model_counts': self.results['multi']['model_counts'],
                    'num_samples': len(self.results['multi']['image_names'])
                }
            }
        }
        
        output_path = os.path.join(output_dir, 'validation_results.json')
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"Results saved to: {output_path}")


def main():
    """
    主函数
    """
    # 配置参数
    SINGLE_DATASET_PATH = "ultralytics/models/yolo/obb/datasets/split_single_data_new"
    MULTI_DATASET_PATH = "ultralytics/models/yolo/obb/datasets/split_multiple_data_new"
    MODEL_PATH = "best_multi.pt"  # 修改为你的模型路径
    NUM_SAMPLES_SINGLE = 0   # 不使用单气孔数据集（模型未在此数据集上训练）
    NUM_SAMPLES_MULTI = 50   # 只使用多气孔数据集的50张图像
    
    # 创建验证器
    validator = ManualVsModelValidator(
        single_dataset_path=SINGLE_DATASET_PATH,
        multi_dataset_path=MULTI_DATASET_PATH,
        model_path=MODEL_PATH,
        num_samples_single=NUM_SAMPLES_SINGLE,
        num_samples_multi=NUM_SAMPLES_MULTI
    )
    
    # 运行验证
    validator.run_validation()
    
    # 计算统计指标（只使用多气孔数据）
    stats_multi = validator.calculate_statistics('multi')
    
    # 打印结果
    print("\n" + "="*60)
    print("STATISTICAL RESULTS (Multi-Stomata Dataset)")
    print("="*60 + "\n")
    validator._print_stats_section(stats_multi)
    print("\n" + "="*60 + "\n")
    
    # 绘制图表（使用多气孔数据）
    validator.plot_correlation(stats_multi)
    
    # 保存结果
    output_data = {
        'statistics': {
            'multi_stomata': stats_multi
        },
        'raw_data': {
            'multi_stomata': {
                'image_names': validator.results['multi']['image_names'],
                'manual_counts': validator.results['multi']['manual_counts'],
                'model_counts': validator.results['multi']['model_counts'],
                'num_samples': len(validator.results['multi']['image_names'])
            }
        },
        'note': 'Only multi-stomata dataset is used because the model (best_multi.pt) was trained on this dataset.'
    }
    
    os.makedirs("validation_results", exist_ok=True)
    output_path = os.path.join("validation_results", 'validation_results.json')
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Results saved to: {output_path}")
    
    print("\n Validation complete! Check 'validation_results' folder for outputs.")
    print("\n Summary:")
    print(f"   - Multi-stomata images: {len(validator.results['multi']['image_names'])}")
    print(f"   - R² (count): {stats_multi['count']['r2']:.4f}")
    print(f"   - RMSE (count): {stats_multi['count']['rmse']:.2f} stomata")
    print(f"   - Correlation (count): {stats_multi['count']['correlation']:.4f}")
    if 'major_axis' in stats_multi:
        print(f"   - R² (major axis): {stats_multi['major_axis']['r2']:.4f}")
    if 'minor_axis' in stats_multi:
        print(f"   - R² (minor axis): {stats_multi['minor_axis']['r2']:.4f}")


if __name__ == "__main__":
    main()