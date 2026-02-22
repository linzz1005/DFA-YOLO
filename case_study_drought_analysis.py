"""
Case Study: 干旱胁迫对玉米气孔特征的影响分析
使用DFA-YOLO检测和量化干旱处理(WS)与正常浇水(WW)条件下的气孔差异

数据集：
- 品种：KN5585（野生型）
- WW：正常浇水对照组
- WS：干旱处理组

分析指标：
1. 气孔密度 (stomata/image)
2. 气孔面积 (pixels²)
3. 气孔长轴长度 (pixels)
4. 气孔短轴长度 (pixels)
"""

import os
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from scipy import stats
import json
import pandas as pd

# 设置中文字体
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.unicode_minus'] = False


class DroughtStomataAnalyzer:
    def __init__(self, 
                 ww_dir="WT/WW",
                 ws_dir="WT/WS", 
                 model_path="best_multi.pt",
                 conf_threshold=0.25):
        """
        初始化干旱胁迫分析器
        
        Args:
            ww_dir: 正常浇水组图像目录
            ws_dir: 干旱处理组图像目录
            model_path: DFA-YOLO模型路径
            conf_threshold: 检测置信度阈值
        """
        self.ww_dir = Path(ww_dir)
        self.ws_dir = Path(ws_dir)
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        
        # 加载模型
        print(f"Loading DFA-YOLO model from {model_path}...")
        self.model = YOLO(model_path)
        
        # 存储结果
        self.results = {
            'WW': {
                'densities': [],      # 气孔密度（每张图）
                'areas': [],          # 气孔面积（每个气孔）
                'major_axes': [],     # 长轴长度
                'minor_axes': [],     # 短轴长度
                'image_names': []
            },
            'WS': {
                'densities': [],
                'areas': [],
                'major_axes': [],
                'minor_axes': [],
                'image_names': []
            }
        }
    
    def get_image_files(self, directory):
        """获取目录下所有图像文件"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(directory.glob(f"*{ext}")))
        # 去重（Windows文件系统不区分大小写可能导致重复）
        image_files = list(set(image_files))
        return sorted(image_files)
    
    def analyze_image(self, image_path):
        """
        分析单张图像的气孔特征
        
        Returns:
            dict: {
                'count': 气孔数量,
                'areas': 气孔面积列表,
                'major_axes': 长轴列表,
                'minor_axes': 短轴列表
            }
        """
        # 使用DFA-YOLO检测
        results = self.model.predict(str(image_path), conf=self.conf_threshold, verbose=False)
        
        if len(results) == 0 or results[0].obb is None:
            return {
                'count': 0,
                'areas': [],
                'major_axes': [],
                'minor_axes': []
            }
        
        obb = results[0].obb
        
        if len(obb) == 0:
            return {
                'count': 0,
                'areas': [],
                'major_axes': [],
                'minor_axes': []
            }
        
        areas = []
        major_axes = []
        minor_axes = []
        
        # 提取每个气孔的特征
        for i in range(len(obb)):
            # obb.xywhr: [cx, cy, w, h, rotation]
            xywhr = obb.xywhr[i].cpu().numpy()
            cx, cy, w, h, angle = xywhr
            
            # 计算面积
            area = w * h
            areas.append(area)
            
            # 计算长轴和短轴
            major_axis = max(w, h)
            minor_axis = min(w, h)
            major_axes.append(major_axis)
            minor_axes.append(minor_axis)
        
        return {
            'count': len(obb),
            'areas': areas,
            'major_axes': major_axes,
            'minor_axes': minor_axes
        }
    
    def analyze_treatment(self, treatment='WW'):
        """
        分析一个处理组的所有图像
        
        Args:
            treatment: 'WW' 或 'WS'
        """
        if treatment == 'WW':
            image_dir = self.ww_dir
        else:
            image_dir = self.ws_dir
        
        image_files = self.get_image_files(image_dir)
        
        print(f"\n{'='*60}")
        print(f"Analyzing {treatment} treatment ({len(image_files)} images)")
        print(f"{'='*60}\n")
        
        for idx, image_path in enumerate(image_files, 1):
            print(f"Processing {idx}/{len(image_files)}: {image_path.name}")
            
            # 分析图像
            result = self.analyze_image(image_path)
            
            # 存储结果
            self.results[treatment]['image_names'].append(image_path.name)
            self.results[treatment]['densities'].append(result['count'])
            self.results[treatment]['areas'].extend(result['areas'])
            self.results[treatment]['major_axes'].extend(result['major_axes'])
            self.results[treatment]['minor_axes'].extend(result['minor_axes'])
            
            print(f"  Detected: {result['count']} stomata")
    
    def run_analysis(self):
        """运行完整分析"""
        print("\n" + "="*60)
        print("DROUGHT STRESS CASE STUDY")
        print("Genotype: KN5585 (Wild Type)")
        print("="*60)
        
        # 分析两个处理组
        self.analyze_treatment('WW')
        self.analyze_treatment('WS')
        
        print("\n" + "="*60)
        print("Analysis Complete!")
        print("="*60 + "\n")
    
    def calculate_statistics(self):
        """计算统计指标和显著性检验"""
        stats_results = {}
        
        # 1. 气孔密度统计
        ww_densities = np.array(self.results['WW']['densities'])
        ws_densities = np.array(self.results['WS']['densities'])
        
        # t检验
        t_stat_density, p_value_density = stats.ttest_ind(ww_densities, ws_densities)
        
        stats_results['density'] = {
            'WW_mean': ww_densities.mean(),
            'WW_std': ww_densities.std(),
            'WW_sem': ww_densities.std() / np.sqrt(len(ww_densities)),
            'WS_mean': ws_densities.mean(),
            'WS_std': ws_densities.std(),
            'WS_sem': ws_densities.std() / np.sqrt(len(ws_densities)),
            't_statistic': t_stat_density,
            'p_value': p_value_density,
            'significant': p_value_density < 0.05
        }
        
        # 2. 气孔面积统计
        ww_areas = np.array(self.results['WW']['areas'])
        ws_areas = np.array(self.results['WS']['areas'])
        
        t_stat_area, p_value_area = stats.ttest_ind(ww_areas, ws_areas)
        
        stats_results['area'] = {
            'WW_mean': ww_areas.mean(),
            'WW_std': ww_areas.std(),
            'WW_sem': ww_areas.std() / np.sqrt(len(ww_areas)),
            'WS_mean': ws_areas.mean(),
            'WS_std': ws_areas.std(),
            'WS_sem': ws_areas.std() / np.sqrt(len(ws_areas)),
            't_statistic': t_stat_area,
            'p_value': p_value_area,
            'significant': p_value_area < 0.05
        }
        
        # 3. 长轴统计
        ww_major = np.array(self.results['WW']['major_axes'])
        ws_major = np.array(self.results['WS']['major_axes'])
        
        t_stat_major, p_value_major = stats.ttest_ind(ww_major, ws_major)
        
        stats_results['major_axis'] = {
            'WW_mean': ww_major.mean(),
            'WW_std': ww_major.std(),
            'WW_sem': ww_major.std() / np.sqrt(len(ww_major)),
            'WS_mean': ws_major.mean(),
            'WS_std': ws_major.std(),
            'WS_sem': ws_major.std() / np.sqrt(len(ws_major)),
            't_statistic': t_stat_major,
            'p_value': p_value_major,
            'significant': p_value_major < 0.05
        }
        
        # 4. 短轴统计
        ww_minor = np.array(self.results['WW']['minor_axes'])
        ws_minor = np.array(self.results['WS']['minor_axes'])
        
        t_stat_minor, p_value_minor = stats.ttest_ind(ww_minor, ws_minor)
        
        stats_results['minor_axis'] = {
            'WW_mean': ww_minor.mean(),
            'WW_std': ww_minor.std(),
            'WW_sem': ww_minor.std() / np.sqrt(len(ww_minor)),
            'WS_mean': ws_minor.mean(),
            'WS_std': ws_minor.std(),
            'WS_sem': ws_minor.std() / np.sqrt(len(ws_minor)),
            't_statistic': t_stat_minor,
            'p_value': p_value_minor,
            'significant': p_value_minor < 0.05
        }
        
        return stats_results
    
    def print_statistics(self, stats_results):
        """打印统计结果"""
        print("\n" + "="*60)
        print("STATISTICAL ANALYSIS RESULTS")
        print("="*60 + "\n")
        
        metrics = [
            ('Stomatal Density (stomata/image)', 'density'),
            ('Stomatal Area (pixels²)', 'area'),
            ('Major Axis Length (pixels)', 'major_axis'),
            ('Minor Axis Length (pixels)', 'minor_axis')
        ]
        
        for metric_name, metric_key in metrics:
            stat = stats_results[metric_key]
            print(f"{metric_name}:")
            print(f"  WW (Control):  {stat['WW_mean']:.2f} ± {stat['WW_sem']:.2f}")
            print(f"  WS (Drought):  {stat['WS_mean']:.2f} ± {stat['WS_sem']:.2f}")
            print(f"  t-statistic:   {stat['t_statistic']:.4f}")
            print(f"  P-value:       {stat['p_value']:.4e}")
            
            if stat['significant']:
                if stat['WW_mean'] > stat['WS_mean']:
                    print(f"  ✓ Significantly DECREASED under drought (p < 0.05)")
                else:
                    print(f"  ✓ Significantly INCREASED under drought (p < 0.05)")
            else:
                print(f"  ✗ No significant difference (p ≥ 0.05)")
            print()
    
    def plot_comparison(self, stats_results, output_dir="case_study_results"):
        """
        绘制对比柱状图（优化版 - Times New Roman字体）
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置全局字体和样式
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 20  # 增大全局字号
        plt.rcParams['axes.linewidth'] = 2.5
        plt.rcParams['xtick.major.width'] = 2.5
        plt.rcParams['ytick.major.width'] = 2.5
        plt.rcParams['xtick.major.size'] = 7
        plt.rcParams['ytick.major.size'] = 7
        
        # 准备数据
        metrics = [
            ('Stomatal Density\n(stomata/image)', 'density'),
            ('Stomatal Area\n(pixels²)', 'area'),
            ('Major Axis\n(pixels)', 'major_axis'),
            ('Minor Axis\n(pixels)', 'minor_axis')
        ]
        
        # 创建2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=600)
        axes = axes.flatten()
        
        # 色盲友好配色方案（使用图中的黄色和青绿色）
        color_ww = '#84c3b7'  # 青绿色（对照组）- RGB(132, 195, 183)
        color_ws = '#fbe79e'  # 黄色（处理组）- RGB(251, 231, 158)
        
        # 误差线颜色（更深的颜色，更清晰可见）
        error_color_ww = '#3d7a6d'  # 深青绿色（加深）
        error_color_ws = '#b89a40'  # 深黄色（加深）
        
        for idx, (metric_name, metric_key) in enumerate(metrics):
            ax = axes[idx]
            stat = stats_results[metric_key]
            
            # 数据
            means = [stat['WW_mean'], stat['WS_mean']]
            sems = [stat['WW_sem'], stat['WS_sem']]
            labels = ['WW', 'WS']
            colors = [color_ww, color_ws]
            error_colors = [error_color_ww, error_color_ws]
            
            # 绘制柱状图（使用标准位置，柱子宽度0.5）
            x_pos = np.array([0, 1])  # 标准位置
            bar_width = 0.5  # 柱子宽度
            
            # 分别绘制每个柱子以使用不同的误差线颜色
            for i, (x, mean, sem, color, err_color, label) in enumerate(zip(x_pos, means, sems, colors, error_colors, labels)):
                ax.bar(x, mean, 
                      width=bar_width,
                      color=color, 
                      edgecolor=err_color, 
                      linewidth=2.5,
                      zorder=3)
                
                # 单独绘制误差线
                ax.errorbar(x, mean, yerr=sem,
                           fmt='none',
                           capsize=7,
                           ecolor=err_color,
                           elinewidth=3.0,
                           capthick=3.0,
                           zorder=4)
            
            
            # 显著性标记已移除（用户自行添加）
            # y_max = max(means[0] + sems[0], means[1] + sems[1])
            
            # c图和d图（major_axis和minor_axis）纵轴刻度保持一致，都是0-80
            if metric_key in ['major_axis', 'minor_axis']:
                ax.set_ylim(0, 80)  # 统一范围0-80
            else:
                ax.set_ylim(0, max(means) * 1.25)
            
            # 设置标签（统一字号）
            ax.set_ylabel(metric_name, fontsize=22, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, fontsize=22, fontweight='bold')
            ax.set_xlim(-0.5, 1.5)
            
            # 设置刻度标签字号（与其他字号统一）
            ax.tick_params(axis='both', labelsize=20)
            
            # 美化坐标轴
            ax.spines['top'].set_visible(True)
            ax.spines['right'].set_visible(True)
            ax.spines['left'].set_linewidth(2.5)
            ax.spines['bottom'].set_linewidth(2.5)
            ax.spines['top'].set_linewidth(2.5)
            ax.spines['right'].set_linewidth(2.5)
            
            # 网格线
            ax.yaxis.grid(False)
            ax.set_axisbelow(True)
            
            # 添加子图标签（带括号，不加粗，统一字号，位置调整避免与纵轴重叠）
            ax.text(-0.25, 1.08, f'({chr(97 + idx)})', 
                   transform=ax.transAxes,
                   fontsize=24, fontweight='normal', va='top')
        
        # 调整子图间距
        plt.tight_layout(pad=3.0, h_pad=4.0, w_pad=4.0)
        
        # 保存（高质量）
        output_path = os.path.join(output_dir, 'Fig9_Drought_Stress_Comparison.png')
        plt.savefig(output_path, dpi=600, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print(f"\nComparison plot saved to: {output_path}")
        
        # 保存PDF版本
        output_path_pdf = os.path.join(output_dir, 'Fig9_Drought_Stress_Comparison.pdf')
        plt.savefig(output_path_pdf, format='pdf', bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print(f"PDF version saved to: {output_path_pdf}")
        plt.close()
    
    def save_results(self, stats_results, output_dir="case_study_results"):
        """保存结果到JSON和CSV"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存统计结果到JSON
        json_path = os.path.join(output_dir, 'drought_analysis_statistics.json')
        with open(json_path, 'w') as f:
            # 转换numpy类型为Python原生类型
            stats_json = {}
            for key, value in stats_results.items():
                stats_json[key] = {k: bool(v) if isinstance(v, np.bool_) else (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                                  for k, v in value.items()}
            json.dump(stats_json, f, indent=2)
        print(f"Statistics saved to: {json_path}")
        
        # 保存原始数据到CSV
        # WW组
        ww_df = pd.DataFrame({
            'Treatment': 'WW',
            'Image': self.results['WW']['image_names'],
            'Stomatal_Count': self.results['WW']['densities']
        })
        
        # WS组
        ws_df = pd.DataFrame({
            'Treatment': 'WS',
            'Image': self.results['WS']['image_names'],
            'Stomatal_Count': self.results['WS']['densities']
        })
        
        # 合并
        combined_df = pd.concat([ww_df, ws_df], ignore_index=True)
        csv_path = os.path.join(output_dir, 'drought_analysis_raw_data.csv')
        combined_df.to_csv(csv_path, index=False)
        print(f"Raw data saved to: {csv_path}")


def main():
    """主函数"""
    # 创建分析器
    analyzer = DroughtStomataAnalyzer(
        ww_dir="WT/WW",
        ws_dir="WT/WS",
        model_path="best_multi.pt",
        conf_threshold=0.25
    )
    
    # 运行分析
    analyzer.run_analysis()
    
    # 计算统计
    stats_results = analyzer.calculate_statistics()
    
    # 打印结果
    analyzer.print_statistics(stats_results)
    
    # 绘制图表
    analyzer.plot_comparison(stats_results)
    
    # 保存结果
    analyzer.save_results(stats_results)
    
    print("\n✅ Case Study Analysis Complete!")
    print("\nGenerated files:")
    print("  - case_study_results/Fig9_Drought_Stress_Comparison.png")
    print("  - case_study_results/drought_analysis_statistics.json")
    print("  - case_study_results/drought_analysis_raw_data.csv")


if __name__ == "__main__":
    main()
