#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
云端服务器FPS测试脚本
专为云端环境设计，支持GPU/CPU自动检测，批量测试等
"""

import os
import sys
import time
import psutil
import platform
import numpy as np
from pathlib import Path
import json
import argparse
from datetime import datetime

try:
    import torch
    import torch.cuda
    from ultralytics import YOLO
    from ultralytics.utils.benchmarks import benchmark
    HAS_TORCH = True
except ImportError as e:
    print(f" 导入错误: {e}")
    print("请确保已安装 ultralytics 和 torch")
    sys.exit(1)

class CloudFPSTester:
    """云端FPS测试器"""
    
    def __init__(self, model_path, output_dir="fps_results"):
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 系统信息
        self.system_info = self.get_system_info()
        self.device_info = self.get_device_info()
        
        # 测试结果
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "system_info": self.system_info,
            "device_info": self.device_info,
            "model_path": str(model_path),
            "tests": {}
        }
    
    def get_system_info(self):
        """获取系统信息"""
        try:
            return {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "architecture": platform.architecture(),
                "cpu_count": psutil.cpu_count(),
                "memory_total": f"{psutil.virtual_memory().total / (1024**3):.1f} GB",
                "python_version": sys.version,
            }
        except Exception as e:
            return {"error": str(e)}
    
    def get_device_info(self):
        """获取设备信息"""
        device_info = {"cpu": True}
        
        if torch.cuda.is_available():
            device_info["cuda"] = True
            device_info["gpu_count"] = torch.cuda.device_count()
            device_info["gpu_names"] = []
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                device_info["gpu_names"].append(gpu_name)
                device_info[f"gpu_{i}_memory"] = f"{torch.cuda.get_device_properties(i).total_memory / (1024**3):.1f} GB"
        else:
            device_info["cuda"] = False
            device_info["gpu_count"] = 0
        
        return device_info
    
    def print_system_info(self):
        """打印系统信息"""
        print("  云端服务器信息")
        print("=" * 60)
        print(f"系统: {self.system_info.get('platform', 'Unknown')}")
        print(f"处理器: {self.system_info.get('processor', 'Unknown')}")
        print(f"CPU核数: {self.system_info.get('cpu_count', 'Unknown')}")
        print(f"内存: {self.system_info.get('memory_total', 'Unknown')}")
        
        if self.device_info["cuda"]:
            print(f"GPU:  可用 ({self.device_info['gpu_count']} 个)")
            for i, name in enumerate(self.device_info["gpu_names"]):
                memory = self.device_info.get(f"gpu_{i}_memory", "Unknown")
                print(f"  GPU {i}: {name} ({memory})")
        else:
            print("GPU:  不可用")
        print("=" * 60)
    
    def load_model(self):
        """加载模型"""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
    
        print(f" 加载模型: {self.model_path}")
        model = YOLO(self.model_path)
        print(f" 模型加载成功 (任务: {model.task})")
        return model
    
    def warmup_model(self, model, device="cpu", warmup_runs=5):
        """预热模型"""
        print(f" 预热模型 (设备: {device}, 运行: {warmup_runs} 次)...")
        
        model = model.to(device)
        test_image = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)
        
        for i in range(warmup_runs):
            with torch.no_grad():
                _ = model(test_image, verbose=False)
            print(f"   预热进度: {i+1}/{warmup_runs}")
        
        print(" 模型预热完成")
        return model
    
    def test_basic_fps(self, model, device="cpu", test_runs=20, img_size=1024):
        """基础FPS测试"""
        print(f"\n 基础FPS测试 (设备: {device}, 图像: {img_size}x{img_size})")
        print("-" * 50)
        
        model = model.to(device)
        
        inference_times = []
        total_times = []
        preprocess_times = []
        postprocess_times = []
        
        for i in range(test_runs):
            # 创建随机测试图像
            test_image = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
            
            # 推理
            start_time = time.time()
            with torch.no_grad():
                results = model(test_image, verbose=False)
            end_time = time.time()
            
            # 获取详细时间
            speed = results[0].speed
            inference_times.append(speed['inference'])
            preprocess_times.append(speed['preprocess'])
            postprocess_times.append(speed['postprocess'])
            total_times.append(sum(speed.values()))
            
            if (i + 1) % 5 == 0:
                print(f"   进度: {i+1}/{test_runs}")
        
        # 计算统计信息
        stats = {
            "device": device,
            "image_size": img_size,
            "test_runs": test_runs,
            "preprocess_time": {
                "mean": np.mean(preprocess_times),
                "std": np.std(preprocess_times),
                "min": np.min(preprocess_times),
                "max": np.max(preprocess_times)
            },
            "inference_time": {
                "mean": np.mean(inference_times),
                "std": np.std(inference_times),
                "min": np.min(inference_times),
                "max": np.max(inference_times)
            },
            "postprocess_time": {
                "mean": np.mean(postprocess_times),
                "std": np.std(postprocess_times),
                "min": np.min(postprocess_times),
                "max": np.max(postprocess_times)
            },
            "total_time": {
                "mean": np.mean(total_times),
                "std": np.std(total_times),
                "min": np.min(total_times),
                "max": np.max(total_times)
            }
        }
        
        # 计算FPS
        stats["fps"] = {
            "inference_only": 1000 / stats["inference_time"]["mean"],
            "total": 1000 / stats["total_time"]["mean"]
        }
        
        # 打印结果
        print(f" 测试结果:")
        print(f"   预处理: {stats['preprocess_time']['mean']:.2f} ± {stats['preprocess_time']['std']:.2f} ms")
        print(f"   推理时间: {stats['inference_time']['mean']:.2f} ± {stats['inference_time']['std']:.2f} ms")
        print(f"   后处理: {stats['postprocess_time']['mean']:.2f} ± {stats['postprocess_time']['std']:.2f} ms")
        print(f"   总时间: {stats['total_time']['mean']:.2f} ± {stats['total_time']['std']:.2f} ms")
        print(f"   推理FPS: {stats['fps']['inference_only']:.1f}")
        print(f"   总体FPS: {stats['fps']['total']:.1f}")
        
        return stats
    
    def test_batch_inference(self, model, device="cpu", batch_sizes=[1, 2, 4, 8], img_size=1024):
        """批量推理测试"""
        print(f"\n 批量推理测试 (设备: {device})")
        print("-" * 50)
        
        model = model.to(device)
        batch_results = {}
        
        print(f"{'批量大小':<8} {'总时间(ms)':<12} {'单张时间(ms)':<14} {'FPS':<8}")
        print("-" * 50)
        
        for batch_size in batch_sizes:
            try:
                # 创建批量图像
                batch_images = []
                for _ in range(batch_size):
                    img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
                    batch_images.append(img)
                
                # 多次测试取平均
                times = []
                for _ in range(5):  # 5次测试
                    start_time = time.time()
                    with torch.no_grad():
                        results = model(batch_images, verbose=False)
                    end_time = time.time()
                    times.append((end_time - start_time) * 1000)  # 转换为毫秒
                
                avg_time = np.mean(times)
                time_per_image = avg_time / batch_size
                fps = 1000 / time_per_image
                
                batch_results[batch_size] = {
                    "total_time": avg_time,
                    "time_per_image": time_per_image,
                    "fps": fps
                }
                
                print(f"{batch_size:<8} {avg_time:<12.2f} {time_per_image:<14.2f} {fps:<8.1f}")
                
            except Exception as e:
                print(f"{batch_size:<8} 失败: {str(e)[:30]}...")
                batch_results[batch_size] = {"error": str(e)}
        
        return batch_results
    
    def test_different_sizes(self, model, device="cpu", sizes=[640, 800, 1024, 1280]):
        """不同图像尺寸测试"""
        print(f"\n 不同图像尺寸测试 (设备: {device})")
        print("-" * 50)
        
        model = model.to(device)
        size_results = {}
        
        print(f"{'尺寸':<8} {'推理时间(ms)':<14} {'总时间(ms)':<12} {'FPS':<8} {'内存使用':<10}")
        print("-" * 70)
        
        for size in sizes:
            try:
                # 监控内存使用
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    memory_before = torch.cuda.memory_allocated() / (1024**2)  # MB
                
                # 测试
                times = []
                total_times = []
                
                for _ in range(10):
                    test_img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
                    
                    with torch.no_grad():
                        results = model(test_img, verbose=False)
                    
                    speed = results[0].speed
                    times.append(speed['inference'])
                    total_times.append(sum(speed.values()))
                
                avg_inference = np.mean(times)
                avg_total = np.mean(total_times)
                fps = 1000 / avg_total
                
                # 内存使用
                memory_info = "N/A"
                if device == "cuda" and torch.cuda.is_available():
                    memory_after = torch.cuda.memory_allocated() / (1024**2)  # MB
                    memory_used = memory_after - memory_before
                    memory_info = f"{memory_used:.0f}MB"
                
                size_results[size] = {
                    "inference_time": avg_inference,
                    "total_time": avg_total,
                    "fps": fps,
                    "memory_usage": memory_info
                }
                
                print(f"{size:<8} {avg_inference:<14.2f} {avg_total:<12.2f} {fps:<8.1f} {memory_info:<10}")
                
            except Exception as e:
                print(f"{size:<8} 失败: {str(e)[:40]}...")
                size_results[size] = {"error": str(e)}
        
        return size_results
    
    def run_comprehensive_test(self):
        """运行综合测试"""
        print(" 开始云端综合FPS测试")
        print("=" * 60)
        
        # 打印系统信息
        self.print_system_info()
        
        try:
            # 加载模型
            model = self.load_model()
            
            # 确定可用设备
            devices = ["cpu"]
            if self.device_info["cuda"]:
                devices.append("cuda")
            
            # 对每个设备进行测试
            for device in devices:
                print(f"\n 测试设备: {device.upper()}")
                print("=" * 60)
                
                # 预热模型
                warmed_model = self.warmup_model(model, device)
                
                # 基础FPS测试
                basic_stats = self.test_basic_fps(warmed_model, device)
                self.results["tests"][f"basic_{device}"] = basic_stats
                
                # 批量推理测试（仅在GPU上或CPU性能足够时）
                if device == "cuda" or self.system_info.get("cpu_count", 1) >= 4:
                    batch_stats = self.test_batch_inference(warmed_model, device)
                    self.results["tests"][f"batch_{device}"] = batch_stats
                
                # 不同尺寸测试
                size_stats = self.test_different_sizes(warmed_model, device)
                self.results["tests"][f"sizes_{device}"] = size_stats
            
            # 保存结果
            self.save_results()
            
            # 生成报告
            self.generate_report()
            
        except Exception as e:
            print(f" 测试过程中出现错误: {e}")
            self.results["error"] = str(e)
            self.save_results()
    
    def save_results(self):
        """保存测试结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = self.output_dir / f"fps_test_results_{timestamp}.json"
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        print(f"\n 测试结果已保存到: {result_file}")
    
    def generate_report(self):
        """生成测试报告"""
        print(f"\n 云端FPS测试报告")
        print("=" * 60)
        
        # 找出最佳配置
        best_fps = 0
        best_config = ""
        
        for test_name, test_data in self.results["tests"].items():
            if "basic_" in test_name and isinstance(test_data, dict) and "fps" in test_data:
                fps = test_data["fps"]["total"]
                if fps > best_fps:
                    best_fps = fps
                    best_config = test_name
        
        print(f" 最佳性能配置: {best_config}")
        print(f"   最高FPS: {best_fps:.1f}")
        
        # 推荐配置
        print(f"\n 云端部署推荐:")
        if self.device_info["cuda"]:
            print(f"   - 设备: GPU (CUDA) - 显著提升性能")
            print(f"   - 图像尺寸: 640x640 (平衡精度和速度)")
            print(f"   - 批量处理: 建议批量大小 4-8")
        else:
            print(f"   - 设备: CPU - 考虑增加CPU核数")
            print(f"   - 图像尺寸: 320x320 或 480x480 (提升速度)")
            print(f"   - 并发处理: 利用多核CPU并行")
        
        print(f"\n🔧 优化建议:")
        print(f"   - 使用半精度推理 (half=True) 可提升GPU速度")
        print(f"   - 考虑模型量化或蒸馏以减少计算量")
        print(f"   - 使用TensorRT或ONNX Runtime加速推理")
        print(f"   - 批量处理可提高GPU利用率")

def main():
    parser = argparse.ArgumentParser(description="云端FPS测试脚本 - 1024x1024图像测试")
    parser.add_argument("--model", type=str, 
                       default=r"D:\ultralytics-main2\runs\obb\yolov8n_obb_gpu\weights\best.pt",
                       help="模型文件路径")
    parser.add_argument("--output", type=str, default="fps_results_1024",
                       help="结果输出目录")
    
    args = parser.parse_args()
    
    print(f" 测试配置: 1024x1024 图像尺寸")
    print(f" 模型路径: {args.model}")
    print(f" 输出目录: {args.output}")
    print("=" * 60)
    
    # 创建测试器并运行
    tester = CloudFPSTester(args.model, args.output)
    tester.run_comprehensive_test()

if __name__ == "__main__":
    main()
