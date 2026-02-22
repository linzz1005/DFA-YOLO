"""
计算气孔面积占比和正负样本比
基于实际数据集统计
"""

import numpy as np
import json

# 从验证实验结果读取数据
with open('validation_results/validation_results.json', 'r') as f:
    data = json.load(f)

# 提取多气孔数据
multi_data = data['raw_data']['multi_stomata']
manual_counts = multi_data['manual_counts']

print("="*60)
print("气孔面积占比和正负样本比计算")
print("="*60)

# 基本参数
image_size = 1024 * 1024  # 图像总像素
avg_stomata_per_image = np.mean(manual_counts)
max_stomata_per_image = np.max(manual_counts)
min_stomata_per_image = np.min(manual_counts)

print(f"\n1. 数据集统计：")
print(f"   - 图像尺寸: 1024×1024 = {image_size:,} 像素")
print(f"   - 平均气孔数/图: {avg_stomata_per_image:.1f}")
print(f"   - 最大气孔数/图: {max_stomata_per_image}")
print(f"   - 最小气孔数/图: {min_stomata_per_image}")

# 估算单个气孔的平均面积（基于OBB）
# 假设气孔平均尺寸约为 40×20 像素（长轴×短轴）
# 这是基于显微镜下玉米气孔的典型尺寸
avg_stomata_major_axis = 40  # 像素
avg_stomata_minor_axis = 20  # 像素
avg_stomata_area = avg_stomata_major_axis * avg_stomata_minor_axis

print(f"\n2. 单个气孔估算：")
print(f"   - 假设平均长轴: {avg_stomata_major_axis} 像素")
print(f"   - 假设平均短轴: {avg_stomata_minor_axis} 像素")
print(f"   - 单个气孔面积: {avg_stomata_area} 像素²")

# 计算气孔总面积占比
total_stomata_area = avg_stomata_per_image * avg_stomata_area
area_ratio = (total_stomata_area / image_size) * 100

print(f"\n3. 面积占比计算：")
print(f"   - 平均气孔总面积: {total_stomata_area:,.0f} 像素²")
print(f"   - 图像总面积: {image_size:,} 像素²")
print(f"   - 气孔面积占比: {area_ratio:.2f}%")

# 计算正负样本比
# 在目标检测中，正样本是anchor与GT的IoU > 阈值的anchor
# 负样本是其余的anchor
# 简化计算：正样本区域 vs 背景区域
positive_area = total_stomata_area
negative_area = image_size - total_stomata_area
pos_neg_ratio = negative_area / positive_area

print(f"\n4. 正负样本比计算：")
print(f"   - 正样本区域（气孔）: {positive_area:,.0f} 像素²")
print(f"   - 负样本区域（背景）: {negative_area:,.0f} 像素²")
print(f"   - 正负样本比: 1:{pos_neg_ratio:.0f}")

# 不同气孔尺寸假设下的敏感性分析
print(f"\n5. 敏感性分析（不同气孔尺寸假设）：")
print(f"   {'气孔尺寸':<15} {'面积占比':<12} {'正负样本比'}")
print(f"   {'-'*45}")

for major, minor in [(30, 15), (35, 18), (40, 20), (45, 22), (50, 25)]:
    area = major * minor
    total_area = avg_stomata_per_image * area
    ratio = (total_area / image_size) * 100
    pos_neg = (image_size - total_area) / total_area
    print(f"   {major}×{minor} 像素{'':<5} {ratio:>5.2f}%{'':<6} 1:{pos_neg:.0f}")