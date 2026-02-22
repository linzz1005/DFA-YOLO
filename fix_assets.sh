#!/bin/bash
# 修复Linux云服务器上缺失的assets文件

# 创建assets目录
mkdir -p /root/ultralytics-main2/ultralytics/assets/

# 下载缺失的图片文件
cd /root/ultralytics-main2/ultralytics/assets/

echo "正在下载 bus.jpg..."
wget -O bus.jpg https://ultralytics.com/images/bus.jpg

echo "正在下载 zidane.jpg..."
wget -O zidane.jpg https://ultralytics.com/images/zidane.jpg

# 验证文件是否存在
echo "验证文件:"
ls -la /root/ultralytics-main2/ultralytics/assets/

echo "✅ Assets文件修复完成！"












































































































