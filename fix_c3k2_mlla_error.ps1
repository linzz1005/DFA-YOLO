# 修复 C3k2_MLLA 未定义错误 - Windows PowerShell版本

echo "🔧 正在应用 C3k2_MLLA 修复补丁..."

# 备份原文件
Copy-Item "ultralytics\nn\tasks.py" "ultralytics\nn\tasks.py.backup"
Write-Host "✅ 已备份原文件到 tasks.py.backup" -ForegroundColor Green

# 读取文件内容并移除包含 C3k2_MLLA 的行
$content = Get-Content "ultralytics\nn\tasks.py" | Where-Object { $_ -notmatch "C3k2_MLLA" }
$content | Set-Content "ultralytics\nn\tasks.py"

Write-Host "✅ 已从 tasks.py 中移除未定义的 C3k2_MLLA 模块" -ForegroundColor Green

# 验证修复
$check = Get-Content "ultralytics\nn\tasks.py" | Select-String "C3k2_MLLA"
if ($null -eq $check) {
    Write-Host "🎉 修复成功！C3k2_MLLA 已从模块列表中移除" -ForegroundColor Green
} else {
    Write-Host "❌ 修复失败，请手动检查" -ForegroundColor Red
    exit 1
}

Write-Host "📝 现在可以正常运行训练了：" -ForegroundColor Yellow
Write-Host "   python train_with_config.py --config distill_config.yaml" -ForegroundColor Cyan










































































