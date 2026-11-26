$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:COMPANION_MODEL_API_KEY = [Environment]::GetEnvironmentVariable('COMPANION_MODEL_API_KEY', 'User')
if (-not $env:COMPANION_MODEL_API_KEY) { throw '请先在用户环境变量中配置 COMPANION_MODEL_API_KEY。' }
$env:COMPANION_MODEL_BASE_URL = 'https://ws-q4kl9mya3d8gq2aj.cn-beijing.maas.aliyuncs.com/compatible-mode/v1'
$env:COMPANION_DEVICE_TOKEN = (Get-Content -LiteralPath '.device-token' -Raw).Trim()
$env:COMPANION_HOST = (Get-Content -LiteralPath '.test-network.json' -Raw | ConvertFrom-Json).host
$env:COMPANION_VOICEPRINT_SHADOW = '1'
$env:COMPANION_TTS_CACHE = '1'
$env:COMPANION_ASR_KEEPALIVE = '1'
$env:COMPANION_STREAM_ASR = '1'
$env:COMPANION_TIMING = '1'
Write-Host "测试后端监听地址：$($env:COMPANION_HOST):8080。保持此窗口运行。"
python -X utf8 server.py
