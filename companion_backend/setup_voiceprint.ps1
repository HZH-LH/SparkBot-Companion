$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python -m pip install --target .speaker_deps 'sherpa-onnx==1.13.8' 'numpy==2.5.5'
if ($LASTEXITCODE -ne 0) { throw '声纹依赖安装失败' }
$modelDir = Join-Path $PSScriptRoot '.speaker_assets'
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
$modelPath = Join-Path $modelDir 'wespeaker_zh_cnceleb_resnet34.onnx'
$expected = 'F86CD6C509F331F0E20B07BD48D1B2EB7DE54202643401C4E84695AC861A0E5A'
if (-not (Test-Path -LiteralPath $modelPath)) {
    Invoke-WebRequest -Uri 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_zh_cnceleb_resnet34.onnx' -OutFile $modelPath
}
if ((Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash -ne $expected) {
    throw '声纹模型 SHA-256 校验失败；请检查模型文件'
}
Write-Host '声纹模型与依赖已准备。注册请参考 README。'
