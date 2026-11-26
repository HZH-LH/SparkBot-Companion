param([Parameter(Mandatory = $true)][ValidatePattern('^COM[0-9]+$')][string]$Port, [switch]$Monitor)
$ErrorActionPreference = 'Stop'
$env:IDF_TOOLS_PATH = 'D:\Espressif\tools'
$env:IDF_GITHUB_ASSETS = 'dl.espressif.com/github_assets'
$env:PATH = 'D:\Espressif\python311;D:\Espressif\python311\Scripts;D:\Espressif\python311\Library\bin;' + $env:PATH
. 'D:\Espressif\esp-idf-v5.2.3\export.ps1'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..\esp_sparkbot\example\factory_demo_v1')
idf.py -B build_optimized -D SDKCONFIG=sdkconfig.optimized build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& 'D:\Espressif\tools\python_env\idf5.2_py3.11_env\Scripts\python.exe' -m esptool --chip esp32s3 -p $Port -b 460800 --before default_reset --after hard_reset write_flash --flash_mode dio --flash_size 16MB --flash_freq 80m 0x20000 build_optimized\factory_demo_v1.bin
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($Monitor) {
    idf.py -B build_optimized -D SDKCONFIG=sdkconfig.optimized -p $Port monitor
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
