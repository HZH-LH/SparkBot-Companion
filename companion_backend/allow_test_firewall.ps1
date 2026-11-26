$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$hostAddress = (Get-Content -LiteralPath '.test-network.json' -Raw | ConvertFrom-Json).host
$adapter = Get-NetIPAddress -AddressFamily IPv4 -IPAddress $hostAddress | Select-Object -First 1 -ExpandProperty InterfaceAlias
$pythonPath = (Get-Command python -CommandType Application | Select-Object -First 1).Source
if (-not $adapter -or -not $pythonPath) { throw '无法找到测试网卡或 Python。' }
New-NetFirewallRule -DisplayName 'SparkBot 局域网测试 8080' -Direction Inbound -Action Allow -Profile Public -Protocol TCP -LocalPort 8080 -LocalAddress $hostAddress -RemoteAddress LocalSubnet -InterfaceAlias $adapter -Program $pythonPath | Out-Null
Write-Host '已为当前热点网卡上的 Python 8080 端口创建局域网入站规则。'
