$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$localTools = Join-Path $PWD '.tools'
$localTemp = Join-Path $localTools 'temp'
New-Item -ItemType Directory -Force -Path $localTemp | Out-Null
$env:UV_CACHE_DIR = Join-Path $localTools 'cache'
$env:TEMP = $localTemp
$env:TMP = $localTemp
$uv = Join-Path $localTools 'uv.exe'
if (-not (Test-Path -LiteralPath $uv)) { $uv = 'uv' }
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) { throw 'Run uv sync first.' }
& $uv pip install --python .venv/Scripts/python.exe --target .tools/gpu 'onnxruntime-gpu[cuda,cudnn]==1.22.0'
if ($LASTEXITCODE -ne 0) { throw 'CUDA package installation failed.' }
