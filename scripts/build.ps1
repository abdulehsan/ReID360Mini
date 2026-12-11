$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
$oldCache = $env:PYINSTALLER_CONFIG_DIR
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
$oldPlotCache = $env:MPLCONFIGDIR
try {
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $root '.tools/pyinstaller-cache'
    $env:TEMP = Join-Path $root '.tools/temp'
    $env:TMP = $env:TEMP
    $env:MPLCONFIGDIR = Join-Path $root '.tools/matplotlib'
    New-Item -ItemType Directory -Force $env:TEMP | Out-Null
    $python = Join-Path $root '.venv/Scripts/python.exe'
    $options = @('--clean','--noconfirm','--onedir','--name','FaceDoorAPI','--paths','.',
        '--workpath','build/windows','--specpath','build/windows','--collect-submodules','uvicorn',
        '--collect-all','insightface','--collect-binaries','onnxruntime',
        '--exclude-module','gradio','--exclude-module','torch','--exclude-module','tensorflow')
    & $python -m PyInstaller @options scripts/api_entry.py
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed' }
} finally {
    $env:PYINSTALLER_CONFIG_DIR = $oldCache
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    $env:MPLCONFIGDIR = $oldPlotCache
    Pop-Location
}
