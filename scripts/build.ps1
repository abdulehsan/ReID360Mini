param([switch]$ApiOnly)

$ErrorActionPreference = "Stop"
$previousCache = $env:PYINSTALLER_CONFIG_DIR
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    $dependencies = @("--group", "build", "--extra", "vision", "--extra", "hardware")
    $options = @("--clean", "--noconfirm", "--onedir", "--name", "ReID-Gate", "--workpath", "build/windows",
                 "--specpath", "build/windows", "--collect-submodules", "uvicorn")
    if ($ApiOnly) {
        $options += @("--exclude-module", "gradio", "--exclude-module", "matplotlib")
    } else {
        $dependencies += @("--extra", "dashboard")
        $options += @("--collect-all", "gradio", "--collect-all", "gradio_client",
                      "--collect-data", "safehttpx", "--collect-data", "groovy")
    }
    $options += @("--collect-binaries", "onnxruntime", "--collect-all", "faiss",
                  "--exclude-module", "onnx", "--exclude-module", "torch",
                  "--exclude-module", "torchvision", "--exclude-module", "tensorflow",
                  "--exclude-module", "PySide6", "--exclude-module", "PyQt6")
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $projectRoot 'build/pyinstaller-cache'
    & uv run --locked @dependencies python -m PyInstaller @options --paths src src/reid_gate/server.py
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }
}
finally {
    $env:PYINSTALLER_CONFIG_DIR = $previousCache
    Pop-Location
}
