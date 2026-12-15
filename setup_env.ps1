$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = $PSScriptRoot
$runtime = Join-Path $root ".runtime"
New-Item -ItemType Directory -Force -Path $runtime | Out-Null

$uvExe = Join-Path $runtime "uv.exe"
if (-not (Test-Path $uvExe)) {
    $zipPath = Join-Path $runtime "uv.zip"
    Write-Host "Baixando gerenciador Python (uv)..."
    Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zipPath -UseBasicParsing
    Expand-Archive -Path $zipPath -DestinationPath $runtime -Force
    Remove-Item $zipPath -Force
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $runtime "python"
$env:UV_CACHE_DIR = Join-Path $runtime "cache"
$env:UV_LINK_MODE = "copy"

$venvDir = Join-Path $root ".venv"
if (-not (Test-Path (Join-Path $venvDir "Scripts\python.exe"))) {
    Write-Host "Instalando Python 3.12 isolado e criando .venv..."
    & $uvExe venv $venvDir --python 3.12
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Instalando dependencias do requirements.txt..."
& $uvExe pip install --python (Join-Path $venvDir "Scripts\python.exe") -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Ambiente configurado com sucesso!"
& (Join-Path $venvDir "Scripts\python.exe") --version
