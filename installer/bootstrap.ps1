$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$packageDir = Split-Path -Parent $PSScriptRoot
$bootstrap = Join-Path $PSScriptRoot ".bootstrap"
$uvVersion = "0.13.9"

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
    Write-Error "aeAtmos for Windows needs a 64-bit Intel or AMD processor (x64)."
}
$target = "x86_64-pc-windows-msvc"
$sha = "edd61f7f5728a56cc62455386661860bdfc7bab65872f39b0c25bdcc1d8e1beb"

$uv = Join-Path $bootstrap "bin\uv.exe"
if (-not (Test-Path $uv)) {
    $downloads = Join-Path $bootstrap "downloads"
    New-Item -ItemType Directory -Force -Path $downloads, (Join-Path $bootstrap "bin") | Out-Null
    $archive = Join-Path $downloads "uv-$target.zip"
    Write-Host "Downloading the installer helper..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-$target.zip" -OutFile $archive
    $hasher = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($archive)
    try { $hash = ([BitConverter]::ToString($hasher.ComputeHash($stream)) -replace "-", "").ToLower() } finally { $stream.Dispose() }
    if ($hash -ne $sha) {
        Write-Error "The installer helper download is corrupted. Run the installer again."
    }
    $extracted = Join-Path $downloads "uv"
    if (Test-Path $extracted) { Remove-Item -Recurse -Force $extracted }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $extracted)
    Copy-Item (Get-ChildItem -Recurse -Path $extracted -Filter "uv.exe" | Select-Object -First 1).FullName $uv
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $bootstrap "python"
$env:UV_PYTHON_CACHE_DIR = Join-Path $bootstrap "downloads\python"
$env:UV_CACHE_DIR = Join-Path $bootstrap "downloads\packages"
Write-Host "Preparing the installer..."
& $uv --no-config python install 3.11 --no-bin | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Error "Python 3.11 could not be installed." }
$python = (& $uv --no-config python find 3.11 --managed-python --no-project).Trim()
& $python -I (Join-Path $packageDir "installer\install_aeatmos.py") --uv $uv --python-cache $env:UV_PYTHON_CACHE_DIR @args
exit $LASTEXITCODE
