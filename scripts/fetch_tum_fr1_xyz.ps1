# =============================================================================
# 下载 TUM RGB-D freiburg1_xyz（公开真机序列）并转成本仓库 dataset 格式
#
# 用法（在仓库根目录）：
#   powershell -ExecutionPolicy Bypass -File scripts/fetch_tum_fr1_xyz.ps1
#
# 可选参数：
#   -PythonExe  默认优先 C:\Users\lee\Downloads\pyvtk\python.exe，否则 PATH 里的 python
#   -MaxFrames  转换最多帧数（默认 200；0=全部）
# =============================================================================
param(
  [string]$PythonExe = "",
  [int]$MaxFrames = 200
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Resolve-Python {
  param([string]$Hint)
  if ($Hint -and (Test-Path $Hint)) { return (Resolve-Path $Hint).Path }
  $candidates = @(
    "C:\Users\lee\Downloads\pyvtk\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
  )
  foreach ($c in $candidates) {
    if (Test-Path $c) { return $c }
  }
  $cmd = Get-Command python -ErrorAction SilentlyContinue
  if ($cmd -and $cmd.Source -notmatch "WindowsApps") { return $cmd.Source }
  throw "未找到可用 Python。请安装或传入 -PythonExe，例如：-PythonExe C:\Users\lee\Downloads\pyvtk\python.exe"
}

$py = Resolve-Python -Hint $PythonExe
Write-Host "[fetch] python = $py"
& $py --version

$rawDir = Join-Path $Root "data\tum_raw"
$tgz = Join-Path $rawDir "rgbd_dataset_freiburg1_xyz.tgz"
$extractDir = Join-Path $rawDir "rgbd_dataset_freiburg1_xyz"
$outDir = Join-Path $Root "data\tum\fr1_xyz"
$url = "https://vision.in.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"

New-Item -ItemType Directory -Force -Path $rawDir | Out-Null

if (-not (Test-Path $tgz) -or ((Get-Item $tgz).Length -lt 1MB)) {
  Write-Host "[fetch] downloading $url"
  Write-Host "[fetch] -> $tgz  (~427MB，需几分钟)"
  curl.exe -L --fail --retry 3 -o $tgz $url
  if ($LASTEXITCODE -ne 0) { throw "curl 下载失败 exit=$LASTEXITCODE" }
} else {
  Write-Host "[fetch] already have $tgz ($([math]::Round((Get-Item $tgz).Length/1MB,1)) MB)"
}

if (-not (Test-Path (Join-Path $extractDir "rgb.txt"))) {
  Write-Host "[fetch] extracting..."
  if (Test-Path $extractDir) { Remove-Item -Recurse -Force $extractDir }
  # tar 在 Win10+ 可用；.tgz = gzip + ustar
  tar -xzf $tgz -C $rawDir
  if (-not (Test-Path (Join-Path $extractDir "rgb.txt"))) {
    throw "解压后未找到 $extractDir\rgb.txt"
  }
} else {
  Write-Host "[fetch] already extracted: $extractDir"
}

$convert = Join-Path $Root "scripts\convert_tum_to_dataset.py"
$args = @(
  $convert,
  "--tum-root", $extractDir,
  "--out", $outDir,
  "--preset", "freiburg1"
)
if ($MaxFrames -gt 0) {
  $args += @("--max-frames", "$MaxFrames")
}

Write-Host "[fetch] converting -> $outDir"
& $py @args
if ($LASTEXITCODE -ne 0) { throw "转换失败 exit=$LASTEXITCODE" }

Write-Host ""
Write-Host "[done] dataset ready: $outDir"
Write-Host "  运行（尽快扫完）："
Write-Host "    tsdf_scan_app configs/tum_dataset.json"
Write-Host "  或固定帧率模拟相机："
Write-Host "    改 configs/structured_light_playback.json 的 dataset_dir 为 data/tum/fr1_xyz"
Write-Host "    再 tsdf_scan_app configs/structured_light_playback.json"
