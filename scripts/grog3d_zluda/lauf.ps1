# Startet scripts\grog3d_zluda\lauf.py (Grog3D-Geometrie) auf einer Karte: Umgebung wie scripts\auf_karte.ps1
# (ZLUDA, HIP 5.7), aber mit dem Grog3D-venv (D:\models\grog3d\venv, sieht venv-zluda mit, dazu trimesh/scipy).
# Beispiel: scripts\grog3d_zluda\lauf.ps1 -Karte 0 -Aus D:\models\grog3d\aus\room
param([int]$Karte = 0, [string[]]$Bilder = @(), [string]$Aus = "D:\models\grog3d\aus\room", [string]$Dtype = "float16",
      [string]$Venv = "D:\models\grog3d\venv", [switch]$Profil, [switch]$Textur, [switch]$NurTextur)
$wurzel = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$hip = "$wurzel\hip57\Program Files 64\AMD\ROCm\5.7\"
$env:HIP_PATH = $hip; $env:HIP_PATH_57 = $hip
$env:PATH = $hip + "bin;$wurzel\zluda;$wurzel\venv-zluda\Scripts;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = $hip + "bin\rocblas\library"
$env:FT_ZLUDA = "1"; $env:ZLUDA_COMGR_LOG_LEVEL = "1"; $env:DISABLE_ADDMM_CUDA_LT = "1"
$env:PYTHONUNBUFFERED = "1"; $env:HF_HUB_OFFLINE = "1"; $env:HIP_VISIBLE_DEVICES = "$Karte"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:512"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$skript = if ($env:FT_GROG_SKRIPT) { $env:FT_GROG_SKRIPT } else { "lauf.py" }
$argsPy = @("$PSScriptRoot\$skript", "--aus", $Aus, "--dtype", $Dtype)
if ($Bilder.Count -gt 0) { $argsPy += "--bilder"; $argsPy += $Bilder }
if ($Profil) { $argsPy += "--profil" }
if ($Textur) { $argsPy += "--textur" }
if ($NurTextur) { $argsPy += "--nur-textur" }
& "$wurzel\zluda\zluda.exe" -- "$Venv\Scripts\python.exe" @argsPy
