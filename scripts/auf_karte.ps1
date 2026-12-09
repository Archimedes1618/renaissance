# Startet ein Python-Skript aus scripts\ (oder einen relativen Pfad dazu) auf einer Karte mit derselben Umgebung wie
# scripts\profil_schritt.ps1 (ZLUDA, HIP 5.7). Die Karte muss frei sein. -Teile geht als Argumente an das Skript.
# Beispiel: scripts\auf_karte.ps1 -Karte 1 -Skript longcat_pruefen.py -Teile attn,vae
param([int]$Karte = 1, [string[]]$Teile = @(), [Parameter(Mandatory = $true)][string]$Skript)
$wurzel = Split-Path $PSScriptRoot -Parent
$hip = "$wurzel\hip57\Program Files 64\AMD\ROCm\5.7\"
$env:HIP_PATH = $hip; $env:HIP_PATH_57 = $hip
$env:PATH = $hip + "bin;$wurzel\zluda;$wurzel\venv-zluda\Scripts;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = $hip + "bin\rocblas\library"
$env:FT_ZLUDA = "1"; $env:ZLUDA_COMGR_LOG_LEVEL = "1"; $env:DISABLE_ADDMM_CUDA_LT = "1"
$env:PYTHONUNBUFFERED = "1"; $env:HF_HUB_OFFLINE = "1"; $env:HIP_VISIBLE_DEVICES = "$Karte"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:512"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$skript = Join-Path $PSScriptRoot $Skript
& "$wurzel\zluda\zluda.exe" -- "$wurzel\venv-zluda\Scripts\python.exe" $skript @Teile
