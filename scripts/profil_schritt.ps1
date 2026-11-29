# Startet scripts\profil_schritt.py auf einer Karte mit derselben Umgebung wie ein API-Worker (siehe api\server.py,
# _worker_env). Die Karte muss frei sein (Server in der GUI auf die andere Karte stellen).
param([int]$Karte = 1, [string]$Praezision = "mixed", [string]$Skript = "profil_schritt.py")
$hip = "C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\"
$env:HIP_PATH = $hip; $env:HIP_PATH_57 = $hip
$env:PATH = $hip + "bin;C:\flux-train\zluda;C:\flux-train\venv-zluda\Scripts;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = $hip + "bin\rocblas\library"
$env:FT_ZLUDA = "1"; $env:ZLUDA_COMGR_LOG_LEVEL = "1"; $env:DISABLE_ADDMM_CUDA_LT = "1"; $env:FT_FLASH = "1"
$env:PYTHONUNBUFFERED = "1"; $env:HF_HUB_OFFLINE = "1"; $env:HIP_VISIBLE_DEVICES = "$Karte"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:512"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
if ($Praezision -eq "mixed") { $env:FT_AUTOCAST = "fp16" } else { Remove-Item Env:FT_AUTOCAST -ErrorAction SilentlyContinue }
Set-Location C:\flux-train\musubi-tuner
& C:\flux-train\zluda\zluda.exe -- C:\flux-train\venv-zluda\Scripts\python.exe (Join-Path C:\flux-train\scripts $Skript)
