# Wan 2.2-TI2V-5B mit CFG auf zwei Karten (api\test_wan.py): Helfer-Prozess (unbedingter Durchlauf) auf -Helfer,
# Hauptprozess (Text-Encoder, bedingter Durchlauf, VAE) auf -Karte. Beide Karten muessen frei sein. Umgebung wie
# scripts\profil_schritt.ps1; Verbindung nur ueber 127.0.0.1 mit einem je Start neu erzeugten Schluessel.
# Beispiel: scripts\wan_zwei_karten.ps1 -Stufen superspeed -Aus api\test_output\wan\zwei
param([int]$Karte = 0, [int]$Helfer = 1, [string]$Praezision = "mixed",
      [string]$Stufen = "alt,hd,quality,speed,superspeed", [string]$Aus = "", [int]$Port = 47611,
      [string]$HelferLog = "")
$wurzel = Split-Path $PSScriptRoot -Parent
$hip = "$wurzel\hip57\Program Files 64\AMD\ROCm\5.7\"
$env:HIP_PATH = $hip; $env:HIP_PATH_57 = $hip
$env:PATH = $hip + "bin;$wurzel\zluda;$wurzel\venv-zluda\Scripts;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = $hip + "bin\rocblas\library"
$env:FT_ZLUDA = "1"; $env:ZLUDA_COMGR_LOG_LEVEL = "1"; $env:DISABLE_ADDMM_CUDA_LT = "1"; $env:FT_FLASH = "1"
$env:PYTHONUNBUFFERED = "1"; $env:HF_HUB_OFFLINE = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:512"
$env:FT_WAN_STUFEN = $Stufen; $env:FT_WAN_PORT = "$Port"
$env:FT_WAN_SCHLUESSEL = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
if ($Aus) { $env:FT_AUS = (Resolve-Path -LiteralPath (New-Item -ItemType Directory -Force $Aus)).Path }
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
if ($Praezision -eq "mixed") { $env:FT_AUTOCAST = "fp16" } else { Remove-Item Env:FT_AUTOCAST -ErrorAction SilentlyContinue }
$skript = Join-Path (Split-Path $PSScriptRoot -Parent) "api\test_wan.py"
if (-not $HelferLog) { $HelferLog = Join-Path $env:TEMP "wan_helfer_$Helfer.log" }
Set-Location "$wurzel\musubi-tuner"

$env:HIP_VISIBLE_DEVICES = "$Helfer"; $env:FT_WAN_ROLLE = "helfer"
$h = Start-Process -FilePath "$wurzel\zluda\zluda.exe" -NoNewWindow -PassThru `
    -ArgumentList @("--", "$wurzel\venv-zluda\Scripts\python.exe", "`"$skript`"") `
    -RedirectStandardOutput $HelferLog -RedirectStandardError "$HelferLog.err"
$env:HIP_VISIBLE_DEVICES = "$Karte"; $env:FT_WAN_ROLLE = ""
try {
    & "$wurzel\zluda\zluda.exe" -- "$wurzel\venv-zluda\Scripts\python.exe" $skript 2>&1 |
        Where-Object { "$_" -notmatch "Compilation is in progress" } | ForEach-Object { "$(Get-Date -Format HH:mm:ss) $_" }
} finally {
    if (-not $h.WaitForExit(60000)) { "Helfer reagiert nicht, wird beendet"; Stop-Process -Id $h.Id -Force }
    Get-Content $HelferLog | ForEach-Object { "Helfer: $_" }
}
