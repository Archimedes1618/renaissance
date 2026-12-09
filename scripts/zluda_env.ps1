# Setzt die Umgebung fuer PyTorch (CUDA 11.8) ueber ZLUDA auf HIP 5.7 (gfx906).
# Aufruf:  . <Repository>\scripts\zluda_env.ps1 ; zl python skript.py
$FT_WURZEL = Split-Path $PSScriptRoot -Parent
$env:HIP_PATH = "$FT_WURZEL\hip57\Program Files 64\AMD\ROCm\5.7\"
$env:HIP_PATH_57 = $env:HIP_PATH
$env:PATH = "$($env:HIP_PATH)bin;$FT_WURZEL\zluda;$FT_WURZEL\venv-zluda\Scripts;$env:PATH"
$env:ROCBLAS_TENSILE_LIBPATH = "$($env:HIP_PATH)bin\rocblas\library"
$env:FT_ZLUDA = '1'
$env:ZLUDA_COMGR_LOG_LEVEL = '1'

function zl {
    & "$FT_WURZEL\zluda\zluda.exe" -- @args
}

$env:DISABLE_ADDMM_CUDA_LT = '1'   # ZLUDA kennt kein cublasLt
$env:FT_QWEN3_TOKENIZER = "$FT_WURZEL\models\qwen3-4b-tokenizer"   # unabhaengig vom HF-Cache des Kontos

