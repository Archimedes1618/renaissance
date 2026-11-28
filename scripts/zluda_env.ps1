# Setzt die Umgebung fuer PyTorch (CUDA 11.8) ueber ZLUDA auf HIP 5.7 (gfx906).
# Aufruf:  . C:\flux-train\scripts\zluda_env.ps1 ; zl python skript.py
$env:HIP_PATH = 'C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\'
$env:HIP_PATH_57 = $env:HIP_PATH
$env:PATH = "C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\bin;C:\flux-train\zluda;C:\flux-train\venv-zluda\Scripts;$env:PATH"
$env:ROCBLAS_TENSILE_LIBPATH = 'C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\bin\rocblas\library'
$env:FT_ZLUDA = '1'
$env:ZLUDA_COMGR_LOG_LEVEL = '1'

function zl {
    & C:\flux-train\zluda\zluda.exe -- @args
}

$env:DISABLE_ADDMM_CUDA_LT = '1'   # ZLUDA kennt kein cublasLt
$env:FT_QWEN3_TOKENIZER = 'C:\flux-train\models\qwen3-4b-tokenizer'   # unabhaengig vom HF-Cache des Kontos

