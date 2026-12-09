# Erzeugt ein Bild mit FLUX.2-klein-base-4B auf einer MI60 und stempelt jede Ausgabezeile mit der Uhrzeit.
param(
    [int]$Size = 1024,
    [int]$Steps = 20,   # Testvorgabe des Nutzers: 20 Schritte
    [int]$Seed = 1234,
    [string]$Prompt = "a minimalist concrete and glass pavilion on a still lake at blue hour, warm interior light, reflection in the water, pine forest",
    [string]$Lora = "",
    [ValidateSet('bf16', 'fp16', 'fp32', 'mixed')][string]$Dtype = 'mixed',   # mixed (Standard seit 24.11.2026) = fp32-Gewichte/Residual + fp16-Matmuls, ~18 % schneller als fp32; fp16 ergibt schwarze Bilder
    [switch]$NoFlash   # ohne gfx906-Flash-Attention (Standard-Attention von PyTorch)
)
if ($Dtype -eq 'mixed') { $env:FT_DIT_DTYPE = 'fp32'; $env:FT_AUTOCAST = 'fp16' }
else { $env:FT_DIT_DTYPE = $Dtype; Remove-Item Env:FT_AUTOCAST -ErrorAction SilentlyContinue }
$env:FT_FLASH = if ($NoFlash) { '0' } else { '1' }   # gfx906-Flash-Attention (Standard an)
$wurzel = Split-Path $PSScriptRoot -Parent
. "$wurzel\scripts\zluda_env.ps1"
$py = "$wurzel\venv-zluda\Scripts\python.exe"
# FLUX.2 klein base 4B files: config.json "model" block or the model catalogue (Hugging Face cache, api\modelle.py)
$m = & $py "$wurzel\api\modelle.py" flux2 | ConvertFrom-Json
if (-not $m) { throw 'FLUX.2 klein base 4B not found - download it in the GUI (Models tab)' }
$env:PYTHONUNBUFFERED = '1'
$env:CUDA_VISIBLE_DEVICES = '0'
Set-Location "$wurzel\musubi-tuner"
$genArgs = @(
    'src\musubi_tuner\flux_2_generate_image.py',
    '--model_version', 'klein-base-4b',
    '--dit', $m.dit,
    '--vae', $m.vae,
    '--text_encoder', $m.text_encoder,
    '--prompt', $Prompt,
    '--image_size', $Size, $Size,
    '--infer_steps', $Steps,
    '--seed', $Seed,
    '--save_path', "$wurzel\output\samples",
    '--output_type', 'images'
)
if ($Lora) { $genArgs += @('--lora_weight', $Lora, '--lora_multiplier', '1.0') }
$t0 = Get-Date
"{0:HH:mm:ss} START {1}px, {2} Schritte, {3}, Flash={4}" -f $t0, $Size, $Steps, $Dtype, $env:FT_FLASH
zl $py @genArgs 2>&1 |
    Where-Object { "$_" -notmatch 'Compilation is in progress|zluda_env.ps1|^\s*\+|CategoryInfo|FullyQualified|RemoteException|httpx' } |
    ForEach-Object { "{0:HH:mm:ss} {1}" -f (Get-Date), "$_" }
"{0:HH:mm:ss} ENDE, Gesamtdauer {1:N1} s" -f (Get-Date), ((Get-Date) - $t0).TotalSeconds
