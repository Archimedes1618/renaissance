# Technischer Pipeline-Test: kurzes FLUX.2-klein-base-4B-LoRA-Training auf einer MI60 ueber ZLUDA.
# Testlaeufe hoechstens 30 Schritte (Vorgabe des Nutzers); laengere Laeufe nur mit seiner Freigabe (-Freigabe).
param(
    [ValidateRange(1, 1000)][int]$Steps = 30,
    [switch]$Freigabe,   # erlaubt mehr als 30 Schritte (nur nach ausdruecklicher Freigabe durch den Nutzer)
    [string]$OutputName = 'pipeline_test_lora',
    [switch]$NoFlash,   # ohne gfx906-Flash-Attention (Standard: an, FT_FLASH=2)    [ValidateSet('bf16', 'fp32', 'mixed')][string]$Dtype = 'mixed',   # mixed (Standard seit 24.11.2026) = fp32-Gewichte + fp16-Autocast (mit Grad-Scaler), ~20 % schneller als fp32; fp32 ~1,8x schneller als emuliertes bf16
    [string]$DatasetConfig = (Join-Path (Split-Path $PSScriptRoot -Parent) 'dataset\pipeline_test.toml'),
    [int]$Seed = 42,
    [ValidateRange(0, 1)][int]$Karte = 0,   # 0 = erste MI60 (PCI-Bus 16), 1 = zweite
    # Gradient Checkpointing. auto (Standard seit 05.12.2026, Plan Ansatz 8b): aus, wenn alle Aufloesungen im
    # Dataset-Config <= 512 px, Batch 1 und Dtype mixed/bf16 (gemessen 2,32 statt 3,38 s/Schritt, 27,9 GB, LoRA
    # bitgleich); sonst an (1024 px und fp32 passen ohne nicht in 32 GB).
    [ValidateSet('auto', 'an', 'aus')][string]$Checkpointing = 'auto',
    [string]$OutputDir = (Join-Path (Split-Path $PSScriptRoot -Parent) 'output'),
    # int8-Basis (Plan Ansatz 11, scripts\w8a8_training.py, nur -Dtype mixed): vor = Block-Linears vorwaerts int8,
    # Eingangsgradient fp16; voll = auch der Eingangsgradient int8
    [ValidateSet('aus', 'vor', 'voll')][string]$W8A8 = 'aus'
)
if ($Steps -gt 30 -and -not $Freigabe) { throw 'Mehr als 30 Schritte nur mit -Freigabe (Vorgabe des Nutzers)' }
$speichern = [Math]::Min($Steps, 100)   # Zwischenstaende alle 100 Schritte (bei <= 30 Schritten nur am Ende)
if ($W8A8 -ne 'aus' -and $Dtype -ne 'mixed') { throw '-W8A8 braucht -Dtype mixed' }
if ($W8A8 -eq 'aus') { Remove-Item Env:FT_TRAIN_W8A8 -ErrorAction SilentlyContinue } else { $env:FT_TRAIN_W8A8 = $W8A8 }
$wurzel = Split-Path $PSScriptRoot   # musubi-tuner aus diesem Checkout (auch aus einem Worktree)
$env:PYTHONPATH = "$wurzel\musubi-tuner\src"
if ($Checkpointing -eq 'auto') {
    $toml = Get-Content $DatasetConfig -Raw
    $aufl = @([regex]::Matches($toml, '(?m)^\s*resolution\s*=\s*\[\s*(\d+)\s*,\s*(\d+)') | ForEach-Object { [int]$_.Groups[1].Value; [int]$_.Groups[2].Value })
    $batch = @([regex]::Matches($toml, '(?m)^\s*batch_size\s*=\s*(\d+)') | ForEach-Object { [int]$_.Groups[1].Value })
    $klein = $aufl.Count -gt 0 -and ($aufl | Measure-Object -Maximum).Maximum -le 512 -and
             ($batch.Count -eq 0 -or ($batch | Measure-Object -Maximum).Maximum -le 1) -and $Dtype -ne 'fp32'
    $Checkpointing = if ($klein) { 'aus' } else { 'an' }
}
$gc = @(if ($Checkpointing -eq 'an') { '--gradient_checkpointing' })   # @(...): sonst splattet PowerShell den String zeichenweise
if ($Dtype -eq 'fp32') { $env:FT_TRAIN_DIT_DTYPE = 'float32'; $mp = 'no' }
elseif ($Dtype -eq 'mixed') { $env:FT_TRAIN_DIT_DTYPE = 'float32'; $mp = 'fp16' }
else { Remove-Item Env:FT_TRAIN_DIT_DTYPE -ErrorAction SilentlyContinue; $mp = 'bf16' }
. "$wurzel\scripts\zluda_env.ps1"
$py = "$wurzel\venv-zluda\Scripts\python.exe"
# FLUX.2 klein base 4B files: config.json "model" block or the model catalogue (Hugging Face cache, api\modelle.py)
$m = & $py "$wurzel\api\modelle.py" flux2 | ConvertFrom-Json
if (-not $m) { throw 'FLUX.2 klein base 4B not found - download it in the GUI (Models tab)' }
$env:PYTHONUNBUFFERED = '1'
$env:CUDA_VISIBLE_DEVICES = "$Karte"   # 0 = erste MI60 (PCI-Bus 16; die GT 1030 ist unter ZLUDA ohnehin unsichtbar)
$env:FT_FLASH = if ($NoFlash) { '0' } else { '2' }
"{0:HH:mm:ss} START Training {1} Schritte, Flash={2}, Dtype={3}, Checkpointing={4}, W8A8={5}, Ausgabe {6}, musubi aus {7}" -f (Get-Date), $Steps, $env:FT_FLASH, $Dtype, $Checkpointing, $W8A8, $OutputName, $wurzel
Set-Location "$wurzel\musubi-tuner"
zl $py src\musubi_tuner\flux_2_train_network.py `
    --model_version klein-base-4b `
    --dit $m.dit `
    --vae $m.vae `
    --text_encoder $m.text_encoder `
    --dataset_config $DatasetConfig `
    --sdpa --mixed_precision $mp `
    --timestep_sampling flux2_shift --weighting_scheme none `
    --optimizer_type adamw --learning_rate 1e-4 @gc `
    --max_data_loader_n_workers 0 `
    --network_module networks.lora_flux_2 --network_dim 16 --network_alpha 16 `
    --max_train_steps $Steps --save_every_n_steps $speichern --seed $Seed `
    --output_dir $OutputDir --output_name $OutputName `
    *>&1 | Where-Object { "$_" -notmatch 'Compilation is in progress|zluda_env.ps1|^\s*\+|CategoryInfo|FullyQualified|RemoteException' } | ForEach-Object { "{0:HH:mm:ss} {1}" -f (Get-Date), "$_" }
"{0:HH:mm:ss} ENDE" -f (Get-Date)
