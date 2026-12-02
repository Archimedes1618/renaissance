# bf16-Nachbau des Pavillon-Originals output\samples\20261123-171512-486_1234__000.png (02.12.2026):
# musubi flux_2_generate_image.py wie scripts\gen_timed.ps1 -Dtype bf16 -Steps 50, aber Karte waehlbar und Ausgabe nach
# api\test_output\bf16\<Name>.png. -Flash = gfx906-Flash-Attention statt PyTorch-math (zweite bf16-Umsetzung).
param([int]$Karte = 0, [switch]$Flash, [int]$Steps = 50, [string]$Name = "pavillon_bf16", [string]$Dtype = "bf16")
. C:\flux-train\scripts\zluda_env.ps1
$env:FT_DIT_DTYPE = $Dtype; Remove-Item Env:FT_AUTOCAST -ErrorAction SilentlyContinue
$env:FT_FLASH = if ($Flash) { '1' } else { '0' }
$env:PYTHONUNBUFFERED = '1'; $env:HF_HUB_OFFLINE = '1'; $env:HIP_VISIBLE_DEVICES = "$Karte"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$aus = "C:\flux-train\api\test_output\bf16\tmp_$Name"
New-Item -ItemType Directory -Force $aus | Out-Null
Set-Location C:\flux-train\musubi-tuner
$t0 = Get-Date
zl C:\flux-train\venv-zluda\Scripts\python.exe src\musubi_tuner\flux_2_generate_image.py `
    --model_version klein-base-4b --dit C:\flux-train\models\flux-2-klein-base-4b.safetensors `
    --vae C:\flux-train\models\flux2-ae-bfl.safetensors `
    --text_encoder C:\vegaflux-studio2\models\black-forest-labs_FLUX.2-klein-4B\text_encoder\model-00001-of-00002.safetensors `
    --prompt "a minimalist concrete and glass pavilion on a still lake at blue hour, warm interior light, reflection in the water, pine forest" `
    --image_size 1024 1024 --infer_steps $Steps --seed 1234 --save_path $aus --output_type images 2>&1 |
    Where-Object { "$_" -notmatch 'Compilation is in progress|^\s*\+|CategoryInfo|FullyQualified|RemoteException|httpx' } |
    ForEach-Object { "{0:HH:mm:ss} {1}" -f (Get-Date), "$_" }
$png = Get-ChildItem $aus -Filter *.png | Select-Object -First 1
if ($png) { Move-Item $png.FullName "C:\flux-train\api\test_output\bf16\$Name.png" -Force }
"{0:HH:mm:ss} ENDE {1}, Gesamtdauer {2:N1} s" -f (Get-Date), $Name, ((Get-Date) - $t0).TotalSeconds
