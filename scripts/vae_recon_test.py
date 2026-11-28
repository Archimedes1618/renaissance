import sys, torch, numpy as np
from PIL import Image
sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_utils
torch.backends.cudnn.enabled = (sys.argv[1] == "miopen")
ae = flux2_utils.load_ae(r"C:\flux-train\models\flux2-ae-bfl.safetensors", dtype=torch.float32, device="cuda", disable_mmap=True).eval()
img = Image.open(r"C:\flux-train\dataset\pipeline_test\lens.jpg").convert("RGB").resize((512, 512))
x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1)[None].cuda() / 127.5 - 1
with torch.no_grad():
    print("encode ...", flush=True); z = ae.encode(x); torch.cuda.synchronize()
    print("decode ...", flush=True); y = ae.decode(z).float().clamp(-1, 1); torch.cuda.synchronize()
mse = (((y - x) / 2) ** 2).mean().item()
print(f"MIOpen={'an' if torch.backends.cudnn.enabled else 'aus'}: PSNR {10*np.log10(1/mse):.2f} dB", flush=True)