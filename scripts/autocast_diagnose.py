"""Unter fp16-Autocast (fp32-Gewichte): welches Modul liefert als erstes inf/NaN bzw. Werte > 65504 in fp16?"""
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

dev = torch.device("cuda:0")
info = flux2_utils.FLUX2_MODEL_INFO["klein-base-4b"]
model = flux2_utils.load_flow_model(dev, info, r"C:\flux-train\models\flux-2-klein-base-4b.safetensors",
                                    "torch", False, dev, torch.float32).eval()
te = load_file(r"C:\flux-train\dataset\pipeline_test_cache_1024\pavilion_f2k4b_te.safetensors")
ctx_vec = te[[k for k in te if te[k].dim() >= 2][0]].float()[None]
ctx, ctx_ids = flux2_utils.prc_txt(ctx_vec.to(dev))
torch.manual_seed(0)
x, x_ids = flux2_utils.prc_img(torch.randn(1, 128, 64, 64, device=dev))

ereignisse = []


def haken(name):
    def h(mod, inp, out):
        for wo, t in (("ein", inp[0] if isinstance(inp, tuple) and inp else None), ("aus", out[0] if isinstance(out, tuple) else out)):
            if torch.is_tensor(t) and t.is_floating_point():
                endlich = torch.isfinite(t).all().item()
                mx = t.detach().float().abs().nan_to_num(posinf=1e30).max().item()
                if not endlich or (t.dtype == torch.float16 and mx > 60000):
                    ereignisse.append(f"{name:50s} {wo} dtype={str(t.dtype):14s} endlich={endlich} max={mx:.1f}")
    return h


for n, m in model.named_modules():
    if n and n.count(".") <= 3:
        m.register_forward_hook(haken(n))

with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    out = model(x=x, x_ids=x_ids, timesteps=torch.full((1,), 0.9, device=dev), ctx=ctx, ctx_ids=ctx_ids, guidance=None)
print("Ausgabe endlich:", torch.isfinite(out).all().item())
print(f"{len(ereignisse)} auffaellige Stellen, die ersten 15 (in Ausfuehrungsreihenfolge):")
for e in ereignisse[:15]:
    print("  ", e)
