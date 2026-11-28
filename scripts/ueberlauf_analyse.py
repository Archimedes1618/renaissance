"""Wo wuerde FLUX.2-klein-base-4B in fp16 ueberlaufen? Ein fp32-Durchlauf (1024 px) mit echtem Text-Embedding
aus dem Cache; fuer jede Linear-Schicht und jeden Block wird der groesste Betrag von Ein- und Ausgabe protokolliert.
fp16 kann hoechstens 65504 darstellen. Aufruf: zl python ueberlauf_analyse.py"""
import sys
from collections import defaultdict

import torch
from safetensors.torch import load_file

sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

FP16_MAX = 65504.0
dev = torch.device("cuda:0")
info = flux2_utils.FLUX2_MODEL_INFO["klein-base-4b"]
model = flux2_utils.load_flow_model(dev, info, r"C:\flux-train\models\flux-2-klein-base-4b.safetensors",
                                    "torch", False, dev, torch.float32).eval()

te = load_file(r"C:\flux-train\dataset\pipeline_test_cache_1024\pavilion_f2k4b_te.safetensors")
schluessel = [k for k in te if te[k].dim() >= 2]
ctx_vec = te[schluessel[0]].float()
if ctx_vec.dim() == 2:
    ctx_vec = ctx_vec[None]
print(f"Text-Embedding '{schluessel[0]}' {tuple(ctx_vec.shape)}, max|x| = {ctx_vec.abs().max().item():.1f}")

maxima = defaultdict(lambda: [0.0, 0.0])  # name -> [max|ein|, max|aus|]


def haken(name):
    def h(mod, inp, out):
        x = inp[0] if isinstance(inp, tuple) else inp
        y = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(x):
            maxima[name][0] = max(maxima[name][0], x.detach().abs().max().item())
        if torch.is_tensor(y):
            maxima[name][1] = max(maxima[name][1], y.detach().abs().max().item())
    return h


for n, m in model.named_modules():
    if isinstance(m, torch.nn.Linear) or n.count(".") == 1 and ("blocks." in n):
        m.register_forward_hook(haken(n))

ctx, ctx_ids = flux2_utils.prc_txt(ctx_vec.to(dev))
torch.manual_seed(0)
x, x_ids = flux2_utils.prc_img(torch.randn(1, 128, 64, 64, device=dev))
with torch.no_grad():
    for tw in (0.9, 0.5, 0.1):  # verschiedene Zeitpunkte im Entrauschen
        model(x=x, x_ids=x_ids, timesteps=torch.full((1,), tw, device=dev), ctx=ctx, ctx_ids=ctx_ids, guidance=None)

reihen = sorted(maxima.items(), key=lambda kv: -max(kv[1]))
print(f"\nGroesste Betraege (fp16-Maximum {FP16_MAX:.0f}); '!!' = ueberlaeuft in fp16")
for name, (ein, aus) in reihen[:25]:
    flag = "!!" if max(ein, aus) > FP16_MAX else "  "
    print(f"{flag} {name:55s} ein {ein:12.1f}  aus {aus:12.1f}")
n_ueber = sum(1 for _, (e, a) in maxima.items() if max(e, a) > FP16_MAX)
print(f"\n{n_ueber} von {len(maxima)} Modulen ueberschreiten 65504")
