"""Zeit pro DiT-Durchlauf (1024 px) ohne Messhaken: erster Durchlauf getrennt von den folgenden.
Aufruf: zl python time_passes.py <bf16|fp16|fp32>
"""
import sys
import time

import torch

sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[sys.argv[1]]
dev = torch.device("cuda:0")
info = flux2_utils.FLUX2_MODEL_INFO["klein-base-4b"]
model = flux2_utils.load_flow_model(dev, info, r"C:\flux-train\models\flux-2-klein-base-4b.safetensors", "torch", False, dev, DT).eval()
x, x_ids = flux2_utils.prc_img(torch.randn(1, 128, 64, 64, device=dev, dtype=DT))
ctx, ctx_ids = flux2_utils.prc_txt(torch.randn(1, 512, info.params.context_in_dim, device=dev, dtype=DT))
t = torch.full((1,), 0.5, device=dev, dtype=DT)

res = []
with torch.no_grad(), torch.autocast("cuda", dtype=DT, enabled=DT != torch.float32):
    for i in range(4):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        model(x=x, x_ids=x_ids, timesteps=t, ctx=ctx, ctx_ids=ctx_ids, guidance=None)
        torch.cuda.synchronize(dev)
        res.append(time.perf_counter() - t0)
steady = sum(res[1:]) / 3
print(f"== {sys.argv[1]}: 1. Durchlauf {res[0]:.1f} s | danach {steady:.2f} s je Durchlauf = {2 * steady:.1f} s pro Schritt (mit CFG)")
