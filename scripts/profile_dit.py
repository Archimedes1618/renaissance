"""Zerlegt die Rechenzeit eines FLUX.2-klein-base-4B-Durchlaufs (1024 px) auf der MI60 nach Bausteinen.
Aufruf: zl python profile_dit.py <bf16|fp16|fp32>
"""
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_models, flux2_utils  # noqa: E402

DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[sys.argv[1]]
dev = torch.device("cuda:0")
info = flux2_utils.FLUX2_MODEL_INFO["klein-base-4b"]
model = flux2_utils.load_flow_model(
    dev, info, r"C:\flux-train\models\flux-2-klein-base-4b.safetensors", "torch", False, dev, DT
)
model.eval()

ctx_dim = info.params.context_in_dim
noise = torch.randn(1, 128, 64, 64, device=dev, dtype=DT)  # 1024 px -> 64x64 gepackte Latents
x, x_ids = flux2_utils.prc_img(noise)
ctx, ctx_ids = flux2_utils.prc_txt(torch.randn(1, 512, ctx_dim, device=dev, dtype=DT))
t = torch.full((1,), 0.5, device=dev, dtype=DT)

times = defaultdict(float)
starts = {}


def pre(name):
    def h(mod, inp):
        torch.cuda.synchronize(dev)
        starts[name] = time.perf_counter()
    return h


def post(name):
    def h(mod, inp, out):
        torch.cuda.synchronize(dev)
        times[name] += time.perf_counter() - starts[name]
    return h


# Zeit der Linear-Schichten innerhalb der Bloecke, getrennt nach Blocktyp
for bname, blocks in (("double", model.double_blocks), ("single", model.single_blocks)):
    for i, blk in enumerate(blocks):
        blk.register_forward_pre_hook(pre(f"{bname}_block"))
        blk.register_forward_hook(post(f"{bname}_block"))
        for n, m in blk.named_modules():
            if isinstance(m, torch.nn.Linear):
                key = f"{bname}.linear"
                m.register_forward_pre_hook(pre(key + str(id(m))))
                m.register_forward_hook(post(key + str(id(m))))

# Attention-Funktion separat stoppen
orig_sdpa = F.scaled_dot_product_attention


def timed_sdpa(*a, **k):
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    r = orig_sdpa(*a, **k)
    torch.cuda.synchronize(dev)
    times["sdpa"] += time.perf_counter() - t0
    return r


F.scaled_dot_product_attention = timed_sdpa
torch.nn.functional.scaled_dot_product_attention = timed_sdpa

with torch.no_grad(), torch.autocast("cuda", dtype=DT, enabled=DT != torch.float32):
    model(x=x, x_ids=x_ids, timesteps=t, ctx=ctx, ctx_ids=ctx_ids, guidance=None)  # Aufwaermen
    times.clear()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    out = model(x=x, x_ids=x_ids, timesteps=t, ctx=ctx, ctx_ids=ctx_ids, guidance=None)
    torch.cuda.synchronize(dev)
    total = time.perf_counter() - t0

lin = defaultdict(float)
for k, v in times.items():
    if ".linear" in k:
        lin[k.split(".linear")[0]] += v
blocks_total = times["double_block"] + times["single_block"]
lin_total = lin["double"] + lin["single"]
print(f"== {sys.argv[1]}: ein Durchlauf (1 von 2 pro Schritt) = {total:.2f} s, Ausgabe endlich: {torch.isfinite(out).all().item()}")
print(f"   Linear-Schichten (Matmul): {lin_total:.2f} s  ({100 * lin_total / total:.0f} %)")
print(f"   Attention (SDPA math):     {times['sdpa']:.2f} s  ({100 * times['sdpa'] / total:.0f} %)")
rest = blocks_total - lin_total - times["sdpa"]
print(f"   Rest in Bloecken (Norm, RoPE, Modulation, Casts): {rest:.2f} s  ({100 * rest / total:.0f} %)")
print(f"   ausserhalb der Bloecke:    {total - blocks_total:.2f} s")
