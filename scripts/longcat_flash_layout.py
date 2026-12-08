r"""Flash v7/Turbo in LongCat-Form (Sq 35 972, Sk 37 536, 32 Koepfe x 128): Einfluss des Speicherlayouts von q/k/v
(dicht [B,H,S,D] gegen Sicht aus dem qkv-Ergebnis mit Zeilenabstand 3*H*D). Start: mi50_vllm_vorabtest.ps1 -Skript ..."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402

DEV = torch.device("cuda:0")
flash_gfx906.pruefe_geraet(DEV)
H, D, SK = 32, 128, 37536
SQ = SK - 1564
qkv = torch.randn(1, SK, 3, H, D, device=DEV, dtype=torch.float16)
q_s, k_s, v_s = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # Sichten [1, H, S, D], Zeilenabstand 3*H*D
q_s = q_s[:, :, 1564:]
q_d, k_d, v_d = q_s.contiguous(), k_s.contiguous(), v_s.contiguous()
fl = 4 * SQ * SK * D * H


def zeit(f, n=2):
    f()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


for var in ("v7",):
    flash_gfx906.waehle(var)
    for turbo in (False, True):
        flash_gfx906.TURBO = turbo
        for name, (q, k, v) in (("alles dicht", (q_d, k_d, v_d)), ("q dicht, k dicht, v Sicht", (q_d, k_d, v_s)),
                                ("alles Sicht", (q_s, k_s, v_s))):
            t = zeit(lambda: flash_gfx906.sdpa_fa(q, k, v))
            print(f"{'Turbo' if turbo else var:6s} {name:28s} {t * 1000:7.0f} ms  {fl / t / 1e12:5.1f} TF", flush=True)
flash_gfx906.TURBO = False
