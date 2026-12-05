r"""Pruefung Referenz-K/V-Cache (05.12.2026, Plan Ansatz 9, flux2_models.FtRefCache).

Ein DiT-Durchlauf wie beim Aktions-Sheet (Bild 1024 px = 4096 Token, eine Referenz 1024 px = 4096 Token, 512 Text):
  voll     - normaler Durchlauf mit Referenz-Token (FT_REF None)
  fuellen  - derselbe Durchlauf, merkt K/V der Referenz-Token (muss bitgleich zu voll sein)
  nutzen   - nur Bild + Text, Referenz-K/V aus dem Cache (gleiche K/V, also bis auf Rundung gleich zu voll)
je Stufe (hd, speed, superspeed mit den Fusionskerneln, dazu hd ohne qk_rope = PyTorch-Weg): Zeit und Abweichung.
Start (Server aus, Karte frei):
  scripts\profil_schritt.ps1 -Karte 0 -Praezision mixed `
      -Skript ..\.claude\worktrees\flux2-optimierung-recherche-c66bf3\api\test_ref_cache.py
Ergebnis: api\test_output\ref_cache\pruefung.txt"""
import json
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import torch  # noqa: E402

import worker  # noqa: E402
import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402
from musubi_tuner.flux_2 import flux2_models as fm  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
from test_lora_kosten import HAUPT_API, eingaben, stufe_setzen  # noqa: E402

AUS = os.path.join(API, "test_output", "ref_cache")
ZEILEN = []


def aus(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    ZEILEN.append(s)


def lauf(modell, x, x_ids, ctx, ctx_ids, t_vec, rc=None, modus=None):
    fm.FT_REF = rc
    if rc is not None:
        rc.start(modus, "c")
    try:
        with torch.no_grad(), flux2_utils._ft_autocast(x):
            return modell(x=x, x_ids=x_ids, timesteps=t_vec, ctx=ctx, ctx_ids=ctx_ids, guidance=None)
    finally:
        if rc is not None:
            rc.ende()
        fm.FT_REF = None


def zeit(f, wdh):
    for _ in range(2):
        y = f()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(wdh):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / wdh, y.float()


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    bus = flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    with open(os.path.join(HAUPT_API, "config.json"), encoding="utf-8-sig") as f:
        m = json.load(f)["model"]
    info = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
    modell = flux2_utils.load_flow_model(device, info, m["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    w8a8.einbauen(modell, danach_fp16=True)
    for setzen in (worker.qk_rope_setzen, worker.gate_res_setzen, worker.swiglu_setzen, worker.ln_mod_setzen):
        setzen(True)
    aus(f"Referenz-K/V-Cache {time.strftime('%Y-%m-%d %H:%M')}: {torch.cuda.get_device_name(device)}, PCI-Bus {bus}, flux2_models aus {fm.__file__}")
    os.makedirs(AUS, exist_ok=True)

    x, x_ids, ctx, ctx_ids, t_vec = eingaben(1024, device)
    g = torch.Generator(device="cpu").manual_seed(1)
    ref, ref_ids = flux2_utils.pack_control_latent([torch.randn(128, 64, 64, generator=g).to(torch.bfloat16)])
    ref, ref_ids = ref.to(device, dtype=torch.float32), ref_ids.to(device)
    x_voll, ids_voll = torch.cat((x, ref), 1), torch.cat((x_ids, ref_ids), 1)
    n = x.shape[1]
    aus(f"Token: Bild {n}, Referenz {ref.shape[1]}, Text {ctx.shape[1]}")

    for stufe, pytorch in (("hd", False), ("speed", False), ("superspeed", False), ("hd", True)):
        stufe_setzen(stufe)
        worker.qk_rope_setzen(not pytorch)
        rc = fm.FtRefCache(ref.shape[1])
        t_voll, y_voll = zeit(lambda: lauf(modell, x_voll, ids_voll, ctx, ctx_ids, t_vec), 4)
        y_fuell = lauf(modell, x_voll, ids_voll, ctx, ctx_ids, t_vec, rc, "fuellen").float()
        t_nutz, y_nutz = zeit(lambda: lauf(modell, x, x_ids, ctx, ctx_ids, t_vec, rc, "nutzen"), 4)
        y_voll, y_fuell = y_voll[:, :n], y_fuell[:, :n]
        d = y_nutz - y_voll
        aus(f"{stufe:10s}{' (PyTorch-Weg)' if pytorch else '':14s} voll {t_voll * 1000:7.1f} ms, nutzen {t_nutz * 1000:7.1f} ms "
            f"({(t_nutz - t_voll) / t_voll:+5.1%}); fuellen {'BITGLEICH' if torch.equal(y_fuell, y_voll) else 'ANDERS'} "
            f"zu voll; nutzen<->voll rel L2 {(d.norm() / y_voll.norm()).item():.2e}, max {d.abs().max().item():.2e}; "
            f"Cache {rc.bytes() / 2**30:.2f} GiB je Durchlauf")
        del rc
        torch.cuda.empty_cache()
    worker.qk_rope_setzen(True)
    with open(os.path.join(AUS, "pruefung.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(ZEILEN) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
