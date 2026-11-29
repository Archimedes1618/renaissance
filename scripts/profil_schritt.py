"""Zeitaufteilung eines DiT-Durchlaufs (FLUX.2 klein base 4B) auf einer MI50: Attention / Linear-Schichten / Rest.
Dazu Einzelmessungen: Flash-Attention-Kernel, fp16-GEMM und (falls verfuegbar) int8-GEMM in TFLOPS.

Start wie ein API-Worker (zluda.exe, HIP_VISIBLE_DEVICES, FT_ZLUDA/FT_FLASH/FT_AUTOCAST), z. B. mit
scripts\\profil_schritt.ps1 -Karte 1. Braucht eine freie Karte (~18 GB). Zufallseingaben in den richtigen Formen:
die Rechenzeit haengt nicht von den Werten ab. Ergebnis zusaetzlich in C:\\flux-train\\output\\profil_schritt.txt.
"""
import json
import os
import sys
import time

sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
sys.path.insert(0, r"C:\flux-train\scripts")

import torch
import torch.nn.functional as F

from musubi_tuner.flux_2 import flux2_utils

ZEILEN = []


def aus(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    ZEILEN.append(s)


def sync():
    torch.cuda.synchronize()


# ------------------------------------------------------------------ Zeitmessung per Wrapper (mit Synchronisation)
class Uhr:
    def __init__(self):
        self.aktiv = False
        self.t = {"attention": 0.0, "linear": 0.0}
        self.n = {"attention": 0, "linear": 0}

    def reset(self):
        for k in self.t:
            self.t[k], self.n[k] = 0.0, 0


UHR = Uhr()
_orig_sdpa = torch.nn.functional.scaled_dot_product_attention  # schon durch sitecustomize auf Flash umgebogen


def _sdpa_gemessen(*a, **kw):
    if not UHR.aktiv:
        return _orig_sdpa(*a, **kw)
    sync()
    t0 = time.perf_counter()
    r = _orig_sdpa(*a, **kw)
    sync()
    UHR.t["attention"] += time.perf_counter() - t0
    UHR.n["attention"] += 1
    return r


torch.nn.functional.scaled_dot_product_attention = _sdpa_gemessen


def linear_uhren(modell):
    start = {}

    def vor(m, inp):
        if UHR.aktiv:
            sync()
            start[id(m)] = time.perf_counter()

    def nach(m, inp, out):
        if UHR.aktiv:
            sync()
            UHR.t["linear"] += time.perf_counter() - start.pop(id(m))
            UHR.n["linear"] += 1

    for m in modell.modules():
        if isinstance(m, torch.nn.Linear):
            m.register_forward_pre_hook(vor)
            m.register_forward_hook(nach)


# ------------------------------------------------------------------ Eingaben wie im Worker
def eingaben(groesse, mit_ref, device):
    g = torch.Generator(device="cpu").manual_seed(0)
    lat = groesse // 16
    rauschen = torch.randn(1, 128, lat, lat, generator=g).to(device)
    x, x_ids = flux2_utils.prc_img(rauschen)
    ctx = (torch.randn(1, 512, 7680, generator=g) * 0.1).to(device)
    ctx, ctx_ids = flux2_utils.prc_txt(ctx)
    ref = ref_ids = None
    if mit_ref:
        ref, ref_ids = flux2_utils.pack_control_latent([torch.randn(128, lat, lat, generator=g)])
        ref, ref_ids = ref.to(device), ref_ids.to(device)
        x_in, x_in_ids = torch.cat((x, ref), dim=1), torch.cat((x_ids, ref_ids), dim=1)
    else:
        x_in, x_in_ids = x, x_ids
    t_vec = torch.full((1,), 0.5, device=device)
    return x_in, x_in_ids, ctx, ctx_ids, t_vec


def durchlauf(modell, e):
    x_in, x_in_ids, ctx, ctx_ids, t_vec = e
    with torch.no_grad(), flux2_utils._ft_autocast(x_in):
        return modell(x=x_in, x_ids=x_in_ids, timesteps=t_vec, ctx=ctx, ctx_ids=ctx_ids, guidance=None)


def miss_fall(modell, name, groesse, mit_ref, device):
    e = eingaben(groesse, mit_ref, device)
    n_tok = e[0].shape[1] + e[2].shape[1]
    for _ in range(2):  # Aufwaermen (Kernel laden)
        durchlauf(modell, e)
    sync()
    wdh = 3
    t0 = time.perf_counter()
    for _ in range(wdh):
        durchlauf(modell, e)
    sync()
    t_frei = (time.perf_counter() - t0) / wdh
    # instrumentiert
    UHR.reset()
    UHR.aktiv = True
    sync()
    t0 = time.perf_counter()
    durchlauf(modell, e)
    sync()
    t_inst = time.perf_counter() - t0
    UHR.aktiv = False
    a, l = UHR.t["attention"], UHR.t["linear"]
    rest = max(t_inst - a - l, 0.0)
    aus(f"\n{name}: {n_tok} Token ({e[0].shape[1]} Bild/Referenz + 512 Text)")
    aus(f"  Durchlauf ohne Messhaken: {t_frei:.2f} s   (ein Entrauschungsschritt mit CFG = 2 Durchlaeufe)")
    aus(f"  mit Messhaken: {t_inst:.2f} s  -> Attention {a:.2f} s ({a / t_inst:5.1%}, {UHR.n['attention']} Aufrufe), "
        f"Linear {l:.2f} s ({l / t_inst:5.1%}, {UHR.n['linear']} Aufrufe), Rest {rest:.2f} s ({rest / t_inst:5.1%})")
    return {"name": name, "token": n_tok, "t_frei": t_frei, "t_inst": t_inst, "attention": a, "linear": l, "rest": rest}


# ------------------------------------------------------------------ Einzelmessungen
def tflops(fn, flops, wdh=10):
    fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(wdh):
        fn()
    sync()
    dt = (time.perf_counter() - t0) / wdh
    return flops / dt / 1e12, dt


def einzelmessungen(device):
    aus("\nEinzelmessungen (Spitzenwerte MI50 laut AMD: fp16 26,8 TFLOPS, int8 53,6 TOPS):")
    for n in (4608, 8704):
        q = torch.randn(1, 24, n, 128, device=device, dtype=torch.float16)
        k, v = torch.randn_like(q), torch.randn_like(q)
        tf, dt = tflops(lambda: _orig_sdpa(q, k, v), 4 * n * n * 128 * 24)
        aus(f"  Flash-Attention fp16, {n} Token, 24 Koepfe x 128: {dt * 1000:7.1f} ms, {tf:5.1f} TFLOPS")
    n = 8704
    for name, k_, m_ in (("linear1 (Einzelblock)", 3072, 3072 * 3 + 9216 * 2), ("linear2 (Einzelblock)", 3072 + 9216, 3072)):
        a = torch.randn(n, k_, device=device, dtype=torch.float16)
        b = torch.randn(k_, m_, device=device, dtype=torch.float16)
        tf, dt = tflops(lambda: a @ b, 2 * n * k_ * m_)
        aus(f"  GEMM fp16 {name} {n}x{k_} @ {k_}x{m_}: {dt * 1000:7.1f} ms, {tf:5.1f} TFLOPS")
        try:
            ai = torch.randint(-127, 127, (n, k_), device=device, dtype=torch.int8)
            bi = torch.randint(-127, 127, (k_, m_), device=device, dtype=torch.int8)
            tf, dt = tflops(lambda: torch._int_mm(ai, bi), 2 * n * k_ * m_)
            aus(f"  GEMM int8 {name} (torch._int_mm):            {dt * 1000:7.1f} ms, {tf:5.1f} TOPS")
        except Exception as ex:  # noqa: BLE001
            aus(f"  GEMM int8 {name}: nicht verfuegbar ({type(ex).__name__}: {str(ex).splitlines()[0][:120]})")


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    from flash_gfx906 import pruefe_geraet

    bus = pruefe_geraet(device)
    with open(r"C:\flux-train\api\config.json", encoding="utf-8-sig") as f:
        m = json.load(f)["model"]
    aus(f"Messung {time.strftime('%Y-%m-%d %H:%M')}: {torch.cuda.get_device_name(device)}, PCI-Bus {bus}, "
        f"FT_AUTOCAST={os.environ.get('FT_AUTOCAST')}, FT_FLASH={os.environ.get('FT_FLASH')}")
    info = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
    t0 = time.time()
    modell = flux2_utils.load_flow_model(device, info, m["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    aus(f"DiT geladen in {time.time() - t0:.0f} s")
    linear_uhren(modell)
    erg = [miss_fall(modell, "Lauf-Sheet 512 px", 512, False, device),
           miss_fall(modell, "Lauf-Sheet 1024 px", 1024, False, device),
           miss_fall(modell, "Aktions-Sheet 1024 px mit Referenz", 1024, True, device)]
    einzelmessungen(device)
    aus("\nHochrechnung je Bild (20 Schritte x 2 Durchlaeufe, Anteile aus der Messung mit Haken):")
    for r in erg:
        ges = 40 * r["t_frei"]
        aus(f"  {r['name']:36s} {ges:6.0f} s Entrauschen, davon Attention ~{ges * r['attention'] / r['t_inst']:5.0f} s, "
            f"Linear ~{ges * r['linear'] / r['t_inst']:5.0f} s, Rest ~{ges * r['rest'] / r['t_inst']:5.0f} s")
    os.makedirs(r"C:\flux-train\output", exist_ok=True)
    with open(r"C:\flux-train\output\profil_schritt.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(ZEILEN) + "\n")


if __name__ == "__main__":
    main()
