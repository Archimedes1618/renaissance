r"""Profil des "Rest"-Anteils eines DiT-Durchlaufs (05.12.2026, Plan Ansatz 7, Schichtfusion).

Ein Durchlauf je Stufe (hd, speed, superspeed; quality = hd- und speed-Schritte gemischt) und Groesse, ohne LoRA
(seit merge kostet sie nichts), 512 Text-Token. Zeitmessung mit Synchronisation vor und nach jedem gemessenen
Aufruf, geschachtelt: jede Kategorie zaehlt nur ihre eigene Zeit (ohne gemessene Unteraufrufe).
Kategorien:
  attention      Flash-Kernel (scaled_dot_product_attention)
  gemm           Linear ohne die int8-Kernel (rocBLAS fp16 bzw. int8, autocast-Casts, contiguous-Kopien)
  quant/dequant  w8a8-Kernel w8_quant_f32/_f16 bzw. w8_dequant
  layernorm      pre_norm/img_norm/txt_norm (fp32, ohne Affine)
  qknorm         QKNorm (RMSNorm in fp32 + Rueckwandlung)
  rope           apply_rope (fp32)
  attn_layout    attention() ohne Flash und RoPE (Transpose, Kopien fuer den Kernel)
  swiglu         SiLUActivation (chunk, silu, mul)
  gate           _ft_gp (gate.float() * out.float())
  cat            torch.cat (q/k/v-Verkettung im Doppelblock, attn+mlp im Einzelblock)
  rearrange      einops.rearrange (meist Views)
  sonst          Rest: Modulation (1+scale)*x+shift, Residual-Addition, Einbettungen, final_layer ...
Start (Server aus, Karte frei):
  $env:FT_GROESSEN="1024,2048"; scripts\profil_schritt.ps1 -Karte 0 -Praezision mixed `
      -Skript ..\.claude\worktrees\flux2-optimierung-recherche-c66bf3\api\test_rest_profil.py
Ergebnis: api\test_output\rest_profil\ergebnis_<groessen>.txt und .jsonl"""
import json
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import torch  # noqa: E402

import worker  # noqa: E402  (setzt sys.path auf musubi und scripts)
import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402
from musubi_tuner.flux_2 import flux2_models as fm  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
from test_lora_kosten import HAUPT_API, eingaben, durchlauf, stufe_setzen  # noqa: E402

AUS = os.path.join(API, "test_output", "rest_profil")
STUFEN = ["hd", "speed", "superspeed"]
KATEGORIEN = ["attention", "gemm", "quant", "dequant", "layernorm", "qknorm", "rope", "attn_layout", "swiglu", "gate",
              "cat", "rearrange", "sonst"]
ZEILEN = []


def aus(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    ZEILEN.append(s)


def sync():
    torch.cuda.synchronize()


class Uhr:
    """Geschachtelte Zeitnahme: exklusive Zeit je Kategorie."""
    aktiv = False
    stapel = []  # [kategorie, start, zeit_der_kinder]
    t = {}
    n = {}

    @classmethod
    def reset(cls):
        cls.t = {k: 0.0 for k in KATEGORIEN}
        cls.n = {k: 0 for k in KATEGORIEN}
        cls.stapel = []

    @classmethod
    def rein(cls, kat):
        sync()
        cls.stapel.append([kat, time.perf_counter(), 0.0])

    @classmethod
    def raus(cls):
        sync()
        kat, t0, kinder = cls.stapel.pop()
        dauer = time.perf_counter() - t0
        cls.t[kat] += dauer - kinder
        cls.n[kat] += 1
        if cls.stapel:
            cls.stapel[-1][2] += dauer


Uhr.reset()


def gemessen(kat, f):
    def g(*a, **kw):
        if not Uhr.aktiv:
            return f(*a, **kw)
        Uhr.rein(kat)
        try:
            return f(*a, **kw)
        finally:
            Uhr.raus()
    return g


def instrumentieren(modell):
    torch.nn.functional.scaled_dot_product_attention = gemessen(
        "attention", torch.nn.functional.scaled_dot_product_attention)
    fm.apply_rope = gemessen("rope", fm.apply_rope)
    fm.attention = gemessen("attn_layout", fm.attention)
    fm._ft_gp = gemessen("gate", fm._ft_gp)
    fm.rearrange = gemessen("rearrange", fm.rearrange)
    fm.QKNorm.forward = gemessen("qknorm", fm.QKNorm.forward)
    fm.SiLUActivation.forward = gemessen("swiglu", fm.SiLUActivation.forward)
    torch.cat = gemessen("cat", torch.cat)
    lancia = w8a8._lancia

    def lancia_gemessen(nome, bloecke, args):
        if not Uhr.aktiv:
            return lancia(nome, bloecke, args)
        Uhr.rein("dequant" if nome == "w8_dequant" else "quant")
        try:
            return lancia(nome, bloecke, args)
        finally:
            Uhr.raus()

    w8a8._lancia = lancia_gemessen

    def vor(kat):
        def h(m, inp):
            if Uhr.aktiv:
                Uhr.rein(kat)
        return h

    def nach(m, inp, out):
        if Uhr.aktiv:
            Uhr.raus()

    for m in modell.modules():
        if isinstance(m, torch.nn.Linear):
            m.register_forward_pre_hook(vor("gemm"))
            m.register_forward_hook(nach)
        elif isinstance(m, torch.nn.LayerNorm):
            m.register_forward_pre_hook(vor("layernorm"))
            m.register_forward_hook(nach)


def miss(modell, e, wdh):
    for _ in range(2):
        durchlauf(modell, e)
    sync()
    t0 = time.perf_counter()
    for _ in range(wdh):
        durchlauf(modell, e)
    sync()
    t_frei = (time.perf_counter() - t0) / wdh
    Uhr.reset()
    Uhr.aktiv = True
    Uhr.rein("sonst")
    durchlauf(modell, e)
    Uhr.raus()
    Uhr.aktiv = False
    t_inst = sum(Uhr.t.values())
    return {"t_frei": t_frei, "t_inst": t_inst, **{k: Uhr.t[k] for k in KATEGORIEN},
            **{f"n_{k}": Uhr.n[k] for k in KATEGORIEN}}


def main():
    groessen = [int(g) for g in os.environ.get("FT_GROESSEN", "1024").split(",") if g.strip()]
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
    instrumentieren(modell)
    aus(f"Rest-Profil {time.strftime('%Y-%m-%d %H:%M')}: {torch.cuda.get_device_name(device)}, PCI-Bus {bus}, "
        f"Groessen {groessen}, ohne LoRA, 512 Text-Token")
    os.makedirs(AUS, exist_ok=True)
    tag = "_".join(str(g) for g in groessen)
    protokoll = os.path.join(AUS, f"ergebnis_{tag}.jsonl")
    for groesse in groessen:
        e = eingaben(groesse, device)
        for stufe in STUFEN:
            stufe_setzen(stufe)
            r = miss(modell, e, 3 if groesse >= 2048 else 6)
            r.update({"groesse": groesse, "stufe": stufe})
            with open(protokoll, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            ti = r["t_inst"]
            aus(f"\n{groesse} px {stufe}: frei {r['t_frei'] * 1000:.0f} ms/Durchlauf, mit Messhaken {ti * 1000:.0f} ms")
            for k in sorted(KATEGORIEN, key=lambda k: -r[k]):
                aus(f"  {k:12s} {r[k] * 1000:8.1f} ms {r[k] / ti:6.1%}  ({r['n_' + k]} Aufrufe)")
        del e
        torch.cuda.empty_cache()
    with open(os.path.join(AUS, f"ergebnis_{tag}.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(ZEILEN) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
