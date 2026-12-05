r"""Pruefung Dequant + Gate + Residual als ein Kernel (05.12.2026, Plan Ansatz 7, scripts\gate_res.py).

DiT-Durchlauf je Stufe (hd, speed, superspeed) mit und ohne Kernel (QK-Rope-Kernel in beiden Faellen an): Zeit und
Abweichung der Ausgabe. Erwartet: bitgleich (gleiche Rundungspunkte wie PyTorch).
Start (Server aus, Karte frei):
  $env:FT_GROESSEN="1024"; scripts\profil_schritt.ps1 -Karte 0 -Praezision mixed `
      -Skript ..\.claude\worktrees\flux2-optimierung-recherche-c66bf3\api\test_gate_res.py
Ergebnis: api\test_output\gate_res\ergebnis_<groessen>.txt"""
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
from test_lora_kosten import HAUPT_API, eingaben, durchlauf, stufe_setzen  # noqa: E402

AUS = os.path.join(API, "test_output", "gate_res")
# FT_SCHALTER: welcher Kernel verglichen wird ("gate_res" oder "swiglu"; bei "swiglu" ist gate_res in beiden Faellen an)
SCHALTER = os.environ.get("FT_SCHALTER", "gate_res")
STUFEN = ["hd", "speed", "superspeed"]
ZEILEN = []


def aus(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    ZEILEN.append(s)


def zeit(modell, e, wdh):
    for _ in range(2):
        y = durchlauf(modell, e)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(wdh):
        durchlauf(modell, e)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / wdh, y.float()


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
    worker.qk_rope_setzen(True)
    setzen = {"swiglu": worker.swiglu_setzen, "ln_mod": worker.ln_mod_setzen}.get(SCHALTER, worker.gate_res_setzen)
    worker.gate_res_setzen(True)
    if SCHALTER == "gate_res":
        worker.swiglu_setzen(False)
    if SCHALTER != "ln_mod":
        worker.ln_mod_setzen(False)
    aus(f"Kernel-Pruefung {SCHALTER} {time.strftime('%Y-%m-%d %H:%M')}: {torch.cuda.get_device_name(device)}, PCI-Bus {bus}, "
        f"Groessen {groessen}, flux2_models aus {fm.__file__}")
    os.makedirs(AUS, exist_ok=True)
    for groesse in groessen:
        e = eingaben(groesse, device)
        for runde in range(2):
            for stufe in STUFEN:
                stufe_setzen(stufe)
                r = {}
                for an in ((False, True) if runde == 0 else (True, False)):
                    setzen(an)
                    r[an] = zeit(modell, e, 3 if groesse >= 2048 else 6)
                setzen(True)
                (t_aus, y_aus), (t_an, y_an) = r[False], r[True]
                d = y_an - y_aus
                aus(f"{groesse} px {stufe:10s} R{runde}: PyTorch {t_aus * 1000:7.1f} ms, Kernel {t_an * 1000:7.1f} ms "
                    f"({(t_an - t_aus) * 1000:+6.1f} ms, {(t_an - t_aus) / t_aus:+5.1%}, je Bild {(t_an - t_aus) * 40:+5.1f} s); "
                    f"Ausgabe {'BITGLEICH' if torch.equal(y_an, y_aus) else 'anders'}: rel L2 "
                    f"{(d.norm() / y_aus.norm()).item():.2e}, max {d.abs().max().item():.2e}")
        del e
        torch.cuda.empty_cache()
    with open(os.path.join(AUS, f"ergebnis_{SCHALTER}_{'_'.join(map(str, groessen))}.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(ZEILEN) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
