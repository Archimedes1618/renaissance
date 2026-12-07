r"""Diagnose FLUX 3 Klein unter fp16 (07.12.2026): ein DiT-Durchlauf (Schritt 0 und ein spaeter Schritt) in fp32 und
unter fp16-Autocast, Hoechstwerte je Block (Residual-Strom und Zwischenwerte) und erste Stelle mit NaN/Inf.
Start: scripts\profil_schritt.ps1 -Karte 1 -Praezision mixed -Skript ..\.claude\worktrees\mi50-vllm-vorabtest-ea64c0\api\test_flux3_diag.py"""
import gc
import os
import sys

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import torch  # noqa: E402

import test_referenz as tr  # noqa: E402
from test_referenz import worker, flash_gfx906, flux2_utils  # noqa: E402
import flux3_klein as f3  # noqa: E402

DIR3 = os.environ.get("FT_F3_DIR", r"D:\models\flux3-klein")


def main():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    flash_gfx906.pruefe_geraet(dev)
    worker.rocblas_ohne_atomics()
    te = f3.TextEncoder3(os.path.join(DIR3, "text_encoder"), dev)
    tok, _ = te(tr.VORLAGE.format(tr.FIGUREN["zauberer"]))
    print("Text: max", tok.float().abs().max().item(), "endlich", torch.isfinite(tok.float()).all().item(), flush=True)
    del te
    gc.collect()
    torch.cuda.empty_cache()
    modell = f3.laden(os.path.join(DIR3, "model.safetensors"), dev, torch.float32)
    worker.qk_rope_setzen(False)
    worker.ln_mod_setzen(False)
    flash_gfx906.waehle("v6")
    h = w = 64
    ctx = tok.to(dev, torch.float32)[None]
    ctx_ids = f3.text_ids(tok.shape[0], dev)[None]
    x_ids = f3.bild_ids(h, w, dev)[None]
    plan = f3.zeitplan(16)
    werte = {}

    def haken(name):
        def f(mod, inp, out):
            o = out if torch.is_tensor(out) else out[0]
            werte[name] = (o.float().abs().max().item(), torch.isfinite(o).all().item())
        return f

    hs = []
    for name, mod in modell.named_modules():
        if name.endswith(("linear1", "linear2")) or name in ("txt_in", "emb_in.image", "final_layer"):
            hs.append(mod.register_forward_hook(haken(name)))
    x = f3.rauschen(h, w, 11).to(dev)
    for schritt in (0, 12):
        for art in ("fp32", "fp16"):
            werte.clear()
            ctxm = torch.autocast("cuda", dtype=torch.float16) if art == "fp16" else torch.autocast("cuda", enabled=False)
            with torch.no_grad(), ctxm:
                v = modell(x[None], x_ids, ctx, ctx_ids, plan[schritt].item(), t_ref=plan[schritt + 1].item())
            print(f"--- Schritt {schritt}, {art}: Ausgabe max {v.float().abs().max().item():.3g}, endlich "
                  f"{torch.isfinite(v).all().item()}", flush=True)
            erste = None
            for name, (m, ok) in werte.items():
                if not ok and erste is None:
                    erste = name
            groesste = sorted(werte.items(), key=lambda kv: -kv[1][0] if kv[1][1] else -1e30)[:6]
            print("  erste NaN/Inf:", erste, "| groesste endliche:", [(n, f"{m:.3g}") for n, (m, ok) in groesste], flush=True)
            if art == "fp32":
                ref = v.float()
            else:
                d = (v.float() - ref)
                print(f"  fp16 gegen fp32: rel {(d.norm() / ref.norm()).item():.2e}", flush=True)
    for x_ in hs:
        x_.remove()


if __name__ == "__main__":
    main()
