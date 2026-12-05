r"""Pruefung QK-Norm + RoPE als ein Kernel (05.12.2026, Plan Ansatz 7, scripts\qk_rope.py).

1. Kernel gegen PyTorch (musubi QKNorm + apply_rope) fuer Einzelblock (qkv-Stueck von linear1, Zeilenabstand 27648)
   und Doppelblock (Text + Bild an ihre Stelle im verketteten q/k/v): echte Norm-Skalen, echte RoPE-Positionen,
   Werte wie im Modell (qkv aus einem echten Durchlauf). Gezaehlt: fp16-Werte, die abweichen, groesster Fehler.
2. DiT-Durchlauf je Stufe (hd, speed, superspeed) mit und ohne Kernel: Zeit und Abweichung der Ausgabe.
Start (Server aus, Karte frei):
  $env:FT_GROESSEN="1024"; scripts\profil_schritt.ps1 -Karte 0 -Praezision mixed `
      -Skript ..\.claude\worktrees\flux2-optimierung-recherche-c66bf3\api\test_qk_rope.py
Ergebnis: api\test_output\qk_rope\ergebnis_<groessen>.txt"""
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
import qk_rope  # noqa: E402
from musubi_tuner.flux_2 import flux2_models as fm  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
from test_lora_kosten import HAUPT_API, eingaben, durchlauf, stufe_setzen  # noqa: E402

AUS = os.path.join(API, "test_output", "qk_rope")
STUFEN = ["hd", "speed", "superspeed"]
ZEILEN = []


def aus(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    ZEILEN.append(s)


def sync():
    torch.cuda.synchronize()


def vergleich(name, a, b):
    """a = Kernel, b = PyTorch (beide fp16)."""
    d = (a.float() - b.float()).abs()
    anders = (a != b).sum().item()
    rel = (d.norm() / b.float().norm()).item()
    aus(f"  {name:28s} abweichend {anders:9d} von {a.numel():10d} ({anders / a.numel():.2e}), max {d.max().item():.3e}, "
        f"rel L2 {rel:.2e}")
    return anders / a.numel(), d.max().item()


def kernel_pruefen(modell, e):
    """qkv aus einem echten Durchlauf abgreifen und Kernel gegen PyTorch rechnen."""
    fang = {}

    def h1(m, inp, out):
        fang.setdefault("single", out.detach().clone())

    def h2(m, inp, out):
        fang.setdefault("img", out.detach().clone())

    def h3(m, inp, out):
        fang.setdefault("txt", out.detach().clone())

    sb, db = modell.single_blocks[7], modell.double_blocks[2]
    hs = [sb.linear1.register_forward_hook(h1), db.img_attn.qkv.register_forward_hook(h2),
          db.txt_attn.qkv.register_forward_hook(h3)]
    alt = fm.FT_QK_ROPE
    fm.FT_QK_ROPE = None
    durchlauf(modell, e)
    fm.FT_QK_ROPE = alt
    for h in hs:
        h.remove()
    x, x_ids, ctx, ctx_ids, _ = e
    pe_x, pe_ctx = modell.pe_embedder(x_ids), modell.pe_embedder(ctx_ids)
    H, D = sb.num_heads, sb.hidden_size // sb.num_heads
    ergebnis = []
    with torch.no_grad():
        # Einzelblock: qkv ist das erste Stueck von linear1 (Zeilenabstand 27648), pe = [Text, Bild]
        lin1 = fang["single"]
        qkv = lin1[..., :3 * sb.hidden_size]
        pe = torch.cat((pe_ctx, pe_x), dim=2)
        q, k, v = fm.rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=H)
        qn, kn = sb.norm(q, k, v)
        rq, rk = fm.apply_rope(qn, kn, pe)
        kq, kk = (torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (rq, rk))
        qk_rope.anwenden(qkv[0], H, sb.norm, pe[0, 0], kq[0], kk[0])
        sync()
        aus(f"Kernel gegen PyTorch, Einzelblock 7 (L={qkv.shape[1]}, Zeilenabstand {qkv.stride(1)}):")
        ergebnis += [vergleich("q", kq, rq), vergleich("k", kk, rk)]
        # Doppelblock: Text und Bild getrennt normiert, dann verkettet [Text, Bild]
        img, txt = fang["img"], fang["txt"]
        iq, ik, iv = fm.rearrange(img, "B L (K H D) -> K B H L D", K=3, H=H)
        tq, tk, tv = fm.rearrange(txt, "B L (K H D) -> K B H L D", K=3, H=H)
        iq, ik = db.img_attn.norm(iq, ik, iv)
        tq, tk = db.txt_attn.norm(tq, tk, tv)
        q, k, v = torch.cat((tq, iq), 2), torch.cat((tk, ik), 2), torch.cat((tv, iv), 2)
        rq, rk = fm.apply_rope(q, k, torch.cat((pe_ctx, pe_x), dim=2))
        kq, kk, kv = (torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (rq, rk, v))
        qk_rope.anwenden(txt[0], H, db.txt_attn.norm, pe_ctx[0, 0], kq[0], kk[0], kv[0], 0)
        qk_rope.anwenden(img[0], H, db.img_attn.norm, pe_x[0, 0], kq[0], kk[0], kv[0], txt.shape[1])
        sync()
        aus(f"Kernel gegen PyTorch, Doppelblock 2 (Text {txt.shape[1]} + Bild {img.shape[1]}):")
        ergebnis += [vergleich("q", kq, rq), vergleich("k", kk, rk), vergleich("v (Kopie)", kv, v)]
    return ergebnis


def zeit(modell, e, wdh):
    for _ in range(2):
        y = durchlauf(modell, e)
    sync()
    t0 = time.perf_counter()
    for _ in range(wdh):
        durchlauf(modell, e)
    sync()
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
    aus(f"QK-Rope-Pruefung {time.strftime('%Y-%m-%d %H:%M')}: {torch.cuda.get_device_name(device)}, PCI-Bus {bus}, "
        f"Groessen {groessen}, flux2_models aus {fm.__file__}")
    os.makedirs(AUS, exist_ok=True)
    for groesse in groessen:
        e = eingaben(groesse, device)
        stufe_setzen("hd")
        kernel_pruefen(modell, e)
        for runde in range(2):
            for stufe in STUFEN:
                stufe_setzen(stufe)
                r = {}
                for an in ((False, True) if runde == 0 else (True, False)):
                    worker.qk_rope_setzen(an)
                    r[an] = zeit(modell, e, 3 if groesse >= 2048 else 6)
                worker.qk_rope_setzen(True)
                (t_aus, y_aus), (t_an, y_an) = r[False], r[True]
                d = y_an - y_aus
                aus(f"{groesse} px {stufe:10s} R{runde}: PyTorch {t_aus * 1000:7.1f} ms, Kernel {t_an * 1000:7.1f} ms "
                    f"({(t_an - t_aus) * 1000:+6.1f} ms, {(t_an - t_aus) / t_aus:+5.1%}, je Bild {(t_an - t_aus) * 40:+5.1f} s); "
                    f"Ausgabe rel L2 {(d.norm() / y_aus.norm()).item():.2e}, max {d.abs().max().item():.2e}")
        del e
        torch.cuda.empty_cache()
    with open(os.path.join(AUS, f"ergebnis_{'_'.join(map(str, groessen))}.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(ZEILEN) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
