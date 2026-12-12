r"""Eigener int8-GEMM im W8A8-Weg (Einbau 12.12.2026, scripts\w8a8.py Paneele + scripts\w8a8_gemm.py): rechnet der
eingebaute Weg bitgleich zum bisherigen (rocBLAS + Dequant-Kernel), und was bringt er?

Je Teil wird das Modell wie in der Pipeline aufgebaut, dann abwechselnd im Zeilenlayout (rocBLAS, bisheriger Weg) und
mit Paneelen (w8a8.paneele_einbauen / paneele_ausbauen) gerechnet: gleiche Eingaben, Ausgabe bitweise verglichen,
Zeit je Durchlauf.

  FT_TEIL=einheit   Funktionen von w8a8/gate_res mit Zufallsdaten: Zeilenlayout gegen Paneele, alle Wege und Raender
  FT_TEIL=flux2     FLUX.2 klein base 4B wie im Worker, DiT-Durchlauf 1024 px / mit Referenz / 2048 px
  FT_TEIL=flux3     FLUX 3 Klein wie api\pipelines.flux3_klein, DiT-Durchlauf 1024 px
  FT_TEIL=ideogram  Ideogram 4.6 wie api\pipelines.ideogram46, DiT-Durchlauf 1024 px
  FT_TEIL=wan       ein Wan-5B-Block (Zufallsgewichte, scripts\wan_fusion_profil.py)
  FT_TEIL=longcat   ein LongCat-Avatar-Block (Zufallsgewichte, scripts\longcat_block_profil.py), 480p, mit LoRA
  FT_TEIL=bild      ganzer Bildlauf ueber den Worker-Code (worker.erzeuge: Text-Encoder, LoRA-Merge, 20 Schritte, VAE),
                    Zauberer-Lauf-Sheet 1024 px in speed und superspeed, PNG Pixel fuer Pixel verglichen
rocBLAS-Atomics aus wie im Worker (sonst streut u. a. die Turbo-Attention bei head_dim 256 von Lauf zu Lauf).

Start: $env:FT_TEIL = "flux2"; scripts\profil_schritt.ps1 -Karte 1 -Praezision mixed -Skript ..\api\test_w8a8_paneele.py
Ergebnis: api\test_output\w8a8_paneele\ergebnis_<teil>.txt"""
import ctypes
import json
import os
import statistics
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(API)
sys.path.insert(0, API)
sys.path.insert(0, os.path.join(WURZEL, "musubi-tuner", "src"))
sys.path.insert(0, os.path.join(WURZEL, "scripts"))

import torch  # noqa: E402

import flash_gfx906  # noqa: E402
import gate_res  # noqa: E402
import w8a8  # noqa: E402
import w8a8_gemm as g8  # noqa: E402

AUS = os.path.join(API, "test_output", "w8a8_paneele")
TEIL = os.environ.get("FT_TEIL", "einheit")
KURZ = os.environ.get("FT_KURZ") == "1"
vp = ctypes.c_void_p
ZEILEN = []
FEHLER = []


def aus(s=""):
    print(s, flush=True)
    ZEILEN.append(s)


def pruefe(name, ok):
    if not ok:
        FEHLER.append(name)
    return "bitgleich" if ok else "ABWEICHEND"


def layout(modell, paneele, danach=None):
    n = w8a8.paneele_einbauen(modell) if paneele else w8a8.paneele_ausbauen(modell)
    if danach:
        danach()
    return n


def messen(name, modell, lauf, wdh=3, danach=None):
    """Zeilenlayout und Paneele abwechselnd: Ausgabe bitgleich? Zeit je Durchlauf (Median)."""
    ausg, z = {}, {False: [], True: []}
    for runde in range(2):
        for pan in (False, True):
            layout(modell, pan, danach)
            o = lauf()
            if runde == 0:
                ausg[pan] = o
                ausg[(pan, 2)] = lauf()
            del o
            t = []
            for _ in range(wdh):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                lauf()
                torch.cuda.synchronize()
                t.append(time.perf_counter() - t0)
            z[pan].append(statistics.median(t))
    wieder = bool((ausg[(False, 2)] == ausg[False]).all())
    gleich = bool((ausg[True] == ausg[False]).all()) and bool((ausg[(True, 2)] == ausg[False]).all())
    endlich = bool(torch.isfinite(ausg[False]).all())
    th, tn = statistics.median(z[False]), statistics.median(z[True])
    if not wieder:
        aus(f"{name}: ACHTUNG, schon der bisherige Weg ist nicht bitgleich von Lauf zu Lauf")
    aus(f"{name}: bisher {th * 1000:8.1f} ms | Paneele {tn * 1000:8.1f} ms (-{(1 - tn / th) * 100:.1f} %), Ausgabe "
        f"{pruefe(name, gleich and wieder)}{'' if endlich else ', NICHT ENDLICH'}")
    return th, tn


def zaehle(modell):
    p = sum(1 for m in modell.modules() if isinstance(getattr(m, "_w8", None), w8a8.Paneele))
    z = sum(1 for m in modell.modules() if isinstance(getattr(m, "_w8", None), torch.Tensor))
    return p, z


# ----------------------------------------------------------------------------------------------------------- Einheit
def einheit():
    g = torch.Generator(device="cpu").manual_seed(3)
    dev = "cuda"

    def daten(m, k, n):
        x = (torch.randn(m, k, generator=g) * 0.7).half().to(dev)
        w = (torch.randn(n, k, generator=g) * 0.02).to(dev)
        w8, sw = w8a8.quant_gewicht(w8a8.had_rot(w) if k % 128 == 0 else w)
        b = (torch.randn(n, generator=g) * 0.3).to(dev)
        return x, w8, sw, b

    aus("Paneele: Umstellen, Sichten, Verketten")
    x, w8, sw, b = daten(300, 512, 96)
    p = w8a8.Paneele.aus_zeilen(w8)
    aus(f"  zurueck ins Zeilenlayout: {pruefe('zeilen', bool((p.zeilen() == w8).all()))}")
    aus(f"  Sicht [32:80]: {pruefe('sicht', bool((p[32:80].zeilen() == w8[32:80]).all()))}, Sicht [48:96]: "
        f"{pruefe('sicht2', bool((p[48:].zeilen() == w8[48:]).all()))}")
    v = w8a8.Paneele.verketten([p[:32], p[32:], p])
    aus(f"  verketten: {pruefe('verketten', bool((v.zeilen() == torch.cat([w8, w8])).all()))}")
    x8, sx = w8a8.quant_akt(x, True)
    ok = all(bool((w8a8.gemm_i8(x8, q) == w8a8.gemm_i8(x8, r)).all())
             for q, r in ((p, w8), (p[32:80], w8[32:80].contiguous()), (v, torch.cat([w8, w8]).contiguous())))
    aus(f"  GEMM ueber Sichten und Verkettung: {pruefe('gemm sicht', ok)}")

    class Dummy(torch.nn.Module):
        pass
    mod = Dummy()
    mod.a, mod.b, mod.c, mod.d, mod.e = (Dummy() for _ in range(5))
    voll = torch.cat([w8, w8]).contiguous()
    mod.a._w8, mod.b._w8, mod.c._w8 = voll, voll[:96], voll[96:]           # verkettet + Sichten (wie Ideogram w13)
    mod.d._w8 = torch.randint(-127, 128, (48, 100), generator=g, dtype=torch.int8).to(dev)   # K passt nicht
    mod.e._w8 = w8.clone()
    alt = {n: getattr(mod, n)._w8.clone() for n in "abcde"}
    n_ein = w8a8.paneele_einbauen(mod)
    geteilt = mod.b._w8.pan.untyped_storage().data_ptr() == mod.a._w8.pan.untyped_storage().data_ptr()
    arten = "".join("P" if isinstance(getattr(mod, n)._w8, w8a8.Paneele) else "Z" for n in "abcde")
    n_aus = w8a8.paneele_ausbauen(mod)
    ok = all(bool((getattr(mod, n)._w8 == alt[n]).all()) for n in "abcde")
    aus(f"  paneele_einbauen: {n_ein} Module ({arten}, erwartet PPPZP), Sichten teilen den Speicher: {geteilt}; "
        f"ausbauen {n_aus}: {pruefe('ein/ausbauen', ok and arten == 'PPPZP' and geteilt and n_ein == 4 and n_aus == 4)}")

    aus("Funktionen: Zeilenlayout (rocBLAS) gegen Paneele")
    for m, k, n in ((4096, 3072, 9216), (4608, 12288, 3072), (4396, 4608, 4608), (512, 3072, 3072), (240, 3072, 27648),
                    (51, 4096, 8192), (1, 4096, 4096), (7920, 3072, 14336), (5376, 4096, 12288), (300, 768, 8192),
                    (1000, 11008, 4096), (130, 64, 16)):
        x, w8, sw, b = daten(m, k, n)
        p = w8a8.Paneele.aus_zeilen(w8)
        had = k % 128 == 0
        erg = []
        x8, sx = w8a8.quant_akt(x, had)
        erg.append(("gemm_i8", w8a8.gemm_i8(x8, w8), w8a8.gemm_i8(x8, p)))
        y32, sxa = w8a8.gemm_int8(x, w8, had)
        y32p, sxb = w8a8.gemm_int8(x, p, had)
        erg.append(("gemm_int8", y32, y32p))
        erg.append(("gemm_int8 Skalen", sxa, sxb))
        erg.append(("linear_vorquant", w8a8.linear_vorquant(x8, sx, w8, sw), w8a8.linear_vorquant(x8, sx, p, sw)))
        erg.append(("linear_vorquant+Bias", w8a8.linear_vorquant(x8, sx, w8, sw, b), w8a8.linear_vorquant(x8, sx, p, sw, b)))
        erg.append(("linear_int8", w8a8.linear_int8(x, w8, sw, None, had), w8a8.linear_int8(x, p, sw, None, had)))
        erg.append(("linear_int8+Bias", w8a8.linear_int8(x, w8, sw, b, had), w8a8.linear_int8(x, p, sw, b, had)))
        erg.append(("linear_fp32+Bias", w8a8.linear_fp32(x, w8, sw, b, had), w8a8.linear_fp32(x, p, sw, b, had)))
        erg.append(("linear_fp32", w8a8.linear_fp32(x.float(), w8, sw, None, had), w8a8.linear_fp32(x.float(), p, sw, None, had)))
        # Residual: gate_res.dequant_gate_res (FLUX) und wan_fusion.res_i8 (Bias + Gate) gegen w8a8.residual
        gate = (torch.randn(n, generator=g) * 0.5).half().to(dev)
        x0 = torch.randn(m, n, generator=g).to(dev)
        gate_res._init()
        xa = x0.clone()
        gate_res._lancia("dequant_gate_res", xa.numel(), [vp(y32.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()),
                                                           vp(gate.data_ptr()), ctypes.c_int(n),
                                                           ctypes.c_longlong(xa.numel()), vp(xa.data_ptr())])
        x8p, sxp = w8a8.quant_akt(x, had, w8a8.paneel_abstand(p, k))
        erg.append(("residual Gate", xa, w8a8.residual(x8p, sxp, p, sw, x0.clone(), gate=gate)))
        import wan_fusion
        wan_fusion._init()
        xa = x0.clone()
        wan_fusion.res_i8(xa, y32, sx, sw, b, gate.float())
        erg.append(("residual Bias+Gate", xa, w8a8.residual(x8p, sxp, p, sw, x0.clone(), b, gate.float())))
        xa = x0.clone()
        wan_fusion.res_i8(xa, y32, sx, sw, b, None)
        erg.append(("residual Bias", xa, w8a8.residual(x8p, sxp, p, sw, x0.clone(), b)))
        schlecht = [nm for nm, a, c in erg if not bool((a == c).all())]
        aus(f"  M={m:5d} K={k:5d} N={n:5d}: {len(erg)} Wege {pruefe(f'einheit {m}x{k}x{n}', not schlecht)}"
            + (f" ({', '.join(schlecht)})" if schlecht else ""))
        del x, w8, sw, p, erg, x0, xa, y32, y32p
        torch.cuda.empty_cache()

    aus("Fusionskernel des FLUX-Wegs mit nn.Linear (gate_res.anwenden, anwenden_swiglu, ln_mod.anwenden)")
    import ln_mod
    w8a8.AKTIV, w8a8.GLATT = True, False
    for L, C, F in ((4096, 3072, 9216), (240, 3072, 9216), (4608, 3072, 9216)):
        lin_a = torch.nn.Linear(C, C, bias=False).to(dev)          # proj
        lin_b = torch.nn.Linear(C + F, C, bias=False).to(dev)      # linear2 (K = 12288)
        lin_c = torch.nn.Linear(C, C + 2 * F, bias=False).to(dev)  # linear1
        m_alle = torch.nn.ModuleList([lin_a, lin_b, lin_c])
        w8a8.einbauen(m_alle, danach_fp16=True, praefixe=("",), had=True)
        xres = torch.randn(1, L, C, generator=g).to(dev)
        gate = (torch.randn(1, 1, C, generator=g) * 0.5).half().to(dev)
        scale = (torch.randn(1, 1, C, generator=g) * 0.1).half().to(dev)
        shift = (torch.randn(1, 1, C, generator=g) * 0.1).half().to(dev)
        attn = torch.randn(1, L, C, generator=g).half().to(dev)
        mlp = torch.randn(1, L, 2 * F, generator=g).half().to(dev)

        def alle():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                r1 = gate_res.anwenden(xres.clone(), gate, lin_a, attn)
                r2 = gate_res.anwenden_swiglu(xres.clone(), gate, lin_b, attn, mlp)
                r3 = ln_mod.anwenden(xres, scale, shift, lin_c, 1e-6)
            return r1, r2, r3
        a = alle()
        n_p = w8a8.paneele_einbauen(m_alle)
        c = alle()
        w8a8.paneele_ausbauen(m_alle)
        d = alle()
        ok = all(u is not None and bool((u == v).all()) and bool((u == w).all()) for u, v, w in zip(a, c, d))
        aus(f"  L={L:5d}: {n_p} Schichten als Paneele, anwenden / anwenden_swiglu / ln_mod: {pruefe(f'fusion L={L}', ok)}")
        del lin_a, lin_b, lin_c, m_alle
        torch.cuda.empty_cache()
    w8a8.AKTIV = False


# ------------------------------------------------------------------------------------------------------------ FLUX.2
def flux2():
    import ln_mod
    import qk_rope
    from musubi_tuner.flux_2 import flux2_models, flux2_utils
    device = torch.device("cuda:0")
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        cfg = json.load(f)
    import modelle
    m = modelle.flux2_pfade(cfg)
    info = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
    modell = flux2_utils.load_flow_model(device, info, m["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    n_w8 = w8a8.einbauen(modell, danach_fp16=True, had=True)
    flux2_models.FT_QK_ROPE, flux2_models.FT_LN_MOD = qk_rope.anwenden, ln_mod.anwenden
    flux2_models.FT_GATE_RES, flux2_models.FT_SWIGLU_RES = gate_res.anwenden, gate_res.anwenden_swiglu
    n_p = w8a8.paneele_einbauen(modell)
    aus(f"FLUX.2 {m['model_version']}: {n_w8} Linear-Schichten int8 (rotiert), {n_p} als Paneele; frei "
        f"{torch.cuda.mem_get_info(0)[0] / 2 ** 30:.1f} GB")
    w8a8.AKTIV, w8a8.GLATT = True, False
    faelle = [("Lauf-Sheet 1024 px", 1024, False), ("Aktions-Sheet 1024 px mit Referenz", 1024, True), ("2048 px", 2048, False)]
    for stufe, turbo in (("speed", False), ("superspeed", True)):
        flash_gfx906.TURBO = turbo
        for name, groesse, ref in faelle[:1] if KURZ else faelle:
            g = torch.Generator(device="cpu").manual_seed(0)
            lat = groesse // 16
            x, x_ids = flux2_utils.prc_img(torch.randn(1, 128, lat, lat, generator=g).to(device))
            ctx, ctx_ids = flux2_utils.prc_txt((torch.randn(1, 512, 7680, generator=g) * 0.1).to(device))
            if ref:
                r, r_ids = flux2_utils.pack_control_latent([torch.randn(128, lat, lat, generator=g)])
                x, x_ids = torch.cat((x, r.to(device)), dim=1), torch.cat((x_ids, r_ids.to(device)), dim=1)
            t_vec = torch.full((1,), 0.5, device=device)

            def lauf():
                with torch.no_grad(), flux2_utils._ft_autocast(x):
                    return modell(x=x, x_ids=x_ids, timesteps=t_vec, ctx=ctx, ctx_ids=ctx_ids, guidance=None)
            messen(f"  {stufe:10s} {name:36s}", modell, lauf)
            del x, ctx
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------------ FLUX 3
def flux3():
    import flux3_klein as f3
    import ln_mod
    import modelle
    import qk_rope
    from musubi_tuner.flux_2 import flux2_models, flux2_utils
    device = torch.device("cuda:0")
    ordner = modelle.pfade("flux3-image-klein")["flux3-image-klein"]
    modell = f3.laden(os.path.join(ordner, "model.safetensors"), device, torch.float32)
    n_w8 = w8a8.einbauen(modell, danach_fp16=True, praefixe=f3.BLOCK_PRAEFIXE, had=True)
    n_p = w8a8.paneele_einbauen(modell)
    for m in modell.modules():
        if getattr(m, "_w8_eingebaut", False):
            m.weight.data = torch.empty(0, dtype=torch.float16, device=device)
    f3.fp16_sicher(modell)
    torch.cuda.empty_cache()
    flux2_models.FT_QK_ROPE, flux2_models.FT_LN_MOD = qk_rope.anwenden, ln_mod.anwenden
    flux2_models.FT_GATE_RES, flux2_models.FT_SWIGLU_RES = gate_res.anwenden, gate_res.anwenden_swiglu
    aus(f"FLUX 3 Klein: {n_w8} Linear-Schichten int8 (rotiert), {n_p} als Paneele; frei "
        f"{torch.cuda.mem_get_info(0)[0] / 2 ** 30:.1f} GB")
    flash_gfx906.waehle("v7")
    w8a8.AKTIV, w8a8.GLATT = True, False
    g = torch.Generator(device="cpu").manual_seed(0)
    for n_text in (240,) if KURZ else (240, 80, 560):
        ctx = torch.randn(1, n_text, f3.TEXT_DIM, generator=g).to(device)
        ctx_ids = f3.text_ids(n_text, device)[None]
        x = f3.rauschen(64, 64, 11).to(device)
        x_ids = f3.bild_ids(64, 64, device)[None]

        def lauf():
            with torch.no_grad(), flux2_utils._ft_autocast(x):
                return modell(x[None], x_ids, ctx, ctx_ids, 0.5, t_ref=0.45)
        for stufe, turbo in (("speed", False), ("superspeed", True)):
            flash_gfx906.TURBO = turbo
            messen(f"  {stufe:10s} 1024 px, {n_text:3d} Text-Token", modell, lauf)


# ---------------------------------------------------------------------------------------------------------- Ideogram
def ideogram():
    import ideogram46 as ig
    import modelle
    device = torch.device("cuda:0")
    ordner = modelle.pfade("ideogram-4.6-dev")["ideogram-4.6-dev"]
    modell = ig.laden(ordner, device)
    n_w8 = w8a8.einbauen(modell, danach_fp16=True, praefixe=ig.BLOCK_PRAEFIXE, had=True)
    for m in modell.modules():
        if getattr(m, "_w8_eingebaut", False):
            m.weight.data = torch.empty(0, dtype=torch.float16, device=device)
    ig.w13_verbinden(modell)
    frei0 = torch.cuda.mem_get_info(0)[0]
    n_p = w8a8.paneele_einbauen(modell)
    torch.cuda.empty_cache()
    aus(f"Ideogram 4.6: {n_w8} Linear-Schichten int8 (rotiert), {n_p} Module als Paneele (mit Sichten w1/w3); frei "
        f"vorher {frei0 / 2 ** 30:.1f} GB, mit Paneelen {torch.cuda.mem_get_info(0)[0] / 2 ** 30:.1f} GB")
    flash_gfx906.waehle("v7")
    w8a8.AKTIV, w8a8.GLATT = True, False
    gh = gw = 64
    n_text = 300
    g = torch.Generator(device="cpu").manual_seed(0)
    llm = torch.randn(n_text, ig.LLM_DIM, generator=g)
    pos, _ = ig.positionen(n_text, gh, gw, [])
    cos, sin = ig.mrope(pos, device)
    zz = torch.randn(gh * gw, ig.IN_KANAELE, generator=g).to(device)

    def lauf():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            basis = ig.bedingung(modell, llm, None, n_text, 0, gh * gw)
            return ig.vorwaerts(modell, zz, basis, n_text, cos, sin, 0.5)
    for stufe, turbo in (("speed", False), ("superspeed", True)):
        flash_gfx906.TURBO = turbo
        messen(f"  {stufe:10s} 1024 px, L {gh * gw + n_text}", modell, lauf)


# --------------------------------------------------------------------------------------------------------------- Wan
def wan():
    import wan_dit
    import wan_fusion
    import wan_fusion_profil as wp
    dev = torch.device("cuda:0")
    blk = wp.mach_block()
    n_had = w8a8.hadamard_einbauen(blk, ("self_attn.", "cross_attn.", "ffn."))
    n_p = w8a8.paneele_einbauen(blk)
    aus(f"Wan-5B-Block (Zufallsgewichte): {n_had} Schichten rotiert, {n_p} als Paneele")
    flash_gfx906.waehle("v7")
    wan_dit.FUSION, w8a8.AKTIV = True, True

    def danach():   # die verketteten q/k/v-Saetze haengen am Layout: neu bilden lassen
        for m in blk.modules():
            if hasattr(m, "_qkv8"):
                del m._qkv8
    for stufe, turbo in (("speed", False), ("superspeed", True)):
        flash_gfx906.TURBO = turbo
        for name, (f_, h_, w_) in (("720p, 33 Frames", (9, 22, 40)), ("720p, 81 Frames", (21, 22, 40))):
            L = f_ * h_ * w_
            torch.manual_seed(1)
            x = torch.randn(1, L, 3072, device=dev)
            e0 = torch.randn(1, 6, 3072, device=dev) * 0.1
            ctx = torch.randn(1, 512, 3072, device=dev)
            cos, sin = wan_dit.rope_winkel(f_, h_, w_, device=dev)

            def lauf():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    return blk(x.clone(), e0, cos, sin, ctx)
            messen(f"  {stufe:10s} {name} (L {L})", blk, lauf, wdh=5, danach=danach)
    # Bild-zu-Video: die ersten n0 Token (erstes Latent-Frame) mit eigener Zeitstufe, e0 = (n0, e0_erstes, e0_rest)
    f_, h_, w_ = 9, 22, 40
    L, n0 = f_ * h_ * w_, h_ * w_
    torch.manual_seed(2)
    x = torch.randn(1, L, 3072, device=dev)
    e0a, e0b = torch.randn(1, 6, 3072, device=dev) * 0.1, torch.randn(1, 6, 3072, device=dev) * 0.1
    ctx = torch.randn(1, 512, 3072, device=dev)
    cos, sin = wan_dit.rope_winkel(f_, h_, w_, device=dev)

    def lauf_i2v():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return blk(x.clone(), (n0, e0a, e0b), cos, sin, ctx)
    messen(f"  superspeed Bild-zu-Video 33 Frames (L {L}, erstes Frame {n0} Token)", blk, lauf_i2v, wdh=5, danach=danach)
    assert wan_fusion.AN


# ----------------------------------------------------------------------------------------------------------- LongCat
def longcat():
    import longcat_avatar as la
    import longcat_block_profil as lp
    dev = lp.DEV
    T, H, W = lp.T, lp.H, lp.W
    L = T * H * W
    blk = lp._block_zufall()
    n8 = 0
    for name, m in list(blk.named_modules()):
        if la.INT8_SCHICHTEN.match("blocks.0." + name + ".weight"):
            la._int8_setzen(m, m.weight.data, dev, True)
            n8 += 1
    for n, p in blk.named_parameters():
        if la.FP16_GEWICHTE.search(n):
            p.data = p.data.half()
    n_p = w8a8.paneele_einbauen(blk)
    n32, sp = la.fp32_ausgaenge(blk), la.speicher_sparen(blk)
    lp._lora_einbauen(blk, original=False)
    torch.cuda.empty_cache()
    aus(f"LongCat-Avatar-Block (Zufallsgewichte): {n8} Linear-Schichten int8 (rotiert), {n_p} als Paneele, "
        f"fp32-Ausgaenge {n32}, speicher_sparen {sp}, LoRA fp16; L {L}")
    torch.manual_seed(1)
    x = torch.randn(1, L, 4096, device=dev)
    y = torch.randn(1, 51, 4096, device=dev)
    t = torch.randn(1, T, 512, device=dev)
    aud = torch.randn(T, 32, 768, device=dev)

    def lauf():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return blk(x, y, t, [51], (T, H, W), 1, audio_hidden_states=aud)
    flash_gfx906.waehle("v7")
    w8a8.AKTIV, w8a8.GLATT = True, False
    for stufe, turbo in (("speed", False), ("superspeed", True)):
        flash_gfx906.TURBO = turbo
        messen(f"  {stufe:10s} Block", blk, lauf, wdh=2)


# -------------------------------------------------------------------------------------------------------------- Bild
def bild():
    import gc

    import numpy as np
    from PIL import Image

    import test_referenz as tr
    worker, flux2_utils, vae_schnell = tr.worker, tr.flux2_utils, tr.vae_schnell
    device = torch.device("cuda:0")
    with open(os.path.join(tr.CONF, "config.json"), encoding="utf-8-sig") as f:
        mc = json.load(f)["model"]
    info = flux2_utils.FLUX2_MODEL_INFO[mc["model_version"]]
    te = flux2_utils.load_text_embedder(info, mc["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    cache = {}

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te
    prompt = tr.VORLAGE.format(tr.FIGUREN["zauberer"])
    ae = vae_schnell.Vae(flux2_utils.load_ae(mc["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, mc["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    n_w8 = w8a8.einbauen(modell, danach_fp16=True, had=True)
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2, mc["dit"])
    loras = tr.lora_aufloesen(tr.ENDSTAND)
    aus(f"FLUX.2 {mc['model_version']} ueber worker.erzeuge: {n_w8} Linear-Schichten int8 (rotiert), LoRA {tr.ENDSTAND}, "
        f"1024 px, 20 Schritte, Guidance 5, Seed 11")
    os.makedirs(AUS, exist_ok=True)
    bilder, zeiten = {}, {}
    for name, pan in (("zeilen", False), ("paneele", True), ("zeilen2", False), ("paneele2", True)):
        schalter.setze([], "merge")   # LoRA heraus, Layout wechseln; erzeuge mergt neu (Merge-Weg mit dem Layout)
        n = layout(modell, pan)
        p, z = zaehle(modell)
        for stufe in ("speed", "superspeed"):
            flash, turbo, vae = tr.STUFEN[stufe]
            ziel = os.path.join(AUS, f"bild_{stufe}_{name}.png")
            t = {"task_id": f"{stufe}_{name}", "prompt": prompt, "negative_prompt": "", "seed": 11, "width": 1024,
                 "height": 1024, "steps": 20, "guidance": 5.0, "loras": loras, "ref_images": [], "vae": vae,
                 "flash": flash, "out_path": ziel, "meta": {"test": "w8a8_paneele", "layout": name}}
            if turbo:
                t["turbo"] = turbo
            gc.collect()
            torch.cuda.empty_cache()
            erg = worker.erzeuge(t, tr.KeinServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=False)
            p2, z2 = zaehle(modell)
            bilder[(stufe, name)] = np.asarray(Image.open(ziel).convert("RGB")).copy()
            zeiten[(stufe, name)] = erg["meta"]["timings"]["denoise_s"]
            aus(f"  {name:8s} {stufe:10s}: Entrauschen {zeiten[(stufe, name)]:6.2f} s, LoRA {erg['meta']['timings'].get('lora_hook')}, "
                f"Module Paneele/Zeilen vor dem Auftrag {p}/{z}, danach {p2}/{z2} (umgestellt {n})")
    for stufe in ("speed", "superspeed"):
        a = bilder[(stufe, "zeilen")]
        ok = all(bool((bilder[(stufe, nm)] == a).all()) for nm in ("paneele", "zeilen2", "paneele2"))
        tz = min(zeiten[(stufe, "zeilen")], zeiten[(stufe, "zeilen2")])
        tp = min(zeiten[(stufe, "paneele")], zeiten[(stufe, "paneele2")])
        aus(f"{stufe:10s}: bisher {tz:6.2f} s | Paneele {tp:6.2f} s (-{(1 - tp / tz) * 100:.1f} %), Bild Pixel fuer Pixel "
            f"{pruefe('bild ' + stufe, ok)}")


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    flash_gfx906.pruefe_geraet(device)
    aus(f"W8A8 mit eigenem GEMM (eingebaut), Teil {TEIL}, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}, "
        f"FT_W8_PANEELE={os.environ.get('FT_W8_PANEELE', '(1)')}")
    g8.frei_pruefen(28.0)
    rb = ctypes.CDLL(os.path.join(os.environ["HIP_PATH"], "bin", "rocblas.dll"))
    assert rb.rocblas_set_atomics_mode(vp(torch.cuda.current_blas_handle()), ctypes.c_int(0)) == 0
    {"einheit": einheit, "flux2": flux2, "flux3": flux3, "ideogram": ideogram, "wan": wan, "longcat": longcat,
     "bild": bild}[TEIL]()
    flash_gfx906.TURBO, w8a8.AKTIV = False, False
    aus(f"\n{TEIL}: " + ("alles bitgleich" if not FEHLER else f"{len(FEHLER)} ABWEICHUNGEN: {FEHLER}"))
    os.makedirs(AUS, exist_ok=True)
    with open(os.path.join(AUS, f"ergebnis_{TEIL}.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(ZEILEN) + "\n")
    return 1 if FEHLER else 0


if __name__ == "__main__":
    sys.exit(main())
