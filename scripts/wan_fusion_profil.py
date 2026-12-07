r"""Zeitanteile eines Wan-5B-Blocks (07.12.2026): ein Block mit Zufallsgewichten in 720p/33 Frames (L 7920), jeder
Abschnitt von Block.forward einzeln mit Synchronisierung gemessen, fuer hd (fp16 + v7) und superspeed (W8A8 + Turbo).
Zeigt, was ausser GEMM und Attention je Durchlauf Zeit kostet (Grundlage fuer scripts\wan_fusion.py).
Start: scripts\mi50_vllm_vorabtest.ps1 -Karte 1 -Skript wan_fusion_profil.py [-Teile fusion]"""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402
import wan_dit  # noqa: E402

DEV = "cuda:0"
F_, H_, W_ = 9, 22, 40


def mach_block():
    torch.manual_seed(0)
    with torch.device("meta"):
        b = wan_dit.Block(3072, 14336, 24)
    b = b.to_empty(device=DEV)
    with torch.no_grad():
        for n, p in b.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.02)
            elif "norm" in n:
                p.normal_(1, 0.1)
            elif n == "modulation":
                p.normal_(0, 0.1)
            else:
                p.normal_(0, 0.02)
    w8a8.einbauen(b, danach_fp16=True, praefixe=("self_attn.", "cross_attn.", "ffn."))
    return b.eval().requires_grad_(False)


class Uhr:
    def __init__(self):
        self.t, self.z = {}, None

    def __call__(self, name):
        torch.cuda.synchronize()
        jetzt = time.perf_counter()
        if self.z is not None:
            self.t[self.z[0]] = self.t.get(self.z[0], 0.0) + (jetzt - self.z[1]) * 1000
        self.z = (name, jetzt) if name else None


def block_abschnitte(blk, x, e0, cos, sin, ctx, u):
    sa, ca = blk.self_attn, blk.cross_attn
    b, s, c = x.shape
    u("mod")
    e = (blk.modulation.float() + e0).unsqueeze(2).unbind(1)
    u("ln_mod 1")
    h = F.layer_norm(x, (c,), eps=blk.eps) * (1 + e[1]) + e[0]
    u("GEMM q/k/v")
    q, k, v = sa.q(h), sa.k(h), sa.v(h)
    u("RMSNorm q/k")
    q, k = sa.norm_q(q), sa.norm_k(k)
    u("RoPE q/k")
    q = wan_dit.rope(q.view(b, s, sa.heads, sa.hd), cos, sin)
    k = wan_dit.rope(k.view(b, s, sa.heads, sa.hd), cos, sin)
    u("Attention self")
    o = wan_dit.attention(q, k, v.view(b, s, sa.heads, sa.hd))
    u("GEMM o")
    y = sa.o(o)
    u("gate_res 1")
    x = x + y.float() * e[2]
    u("LayerNorm 3")
    h = F.layer_norm(x, (c,), blk.norm3.weight.float(), blk.norm3.bias.float(), blk.eps)
    u("GEMM cross q")
    q = ca.q(h)
    u("RMSNorm cross q")
    q = ca.norm_q(q).view(b, -1, ca.heads, ca.hd)
    u("cross k/v (512)")
    kk = ca.norm_k(ca.k(ctx)).view(b, -1, ca.heads, ca.hd)
    vv = ca.v(ctx).view(b, -1, ca.heads, ca.hd)
    u("Attention cross")
    o = wan_dit.attention(q, kk, vv)
    u("GEMM cross o")
    y = ca.o(o)
    u("Residual cross")
    x = x + y.float()
    u("ln_mod 2")
    h = F.layer_norm(x, (c,), eps=blk.eps) * (1 + e[4]) + e[3]
    u("GEMM ffn 0")
    y = blk.ffn[0](h)
    u("GELU")
    y = blk.ffn[1](y)
    u("GEMM ffn 2")
    y = blk.ffn[2](y)
    u("gate_res 2")
    x = x + y.float() * e[5]
    u(None)
    return x


def modell_teile():
    r"""Echter DiT: ganzer Durchlauf je Stufe ohne/mit Schichtfusion (scripts\wan_fusion.py), Zeit und Abweichung."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "api"))
    dev = torch.device(DEV)
    flash_gfx906.pruefe_geraet(dev)
    frei, ges = torch.cuda.mem_get_info()
    print(f"Karte: {torch.cuda.get_device_name()} frei {frei / 1e9:.1f} / {ges / 1e9:.1f} GB")
    if ges - frei > 3e9:
        sys.exit("Karte belegt - Abbruch")
    t0 = time.time()
    m = wan_dit.dit_laden(r"D:\models\wan22-ti2v-5b", dev, torch.float32)
    w8a8.einbauen(m, danach_fp16=True, praefixe=("blocks.",))
    torch.cuda.empty_cache()
    print(f"DiT geladen {time.time() - t0:.0f} s, belegt {torch.cuda.memory_allocated() / 2**30:.1f} GB")
    torch.manual_seed(0)
    x = torch.randn(48, F_, 2 * H_, 2 * W_, device=dev)
    ctx = torch.randn(1, 40, 4096, device=dev) * 0.1

    import ctypes  # wie api\worker.rocblas_ohne_atomics (ohne den ganzen Worker zu laden), wie in api\test_wan.py
    rb = ctypes.CDLL(os.path.join(os.environ["HIP_PATH"], "bin", "rocblas.dll"))
    assert rb.rocblas_set_atomics_mode(ctypes.c_void_p(torch.cuda.current_blas_handle()), ctypes.c_int(0)) == 0

    def lauf(n=3):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            c = m.text(ctx)
            y = m(x, 500.0, c)
            m(x, 500.0, c)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                m(x, 500.0, c)
            torch.cuda.synchronize()
        return y, (time.perf_counter() - t0) / n

    for stufe, flash, turbo, w8 in (("alt", "alt", False, False), ("hd", "v7", False, False),
                                    ("speed", "v7", False, True), ("superspeed", "v7", True, True)):
        flash_gfx906.waehle(flash)
        flash_gfx906.TURBO, w8a8.AKTIV = turbo, w8
        wan_dit.FUSION = False
        y0, t0 = lauf()
        wan_dit.FUSION = True
        y1, t1 = lauf()
        d = (y1 - y0).float()
        rel = (d.norm() / y0.float().norm()).item()
        cos_ = F.cosine_similarity(y1.flatten().float(), y0.flatten().float(), dim=0).item()
        print(f"{stufe:10s} ohne Fusion {t0:5.2f} s, mit {t1:5.2f} s ({t0 / t1:.2f}x); Ausgabe rel. Abw. {rel:.2e}, "
              f"Kosinus {cos_:.6f}, endlich {bool(torch.isfinite(y1).all())}", flush=True)
    flash_gfx906.TURBO, w8a8.AKTIV = False, False


def main():
    if "modell" in sys.argv[1:]:
        return modell_teile()
    flash_gfx906.pruefe_geraet(torch.device(DEV))
    frei, ges = torch.cuda.mem_get_info()
    print(f"Karte: {torch.cuda.get_device_name()} frei {frei / 1e9:.1f} / {ges / 1e9:.1f} GB")
    if ges - frei > 3e9:
        sys.exit("Karte belegt - Abbruch")
    blk = mach_block()
    L = F_ * H_ * W_
    x = torch.randn(1, L, 3072, device=DEV)
    e0 = torch.randn(1, 6, 3072, device=DEV) * 0.1
    ctx = torch.randn(1, 512, 3072, device=DEV)
    cos, sin = wan_dit.rope_winkel(F_, H_, W_, device=DEV)
    for stufe, turbo, w8 in (("hd", False, False), ("superspeed", True, True)):
        flash_gfx906.waehle("v7")
        flash_gfx906.TURBO, w8a8.AKTIV = turbo, w8
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(2):
                blk(x, e0, cos, sin, ctx)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                blk(x, e0, cos, sin, ctx)
            torch.cuda.synchronize()
            ganz = (time.perf_counter() - t0) / 3 * 1000
            u = Uhr()
            for _ in range(3):
                block_abschnitte(blk, x, e0, cos, sin, ctx, u)
        print(f"\n=== {stufe}: Block am Stueck {ganz:.1f} ms (x 30 = {ganz * 30 / 1000:.2f} s je Durchlauf) ===")
        summe = sum(u.t.values()) / 3
        rest = 0.0
        for n, t in u.t.items():
            t /= 3
            if not (n.startswith("GEMM") or n.startswith("Attention")):
                rest += t
            print(f"{n:18s} {t:7.2f} ms  {100 * t / summe:5.1f} %")
        print(f"{'Summe':18s} {summe:7.2f} ms; davon ausser GEMM/Attention {rest:.1f} ms ({100 * rest / summe:.0f} %)")
    flash_gfx906.TURBO, w8a8.AKTIV = False, False



def pruefen():
    """Ein Block (Zufallsgewichte): Aenderung des Residualstroms (x_aus - x_ein) je Weg gegeneinander, und die
    int8-Teilschritte einzeln gegen den PyTorch-Weg."""
    import wan_fusion
    flash_gfx906.pruefe_geraet(torch.device(DEV))
    blk = mach_block()
    L = F_ * H_ * W_
    torch.manual_seed(1)
    x = torch.randn(1, L, 3072, device=DEV)
    e0 = torch.randn(1, 6, 3072, device=DEV) * 0.1
    ctx = torch.randn(1, 512, 3072, device=DEV)
    cos, sin = wan_dit.rope_winkel(F_, H_, W_, device=DEV)
    flash_gfx906.waehle("v7")
    flash_gfx906.TURBO = False

    def delta(fusion, w8):
        wan_dit.FUSION, w8a8.AKTIV = fusion, w8
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return blk(x.clone(), e0, cos, sin, ctx) - x

    def rel(a, b):
        return ((a - b).norm() / b.norm()).item()

    d = {(f, w): delta(f, w) for f in (False, True) for w in (False, True)}
    print(f"fp16: fusion gegen ohne {rel(d[True, False], d[False, False]):.2e}")
    print(f"int8: fusion gegen ohne {rel(d[True, True], d[False, True]):.2e}")
    print(f"int8 ohne gegen fp16 ohne {rel(d[False, True], d[False, False]):.2e} (Rauschen W8A8)")
    print(f"int8 ohne, 2. Lauf {rel(delta(False, True), d[False, True]):.2e} (Wiederholbarkeit)")

    # Teilschritte int8
    w8a8.AKTIV = True
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        e = (blk.modulation.float() + e0).unsqueeze(2).unbind(1)
        ev = [t.reshape(3072) for t in e]
        x2 = x.view(L, 3072)
        h = F.layer_norm(x, (3072,), eps=blk.eps) * (1 + e[1]) + e[0]
        r = blk.self_attn.q(h)[0]
        sa = blk.self_attn
        w8, sw, b = wan_fusion._qkv8(sa)
        h8, hs = wan_fusion.ln_ab(x2, blk.eps, 1 + ev[1], ev[0], True)
        q = wan_fusion._dequant(w8a8.gemm_i8(h8, w8), hs, sw, b)[:, :3072]
        print(f"ln_ab + qkv-GEMM gegen PyTorch (q): {rel(q.float(), r.float()):.2e}")
        x8r, sxr = w8a8.quant_akt(h[0].contiguous())
        print(f"  int8 gleich: {(x8r == h8).float().mean().item():.6f}, Skalen rel {rel(hs, sxr):.2e}")
        qr = wan_dit.rope(sa.norm_q(r).view(1, L, 24, 128), cos, sin).reshape(L, 3072)
        qf = wan_fusion.rms_rope(r.contiguous(), sa.norm_q.weight, sa.norm_q.eps, cos, sin)
        print(f"rms_rope gegen PyTorch: {rel(qf.float(), qr.half().float()):.2e}")
        f0, f2 = blk.ffn[0], blk.ffn[2]
        h = F.layer_norm(x, (3072,), eps=blk.eps) * (1 + e[4]) + e[3]
        yr = f2(blk.ffn[1](f0(h)))[0]
        l0, l2 = wan_fusion._int8(f0), wan_fusion._int8(f2)
        h8, hs = wan_fusion.ln_ab(x2, blk.eps, 1 + ev[4], ev[3], True)
        g8, gs = wan_fusion.gelu_quant(w8a8.gemm_i8(h8, l0[0]), hs, l0[1], l0[2])
        yf = wan_fusion._dequant(w8a8.gemm_i8(g8, l2[0]), gs, l2[1], l2[2])
        print(f"FFN gegen PyTorch: {rel(yf.float(), yr.float()):.2e}")
        g = blk.ffn[1](f0(h))[0]
        g8r, gsr = w8a8.quant_akt(g.contiguous())
        print(f"  GELU-int8 gleich: {(g8r == g8).float().mean().item():.6f}, Skalen rel {rel(gs, gsr):.2e}")
        # Attention mit v als Sicht in qkv gegen dicht
        qkv = torch.randn(L, 3 * 3072, device=DEV, dtype=torch.float16)
        qq, kq, vq = (qkv[:, i * 3072:(i + 1) * 3072].reshape(1, L, 24, 128).transpose(1, 2) for i in range(3))
        for tur in (False, True):
            flash_gfx906.TURBO = tur
            a = flash_gfx906.sdpa_fa(qq, kq, vq)
            b_ = flash_gfx906.sdpa_fa(qq.contiguous(), kq.contiguous(), vq.contiguous())
            print(f"Attention Sichten gegen dicht (Turbo {tur}): {rel(a.float(), b_.float()):.2e}")
        flash_gfx906.TURBO = False
        # Ausgangsschicht o mit Gate: res_i8 gegen PyTorch
        o = torch.randn(L, 3072, device=DEV, dtype=torch.float16)
        xr = x2 + sa.o(o[None])[0].float() * ev[2]
        xf = x2.clone()
        wan_fusion._ausgang(sa.o, o, xf, ev[2])
        print(f"o + Gate + Residual gegen PyTorch (Aenderung): {rel(xf - x2, xr - x2):.2e}")
        # Cross-Attention-Teil
        ca = blk.cross_attn
        h = F.layer_norm(x, (3072,), blk.norm3.weight.float(), blk.norm3.bias.float(), blk.eps)
        yr = ca(h, ctx)[0].float()
        q = wan_fusion._dequant(w8a8.gemm_i8(*wan_fusion.ln_ab(x2, blk.norm3.eps, blk.norm3.weight.float(),
                                                                 blk.norm3.bias.float(), True)[:1],
                                             wan_fusion._int8(ca.q)[0]) if False else w8a8.gemm_i8(
            wan_fusion.ln_ab(x2, blk.norm3.eps, blk.norm3.weight.float(), blk.norm3.bias.float(), True)[0],
            wan_fusion._int8(ca.q)[0]), wan_fusion.ln_ab(x2, blk.norm3.eps, blk.norm3.weight.float(),
                                                         blk.norm3.bias.float(), True)[1],
            wan_fusion._int8(ca.q)[1], wan_fusion._int8(ca.q)[2])
        qr = ca.q(h)[0]
        print(f"cross q (ln_ab norm3 + GEMM) gegen PyTorch: {rel(q.float(), qr.float()):.2e}")
        q = wan_fusion.rms_rope(q, ca.norm_q.weight, ca.norm_q.eps)
        kk, vv = wan_fusion._kreuz_kv(ca, ctx)
        oc = flash_gfx906.sdpa_fa(q.view(1, L, 24, 128).transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2))
        yf = ca.o(oc.transpose(1, 2).reshape(1, L, 3072))[0].float()
        print(f"cross-Attention gesamt gegen PyTorch: {rel(yf, yr):.2e}")
    w8a8.AKTIV = False


if __name__ == "__main__" and "pruefen" in sys.argv[1:]:
    pruefen()
    sys.exit(0)


if __name__ == "__main__":
    main()
