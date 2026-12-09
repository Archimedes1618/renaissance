r"""FLUNG 8B (black-forest-labs/flung-8b) auf gfx906: Machbarkeitsmessung, 09.12.2026.

Laedt das Modell mit dem Referenzcode von BFL (modeling_flung.py / generation_flung.py aus dem Hugging-Face-Cache,
vorher gelesen: reines PyTorch) und misst auf einer Karte:
  ref   fp16-Gewichte, fp16-Autocast (gfx906 hat kein bf16; der Referenzcode rechnet unter bf16-Autocast)
  w8a8  wie ref, aber alle Linear der 34 Bloecke int8 (scripts\w8a8.py, rocBLAS)
Je Modus: eine Chat-Antwort (Antworttext, Bloecke, Forwards je Block, Zeit), dazu Einzelzeiten fuer einen
Forward (128 Token) und fuer die saubere Schaetzung (top-p ueber das Vokabular + Erwartung ueber die Einbettungen).

Start (Karte frei):  $env:FT_FLASH = "1"; scripts\auf_karte.ps1 -Karte 0 -Skript flung_probe.py [-Teile ref,w8a8]
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w8a8  # noqa: E402

FRAGEN = [
    "A train leaves at 9:40 and arrives at 13:15. How long is the trip in minutes?",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def synchron():
    torch.cuda.synchronize()
    return time.time()


def laden(device):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    import transformers.modeling_utils as tmu

    tmu.caching_allocator_warmup = lambda *a, **k: None  # reserviert sonst den ganzen Speicher am Stueck
    pfad = snapshot_download("black-forest-labs/flung-8b", local_files_only=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(pfad, trust_remote_code=True)
    modell = AutoModel.from_pretrained(pfad, trust_remote_code=True, dtype=torch.float16,
                                       device_map={"": device}).eval()
    # Referenzcode: CUDA-Autocast bf16. gfx906 hat kein bf16 -> fp16 (int8-Schichten laufen nur unter fp16)
    modell._autocast = lambda dev: torch.autocast("cuda", dtype=torch.float16)
    log(f"geladen in {time.time() - t0:.0f} s, belegt {torch.cuda.memory_allocated(device) / 2**30:.1f} GB")
    return modell, tok


QKROPE = [False]
NUCLEUS = {"aufrufe": 0, "dicht": 0}
FUSION = [False]


def residual_fp32(modell):
    """Residual-Strom in fp32 (wie bei LongCat): Die Schichtausgaben bleiben klein (< 100), die Summe ueber 34 Bloecke
    ueberschreitet bei einzelnen Token aber den fp16-Bereich (gesehen ab Block 25). GEMMs bleiben fp16/int8."""
    blk = type(modell.blocks[0])
    m = sys.modules[blk.__module__]

    def forward(self, x, c, pe, attn_mask=None, past_kv=None, return_kv=False):
        if FUSION[0]:
            import flung_kernel
            r = flung_kernel.block_fusioniert(self, m, x, c, pe, attn_mask, past_kv, return_kv)
            if r is not None:
                return r
        x = x.float()
        shift1, scale1, gate1 = self.mod1(c)
        h = m.layernorm_modulation(x, scale1, shift1, m.LN_EPS)
        if QKROPE[0] and x.shape[0] == 1:  # scriptslung_kernel.py: RMSNorm + RoPE + Umordnen als ein Kernel
            import flung_kernel
            qkv = self.attn.qkv(h)
            n = qkv.shape[1]
            if not hasattr(self, "_s_qk"):
                self._s_qk = (self.attn.norm.query_norm.scale.detach().float().contiguous(),
                              self.attn.norm.key_norm.scale.detach().float().contiguous())
            q, k, v = flung_kernel.qk_norm_rope(qkv.reshape(n, -1).half(), self.num_heads, self.head_dim,
                                                *self._s_qk, pe[0, 0].contiguous())
        else:
            q, k, v = self._qkv(h, pe)
        cur_kv = (k, v)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        x = x + gate1.float() * self.attn.proj(m._sdpa(q, k, v, attn_mask)).float()
        shift2, scale2, gate2 = self.mod2(c)
        h = m.layernorm_modulation(x, scale2, shift2, m.LN_EPS)
        x = x + gate2.float() * self.mlp(h).float()
        return (x, cur_kv) if return_kv else x

    blk.forward = forward


def zeit_einmal(modell):
    """Zeitbedingung einmal je Block statt je Token: Beim Sampeln haben alle Token eines Blocks dasselbe sigma (und
    dasselbe t_ref); c wird dann [B, 1, D] und verteilt sich beim Modulieren. Spart die Zeit-MLPs und die
    Modulations-Linears fuer 127 von 128 Zeilen. Ergebnis gleich (gleiche Rechnung je Zeile)."""
    orig = modell._time_cond

    def _time_cond(t, t_ref):
        if t.dim() == 2 and bool((t == t[:, :1]).all()) and (
                t_ref is None or bool((t_ref == t_ref[:, :1]).all())):
            if FUSION[0]:
                import flung_kernel as fk
                fk.setze_zeit(t, t_ref)  # Modulations-Cache je Zeitpaar
                if fk.GEFALTET[0]:
                    if fk.bekannt(fk.ZEIT[0]):  # Modulation kommt aus der Tabelle; c wird nicht gebraucht
                        return torch.zeros(t.shape[0], 1, modell.d_model, device=t.device, dtype=torch.float16)
                    log("unbekanntes Zeitpaar", fk.ZEIT[0], "- Modulationsgewichte zurueck auf die Karte")
                    fk.entfalten(modell)
            return orig(t[:, :1], None if t_ref is None else t_ref[:, :1])
        if FUSION[0]:
            import flung_kernel as fk
            fk.ZEIT[0] = None
            if fk.GEFALTET[0]:
                fk.entfalten(modell)
        return orig(t, t_ref)

    _time_cond.__orig__ = orig
    modell._time_cond = _time_cond


def nucleus_topk(gen_mod, k=512):
    """top-p ueber Top-k statt Sortierung des ganzen Vokabulars (152k je Token und Schritt). Gleiche Maske, solange
    die Masse p innerhalb der k groessten Logits erreicht wird (bei temperature 0.3 fast immer); sonst der
    Originalweg fuer diesen Aufruf. Die Erwartung ueber die Einbettungen laeuft dann nur ueber die Kandidaten."""
    orig = gen_mod.clean_estimate

    def clean_estimate(model, logits, temperature, top_p):
        lg = logits.float() / temperature
        werte, idx = lg.topk(k, dim=-1)
        voll = torch.logsumexp(lg, dim=-1, keepdim=True)
        drop = (werte - voll).exp().cumsum(dim=-1) > top_p
        NUCLEUS["aufrufe"] += 1
        if not bool(drop[..., -1].all()):  # Masse p nicht in den Top-k: Originalweg
            NUCLEUS["dicht"] += 1
            return orig(model, logits, temperature, top_p)
        drop[..., 1:] = drop[..., :-1].clone()
        drop[..., 0] = False
        n = int((~drop).sum(dim=-1).max())  # groesster Nucleus im Block; nur so viele Einbettungen holen
        werte = werte[..., :n].masked_fill(drop[..., :n], float("-inf"))
        probs = torch.softmax(werte, dim=-1)  # [B, L, n], ausserhalb des Nucleus 0
        w = model._normalized_embed_weight(torch.float16)  # 1,1 GB statt 2,2 GB in fp32
        x = torch.einsum("bln,blnd->bld", probs, w[idx[..., :n]].float())
        return x if model.embed_scale == 1.0 else x * model.embed_scale

    gen_mod.clean_estimate = clean_estimate


def einzelzeiten(modell, tok, device, n=5):
    """Ein Forward ueber einen 128-Token-Block (mit Prompt im K/V-Cache) und eine saubere Schaetzung."""
    import importlib

    gen_mod = importlib.import_module(type(modell).__module__.replace("modeling_flung", "generation_flung"))
    ids = modell.render(tok, [{"role": "user", "content": FRAGEN[0]}]).to(device)
    pad = -ids.numel() % 128
    g = torch.Generator(device=device).manual_seed(1)
    with torch.no_grad(), modell._autocast(device):
        caches = gen_mod.prefill(modell, ids, pad)
        pos = torch.arange(pad + ids.numel(), pad + ids.numel() + 128, device=device)[None]
        x = torch.randn(1, 128, modell.embed_rep_dim, device=device, generator=g)
        # ein echtes Zeitpaar des Samplers (Schritt 10 von 64), damit gefaltete Tabellen greifen
        ts = gen_mod.time_grid(64, device)
        a_ = min(1.0, max(0.0, 1.0 - gen_mod.SDE_GAMMA * (float(ts[10]) - float(ts[11]))))
        s_ = float(ts[10].new_tensor(1.0 - a_ * (1.0 - float(ts[10]))))
        sigma = torch.full((1, 128), s_, device=device)
        t_ref_wert = float(ts[11])
        zeiten, schaetz, abschicken = [], [], []
        for _ in range(n):
            t0 = synchron()
            logits, _, r = modell(x, sigma, self_cond=torch.zeros_like(x), position_ids=pos, decode_caches=caches,
                                  t_ref=torch.full_like(sigma, t_ref_wert), return_flow=True)
            abschicken.append(time.time() - t0)  # CPU-Zeit bis alle Kernel abgeschickt sind
            t1 = synchron()
            gen_mod.clean_estimate(modell, logits, 0.3, 0.9)
            t2 = synchron()
            zeiten.append(t1 - t0)
            schaetz.append(t2 - t1)
    endlich = bool(torch.isfinite(logits).all())
    return {"forward_ms": round(1000 * min(zeiten[1:]), 1), "clean_estimate_ms": round(1000 * min(schaetz[1:]), 1),
            "abschicken_ms": round(1000 * min(abschicken[1:]), 1),
            "logits_finite": endlich, "prompt_tokens": int(ids.numel())}


def diagnose(modell, tok, device):
    """Wo laeuft fp16 ueber? Hooks auf Bloecke und ihre Schichten, ein Forward wie in einzelzeiten."""
    werte = []

    def hook(name):
        def f(_m, _inp, out):
            o = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(o):
                werte.append((name, str(o.dtype).replace("torch.", ""), float(o.detach().float().abs().amax()),
                              bool(torch.isfinite(o).all())))
        return f

    hs = []
    for i, b in enumerate(modell.blocks):
        for name, m in (("qkv", b.attn.qkv), ("proj", b.attn.proj), ("mlp_in", b.mlp[0]), ("mlp_out", b.mlp[2]),
                        ("mod1", b.mod1.lin), ("mod2", b.mod2.lin), ("block", b)):
            hs.append(m.register_forward_hook(hook(f"{i}.{name}")))
    for name in ("input_head", "self_cond_proj", "norm_out", "output_head"):
        m = getattr(modell, name, None)
        if m is not None:
            hs.append(m.register_forward_hook(hook(name)))
    try:
        einzelzeiten(modell, tok, device, n=2)
    finally:
        for h in hs:
            h.remove()
    erster = next((w for w in werte if not w[3]), None)
    log("erster nicht endlicher Wert:", erster)
    for i in range(len(modell.blocks)):
        zeile = {w[0].split(".", 1)[1]: round(w[2]) for w in werte if w[0].startswith(f"{i}.") and w[3]}
        if i < 3 or i % 4 == 0 or i >= len(modell.blocks) - 3:
            log(f"Block {i}: max |x| " + ", ".join(f"{k} {v}" for k, v in zeile.items()))
    return {"erster_nicht_endlich": erster, "werte": werte[:400]}


def profil(modell, tok, device):
    """Zeitanteile eines Schritts (Forward + saubere Schaetzung) ueber Hooks mit synchronize (kostet selbst etwas)."""
    import collections

    summen = collections.defaultdict(float)
    start = {}

    def vor(name):
        def f(_m, _inp):
            torch.cuda.synchronize()
            start[name] = time.time()
        return f

    def nach(name):
        def f(_m, _inp, _out):
            torch.cuda.synchronize()
            summen[name] += time.time() - start.pop(name)
        return f

    ziele = [("self_cond_proj", modell.self_cond_proj), ("time_embed", modell.time_embed),
             ("ref_time_embed", modell.ref_time_embed), ("output_head", modell.output_head),
             ("flow_velocity_head", modell.flow_velocity_head)]
    for b in modell.blocks:
        ziele += [("qkv", b.attn.qkv), ("proj", b.attn.proj), ("mlp_in", b.mlp[0]), ("swiglu", b.mlp[1]),
                  ("mlp_out", b.mlp[2]), ("mod", b.mod1.lin), ("mod", b.mod2.lin), ("block", b)]
    hs = []
    for name, m in ziele:
        hs.append(m.register_forward_pre_hook(vor(f"{name}@{id(m)}")))
        hs.append(m.register_forward_hook(nach(f"{name}@{id(m)}")))
    try:
        e = einzelzeiten(modell, tok, device, n=4)
    finally:
        for h in hs:
            h.remove()
    gesamt = collections.defaultdict(float)
    for k, v in summen.items():
        gesamt[k.split("@")[0]] += v / 4  # 4 Forwards
    teile = {k: round(1000 * v, 1) for k, v in sorted(gesamt.items(), key=lambda kv: -kv[1])}
    rest = gesamt["block"] - sum(gesamt[k] for k in ("qkv", "proj", "mlp_in", "swiglu", "mlp_out", "mod"))
    teile["block_rest (LN, Mod., Attention, RoPE, Residual)"] = round(1000 * rest, 1)
    log("Profil je Forward (ms, mit Sync-Kosten):", json.dumps(teile, ensure_ascii=False))
    log(f"ohne Hooks: Forward {e['forward_ms']} ms, saubere Schaetzung {e['clean_estimate_ms']} ms")
    return {"teile_ms": teile, **e}


def bausteine(modell, tok, device, n=20):
    """Einzelzeiten der Bausteine eines Forwards mit echten Formen (128 Token), je Baustein n Wiederholungen, ohne
    Hooks. Summe ueber 34 Bloecke; Rest = gemessener Forward minus Summe."""
    import torch.nn.functional as F
    m = sys.modules[type(modell.blocks[0]).__module__]
    b = modell.blocks[0]
    D = modell.d_model
    x = torch.randn(1, 128, D, device=device)
    erg = {}

    def mess(name, fn, je_forward):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            fn()
            t0 = synchron()
            for _ in range(n):
                fn()
            t = (synchron() - t0) / n
        erg[name] = round(1000 * t * je_forward, 1)

    h16 = x.half()
    mess("qkv int8", lambda: b.attn.qkv(h16), 34)
    mess("proj int8", lambda: b.attn.proj(h16), 34)
    mess("mlp_in int8", lambda: b.mlp[0](h16), 34)
    g = torch.randn(1, 128, b.mlp[2].in_features, device=device, dtype=torch.float16)
    mess("mlp_out int8", lambda: b.mlp[2](g), 34)
    u = torch.randn(1, 128, 2 * b.mlp[2].in_features, device=device, dtype=torch.float16)
    mess("swiglu", lambda: b.mlp[1](u), 34)
    sc = torch.randn(1, 1, D, device=device)
    mess("layernorm_modulation x2", lambda: m.layernorm_modulation(x, sc, sc, m.LN_EPS), 68)
    q = torch.randn(1, 56, 128, 64, device=device, dtype=torch.float16)
    mess("qknorm+rope", lambda: m.apply_rope(*b.attn.norm(q, q, q),
                                             modell.rope(1, 128, None, device)), 34)
    import flung_kernel
    qkv16 = torch.randn(128, 3 * D, device=device, dtype=torch.float16)
    pe0 = modell.rope(1, 128, None, device)[0, 0].contiguous()
    s1 = torch.ones(64, device=device)
    mess("qknorm+rope kernel", lambda: flung_kernel.qk_norm_rope(qkv16, 56, 64, s1, s1, pe0), 34)
    kv = torch.randn(1, 56, 256, 64, device=device, dtype=torch.float16)
    mess("attention (kv 256)", lambda: F.scaled_dot_product_attention(q, kv, kv), 34)
    mess("residual+gate x2", lambda: x + sc * h16.float(), 68)
    if w8a8.AKTIV:
        h8 = torch.randint(-100, 100, (128, D), device=device, dtype=torch.int8)
        g8 = torch.randint(-100, 100, (128, b.mlp[2].in_features), device=device, dtype=torch.int8)
        mess("gemm_i8 roh: qkv+proj+mlp_in+mlp_out", lambda: (w8a8.gemm_i8(h8, b.attn.qkv._w8),
                                                             w8a8.gemm_i8(h8, b.attn.proj._w8),
                                                             w8a8.gemm_i8(h8, b.mlp[0]._w8),
                                                             w8a8.gemm_i8(g8, b.mlp[2]._w8)), 34)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            c1 = modell._time_cond(torch.full((1, 1), 0.5, device=device), torch.full((1, 1), 0.49, device=device))
        pe1 = modell.rope(1, 128, torch.arange(300, 428, device=device)[None], device)
        kvp = [(torch.randn(1, 56, 128, 64, device=device, dtype=torch.float16),) * 2]
        alt = FUSION[0]
        for f in (False, True):
            FUSION[0] = f
            mess(f"Block komplett ({'fusioniert' if f else 'unfusioniert'}, KV 128+128)",
                 lambda: b(x, c1, pe1, None, kvp[0], True), 34)
        FUSION[0] = alt
    mess("output_head fp16", lambda: modell.output_head(x), 1)
    mess("self_cond_proj fp16", lambda: modell.self_cond_proj(torch.cat([x, x], -1)), 1)
    e = einzelzeiten(modell, tok, device, n=4)
    erg["summe"] = round(sum(erg.values()), 1)
    erg["forward gemessen"] = e["forward_ms"]
    log("Bausteine je Forward (ms):", json.dumps(erg, ensure_ascii=False))
    return erg


def pruefen(modell, tok, device):
    """Fusionierter Kernel gegen den Referenzweg: q, k, v eines Blocks und die saubere Schaetzung."""
    import importlib
    gen_mod = importlib.import_module(type(modell).__module__.replace("modeling_flung", "generation_flung"))
    import flung_kernel
    b = modell.blocks[5]
    h = (torch.randn(1, 128, modell.d_model, device=device) * 3).half()
    pe = modell.rope(1, 128, torch.arange(300, 428, device=device)[None], device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        q0, k0, v0 = b._qkv(h, pe)
        qkv = b.attn.qkv(h)
        sq = b.attn.norm.query_norm.scale.detach().float().contiguous()
        sk = b.attn.norm.key_norm.scale.detach().float().contiguous()
        q1, k1, v1 = flung_kernel.qk_norm_rope(qkv.reshape(128, -1).half(), b.num_heads, b.head_dim, sq, sk,
                                               pe[0, 0].contiguous())
    d = {n: float((a.float() - c.float()).abs().max()) for n, a, c in (("q", q0, q1), ("k", k0, k1), ("v", v0, v1))}
    d["q_max"] = float(q0.float().abs().max())
    # fusionierter Block gegen den unfusionierten int8-Block (gleiche Eingabe, Zeitbedingung je Block)
    if w8a8.AKTIV:
        x = torch.randn(1, 128, modell.d_model, device=device) * 20
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            c = modell._time_cond(torch.full((1, 1), 0.5, device=device), torch.full((1, 1), 0.49, device=device))
            alt = FUSION[0]
            FUSION[0] = False
            y0 = b(x.clone(), c, pe)
            FUSION[0] = True
            y1 = b(x.clone(), c, pe)
            FUSION[0] = alt
        dy = (y1 - y0).float()
        d["block_rel"] = float(dy.norm() / (y0 - x).float().norm())  # relativ zum Beitrag des Blocks
        d["block_max"] = float(dy.abs().max())
    log("qk_norm_rope gegen Referenz, max |Diff|:", json.dumps(d))
    return d


def kopfvergleich(modell, tok, device):
    """Ausgabekopf int8 gegen fp16 auf echten Logits einer Antwort: Anteil gleicher argmax je Token."""
    import importlib
    gen_mod = importlib.import_module(type(modell).__module__.replace("modeling_flung", "generation_flung"))
    kopf = modell.output_head.proj
    gleich, gesamt, maxdiff = 0, 0, 0.0
    orig_fwd = modell.output_head.forward

    def fwd(h):
        global_ = w8a8.AKTIV
        y8 = orig_fwd(h)
        w8a8.AKTIV = False
        y16 = orig_fwd(h)
        w8a8.AKTIV = global_
        nonlocal gleich, gesamt, maxdiff
        gleich += int((y8.argmax(-1) == y16.argmax(-1)).sum())
        gesamt += y8.shape[0] * y8.shape[1]
        maxdiff = max(maxdiff, float((y8.float() - y16.float()).abs().max()))
        return y8
    modell.output_head.forward = fwd
    try:
        modell.generate_chat([{"role": "user", "content": FRAGEN[0]}], tok, max_new_tokens=256)
    finally:
        modell.output_head.forward = orig_fwd
    log(f"Kopf int8 gegen fp16: argmax gleich {gleich}/{gesamt} ({100 * gleich / max(1, gesamt):.2f} %), "
        f"max |Diff| Logits {maxdiff:.3f}")
    return {"argmax_gleich": gleich, "gesamt": gesamt, "max_diff": maxdiff}


def antworten(modell, tok):
    aus = []
    for frage in FRAGEN:
        t0 = synchron()
        r = modell.generate_chat([{"role": "user", "content": frage}], tok, max_new_tokens=384)
        dauer = synchron() - t0
        aus.append({"frage": frage, "text": r["text"], "tokens": r["n_tokens"], "nfe_per_block": r["nfe_per_block"],
                    "s": round(dauer, 1), "tok_s": round(r["n_tokens"] / dauer, 1)})
        log(f"{r['n_tokens']} Token in {dauer:.1f} s ({r['n_tokens'] / dauer:.1f} tok/s), "
            f"{r['nfe_per_block']:.1f} Forwards je Block")
        log("ANTWORT:", r["text"][:600].replace("\n", " | "))
        if NUCLEUS["aufrufe"]:
            log(f"Nucleus: {NUCLEUS['dicht']} von {NUCLEUS['aufrufe']} Schritten mit Rueckfall auf die volle Sortierung")
            NUCLEUS.update(aufrufe=0, dicht=0)
    return aus


def ohne_flow_kopf(modell, gen_mod):
    """flow_velocity_head nicht rechnen: sein Ergebnis r braucht nur der Euler-Zweig von sample_block, der bei
    t_next <= EPS_MIN laeuft; das Zeitraster endet aber bei T_MIN = 0,01 > EPS_MIN = 0,001. Exakt gleiches Ergebnis."""
    assert gen_mod.T_MIN > gen_mod.EPS_MIN, "Euler-Zweig waere erreichbar"
    D = modell.embed_rep_dim
    modell.flow_velocity_head.forward = lambda h: h.new_zeros(1, 1, 1).expand(h.shape[0], h.shape[1], D)


def int8_einbauen(modell, opt, device):
    """W8A8 fuer qkv, proj, mlp0 (und mlp2, ausser mit m2fp16) aller Bloecke; mit kopf8 auch den Ausgabekopf.
    Die Modulations-Linears bleiben fp16 (mit falten liegen sie ohnehin nicht mehr auf der Karte)."""
    praef = []
    for i in range(len(modell.blocks)):
        praef += [f"blocks.{i}.attn.", f"blocks.{i}.mlp.0"] + ([] if "m2fp16" in opt else [f"blocks.{i}.mlp.2"])
    if "kopf8" in opt:
        praef.append("output_head.")
    n = w8a8.einbauen(modell, danach_fp16=True, praefixe=tuple(praef))
    torch.cuda.empty_cache()
    w8a8.AKTIV, w8a8.GLATT = True, False
    log(f"W8A8: {n} Schichten int8, belegt {torch.cuda.memory_allocated(device) / 2**30:.1f} GB")
    if "falten" in opt and FUSION[0]:
        import importlib
        import flung_kernel
        gen_mod = importlib.import_module(type(modell).__module__.replace("modeling_flung", "generation_flung"))
        t0 = time.time()
        n = flung_kernel.modulation_falten(modell, gen_mod)
        log(f"Modulation gefaltet: {n} Zeitpaare in {time.time() - t0:.0f} s, belegt "
            f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GB")


def optimieren(modell, opt, device):
    """Alle Optimierungen ausser int8 (die setzt int8_einbauen je Modus)."""
    import importlib
    gen_mod = importlib.import_module(type(modell).__module__.replace("modeling_flung", "generation_flung"))
    QKROPE[0] = "qkrope" in opt
    FUSION[0] = "fusion" in opt
    for i, blk in enumerate(modell.blocks):
        blk._idx = i
    if "zeit" in opt:
        zeit_einmal(modell)
    if "topk" in opt:
        nucleus_topk(gen_mod)
    if "ohneflow" in opt:
        ohne_flow_kopf(modell, gen_mod)


def main():
    teile = sys.argv[1].split(",") if len(sys.argv) > 1 else ["ref", "w8a8"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    import flash_gfx906

    flash_gfx906.pruefe_geraet(device)
    flash_gfx906.waehle("v7")
    modell, tok = laden(device)
    if os.environ.get("FT_FLUNG_RES16") != "1":
        residual_fp32(modell)
        log("Residual-Strom fp32")
    opt = os.environ.get("FT_FLUNG_OPT", "zeit,topk").split(",")
    optimieren(modell, opt, device)
    log("Optimierungen:", opt)
    ergebnis = {}
    for teil in teile:
        if teil in ("w8a8", "profil8", "bausteine8", "pruef8", "kopf8"):
            int8_einbauen(modell, os.environ.get("FT_FLUNG_OPT", "").split(","), device)
        else:
            w8a8.AKTIV = False
        log(f"=== {teil}")
        if teil == "diag":
            ergebnis[teil] = diagnose(modell, tok, device)
            continue
        if teil == "kopf8":
            ergebnis[teil] = {"vergleich": kopfvergleich(modell, tok, device), **einzelzeiten(modell, tok, device),
                              "antworten": antworten(modell, tok)}
            log(f"Forward mit Kopf int8: {ergebnis[teil]['forward_ms']} ms")
            continue
        if teil.startswith("pruef"):
            ergebnis[teil] = pruefen(modell, tok, device)
            continue
        if teil.startswith("bausteine"):
            ergebnis[teil] = bausteine(modell, tok, device)
            continue
        if teil.startswith("profil"):
            ergebnis[teil] = profil(modell, tok, device)
            continue
        e = einzelzeiten(modell, tok, device)
        log(f"Forward 128 Token: {e['forward_ms']} ms (CPU zum Abschicken {e['abschicken_ms']} ms), "
            f"saubere Schaetzung {e['clean_estimate_ms']} ms, "
            f"Logits endlich {e['logits_finite']}")
        ergebnis[teil] = {**e, "antworten": antworten(modell, tok)}
    ziel = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "flung_probe.json")
    os.makedirs(os.path.dirname(ziel), exist_ok=True)
    with open(ziel, "w", encoding="utf-8") as f:
        json.dump(ergebnis, f, indent=2, ensure_ascii=False)
    log("fertig:", ziel)


if __name__ == "__main__":
    main()
