r"""ZAYA1.5-8B-Diffusion (Zyphra, Apache 2.0) auf gfx906: Machbarkeitsmessung im normalen (autoregressiven) Modus, 11.12.2026.

Laedt das Modell ueber transformers (eingebautes zaya-Modell, kein trust_remote_code) in fp16 (gfx906 hat kein bf16;
der Residual-Strom bleibt laut Modellcode ohnehin fp32). Die Entwurfskoepfe (draft-heads.safetensors) fuer den
selbstspekulativen "Diffusions"-Modus werden nicht geladen; den gibt es nur in Zyphras vLLM-Images.

Teile:
  chat    gierige Antworten auf ein paar Fragen mit eigener Decode-Schleife (Text, Prefill-Zeit, tok/s)
  zeiten  Zeitanteile eines Decode-Schritts ueber Hooks mit synchronize, dazu CPU-Abschickzeit gegen GPU-Zeit
  bytes   Gewichtsbytes, die ein Decode-Schritt mindestens lesen muss (aktiver Experte, Kopf), und die Bandbreitengrenze

Start (Karte frei):  scripts\auf_karte.ps1 -Karte 0 -Skript zaya_probe.py [-Teile chat,zeiten,bytes]
Modellpfad: Umgebungsvariable FT_ZAYA (Standard D:\models\zaya1.5-8b-diffusion).
"""
import os
import sys
import time

import torch

PFAD = os.environ.get("FT_ZAYA", r"D:\models\zaya1.5-8b-diffusion")
DTYPE = torch.bfloat16 if os.environ.get("FT_ZAYA_DTYPE") == "bf16" else torch.float16

FRAGEN = [
    "A train leaves at 9:40 and arrives at 13:15. How long is the trip in minutes?",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?",
]


def qknorm_fp32():
    """ZayaQKNorm in fp32: Keys in Schicht 0 haben Vektornormen bis ~1,15e5 (> fp16-Max 65504); in fp16 wird die
    Norm inf und der Key auf 0 skaliert -> Unsinn-Ausgaben. Werte selbst passen in fp16."""
    from transformers.models.zaya import modeling_zaya as mz

    def forward(self, q, k):
        dt = q.dtype
        qf, kf = q.float(), k.float()
        eps = torch.finfo(dt).eps
        qf = qf * (self.head_dim_scale / qf.norm(p=2, dim=-1, keepdim=True).clamp_min(eps))
        kf = kf * (self.head_dim_scale / kf.norm(p=2, dim=-1, keepdim=True).clamp_min(eps))
        kf = kf * self.temp.float()[None, None, :, None]
        return qf.to(dt), kf.to(dt)

    mz.ZayaQKNorm.forward = forward


def log(*a):
    print(*a, flush=True)


def synchron():
    torch.cuda.synchronize()
    return time.time()


def laden():
    import transformers.modeling_utils as mu
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # transformers reserviert vorab einen einzigen Block in Modellgroesse (16,5 GiB); das lehnt ZLUDA ab
    mu.caching_allocator_warmup = lambda *a, **k: None
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(PFAD)
    if os.environ.get("FT_ZAYA_CPU") == "1":  # Referenz in bf16 auf der CPU
        modell = AutoModelForCausalLM.from_pretrained(PFAD, dtype=torch.bfloat16, device_map="cpu",
                                                      attn_implementation="sdpa")
        modell.eval()
        return modell, tok
    modell = AutoModelForCausalLM.from_pretrained(PFAD, dtype=DTYPE, device_map="cuda", attn_implementation="sdpa")
    modell.eval()
    log(f"geladen in {time.time() - t0:.1f} s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB belegt, "
        f"attn={modell.config._attn_implementation}")
    return modell, tok


def prompt_ids(tok, frage, denken):
    msgs = [{"role": "user", "content": frage}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=denken,
                                      return_dict=False)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=False)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return ids.to("cuda")


@torch.no_grad()
def gierig(modell, ids, n_max, eos):
    """Eigene gierige Decode-Schleife mit dem nativen Cache des Modells. Gibt Token, Prefill- und Decodezeiten."""
    t0 = synchron()
    out = modell(input_ids=ids, use_cache=True)
    cache = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    t1 = synchron()
    if not torch.isfinite(out.logits[:, -1]).all():
        log("WARNUNG: nicht-endliche Logits im Prefill (fp16-Ueberlauf?)")
    toks = [int(nxt)]
    schritt = []
    for _ in range(n_max - 1):
        ts = time.time()
        out = modell(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        t = int(nxt)  # synchronisiert
        schritt.append(time.time() - ts)
        toks.append(t)
        if t in eos:
            break
    return toks, t1 - t0, schritt


def teil_chat(modell, tok):
    eos = {modell.config.eos_token_id} if isinstance(modell.config.eos_token_id, int) else set(modell.config.eos_token_id)
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    g_eos = getattr(modell.generation_config, "eos_token_id", None)
    eos |= set(g_eos) if isinstance(g_eos, (list, tuple)) else ({g_eos} if g_eos is not None else set())
    log(f"EOS-Token: {sorted(eos)}")
    # Aufwaermen (Kernel kompilieren, Allocator)
    gierig(modell, prompt_ids(tok, "Hi", False), 8, eos)
    laeufe = [(False, f) for f in FRAGEN] + [(True, FRAGEN[2])]
    for denken, frage in laeufe:
        if True:
            ids = prompt_ids(tok, frage, denken)
            toks, t_pre, schritt = gierig(modell, ids, 512 if denken else 256, eos)
            text = tok.decode(toks, skip_special_tokens=False)
            med = sorted(schritt)[len(schritt) // 2] if schritt else float("nan")
            log(f"\n=== denken={denken} | Prompt {ids.shape[1]} Tok | Prefill {t_pre * 1000:.0f} ms | "
                f"{len(toks)} Tok in {sum(schritt):.2f} s = {len(schritt) / max(sum(schritt), 1e-9):.1f} tok/s "
                f"(Median {med * 1000:.1f} ms/Tok)")
            log(text[:1500])


@torch.no_grad()
def teil_zeiten(modell, tok, n=40):
    from transformers.models.zaya import modeling_zaya as mz

    ids = prompt_ids(tok, FRAGEN[0], False)
    out = modell(input_ids=ids, use_cache=True)
    cache = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    # erst ohne Hooks: CPU-Abschickzeit gegen GPU-Zeit
    ab, ge = [], []
    for _ in range(n):
        t0 = synchron()
        out = modell(input_ids=nxt, past_key_values=cache, use_cache=True)
        nxt2 = out.logits[:, -1].argmax(-1, keepdim=True)
        t1 = time.time()
        torch.cuda.synchronize()
        t2 = time.time()
        ab.append(t1 - t0)
        ge.append(t2 - t0)
        cache = out.past_key_values
        nxt = nxt2
    m = lambda xs: sorted(xs)[len(xs) // 2] * 1000  # noqa: E731
    log(f"\nDecode-Schritt ohne Hooks: gesamt {m(ge):.1f} ms, davon CPU-Abschicken {m(ab):.1f} ms "
        f"(nonzero/where im Experten-Code synchronisieren zwischendurch)")

    # Hooks mit synchronize je Modul
    summe = {}
    starts = {}

    def vor(name):
        def f(mod, inp):
            torch.cuda.synchronize()
            starts[id(mod)] = time.time()
        return f

    def nach(name):
        def f(mod, inp, outp):
            torch.cuda.synchronize()
            summe[name] = summe.get(name, 0.0) + time.time() - starts[id(mod)]
        return f

    griffe = []
    for mod in modell.modules():
        name = None
        if isinstance(mod, mz.ZayaCCAProjection):
            name = "CCA-Projektion (q/k/v, Faltung)"
        elif isinstance(mod, mz.ZayaRouter):
            name = "Router"
        elif isinstance(mod, mz.ZayaExperts):
            name = "Experten"
        if name:
            griffe += [mod.register_forward_pre_hook(vor(name)), mod.register_forward_hook(nach(name))]
    # Attention gesamt (inkl. CCA) separat, damit Kern+o_proj = Attention - CCA
    for mod in modell.modules():
        if isinstance(mod, mz.ZayaAttention):
            griffe += [mod.register_forward_pre_hook(vor("Attention gesamt")),
                       mod.register_forward_hook(nach("Attention gesamt"))]
    kopf = modell.lm_head
    griffe += [kopf.register_forward_pre_hook(vor("Ausgabekopf")), kopf.register_forward_hook(nach("Ausgabekopf"))]
    tot = 0.0
    for _ in range(n):
        t0 = synchron()
        out = modell(input_ids=nxt, past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        tot += synchron() - t0
        cache = out.past_key_values
    for g in griffe:
        g.remove()
    summe["Attention-Kern + o_proj + QK-Norm + RoPE"] = summe.pop("Attention gesamt") - summe["CCA-Projektion (q/k/v, Faltung)"]
    rest = tot - sum(summe.values())
    log(f"Mit Hooks (synchronize je Modul, bremst selbst): {tot / n * 1000:.1f} ms je Schritt")
    for k, v in sorted(summe.items(), key=lambda kv: -kv[1]):
        log(f"  {k:<45} {v / n * 1000:7.2f} ms  {v / tot * 100:5.1f} %")
    log(f"  {'Rest (Normen, Residual, Einbettung, Masken)':<45} {rest / n * 1000:7.2f} ms  {rest / tot * 100:5.1f} %")


@torch.no_grad()
def teil_diag(modell, tok):
    """Sucht die Ursache fuer Unsinn-Ausgaben: Prompt, Top-Token, Wertebereiche je Schicht, sdpa gegen eager,
    Faltung GPU gegen CPU."""
    from transformers.models.zaya import modeling_zaya as mz

    ids = prompt_ids(tok, FRAGEN[0], False)
    log("\nPrompt:", repr(tok.decode(ids[0])))
    werte = []

    def hk(name):
        def f(mod, inp, outp):
            o = outp[0] if isinstance(outp, tuple) else outp
            of = o.float()
            werte.append((name, float(of.abs().max()), float(of.pow(2).mean().sqrt()), bool(torch.isfinite(of).all()),
                          str(o.dtype)))
        return f

    griffe = []
    for i, lay in enumerate(modell.model.layers):
        griffe.append(lay.self_attn.register_forward_hook(hk(f"L{i:02d} attn")))
        griffe.append(lay.mlp.register_forward_hook(hk(f"L{i:02d} moe")))
        griffe.append(lay.register_forward_hook(hk(f"L{i:02d} residual")))
    out = modell(input_ids=ids, use_cache=False)
    for g in griffe:
        g.remove()
    for w in werte:
        if w[0].endswith("residual") or not w[3] or w[1] > 3e4:
            log(f"  {w[0]:<16} max {w[1]:10.1f}  rms {w[2]:9.2f}  endlich {w[3]}  {w[4]}")
    lg = out.logits[0, -1].float()
    top = lg.topk(8)
    log("Top-Token sdpa:", [(tok.decode([int(i)]), round(float(v), 2)) for v, i in zip(top.values, top.indices)])

    modell.set_attn_implementation("eager")
    lg_e = modell(input_ids=ids, use_cache=False).logits[0, -1].float()
    modell.set_attn_implementation("sdpa")
    top = lg_e.topk(8)
    log("Top-Token eager:", [(tok.decode([int(i)]), round(float(v), 2)) for v, i in zip(top.values, top.indices)])
    log(f"rel. Abstand Logits sdpa/eager: {float((lg - lg_e).norm() / lg_e.norm()):.4f}")

    # Faltung der ersten Schicht: GPU gegen CPU (fp32)
    cca = modell.model.layers[0].self_attn.qkv_proj
    x = torch.randn(1, cca.conv_qk_depthwise.in_channels, 50, device="cuda", dtype=DTYPE)
    g1 = cca.conv_qk_grouped(cca.conv_qk_depthwise(x)).float()
    dw = cca.conv_qk_depthwise.float().cpu()
    gr = cca.conv_qk_grouped.float().cpu()
    c1 = gr(dw(x.float().cpu()))
    cca.conv_qk_depthwise.to("cuda", DTYPE)
    cca.conv_qk_grouped.to("cuda", DTYPE)
    log(f"Faltung GPU/CPU rel. Abstand: {float((g1.cpu() - c1).norm() / c1.norm()):.5f}")

    # Ein Experte: GPU fp16 gegen CPU fp32
    ex = modell.model.layers[0].mlp.experts
    h = torch.randn(4, ex.hidden_dim, device="cuda", dtype=DTYPE)
    gu = torch.nn.functional.linear(h, ex.gate_up_proj[3])
    g_, u_ = gu.chunk(2, dim=-1)
    y = torch.nn.functional.linear(ex.act_fn(g_) * u_, ex.down_proj[3]).float().cpu()
    hc, w1, w2 = h.float().cpu(), ex.gate_up_proj[3].float().cpu(), ex.down_proj[3].float().cpu()
    g_, u_ = torch.nn.functional.linear(hc, w1).chunk(2, dim=-1)
    yc = torch.nn.functional.linear(torch.nn.functional.silu(g_) * u_, w2)
    log(f"Experte GPU/CPU rel. Abstand: {float((y - yc).norm() / yc.norm()):.5f}")


@torch.no_grad()
def teil_spur(modell, tok):
    """Speichert Zwischenwerte je Untermodul (Prompt FRAGEN[0]); liegt schon eine Spur des anderen Datentyps vor,
    vergleicht es Modul fuer Modul (rel. L2-Abstand, Router-Uebereinstimmung)."""
    from transformers.models.zaya import modeling_zaya as mz

    ordner = os.environ.get("FT_ZAYA_SPUR", ".")
    eigen = os.path.join(ordner, f"zaya_spur_{'bf16' if DTYPE == torch.bfloat16 else 'fp16'}.pt")
    fremd = os.path.join(ordner, f"zaya_spur_{'fp16' if DTYPE == torch.bfloat16 else 'bf16'}.pt")
    spur = {}
    typen = (mz.ZayaCCAProjection, mz.ZayaQKNorm, mz.ZayaAttention, mz.ZayaRouterMLP, mz.ZayaRouter, mz.ZayaExperts,
             mz.ZayaDecoderLayer, mz.ZayaRMSNorm)

    def hk(name):
        def f(mod, inp, outp):
            outs = outp if isinstance(outp, tuple) else (outp,)
            for j, o in enumerate(outs):
                if torch.is_tensor(o):
                    spur[f"{name}#{j}"] = o.detach().float().cpu()
            if isinstance(mod, (mz.ZayaRMSNorm,)):
                spur[f"{name}#in"] = inp[0].detach().float().cpu()
        return f

    griffe = [m.register_forward_hook(hk(n)) for n, m in modell.named_modules() if isinstance(m, typen)]
    ids = prompt_ids(tok, FRAGEN[0], False)
    modell(input_ids=ids, use_cache=False)
    for g in griffe:
        g.remove()
    torch.save(spur, eigen)
    log(f"\nSpur gespeichert: {eigen} ({len(spur)} Tensoren)")
    if not os.path.exists(fremd):
        return
    ref = torch.load(fremd)
    log(f"Vergleich mit {fremd} (rel. Abstand; bei Router#2 Anteil gleicher Experten):")
    zeilen = 0
    for k, a in spur.items():
        b = ref.get(k)
        if b is None or a.shape != b.shape:
            continue
        if k.endswith("gate#2"):  # Router-Indizes
            w = float((a == b).float().mean())
            if w < 0.97:
                log(f"  {k:<60} gleich {w:.2f}")
                zeilen += 1
            continue
        d = float((a - b).norm() / b.norm().clamp_min(1e-12))
        if d > 0.05 or not torch.isfinite(a).all():
            log(f"  {k:<60} {d:8.4f}  max fp {float(a.abs().max()):10.1f} / {float(b.abs().max()):10.1f}")
            zeilen += 1
        if zeilen > 60:
            break


@torch.no_grad()
def teil_profil(modell, tok, n=5):
    """CPU-seitiges Profil (ohne CUPTI) einiger Decode-Schritte: welche aten-Operationen kosten die Zeit."""
    from torch.profiler import ProfilerActivity, profile

    ids = prompt_ids(tok, FRAGEN[0], False)
    out = modell(input_ids=ids, use_cache=True)
    cache, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    for _ in range(3):
        out = modell(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(n):
            out = modell(input_ids=nxt, past_key_values=cache, use_cache=True)
            cache, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
    log(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30, max_name_column_width=45))


@torch.no_grad()
def teil_geruest(modell, n=50):
    """Untergrenze fuer einen schlanken Decode-Pfad in fp16 mit torch-Bordmitteln: je Schicht nur die noetigen
    GEMVs (qkv, o, Router-Down, ein Experte gate_up + down) mit echten Gewichten, Experte per Index ohne
    Synchronisation; dazu der Ausgabekopf. Ohne Attention-Kern, Normen, Faltung (klein)."""
    lay = modell.model.layers
    x = torch.randn(1, modell.config.hidden_size, device="cuda", dtype=DTYPE)
    # Expertenindex als Python-Zahl (Sicht statt Kopie). Optimistisch: im echten Decode kaeme er von der GPU und
    # braeuchte eine Synchronisation je Schicht oder einen eigenen Kernel mit Index-Argument.
    idx = torch.randint(0, modell.config.num_experts, (len(lay),)).tolist()
    qkv = [torch.cat([l.self_attn.qkv_proj.q_proj.weight, l.self_attn.qkv_proj.k_proj.weight,
                      l.self_attn.qkv_proj.v_proj_current.weight, l.self_attn.qkv_proj.v_proj_delayed.weight])
           for l in lay]

    def schritt():
        h = x
        for i, l in enumerate(lay):
            a = torch.nn.functional.linear(h, qkv[i])
            h = h + torch.nn.functional.linear(a[:, :1024], l.self_attn.o_proj.weight)
            r = torch.nn.functional.linear(h, l.mlp.gate.down_proj.weight)
            gu = l.mlp.experts.gate_up_proj[idx[i]]
            g_, u_ = torch.nn.functional.linear(h, gu).chunk(2, dim=-1)
            h = h + torch.nn.functional.linear(torch.nn.functional.silu(g_) * u_, l.mlp.experts.down_proj[idx[i]])
            h = h + r.sum() * 0
        return torch.nn.functional.linear(h, modell.lm_head.weight).argmax(-1)

    for _ in range(3):
        schritt()
    t0 = synchron()
    for _ in range(n):
        schritt()
    t = (synchron() - t0) / n
    log(f"\nGeruest (nur GEMVs, ~{len(lay) * 9 + 2} Kernel je Token, torch-Bordmittel): {t * 1000:.2f} ms/Token "
        f"= {1 / t:.0f} tok/s")


@torch.no_grad()
def teil_schnell(modell, tok, n_gen=200):
    """Eigener Decode-Pfad (zaya_schnell) gegen transformers: gierig n_gen Token mit dem schnellen Pfad erzeugen,
    dann dieselbe Folge in einem transformers-Forward (teacher forcing) rechnen und je Position Logits vergleichen."""
    import zaya_schnell

    t0 = time.time()
    d = zaya_schnell.ZayaSchnell(modell, max_len=int(os.environ.get("FT_ZAYA_MAXLEN", "8192")),
                                  int8=os.environ.get("FT_ZAYA_INT8") == "1",
                                  quant=os.environ.get("FT_ZAYA_QUANT") or None, kopf=os.environ.get("FT_ZAYA_KOPF") or None,
                                  fusion=None if os.environ.get("FT_ZAYA_FUSION") is None else os.environ["FT_ZAYA_FUSION"] == "1")
    log(f"\nzaya_schnell (quant={d.quant}, kopf={d.kopf}, fusion={d.fusion}) aufgebaut in {time.time() - t0:.1f} s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB belegt")
    eos = {1, 106}
    for frage in FRAGEN:
        ids = prompt_ids(tok, frage, False)[0].tolist()
        d.reset()
        t0 = synchron()
        lg = d.prefill(ids)
        nxt = int(lg.argmax())
        t1 = synchron()
        toks, lg_s = [nxt], []
        zeiten = []
        for _ in range(n_gen - 1):
            ts = time.time()
            lg = d.schritt(toks[-1])
            lg_s.append(lg.clone())
            t = int(lg.argmax())
            zeiten.append(time.time() - ts)
            toks.append(t)
            if t in eos:
                break
        med = sorted(zeiten)[len(zeiten) // 2]
        log(f"\n=== schnell | Prompt {len(ids)} Tok, Prefill {(t1 - t0) * 1000:.0f} ms | {len(toks)} Tok, "
            f"{len(zeiten) / sum(zeiten):.1f} tok/s (Median {med * 1000:.2f} ms/Tok)")
        log(tok.decode(toks)[:800])
        # Vergleich mit transformers auf derselben Folge
        folge = torch.tensor([ids + toks], device="cuda")
        ref = modell(input_ids=folge, use_cache=False).logits[0].float()
        p0 = len(ids)  # ref[p0] = Logits nach Token toks[0] -> vergleicht mit lg_s[0]
        rel, gleich = [], 0
        for j, ls in enumerate(lg_s):
            r = ref[p0 + j]
            rel.append(float((ls - r).norm() / r.norm()))
            gleich += int(int(ls.argmax()) == int(r.argmax()))
        log(f"Vergleich transformers: rel. Abstand Logits Median {sorted(rel)[len(rel) // 2]:.4f}, max {max(rel):.4f}; "
            f"Argmax gleich {gleich}/{len(lg_s)}")
        if os.environ.get("FT_ZAYA_NUR_EINE") == "1":
            break
    # reiner Decode ohne Vergleichskopie, Argmax auf der Karte, eine Synchronisation je Token
    d.reset()
    lg = d.prefill(prompt_ids(tok, FRAGEN[0], False)[0].tolist())
    t = int(lg.argmax())
    t0 = synchron()
    for _ in range(200):
        t = int(d.schritt(t).argmax())
    dt = (synchron() - t0) / 200
    log(f"\nreiner Decode (200 Tok ab Position ~45): {dt * 1000:.2f} ms/Tok = {1 / dt:.1f} tok/s")
    gen = torch.Generator(device="cuda").manual_seed(1)
    d.reset()
    t = d.ziehen(d.prefill(prompt_ids(tok, FRAGEN[2], False)[0].tolist()), gen=gen)
    toks = []
    t0 = synchron()
    for _ in range(200):
        t = d.ziehen(d.schritt(t), gen=gen)
        toks.append(int(t))
    dt = (synchron() - t0) / 200
    log(f"Decode mit Sampling (T 0,6, top_p 0,95): {dt * 1000:.2f} ms/Tok = {1 / dt:.1f} tok/s")
    log(tok.decode(toks)[:500])
    z = torch.randn(d.V, device="cuda") * 3
    for k in (64, 256):
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            torch.topk(z, k)
        log(f"torch.topk k={k} auf {d.V}: {(synchron() - t0) / 100 * 1e6:.0f} us")
    erg = d.profil()
    summe = sum(erg.values())
    log(f"Profil je Kernelart (us je Token, jeder Kernel einzeln n-mal gestartet), Summe {summe / 1000:.2f} ms:")
    for k, v in sorted(erg.items(), key=lambda kv: -kv[1]):
        log(f"  {k:<14} {v:8.1f} us  {v / summe * 100:5.1f} %")


@torch.no_grad()
def teil_lang(modell, tok, n_prompt=1500, n_gen=64):
    """Gefuster gegen ungefusten Pfad (fp16) bei langem Kontext: gleicher Prompt (~n_prompt Token), dann n_gen
    gierige Schritte; vergleicht Logits je Schritt (prueft die Zusammenfuehrung der Attention-Abschnitte)."""
    import zaya_schnell

    text = " ".join(FRAGEN * 200)
    ids = tok(text)["input_ids"][:n_prompt]
    erg = {}
    for fusion in (False, True):
        d = zaya_schnell.ZayaSchnell(modell, max_len=4096, quant="fp16", fusion=fusion)
        d.reset()
        lg = d.prefill(ids).clone()
        aus, t = [lg], int(lg.argmax())
        toks = [t]
        for _ in range(n_gen):
            lg = d.schritt(t).clone()
            aus.append(lg)
            t = int(lg.argmax())
            toks.append(t)
        erg[fusion] = (aus, toks)
        del d
        torch.cuda.empty_cache()
    a, b = erg[False], erg[True]
    rel = [float((x - y).norm() / y.norm()) for x, y in zip(a[0], b[0])]
    log(f"\nlang ({len(ids)} Prompt-Token, {n_gen} Schritte, bis {(len(ids) + n_gen) // 64 + 1} Abschnitte): "
        f"rel. Abstand gefust/ungefust Median {sorted(rel)[len(rel) // 2]:.2e}, max {max(rel):.2e}; "
        f"gleiche Token {sum(x == y for x, y in zip(a[1], b[1]))}/{len(a[1])}")


def teil_bytes(modell):
    c = modell.config
    h, L, E, I = c.hidden_size, c.num_hidden_layers, c.num_experts, c.moe_intermediate_size
    exp_aktiv = 3 * h * I  # gate_up + down eines Experten
    gesamt_exp = sum(p.numel() for n_, p in modell.named_parameters() if ".experts." in n_)
    kopf = modell.lm_head.weight.numel()
    rest = sum(p.numel() for n_, p in modell.named_parameters()
               if ".experts." not in n_ and "embed_tokens" not in n_ and "lm_head" not in n_)
    aktiv = L * exp_aktiv + rest + kopf
    log(f"\nParameter: Experten gesamt {gesamt_exp / 1e9:.2f} Mrd., je Schicht {E} x {exp_aktiv / 1e6:.1f} Mio.; "
        f"Nicht-Experten (ohne Einbettung/Kopf) {rest / 1e9:.3f} Mrd.; Kopf {kopf / 1e9:.3f} Mrd.")
    for name, b in (("fp16", 2), ("int8", 1), ("int4", 0.5)):
        by = aktiv * b
        log(f"  {name}: je Token mind. {by / 2**30:.2f} GiB -> bei 1 TB/s {1e12 / by:.0f} tok/s, "
            f"bei 600 GB/s {6e11 / by:.0f} tok/s")


def main():
    teile = sys.argv[1:] or ["chat", "zeiten", "bytes"]
    if len(teile) == 1 and "," in teile[0]:
        teile = teile[0].split(",")
    log(f"Gerät: {torch.cuda.get_device_name(0)}, Teile {teile}")
    if DTYPE == torch.float16 and os.environ.get("FT_ZAYA_QKNORM32", "1") == "1":
        qknorm_fp32()
        log("QK-Norm in fp32")
    modell, tok = laden()
    if "bytes" in teile:
        teil_bytes(modell)
    if "diag" in teile:
        teil_diag(modell, tok)
    if "spur" in teile:
        teil_spur(modell, tok)
    if "profil" in teile:
        teil_profil(modell, tok)
    if "geruest" in teile:
        teil_geruest(modell)
    if "schnell" in teile:
        teil_schnell(modell, tok)
    if "lang" in teile:
        teil_lang(modell, tok)
    if "cpu" in teile:  # nur mit FT_ZAYA_CPU=1: Top-Token und kurze Antwort als bf16-Referenz
        with torch.no_grad():
            ids = prompt_ids(tok, FRAGEN[0], False).cpu()
            t0 = time.time()
            lg = modell(input_ids=ids, use_cache=False).logits[0, -1].float()
            top = lg.topk(8)
            log(f"Top-Token CPU bf16 ({time.time() - t0:.1f} s):",
                [(tok.decode([int(i)]), round(float(v), 2)) for v, i in zip(top.values, top.indices)])
            out = modell(input_ids=ids, use_cache=True)
            cache, nxt, toks = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True), []
            for _ in range(40):
                toks.append(int(nxt))
                out = modell(input_ids=nxt, past_key_values=cache, use_cache=True)
                cache, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
            log("Antwort CPU bf16:", repr(tok.decode(toks)))
    if "chat" in teile:
        teil_chat(modell, tok)
    if "zeiten" in teile:
        teil_zeiten(modell, tok)


if __name__ == "__main__":
    main()
