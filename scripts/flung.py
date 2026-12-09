r"""FLUNG 8B (black-forest-labs/flung-8b, Language-Flow-Modell) auf gfx906: Laden, Optimierungen und Antworten.

Laedt das Modell mit dem Referenzcode von BFL (modeling_flung.py / generation_flung.py aus dem Hugging-Face-Download,
CC BY-NC 4.0, nicht Teil dieses Repositorys) und schaltet die gemessene Bestkonfiguration ein (scripts\flung_bench.py,
GSM8K-200: fp16 88,0 % bei 9,9 tok/s, diese Konfiguration 90,0 % bei 57,5 tok/s, mit 32 Schritten 88,0 % bei 73 tok/s):
  - Residual-Strom fp32 (fp16 laeuft ab Block 25 ueber)
  - W8A8 fuer qkv, proj, mlp0, mlp2 und den Ausgabekopf (scripts\w8a8.py)
  - fusionierter Block und QK-RMSNorm+RoPE-Kernel (scripts\flung_kernel.py)
  - Modulation als Tabellen fuer alle Zeitpaare des Samplers, ihre Gewichte nicht auf der Karte (17 GB statt 22 GB)
  - Zeitbedingung einmal je Block, top-p ueber Top-k, ohne den nie gelesenen flow_velocity_head
Der Sampler bleibt der von BFL.

    import flung
    f = flung.Flung(ordner, torch.device("cuda:0"))
    r = f.antworte([{"role": "user", "content": "..."}], schritte=64, bei_text=print)
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w8a8  # noqa: E402

BESTE = ("zeit", "topk", "qkrope", "fusion", "falten", "ohneflow", "kopf8")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def synchron():
    torch.cuda.synchronize()
    return time.time()


def laden(device, pfad=None):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    import transformers.modeling_utils as tmu

    tmu.caching_allocator_warmup = lambda *a, **k: None  # reserviert sonst den ganzen Speicher am Stueck
    pfad = pfad or snapshot_download("black-forest-labs/flung-8b", local_files_only=True)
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
    if "had" in opt:  # Hadamard-Rotation (scripts\w8a8.py); der fusionierte Block kennt sie noch nicht
        log(f"Hadamard-Rotation: {w8a8.hadamard_einbauen(modell, tuple(praef))} Schichten")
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


class Abbruch(Exception):
    """Die Antwort wurde abgebrochen (abbrechen() lieferte True)."""


class Flung:
    """FLUNG 8B, einmal geladen und optimiert (BESTE), fuer beliebig viele Antworten nacheinander."""

    def __init__(self, device, pfad=None, optionen=BESTE):
        import importlib
        import flash_gfx906

        flash_gfx906.waehle("v7")
        if os.environ.get("FT_FLASH") not in ("1", "2"):
            log("Hinweis: FT_FLASH ist nicht gesetzt - Attention laeuft ueber PyTorch statt ueber die gfx906-Kernel")
        self.device = device
        t0 = time.time()
        self.modell, self.tok = laden(device, pfad)
        residual_fp32(self.modell)
        opt = list(optionen)
        optimieren(self.modell, opt, device)
        int8_einbauen(self.modell, opt, device)
        self.gen = importlib.import_module(type(self.modell).__module__.replace("modeling_flung", "generation_flung"))
        self.ende_id = int(self.tok.convert_tokens_to_ids(self.gen.END_OF_TURN))
        self.max_kontext = self.gen.MAX_CONTEXT
        self.ladezeit = time.time() - t0
        log(f"FLUNG bereit in {self.ladezeit:.0f} s, belegt {torch.cuda.memory_allocated(device) / 2**30:.1f} GB")

    def prompt_ids(self, nachrichten):
        return self.modell.render(self.tok, nachrichten)

    def antworte(self, nachrichten, schritte=64, max_tokens=2048, seed=None, temperature=0.3, top_p=0.9,
                 bei_text=None, abbrechen=None, bei_vorschau=None, vorschau_s=0.15):
        """nachrichten: [{"role": "system"|"user"|"assistant", "content": str}], die letzte vom user.
        bei_text(neu, bisher, n_tokens) nach jedem fertigen 128-Token-Block (Streaming); abbrechen() wird vor jedem
        Entrausch-Schritt gefragt (True -> Abbruch). bei_vorschau(text, schritt, schritte): Zwischenstand des Blocks,
        der gerade entrauscht wird (Argmax je Schritt), hoechstens alle vorschau_s Sekunden.
        Liefert text, n_tokens, prompt_tokens, finish_reason, ..."""
        gen = self.gen
        prompt = self.prompt_ids(nachrichten)
        budget = self.max_kontext - prompt.numel()
        if budget <= 0:
            raise ValueError(f"the conversation is longer than the {self.max_kontext}-token context")
        bloecke, bisher = [], [""]

        def antwort_ids():
            alle = torch.cat(bloecke).tolist()
            return alle[:alle.index(self.ende_id)] if self.ende_id in alle else alle

        orig_sb, orig_ce = gen.sample_block, gen.clean_estimate
        stand = {"schritt": 0, "zuletzt": 0.0}

        def sample_block(*a, **k):
            stand["schritt"] = 0
            ids, n = orig_sb(*a, **k)
            bloecke.append(ids[0])
            if bei_text:
                ids_a = antwort_ids()
                # a character split across two blocks decodes as U+FFFD until the next block: hold it back
                text = self.tok.decode(ids_a, skip_special_tokens=True).rstrip("\ufffd")
                if text.startswith(bisher[0]) and len(text) > len(bisher[0]):
                    bei_text(text[len(bisher[0]):], text, len(ids_a))
                    bisher[0] = text
            return ids, n

        def clean_estimate(model, logits, *a, **k):
            if abbrechen is not None and abbrechen():
                raise Abbruch()
            stand["schritt"] += 1
            if bei_vorschau is not None and time.time() - stand["zuletzt"] >= vorschau_s:
                ids = logits[0].argmax(dim=-1).tolist()
                ids = ids[:ids.index(self.ende_id)] if self.ende_id in ids else ids
                bei_vorschau(self.tok.decode(ids, skip_special_tokens=True), stand["schritt"], int(schritte))
                stand["zuletzt"] = time.time()
            return orig_ce(model, logits, *a, **k)

        gen.sample_block, gen.clean_estimate = sample_block, clean_estimate
        t0 = time.time()
        try:
            r = self.modell.generate(prompt, end_id=self.ende_id, steps=int(schritte),
                                     max_new_tokens=int(min(max_tokens, budget)), seed=seed,
                                     temperature=float(temperature), top_p=float(top_p))
        finally:
            gen.sample_block, gen.clean_estimate = orig_sb, orig_ce
        dauer = time.time() - t0
        roh = self.tok.decode(r["reply_ids"], skip_special_tokens=True)
        if bei_text and len(roh) > len(bisher[0]) and roh.startswith(bisher[0]):
            bei_text(roh[len(bisher[0]):], roh, r["n_tokens"])  # rest (held-back characters, last block)
        text = roh.strip()
        return {"text": text, "n_tokens": r["n_tokens"], "prompt_tokens": int(prompt.numel()),
                "finish_reason": "stop" if self.ende_id in r["ids"] else "length",
                "nfe_per_block": r["nfe_per_block"], "seconds": round(dauer, 2),
                "tok_s": round(r["n_tokens"] / max(dauer, 1e-9), 1), "steps": int(schritte),
                "seed": r["settings"]["seed"]}


def main():
    """Kurztest:  scripts\auf_karte.ps1 -Karte 0 -Skript flung.py -Teile "Frage" [32]"""
    import flash_gfx906

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    flash_gfx906.pruefe_geraet(device)
    flash_gfx906.waehle("v7")
    f = Flung(device)
    frage = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"
    schritte = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    r = f.antworte([{"role": "user", "content": frage}], schritte=schritte,
                   bei_text=lambda neu, _t, n: print(f"[Block, {n} Token] {neu!r}", flush=True))
    log(f"{r['n_tokens']} Token in {r['seconds']} s ({r['tok_s']} tok/s), {r['finish_reason']}")
    print(r["text"])


if __name__ == "__main__":
    main()
