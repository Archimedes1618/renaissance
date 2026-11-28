"""LoRA-Formate fuer FLUX.2 klein erkennen und auf die Module des musubi-Modells (BFL-Namen) abbilden.

Unterstuetzt (Erkennung an den Schluesseln):
  aitoolkit : diffusion_model.double_blocks.N.img_attn.qkv.lora_A.weight ...   (BFL-Namen, qkv fusioniert)
  diffusers : transformer.transformer_blocks.N.attn.to_q.lora_A.weight ...      (Studio-Export)
  peft      : transformer_blocks.N.attn.to_q.lora_A.default.weight ...          (Unsloth-Checkpoints, PEFT)
  musubi    : lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight + .alpha (kohya/musubi)

Dieses Modul braucht fuer die Erkennung kein torch (der Server liest nur die Kopfzeile der safetensors-Datei).
"""
import json
import os
import re
import struct

# diffusers-Name (ohne Blocknummer) -> (BFL-Name, Drittel des fusionierten qkv oder None)
_DOPPEL = {
    "attn.to_q": ("img_attn.qkv", 0),
    "attn.to_k": ("img_attn.qkv", 1),
    "attn.to_v": ("img_attn.qkv", 2),
    "attn.add_q_proj": ("txt_attn.qkv", 0),
    "attn.add_k_proj": ("txt_attn.qkv", 1),
    "attn.add_v_proj": ("txt_attn.qkv", 2),
    "attn.to_out.0": ("img_attn.proj", None),
    "attn.to_add_out": ("txt_attn.proj", None),
    "ff.linear_in": ("img_mlp.0", None),
    "ff.linear_out": ("img_mlp.2", None),
    "ff_context.linear_in": ("txt_mlp.0", None),
    "ff_context.linear_out": ("txt_mlp.2", None),
}
_EINZEL = {
    "attn.to_qkv_mlp_proj": "linear1",
    "attn.to_out": "linear2",
}
_EXTRA = {
    "x_embedder": "img_in",
    "context_embedder": "txt_in",
    "time_guidance_embed.timestep_embedder.linear_1": "time_in.in_layer",
    "time_guidance_embed.timestep_embedder.linear_2": "time_in.out_layer",
    "time_guidance_embed.guidance_embedder.linear_1": "guidance_in.in_layer",
    "time_guidance_embed.guidance_embedder.linear_2": "guidance_in.out_layer",
    "proj_out": "final_layer.linear",
    "norm_out.linear": "final_layer.adaLN_modulation.1",
    "single_stream_modulation.linear": "single_stream_modulation.lin",
    "double_stream_modulation_img.linear": "double_stream_modulation_img.lin",
    "double_stream_modulation_txt.linear": "double_stream_modulation_txt.lin",
}
_PRAEFIXE = ("base_model.model.", "diffusion_model.", "transformer.", "model.")


def lies_kopf(pfad):
    """Liest nur die JSON-Kopfzeile einer safetensors-Datei: (tensoren{name: {dtype, shape}}, metadaten)."""
    with open(pfad, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100 * 2**20:
            raise ValueError("Kopfzeile unplausibel gross - keine safetensors-Datei?")
        kopf = json.loads(f.read(n))
    meta = kopf.pop("__metadata__", {}) or {}
    return kopf, meta


def erkenne_format(schluessel):
    s = list(schluessel)
    if any(k.startswith("lora_unet_") for k in s):
        return "musubi"
    if any(".lora_A.default." in k or ".lora_B.default." in k for k in s):
        return "peft"
    if any(("double_blocks." in k or "single_blocks." in k) and (".lora_A." in k or ".lora_down." in k) for k in s):
        return "aitoolkit"
    if any(("transformer_blocks." in k) and ".lora_A." in k for k in s):
        return "diffusers"
    return None


def _normiere(name):
    """Praefixe und PEFT-Adaptername entfernen, lora_down/up -> lora_A/B."""
    name = name.replace(".default.", ".").replace(".default_0.", ".")
    changed = True
    while changed:
        changed = False
        for p in _PRAEFIXE:
            if name.startswith(p):
                name = name[len(p):]
                changed = True
    return name.replace(".lora_down.", ".lora_A.").replace(".lora_up.", ".lora_B.")


def _bfl_ziel(modul):
    """diffusers/PEFT-Modulname -> (BFL-Modulname, qkv-Drittel oder None). BFL-Namen bleiben unveraendert."""
    m = re.match(r"^transformer_blocks\.(\d+)\.(.+)$", modul) or re.match(r"^sformer_blocks\.(\d+)\.(.+)$", modul)
    if m:
        if m.group(2) not in _DOPPEL:
            raise KeyError(modul)
        ziel, drittel = _DOPPEL[m.group(2)]
        return f"double_blocks.{m.group(1)}.{ziel}", drittel
    m = re.match(r"^single_transformer_blocks\.(\d+)\.(.+)$", modul)
    if m:
        if m.group(2) not in _EINZEL:
            raise KeyError(modul)
        return f"single_blocks.{m.group(1)}.{_EINZEL[m.group(2)]}", None
    if modul in _EXTRA:
        return _EXTRA[modul], None
    return modul, None


def standard_alpha(pfad):
    """alpha aus adapter_config.json bzw. trainer_state.json (Unsloth) neben der Datei; None = alpha = rank."""
    ordner = os.path.dirname(pfad)
    try:
        with open(os.path.join(ordner, "adapter_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get("lora_alpha") and cfg.get("r"):
            return float(cfg["lora_alpha"]), int(cfg["r"])
    except (OSError, ValueError):
        pass
    ident = lies_trainer_identity(ordner)
    if ident and ident.get("lora_alpha") and ident.get("lora_rank"):
        return float(ident["lora_alpha"]), int(ident["lora_rank"])
    return None


def lies_trainer_identity(ordner):
    """'identity' aus der trainer_state.json eines Unsloth-Checkpoints (ohne die riesigen Sampler-Listen zu behalten)."""
    p = os.path.join(ordner, "trainer_state.json")
    if not os.path.exists(p) or os.path.getsize(p) > 64 * 2**20:
        return None
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        ident = dict(d.get("identity") or {})
        ident["global_step"] = d.get("global_step")
        ident["target_steps"] = d.get("target_steps")
        return ident
    except (OSError, ValueError):
        return None


def zuordnen(state_dict, ziel_formen, alpha_cfg=None):
    """Bildet ein LoRA-state_dict auf die Linear-Module des Modells ab.

    state_dict : {schluessel: tensor} (beliebiges Format oben)
    ziel_formen: {bfl_modulname: (out_features, in_features)} der nn.Linear-Module des Modells
    alpha_cfg  : (alpha, rank) als Vorgabe, wenn die Datei keine .alpha-Schluessel hat
    Rueckgabe  : {bfl_modulname: [(A, B, skala, (start, ende) | None), ...]}
    """
    musubi_namen = {n.replace(".", "_"): n for n in ziel_formen}
    paare, alphas = {}, {}
    for k, t in state_dict.items():
        if k.startswith("lora_unet_"):
            basis, _, rest = k[len("lora_unet_"):].partition(".")
            if basis not in musubi_namen:
                raise ValueError(f"LoRA-Schluessel ohne Zielmodul: {k}")
            modul = musubi_namen[basis]
            if rest == "alpha":
                alphas[modul] = float(t.item() if hasattr(t, "item") else t)
                continue
            rest = rest.replace("lora_down", "lora_A").replace("lora_up", "lora_B")
            teil = rest.split(".")[0]
        else:
            n = _normiere(k)
            if n.endswith(".alpha"):
                alphas[n[: -len(".alpha")]] = float(t.item() if hasattr(t, "item") else t)
                continue
            m = re.match(r"^(.+)\.(lora_A|lora_B)\.weight$", n)
            if not m:
                raise ValueError(f"Unbekannter LoRA-Schluessel: {k}")
            modul, teil = m.group(1), m.group(2)
        paare.setdefault(modul, {})[teil] = t

    ergebnis = {}
    for modul, ab in paare.items():
        if set(ab) != {"lora_A", "lora_B"}:
            raise ValueError(f"Unvollstaendiges LoRA-Paar fuer {modul}: {sorted(ab)}")
        A, B = ab["lora_A"], ab["lora_B"]
        rank = A.shape[0]
        try:
            ziel, drittel = _bfl_ziel(modul)
        except KeyError:
            raise ValueError(f"LoRA-Modul ohne Entsprechung im FLUX.2-Modell: {modul}") from None
        if ziel not in ziel_formen:
            raise ValueError(f"LoRA-Modul {modul} -> {ziel} gibt es im Modell nicht")
        aus, ein = ziel_formen[ziel]
        if A.shape[1] != ein:
            raise ValueError(f"{modul}: lora_A hat {A.shape[1]} Eingaenge, Modul {ziel} erwartet {ein}")
        if drittel is None:
            bereich = None
            soll = aus
        else:
            breite = aus // 3
            bereich = (drittel * breite, (drittel + 1) * breite)
            soll = breite
        if B.shape[0] != soll or B.shape[1] != rank:
            raise ValueError(f"{modul}: lora_B {tuple(B.shape)} passt nicht zu ({soll}, {rank})")
        if modul in alphas:
            skala = alphas[modul] / rank
        elif alpha_cfg is not None:
            skala = alpha_cfg[0] / alpha_cfg[1]
        else:
            skala = 1.0  # ai-toolkit/diffusers ohne alpha: alpha = rank
        ergebnis.setdefault(ziel, []).append((A, B, skala, bereich))
    if not ergebnis:
        raise ValueError("Keine LoRA-Gewichte gefunden")
    return ergebnis


def beschreibe(pfad):
    """Kurzinfo fuer die LoRA-Liste (nur Kopfzeile lesen)."""
    kopf, meta = lies_kopf(pfad)
    fmt = erkenne_format(kopf.keys())
    if fmt is None:
        return None
    ranks = [v["shape"][0] for k, v in kopf.items() if (".lora_A." in k or ".lora_down." in k) and v.get("shape")]
    info = {
        "format": fmt,
        "lora_rank": max(ranks) if ranks else None,
        "dtype": sorted({v.get("dtype") for v in kopf.values()}),
        "tensors": len(kopf),
        "family": "flux.2-klein",
        "base_model": "black-forest-labs/FLUX.2-klein-base-4B",
        "steps": None,
        "trigger_prompt": None,
    }
    try:
        ti = json.loads(meta.get("training_info", "{}"))
        info["steps"] = ti.get("step")
    except ValueError:
        pass
    if meta.get("ss_base_model_version"):
        info["meta_base_model_version"] = meta["ss_base_model_version"]
    if meta.get("ss_steps") and info["steps"] is None:
        info["steps"] = int(meta["ss_steps"])
    if meta.get("ss_network_alpha"):
        info["lora_alpha"] = float(meta["ss_network_alpha"])
    ident = lies_trainer_identity(os.path.dirname(pfad)) if fmt == "peft" else None
    if ident:
        info["steps"] = ident.get("global_step")
        info["lora_alpha"] = ident.get("lora_alpha")
        info["resolution"] = ident.get("resolution")
        info["base_model"] = ident.get("base_model") or info["base_model"]
        info["family"] = ident.get("family") or info["family"]
    # Sidecar wie im Studio: <id>.json neben der Datei
    sidecar = os.path.splitext(pfad)[0] + ".json"
    if os.path.exists(sidecar) and os.path.getsize(sidecar) < 2**20:
        try:
            with open(sidecar, encoding="utf-8") as f:
                sc = json.load(f)
            for k in ("family", "base_model", "lora_rank", "steps", "trigger_prompt", "resolution"):
                if sc.get(k) is not None:
                    info[k] = sc[k]
        except (OSError, ValueError):
            pass
    return info
