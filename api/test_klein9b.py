r"""FLUX.2 klein 9B (distilled) mit den Stufen des Branches performance (06.12.2026): Gesamtgewinn wie
api\uebersicht_gesamt.py fuer den 4B, aber ohne LoRA (die 4B-LoRA passt nicht). Eine Karte, Server nicht noetig.

Unterschiede zum 4B-Ablauf (test_referenz.py, Satz "gesamt"), weil DiT (18 GB bf16) + Qwen3-8B (16 GB) nicht
gleichzeitig auf eine 32-GB-Karte passen und der Rechner nur 32 GB RAM hat (fp32-DiT = 36 GB):
  1. Text-Encoder laden, Prompt kodieren (Cache auf der CPU), Encoder wieder freigeben.
  2. DiT in bf16 direkt auf die Karte, dann Linear-Gewichte der Bloecke -> fp16, alles andere -> fp32. Die Werte
     stammen aus bf16, das ist also genau der Zustand des 4B-Wegs (fp32 laden, w8a8.einbauen(danach_fp16=True)).
  3. Stufen wie test_referenz.STUFEN ueber worker.erzeuge_mit_reserve (gleicher Code wie der Server).
Umgebung:
  FT_9B_DIR       Modellordner (Standard D:\models\flux2-klein-9b: flux-2-klein-9b.safetensors, text_encoder\, tokenizer\)
  FT_GROESSEN     Standard 1024,1536,2048
  FT_GES_STUFEN   Standard hd,hdfast,quality,speed,superspeed; Ausgangsstand "alt" in eigenem Lauf mit
                  FT_LORA_HOOK=alt FT_QK_ROPE=0 FT_GATE_RES=0 FT_SWIGLU=0 FT_LN_MOD=0 (wie beim 4B)
  FT_GES_SCHRITTE Standard 8 (wie die 4B-distilled-Reihe)
Start (Karte frei):  scripts\profil_schritt.ps1 -Karte 1 -Praezision mixed `
      -Skript ..\.claude\worktrees\mi50-vllm-vorabtest-ea64c0\api\test_klein9b.py
Ergebnis: api\test_output\klein9b\*.png und ergebnisse_mixed.jsonl"""
import gc
import json
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
DIR9 = os.environ.get("FT_9B_DIR", r"D:\models\flux2-klein-9b")
os.environ.setdefault("FT_QWEN3_8B_TOKENIZER", os.path.join(DIR9, "tokenizer"))
import torch  # noqa: E402

import test_referenz as tr  # noqa: E402  (importiert worker, w8a8, vae_schnell, flash_gfx906)
from test_referenz import worker, w8a8, vae_schnell, flash_gfx906, flux2_utils  # noqa: E402

AUS = os.environ.get("FT_AUS") or os.path.join(API, "test_output", "klein9b")
HAD = os.environ.get("FT_HADAMARD", "1") == "1"  # Hadamard-Rotation vor int8 (Standard wie im Server)


def main():
    assert not tr.GOLD, "nur Praezision mixed (fp32-DiT passt nicht in den Speicher)"
    groessen = [int(x) for x in os.environ.get("FT_GROESSEN", "1024,1536,2048").split(",") if x.strip()]
    stufen = [x.strip() for x in os.environ.get("FT_GES_STUFEN", "hd,hdfast,quality,speed,superspeed").split(",")
              if x.strip()]
    schritte = int(os.environ.get("FT_GES_SCHRITTE", "8"))
    prompt = tr.VORLAGE.format(tr.FIGUREN["zauberer"])
    liste = [(f"k9_zauberer_{g}", s, g) for g in groessen for s in stufen]
    with open(os.path.join(tr.CONF, "config.json"), encoding="utf-8-sig") as f:
        m = json.load(f)["model"]
    info = flux2_utils.FLUX2_MODEL_INFO["klein-9b"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    print(f"{len(liste)} Auftraege, Stufen {stufen}, Groessen {groessen}, {schritte} Schritte", flush=True)

    # 1. Text: kodieren und Encoder wieder freigeben
    t0 = time.time()
    te = flux2_utils.load_text_embedder(info, os.path.join(DIR9, "text_encoder", "model-00001-of-00004.safetensors"),
                                        dtype=torch.bfloat16, device=device, disable_mmap=True)
    te.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        ctx = te([prompt]).cpu()
    del te
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Text kodiert ({ctx.shape}, {time.time() - t0:.1f} s), Encoder freigegeben", flush=True)
    cache = {prompt: ctx}

    def kodiere(p):
        if p not in cache:
            raise RuntimeError(f"Prompt nicht vorab kodiert: {p[:60]}")
        return cache[p]

    # 2. DiT bf16 -> Bloecke-Linear fp16, Rest fp32
    t0 = time.time()
    dit = os.path.join(DIR9, "flux-2-klein-9b.safetensors")
    modell = flux2_utils.load_flow_model(device, info, dit, "torch", False, device, torch.bfloat16)
    modell.to(device).eval().requires_grad_(False)
    n16 = n32 = 0
    with torch.no_grad():
        for name, mod in modell.named_modules():
            block_lin = isinstance(mod, torch.nn.Linear) and name.startswith(("double_blocks.", "single_blocks."))
            for pn, p in mod.named_parameters(recurse=False):
                if block_lin and pn == "weight":
                    p.data = p.data.half()
                    n16 += p.numel()
                else:
                    p.data = p.data.float()
                    n32 += p.numel()
            for bn, b in mod.named_buffers(recurse=False):
                if b.is_floating_point():
                    setattr(mod, bn, b.float())
    torch.cuda.empty_cache()
    params = [(n, p.numel()) for n, p in modell.named_parameters() if p.ndim == 2]
    n_bloecke, hidden = len(modell.double_blocks) + len(modell.single_blocks), modell.hidden_size
    # FT_9B_GEWICHTE: "fp16" (nur fp16-Satz: alt, hd, hdfast), "int8" (nur int8-Satz, fp16-Gewichte der Bloecke
    # freigegeben: speed, superspeed), "beide" (quality; ~26 GB Grundlast, bei 2048 px zu knapp)
    satz = os.environ.get("FT_9B_GEWICHTE", "beide")
    erlaubt = {"fp16": {"alt", "hd", "hdfast"}, "int8": {"speed", "superspeed"}, "beide": set(tr.STUFEN)}[satz]
    assert set(stufen) <= erlaubt, f"Stufen {stufen} passen nicht zum Gewichtssatz {satz}"
    n8 = 0
    if satz in ("int8", "beide"):
        n8 = w8a8.einbauen(modell, danach_fp16=True, had=HAD)
    if satz == "int8":  # der int8-Weg liest nur _w8/_sw; ein Zugriff auf weight faellt mit leerem Tensor sofort auf
        for name, mod in modell.named_modules():
            if getattr(mod, "_w8_eingebaut", False):
                mod.weight.data = torch.empty(0, dtype=torch.float16, device=device)
    torch.cuda.empty_cache()
    print(f"DiT geladen ({time.time() - t0:.1f} s): {n16 / 1e9:.2f} G Parameter fp16, {n32 / 1e9:.2f} G fp32, "
          f"{n8} Schichten int8, Gewichtssatz {satz}; belegt {torch.cuda.memory_allocated(device) / 2**30:.1f} GB", flush=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(m["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2, dit)

    protokoll = os.path.join(AUS, "ergebnisse_mixed.jsonl")
    os.makedirs(AUS, exist_ok=True)
    # Aufwaermen je Stufe (512 px, 1 Schritt, nicht gezaehlt): Kernel uebersetzen, rocBLAS-Loesungen laden
    for stufe in stufen:
        flash, turbo, vae = tr.STUFEN[stufe]
        t = {"task_id": f"warm_{stufe}", "prompt": prompt, "negative_prompt": "", "seed": 1, "width": 512,
             "height": 512, "steps": 1, "guidance": 1.0, "loras": [], "ref_images": [], "vae": vae, "flash": flash,
             "out_path": os.path.join(AUS, "_warm.png"), "meta": {}}
        if turbo:
            t["turbo"] = turbo
        worker.erzeuge(t, tr.KeinServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=False)
    print("aufgewaermt", flush=True)
    for n, (name, stufe, g) in enumerate(liste, 1):
        ziel = os.path.join(AUS, f"{name}_{stufe}.png")
        if os.path.exists(ziel):
            continue
        flash, turbo, vae = tr.STUFEN[stufe]
        t = {"task_id": f"{name}_{stufe}", "prompt": prompt, "negative_prompt": "", "seed": 11, "width": g,
             "height": g, "steps": schritte, "guidance": 1.0, "loras": [], "ref_images": [], "vae": vae,
             "flash": flash, "out_path": ziel, "meta": {"test": "klein9b", "stufe": stufe}}
        if turbo:
            t["turbo"] = turbo
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            erg = worker.erzeuge_mit_reserve(t, tr.KeinServer(), schalter, kodiere, ae, modell, info, device, "mixed")
        except torch.cuda.OutOfMemoryError as e:
            meldung = str(e).splitlines()[0][:160]
            with open(protokoll, "a", encoding="utf-8") as f:
                f.write(json.dumps({"satz": "gesamt9b", "name": name, "stufe": stufe, "groesse": g, "fehler": "OOM",
                                    "meldung": meldung}, ensure_ascii=False) + "\n")
            print(f"[{n}/{len(liste)}] {name} {stufe}: Speicher reicht nicht ({meldung})", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        torch.cuda.synchronize(device)
        z = erg["meta"]["timings"]
        s_img = (g // 16) * (g // 16)
        s_txt = (z.get("text_token") or (ctx.shape[1],))[0]
        fl = schritte * tr.flops_je_durchlauf(params, s_img, s_txt, n_bloecke, hidden)
        zeile = {"satz": "gesamt9b", "name": name, "stufe": stufe, "groesse": g, "seed": 11, "steps": schritte,
                 "denoise_s": z["denoise_s"], "decode_s": z["decode_s"], "total_s": z["total_s"], "vae": z.get("vae"),
                 "spitze_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2), "token_bild": s_img,
                 "token_text": s_txt, "flops": fl, "tflops_eff": round(fl / z["denoise_s"] / 1e12, 2),
                 "flash_kernel": erg["meta"].get("flash_kernel"), "pfad": ziel, "gewichtssatz": satz,
                 "schalter": {k: os.environ.get(k) for k in ("FT_LORA_HOOK", "FT_QK_ROPE", "FT_GATE_RES", "FT_SWIGLU",
                                                             "FT_LN_MOD")}}
        with open(protokoll, "a", encoding="utf-8") as f:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(liste)}] {name} {stufe}: Entrauschen {z['denoise_s']:.1f} s, gesamt {z['total_s']:.1f} s, "
              f"Spitze {zeile['spitze_gb']:.1f} GB, {zeile['tflops_eff']:.2f} TF", flush=True)
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
