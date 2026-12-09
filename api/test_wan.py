r"""Wan 2.2-TI2V-5B (Text-zu-Video) auf unserem Stack (07.12.2026): Funktionstest, Gold (fp32) und die Stufen des
Branches performance. Modell: scripts\wan_dit.py, Text-Encoder/VAE: scripts\wan22 (Kopien aus Wan2.2).

Ablauf: Prompt und Negativ-Prompt mit UMT5-XXL kodieren (fp32 auf der Karte, danach freigeben), DiT laden (Gold: fp32;
sonst Block-Linears fp16 und int8 zugleich, ~13 GB), je Stufe entrauschen (Euler, Flow-Matching mit Shift 5, CFG 5 wie
Wan: je Schritt ein bedingter und ein unbedingter Durchlauf), mit dem Wan-2.2-VAE in fp16 dekodieren.
Stufen (Flash-Variante, Turbo = int8-QK, W8A8):
  gold        fp32 ueberall, Attention SDPA in fp32 (Praezision fp32)
  alt         Flash "alt" (Stand 24.11.), fp16-GEMMs              - Ausgangsstand
  hd          Flash v7, fp16-GEMMs
  quality     Flash v7, die ersten 40 % der Schritte fp16, dann W8A8
  speed       Flash v7, W8A8
  superspeed  Turbo (v7-Bauart), W8A8
Umgebung:
  FT_WAN_DIR       Standard D:\models\wan22-ti2v-5b
  FT_WAN_STUFEN    Standard alt,hd,quality,speed,superspeed (Gold: Praezision fp32, Standard gold)
  FT_WAN_FRAMES    Standard 33 (4k+1)          FT_WAN_GROESSE  Standard 1280x704 (B x H)
  FT_WAN_SCHRITTE  Standard 50                 FT_WAN_CFG      Standard 5.0
  FT_WAN_PROMPTS   Komma-Liste aus MOTIVE (Standard katzen)
  FT_WAN_PORT      CFG auf zwei Karten: der unbedingte Durchlauf laeuft in einem Helfer-Prozess auf der zweiten Karte
                   (FT_WAN_ROLLE=helfer, gleiche Umgebung, eigene HIP_VISIBLE_DEVICES), Verbindung ueber 127.0.0.1:PORT
                   mit dem Schluessel aus FT_WAN_SCHLUESSEL. Start beider Prozesse: scripts\wan_zwei_karten.ps1
Start (Karte frei):  scripts\profil_schritt.ps1 -Karte 1 -Praezision mixed `
      -Skript ..\.claude\worktrees\mi50-vllm-vorabtest-ea64c0\api\test_wan.py   (Gold: -Praezision fp32)
Ergebnis: api\test_output\wan\*.mp4, *_bilder.png (5 Frames), *.npy (alle Frames uint8), ergebnisse_<praez>.jsonl"""
import gc
import json
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
from multiprocessing.connection import Client, Listener

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
sys.path.insert(0, os.path.join(os.path.dirname(API), "scripts"))
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import worker  # noqa: E402
import w8a8  # noqa: E402
import flash_gfx906  # noqa: E402
import wan_dit as wd  # noqa: E402

GOLD = not os.environ.get("FT_AUTOCAST")
FUSION = os.environ.get("FT_WAN_FUSION", "1") == "1"  # Schichtfusionen (ausser im Ausgangsstand alt)
DIR = os.environ.get("FT_WAN_DIR", r"D:\models\wan22-ti2v-5b")
PORT = int(os.environ.get("FT_WAN_PORT") or 0)  # 0: CFG auf einer Karte
ROLLE = os.environ.get("FT_WAN_ROLLE", "")
AUS = os.environ.get("FT_AUS") or os.path.join(API, "test_output", "wan")
HAD = os.environ.get("FT_HADAMARD", "1") == "1"  # Hadamard-Rotation vor int8 (Standard wie im Server)
NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
       "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
       "三条腿，背景人很多，倒着走")  # Wan sample_neg_prompt (shared_config.py)
MOTIVE = {
    "katzen": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    "fischer": ("An elderly fisherman in a yellow oilskin jacket and a dark blue knitted cap mends a net on a wooden "
                "pier at dawn; gulls glide over the calm harbour, soft mist, gentle camera push-in, natural colors."),
}
STUFEN = {  # Name -> (Flash, Turbo, W8A8, Anteil fp16-Schritte am Anfang)
    "alt": ("alt", False, False, 0.0), "hd": ("v7", False, False, 0.0), "quality": ("v7", False, True, 0.4),
    "speed": ("v7", False, True, 0.0), "superspeed": ("v7", True, True, 0.0), "gold": ("v7", False, False, 0.0)}


def flops(modell, L, n_ctx=512):
    """Ein Durchlauf: Linears 2*Gewichte*Token (Cross k/v auf 512 Text-Token), Attention 4*L^2*dim + 4*L*512*dim."""
    f = 0
    for name, p in modell.named_parameters():
        if p.ndim != 2 and not name.endswith("patch_embedding.weight"):
            continue
        n = p.numel()
        if ".cross_attn.k." in name or ".cross_attn.v." in name or name.startswith("text_embedding"):
            f += 2 * n * n_ctx
        elif name.startswith("time_"):
            f += 2 * n
        else:
            f += 2 * n * L
    return f + len(modell.blocks) * (4 * L * L + 4 * L * n_ctx) * modell.dim


def video_schreiben(pfad, frames, fps=24):
    """frames uint8 [F, H, W, 3] -> mp4 (PyAV: libx264, sonst mpeg4)."""
    import av
    for codec in ("libx264", "mpeg4"):
        try:
            with av.open(pfad, "w") as c:
                s = c.add_stream(codec, rate=fps)
                s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
                if codec == "mpeg4":
                    s.bit_rate = 20_000_000
                for fr in frames:
                    for p in s.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                        c.mux(p)
                for p in s.encode():
                    c.mux(p)
            return codec
        except Exception:  # noqa: BLE001
            continue
    return None


def main():
    praez = "fp32" if GOLD else "mixed"
    stufen = [x.strip() for x in os.environ.get("FT_WAN_STUFEN", "gold" if GOLD else
                                                "alt,hd,quality,speed,superspeed").split(",") if x.strip()]
    assert all((s == "gold") == GOLD for s in stufen), "gold nur mit Praezision fp32, die anderen nur mixed"
    frames = int(os.environ.get("FT_WAN_FRAMES", "33"))
    breite, hoehe = (int(v) for v in os.environ.get("FT_WAN_GROESSE", "1280x704").split("x"))
    schritte = int(os.environ.get("FT_WAN_SCHRITTE", "50"))
    cfg = float(os.environ.get("FT_WAN_CFG", "5.0"))
    motive = [x.strip() for x in os.environ.get("FT_WAN_PROMPTS", "katzen").split(",") if x.strip()]
    device = karte_einrichten()
    print(f"Wan 5B ({praez}): Stufen {stufen}, {breite}x{hoehe}, {frames} Frames, {schritte} Schritte, CFG {cfg}, "
          f"Motive {motive}, {'zwei Karten (CFG geteilt)' if PORT and cfg != 1.0 else 'eine Karte'}", flush=True)

    # 1. Text (UMT5-XXL fp32, ~23 GB) kodieren und freigeben
    t0 = time.time()
    t5m, kodiere = wd.t5_laden(os.path.join(DIR, "models_t5_umt5-xxl-enc-bf16.pth"), os.path.join(DIR, "google",
                                                                                                    "umt5-xxl"), device)
    texte = {m: kodiere(MOTIVE[m]) for m in motive}
    neg = kodiere(NEG)
    del t5m, kodiere
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Text kodiert ({', '.join(f'{m}: {t.shape[1]} Token' for m, t in texte.items())}, negativ "
          f"{neg.shape[1]}; {time.time() - t0:.1f} s), Encoder freigegeben", flush=True)
    for m, t in list(texte.items()) + [("neg", neg)]:
        assert torch.isfinite(t).all(), f"T5-Ausgabe {m} nicht endlich"
    helfer = None
    if PORT and cfg != 1.0:  # erst jetzt: der Helfer laedt seinen DiT, waehrend hier der Text-Encoder laeuft
        helfer = verbinden()
        helfer.send(("neg", neg.cpu()))

    # 2. DiT
    t0 = time.time()
    modell = wd.dit_laden(DIR, device, torch.float32)
    n8 = 0 if GOLD else w8a8.einbauen(modell, danach_fp16=True, praefixe=("blocks.",), had=HAD)
    torch.cuda.empty_cache()
    print(f"DiT geladen ({time.time() - t0:.1f} s): {n8} Schichten int8+fp16; belegt "
          f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GB", flush=True)
    def entrausche(motiv, stufe, n_frames, n_schritte):
        flash, turbo, an_w8, anteil = STUFEN[stufe]
        n16 = min(n_schritte - 1, max(1, round(n_schritte * anteil))) if anteil and n_schritte > 1 else 0
        flash_gfx906.waehle(flash)
        wd.FUSION = FUSION and stufe != "alt"  # Ausgangsstand ohne Schichtfusionen (scripts\wan_fusion.py)
        if helfer:
            helfer.send(("stufe", flash, wd.FUSION))
        flash_gfx906.TURBO, w8a8.AKTIV, w8a8.GLATT = (False, False, False) if n16 else (turbo, an_w8, False)
        lf, lh, lw = (n_frames - 1) // 4 + 1, hoehe // 16, breite // 16
        g = torch.Generator(device="cpu").manual_seed(11)
        x = torch.randn(48, lf, lh, lw, generator=g).to(device)
        sig = wd.zeitplan(n_schritte)
        ac = nullcontext() if GOLD else torch.autocast("cuda", dtype=torch.float16)
        torch.cuda.synchronize(device)
        t0 = time.time()
        with torch.no_grad(), ac:
            c_emb, u_emb = modell.text(texte[motiv]), modell.text(neg)
            for i in range(n_schritte):
                if n16 and i == n16:
                    flash_gfx906.TURBO, w8a8.AKTIV = turbo, an_w8
                t = sig[i].item() * 1000
                if helfer:  # unbedingter Durchlauf gleichzeitig auf der zweiten Karte
                    helfer.send(("schritt", x.cpu(), t, flash_gfx906.TURBO, w8a8.AKTIV))
                    vc = modell(x, t, c_emb)
                    vu = helfer.recv().to(device)
                else:
                    vc = modell(x, t, c_emb)
                    vu = modell(x, t, u_emb) if cfg != 1.0 else vc
                x = x + (sig[i + 1] - sig[i]).item() * (vu + cfg * (vc - vu))
                torch.cuda.synchronize(device)
        t_entr = time.time() - t0
        flash_gfx906.TURBO, w8a8.AKTIV = False, False
        return x.cpu(), t_entr, lf * (lh // 2) * (lw // 2)

    def dekodiere(vae, x, ziel=None):
        torch.cuda.synchronize(device)
        t0 = time.time()
        with torch.no_grad():
            vid = vae.decode([x.to(device)])[0]  # [3, F, H, W] in [-1, 1]
        torch.cuda.synchronize(device)
        t_dec = time.time() - t0
        endlich = bool(torch.isfinite(vid).all())
        arr = ((vid.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        del vid
        if ziel:
            np.save(ziel + ".npy", arr)
            idx = np.linspace(0, arr.shape[0] - 1, 5).round().astype(int)
            streifen = np.concatenate([arr[i][::2, ::2] for i in idx], axis=1)
            Image.fromarray(streifen).save(ziel + "_bilder.png")
            video_schreiben(ziel + ".mp4", arr)
        return t_dec, endlich

    os.makedirs(AUS, exist_ok=True)
    protokoll = os.path.join(AUS, f"ergebnisse_{praez}.jsonl")
    # 3. Entrauschen aller Auftraege (DiT allein auf der Karte), Latents auf der CPU sammeln
    for stufe in stufen:  # Aufwaermen: 5 Frames, 1 Schritt (nicht gezaehlt; Kernel uebersetzen)
        entrausche(motive[0], stufe, 5, 1)
    print("aufgewaermt", flush=True)
    liste = [(m, s) for m in motive for s in stufen]
    fertig = []
    for n, (motiv, stufe) in enumerate(liste, 1):
        ziel = os.path.join(AUS, f"wan5b_{motiv}_{frames}f_{schritte}s_{stufe}")
        if os.path.exists(ziel + ".npy"):
            continue
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            lat, t_entr, L = entrausche(motiv, stufe, frames, schritte)
        except torch.cuda.OutOfMemoryError as e:
            print(f"[{n}/{len(liste)}] {motiv} {stufe}: Speicher reicht nicht ({str(e).splitlines()[0][:160]})",
                  flush=True)
            continue
        torch.save(lat, ziel + "_latent.pt")
        durchl = schritte * (2 if cfg != 1.0 else 1)
        fl = durchl * flops(modell, L)
        zeile = {"motiv": motiv, "stufe": stufe, "frames": frames, "breite": breite, "hoehe": hoehe, "steps": schritte,
                 "cfg": cfg, "durchlaeufe": durchl, "karten": 2 if helfer else 1,
                 "token": L, "praezision": praez, "denoise_s": round(t_entr, 2),
                 "je_durchlauf_s": round(t_entr / durchl, 3), "latent_endlich": bool(torch.isfinite(lat).all()),
                 "spitze_dit_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2), "flops": fl,
                 "tflops_eff": round(fl / t_entr / 1e12, 2), "pfad": ziel}
        fertig.append((zeile, lat))
        print(f"[{n}/{len(liste)}] {motiv} {stufe}: Entrauschen {t_entr:.1f} s ({t_entr / durchl:.2f} s je Durchlauf, "
              f"L {L}), Spitze {zeile['spitze_dit_gb']:.1f} GB, {zeile['tflops_eff']:.2f} TF"
              f"{'' if zeile['latent_endlich'] else ', NaN/Inf!'}", flush=True)
    if helfer:
        helfer.send(("ende",))
        helfer.close()
    # 4. DiT freigeben, dann dekodieren (der Wan-VAE braucht allein 15-19 GB: Cache je Faltung, 704x1280x512)
    del modell
    gc.collect()
    torch.cuda.empty_cache()
    vae = wd.vae_laden(os.path.join(DIR, "Wan2.2_VAE.pth"), device, torch.float16)
    dekodiere(vae, torch.zeros(48, 2, hoehe // 16, breite // 16))  # Aufwaermen
    for zeile, lat in fertig:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_dec, endlich = dekodiere(vae, lat, zeile["pfad"])
        zeile.update(decode_s=round(t_dec, 2), endlich=endlich and zeile["latent_endlich"],
                     spitze_vae_gb=round(torch.cuda.max_memory_allocated(device) / 2**30, 2))
        with open(protokoll, "a", encoding="utf-8") as f:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
        print(f"VAE {zeile['motiv']} {zeile['stufe']}: {t_dec:.1f} s, Spitze {zeile['spitze_vae_gb']:.1f} GB"
              f"{'' if endlich else ', NaN/Inf!'}", flush=True)
    print("fertig", flush=True)


def karte_einrichten():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 4 * 2**30) / gesamt, device)  # Luft fuer ZLUDA/MIOpen
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    wd.GOLD = GOLD
    return device


def _schluessel():
    s = os.environ.get("FT_WAN_SCHLUESSEL", "")
    if len(s) < 16:
        raise SystemExit(r"FT_WAN_SCHLUESSEL fehlt (scripts\wan_zwei_karten.ps1 setzt ihn)")
    return s.encode()


def verbinden(warten_s=600):
    """Hauptprozess: Verbindung zum Helfer (der laedt parallel seinen DiT und lauscht dann)."""
    t0 = time.time()
    while True:
        try:
            return Client(("127.0.0.1", PORT), authkey=_schluessel())
        except (ConnectionRefusedError, OSError):
            if time.time() - t0 > warten_s:
                raise
            time.sleep(2)


def helfer_main():
    """Helfer auf der zweiten Karte: rechnet je Schritt den unbedingten Durchlauf (Negativ-Prompt) mit demselben DiT
    und denselben Kerneln wie der Hauptprozess; Ergebnis daher bitgleich zum Lauf auf einer Karte."""
    device = karte_einrichten()
    t0 = time.time()
    modell = wd.dit_laden(DIR, device, torch.float32)
    n8 = 0 if GOLD else w8a8.einbauen(modell, danach_fp16=True, praefixe=("blocks.",), had=HAD)
    torch.cuda.empty_cache()
    print(f"Helfer: DiT geladen ({time.time() - t0:.1f} s, {n8} Schichten int8+fp16), warte auf 127.0.0.1:{PORT}",
          flush=True)
    ac = nullcontext() if GOLD else torch.autocast("cuda", dtype=torch.float16)
    with Listener(("127.0.0.1", PORT), authkey=_schluessel()) as lst, lst.accept() as c:
        neg, u_emb, n = None, None, 0
        while True:
            try:
                msg = c.recv()
            except EOFError:
                break
            if msg[0] == "neg":
                neg, u_emb = msg[1].to(device), None
            elif msg[0] == "stufe":
                flash_gfx906.waehle(msg[1])
                wd.FUSION = msg[2]
            elif msg[0] == "schritt":
                _, x, t, turbo, an_w8 = msg
                flash_gfx906.TURBO, w8a8.AKTIV = turbo, an_w8
                with torch.no_grad(), ac:
                    if u_emb is None:
                        u_emb = modell.text(neg)
                    v = modell(x.to(device), t, u_emb)
                c.send(v.cpu())
                n += 1
            elif msg[0] == "ende":
                break
    print(f"Helfer: {n} Durchlaeufe, beendet", flush=True)


if __name__ == "__main__":
    helfer_main() if ROLLE == "helfer" else main()
