r"""W8A8-Varianten gegen Gold (02.12.2026): Woher kommt die Abweichung, und was holt sie zurueck?
Alle Varianten mit Flash v7, VAE fp16, Base, 20 Schritte, Guidance 5, Seed 11, Lauf-Sheets v4ext2-Endstand 1024 px
(Zauberer, Ritter, Frosch); Gold-Bilder aus test_referenz.py (test_output\referenz\reihe\*_1024_gold.png).
  v7_ohne       - ohne Turbo (Referenzstufe ohne Quantisierung)
  sim_w8        - nur Gewichte int8 (je Ausgangskanal), Aktivierungen fp16 (Simulation, Tempo ohne Aussage)
  sim_a8        - nur Aktivierungen int8 (je Token), Gewichte fp16 (Simulation)
  smooth        - echtes W8A8 mit SmoothQuant (alpha 0.5, Kanal-Maxima aus einem Kalibrierlauf mit anderen Motiven)
  schutz        - echtes W8A8, die Schichten mit dem groessten int8-Fehler (Kalibrierlauf) bleiben fp16
  fp16_4/fp16_8 - die ersten 4 bzw. 8 Schritte ohne Turbo, danach v7 + "w8a8"
  voll_fp16_4   - die ersten 4 Schritte ohne Turbo, danach v7 + "voll"
Dazu Pavillon (ohne LoRA, Seed 1234, Guidance 4, Negativ " ") mit 50 Schritten wie output\samples\...171512:
gold (Praezision fp32), v7_ohne, v7_voll.
Start wie test_referenz.py ueber scripts\profil_schritt.ps1 -Skript ..\api\test_w8a8_varianten.py;
FT_TEIL=0/2 bzw. 1/2 teilt die Mixed-Auftraege auf zwei Karten; FT_KURZ=1 = Probelauf mit 2 Schritten.
Ergebnisse: test_output\w8a8_varianten\ (Bilder, ergebnisse.jsonl, kalibrierung.txt)"""
import gc
import json
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import test_referenz as tr  # noqa: E402  (setzt bei Gold die fp32-Attention, laedt worker/w8a8)
import torch  # noqa: E402

worker, w8a8, flash_gfx906, vae_schnell, flux2_utils = tr.worker, tr.w8a8, tr.flash_gfx906, tr.vae_schnell, tr.flux2_utils
GOLD = tr.GOLD
KURZ = os.environ.get("FT_KURZ") == "1"
AUS = os.path.join(API, "test_output", "w8a8_varianten" + ("_kurz" if KURZ else ""))
PAV = ("a minimalist concrete and glass pavilion on a still lake at blue hour, warm interior light, "
       "reflection in the water, pine forest")
VARIANTEN = {  # Name -> (turbo, Modus, fp16-Schritte am Anfang)
    "v7_ohne": (None, None, 0),
    "sim_w8": (None, "w8sim", 0),
    "sim_a8": (None, "a8sim", 0),
    "smooth": ("w8a8", "smooth", 0),
    "schutz": ("w8a8", "schutz", 0),
    "fp16_4": ("w8a8", None, 4),
    "fp16_8": ("w8a8", None, 8),
    "voll_fp16_4": ("voll", None, 4),
    "v7_voll": ("voll", None, 0),  # nur Pavillon (Figuren liegen aus der Reihe vor)
    # Kombinationen (zweite Runde 02.12.2026)
    "smooth_fp16_4": ("w8a8", "smooth", 4),
    "smooth_fp16_8": ("w8a8", "smooth", 8),
    "smooth_voll": ("voll", "smooth", 0),
    # Hadamard-Rotation vor der int8-Quantisierung (09.12.2026, w8a8.had_rot; Gewichte je Schicht beim ersten Aufruf
    # rotiert und neu quantisiert, auch nach einem LoRA-Merge). Fuer den fairen Vergleich mit FT_GATE_RES=0
    # FT_SWIGLU=0 FT_LN_MOD=0 starten: die fusionierten FLUX-Kernel kennen die Rotation nicht.
    "w8a8_u": ("w8a8", None, 0),
    "had": ("w8a8", "had", 0),
    "voll_u": ("voll", None, 0),
    "had_voll": ("voll", "had", 0),
    # wie im Server (fusionierte FLUX-Kernel an): ohne und mit eingebauter Rotation (w8a8.einbauen had=True,
    # Rotation in den Quant-Kerneln). Die fus_had*-Varianten nur in einem eigenen Lauf (FT_NUR), da einbauen fuer
    # den ganzen Lauf gilt.
    "fus_w8a8": ("w8a8", None, 0),
    "fus_voll": ("voll", None, 0),
    "fus_had": ("w8a8", None, 0),
    "fus_had_voll": ("voll", None, 0),
    "fus_q": ("w8a8", None, 8),  # Stufe quality (8 von 20 Schritten fp16), fusionierte Kernel
    "fus_had_q": ("w8a8", None, 8),
}
ALPHA = 0.5
SCHUTZ_ANTEIL = 0.10  # Anteil der Schichten (nach int8-Fehler), die fp16 bleiben
MODUS = {"m": None}
SCHICHTEN = {}  # name -> Modul
KAL = {}  # name -> {"amax": Tensor [K], "fehler": [..]}
SCHUTZ = set()


def auftraege():
    schritte = 2 if KURZ else 20
    liste = []
    if GOLD:
        liste.append(("pavillon_s1234_50", "gold", {"prompt": PAV, "negative_prompt": " ", "seed": 1234, "width": 1024,
                                                   "height": 1024, "steps": 2 if KURZ else 50, "guidance": 4.0,
                                                   "lora": ""}))
        return liste
    for v in ("v7_ohne", "v7_voll"):
        liste.append(("pavillon_s1234_50", v, {"prompt": PAV, "negative_prompt": " ", "seed": 1234, "width": 1024,
                                               "height": 1024, "steps": 2 if KURZ else 50, "guidance": 4.0, "lora": ""}))
    for v in VARIANTEN:
        if v == "v7_voll":
            continue
        for figur in (["zauberer"] if KURZ else tr.FIGUREN):
            liste.append((f"v4ext2_{figur}_1024", v, {"prompt": tr.VORLAGE.format(tr.FIGUREN[figur]),
                                                       "negative_prompt": "", "seed": 11, "width": 1024, "height": 1024,
                                                       "steps": schritte, "guidance": 5.0, "lora": tr.ENDSTAND}))
    nur = [v for v in os.environ.get("FT_NUR", "").split(",") if v]
    if nur:
        liste = [a for a in liste if a[1] in nur]
    teil = os.environ.get("FT_TEIL")
    if teil:
        k, n = (int(s) for s in teil.split("/"))
        liste = [a for i, a in enumerate(liste) if i % n == k]
    return liste


def quant_zeilen(x2d):
    """Fake-Quant je Zeile (Token) symmetrisch auf int8, wie w8_quant."""
    s = x2d.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    return (torch.round(x2d.float() / s).clamp_(-127, 127) * s).to(x2d.dtype)


def umhuellen(name, m):
    orig = m.forward  # w8a8-Forward (prueft w8a8.AKTIV selbst)

    def forward(x):
        modus = MODUS["m"]
        if modus is None or not torch.is_autocast_enabled():
            return orig(x)
        b = m.bias.half() if m.bias is not None else None
        x2d = x.reshape(-1, x.shape[-1])
        if modus == "kalib":
            xh = x2d.half()
            y = torch.nn.functional.linear(xh, m.weight.half(), b)
            k = KAL.setdefault(name, {"amax": None, "fehler": []})
            a = xh.float().abs().amax(dim=0)
            k["amax"] = a if k["amax"] is None else torch.maximum(k["amax"], a)
            xc = x2d.float().contiguous()
            yq = w8a8.linear_int8(xc, m._w8, m._sw, m.bias)
            k["fehler"].append(((yq.float() - y.float()).norm() / y.float().norm().clamp(min=1e-12)).item())
            return y.reshape(*x.shape[:-1], m.out_features)
        if modus == "w8sim":
            w = (m._w8.half() * m._sw.half()[:, None])
            return torch.nn.functional.linear(x2d.half(), w, b).reshape(*x.shape[:-1], m.out_features)
        if modus == "a8sim":
            return torch.nn.functional.linear(quant_zeilen(x2d.half()), m.weight.half(), b).reshape(
                *x.shape[:-1], m.out_features)
        if modus == "had" and w8a8.AKTIV and m.in_features % w8a8.HAD_N == 0:
            schl = (m.weight.data_ptr(), m.weight._version)
            if getattr(m, "_had_schl", None) != schl:  # nach LoRA-Merge neu (Gewicht geaendert)
                m._w8h, m._swh = w8a8.quant_gewicht(w8a8.had_rot(m.weight.detach().float()))
                m._had_schl = schl
            return w8a8.linear_int8(w8a8.had_rot(x2d).contiguous(), m._w8h, m._swh, m.bias).reshape(
                *x.shape[:-1], m.out_features)
        if modus == "smooth" and w8a8.AKTIV:
            xs = (x2d.float() / m._glatt[None, :]).contiguous()
            return w8a8.linear_int8(xs, m._w8s, m._sws, m.bias).reshape(*x.shape[:-1], m.out_features)
        if modus == "schutz" and w8a8.AKTIV and name in SCHUTZ:
            return torch.nn.functional.linear(x2d.half(), m.weight.half(), b).reshape(*x.shape[:-1], m.out_features)
        return orig(x)

    m.forward = forward


def glaetten_vorbereiten():
    """SmoothQuant: s_j = max|X_j|^a / max|W_j|^(1-a); X/s und W*s, W*s je Ausgangskanal neu auf int8."""
    for name, m in SCHICHTEN.items():
        if hasattr(m, "_w8s"):
            continue
        ax = KAL[name]["amax"].float().clamp(min=1e-5)
        aw = m.weight.float().abs().amax(dim=0).clamp(min=1e-5)
        s = (ax.pow(ALPHA) / aw.pow(1 - ALPHA)).clamp(min=1e-3, max=1e3)
        m._glatt = s.contiguous()
        m._w8s, m._sws = w8a8.quant_gewicht(m.weight.float() * s[None, :])
    torch.cuda.empty_cache()


class Schrittschalter:
    """Ersatz-Server fuer worker.erzeuge(melden=True): schaltet Turbo/W8A8 nach den ersten fp16-Schritten zu."""
    wid = 9

    def __init__(self, turbo, fp16_schritte):
        self.turbo, self.n = turbo, fp16_schritte

    def post(self, art, daten, **k):
        if art == "progress" and self.n and daten.get("phase") == "denoise":
            an = daten["step"] >= self.n
            w8a8.AKTIV = an and self.turbo in ("w8a8", "voll")
            flash_gfx906.TURBO = an and self.turbo == "voll"
        return {}


def main():
    liste = auftraege()
    praez = "fp32" if GOLD else "mixed"
    print(f"{len(liste)} Auftraege ({praez}){' KURZ' if KURZ else ''}", flush=True)
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        mc = json.load(f)["model"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    info = flux2_utils.FLUX2_MODEL_INFO[mc["model_version"]]
    te = flux2_utils.load_text_embedder(info, mc["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(mc["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, mc["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    if not GOLD:
        had = [v.startswith("fus_had") for _, v, _ in liste]
        if any(had) and not all(had):
            raise SystemExit("fus_had*-Varianten nur ohne andere Varianten im selben Lauf (FT_NUR)")
        print(f"Hadamard-Rotation eingebaut: {all(had) and bool(had)}", flush=True)
        w8a8.einbauen(modell, danach_fp16=True, had=all(had) and bool(had))
        for name, m in modell.named_modules():
            if getattr(m, "_w8_eingebaut", False):
                SCHICHTEN[name] = m
                umhuellen(name, m)
    schalter = worker.LoraSchalter(modell, torch.float32 if GOLD else torch.float16, device, 2, mc["dit"])
    cache = {}

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te
    loras = {}
    os.makedirs(AUS, exist_ok=True)

    def lauf(name, variante, p, ziel, turbo, fp16_schritte, modus):
        if p["lora"] not in loras:
            loras[p["lora"]] = tr.lora_aufloesen(p["lora"])
        t = {"task_id": f"{name}_{variante}", "prompt": p["prompt"], "negative_prompt": p["negative_prompt"],
             "seed": p["seed"], "width": p["width"], "height": p["height"], "steps": p["steps"],
             "guidance": p["guidance"], "loras": loras[p["lora"]], "ref_images": [], "vae": "fp32" if GOLD else "fp16",
             "flash": "v7", "out_path": ziel, "meta": {"test": "w8a8_varianten", "variante": variante}}
        if turbo:
            t["turbo"] = turbo
        MODUS["m"] = modus
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            erg = worker.erzeuge(t, Schrittschalter(turbo, fp16_schritte), schalter, kodiere, ae, modell, info, device,
                                 praez, melden=bool(fp16_schritte))
        finally:
            MODUS["m"] = None
        return erg["meta"]["timings"]

    # Kalibrierung (nur fuer smooth/schutz): andere Motive, 8 Schritte, fp16 ohne Turbo
    if any(v in ("smooth", "schutz") for _, v, _ in liste):
        kdatei = os.path.join(AUS, "kalibrierung.pt")
        if os.path.exists(kdatei):
            KAL.update(torch.load(kdatei))
        else:
            for kname, prompt, lora in (
                    ("kal_zwerg", tr.VORLAGE.format("a dwarf with a red beard, a horned helmet and a battle axe"),
                     tr.ENDSTAND),
                    ("kal_hafen", "a small fishing harbour at sunset, wooden boats, seagulls, warm light", "")):
                p = {"prompt": prompt, "negative_prompt": "", "seed": 5, "width": 1024, "height": 1024,
                     "steps": 2 if KURZ else 8, "guidance": 5.0, "lora": lora}
                t0 = time.time()
                lauf(kname, "kalib", p, os.path.join(AUS, f"{kname}.png"), None, 0, "kalib")
                print(f"Kalibrierung {kname}: {time.time() - t0:.0f} s", flush=True)
            torch.save({k: {"amax": v["amax"].cpu(), "fehler": v["fehler"]} for k, v in KAL.items()}, kdatei)
        for k in KAL:
            KAL[k]["amax"] = KAL[k]["amax"].to(device)
        rang = sorted(KAL, key=lambda k: -sum(KAL[k]["fehler"]) / len(KAL[k]["fehler"]))
        SCHUTZ.update(rang[:max(1, round(len(rang) * SCHUTZ_ANTEIL))])
        with open(os.path.join(AUS, "kalibrierung.txt"), "w", encoding="utf-8") as f:
            f.write(f"{len(rang)} Schichten; relativer int8-Fehler (W8A8 gegen fp16, Mittel ueber alle Aufrufe)\n")
            for k in rang:
                fe = KAL[k]["fehler"]
                a = KAL[k]["amax"]
                f.write(f"{'*' if k in SCHUTZ else ' '} {k:<45} {sum(fe) / len(fe):.4f}  Kanal-Max {a.max().item():9.1f}"
                        f"  Median {a.median().item():7.2f}\n")
        print(f"Schutz ({len(SCHUTZ)}): {', '.join(rang[:len(SCHUTZ)])}", flush=True)
        if any(v == "smooth" for _, v, _ in liste):
            glaetten_vorbereiten()

    protokoll = os.path.join(AUS, f"ergebnisse_{praez}.jsonl")
    for n, (name, variante, p) in enumerate(liste, 1):
        ziel = os.path.join(AUS, f"{name}_{variante}.png")
        if os.path.exists(ziel):
            continue
        if GOLD:
            turbo, modus, fp16_schritte = None, None, 0
        else:
            turbo, modus, fp16_schritte = VARIANTEN[variante]
        z = lauf(name, variante, p, ziel, turbo, fp16_schritte, modus)
        zeile = {"name": name, "variante": variante, "steps": p["steps"], "denoise_s": z["denoise_s"],
                 "total_s": z["total_s"], "spitze_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2)}
        with open(protokoll, "a", encoding="utf-8") as f:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(liste)}] {name} {variante}: Entrauschen {z['denoise_s']:.1f} s", flush=True)
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
