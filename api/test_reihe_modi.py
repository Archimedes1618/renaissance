r"""Auftragsreihe Modi x Aufloesungen ueber den Server (02.12.2026): Zeit und Bildwirkung von
  v6 ohne Turbo (Referenz) | v6 + "w8a8" | v6 + "voll" | v7 + "w8a8" | v7 + "voll"
bei 1024 / 1280 / 1536 / 1664 px (2048 ist bei diesen Adaptern auch auf der RTX layout-instabil), Base-Modell,
20 Schritte, Guidance 5, Seed 11, Lauf-Sheet-Prompts (Zauberer, Ritter, Frosch), LoRAs v4ext2- und z35-Endstand.
  python test_reihe_modi.py einreihen     -> ein Job mit allen Auftraegen (kehrt sofort zurueck)
  python test_reihe_modi.py status        -> Fortschritt
  python test_reihe_modi.py auswerten     -> Bilder holen, Zeittabelle, Diagramm, Vergleichsboegen
Ergebnisse: test_output\reihe_modi\ (ergebnis.txt, zeiten.csv, diagramm_zeit.png, bogen_<lora>_<figur>.png)"""
import csv
import io
import json
import math
import os
import statistics
import sys

import numpy as np
import requests
from PIL import Image, ImageDraw

API = os.path.dirname(os.path.abspath(__file__))
AUS = os.path.join(API, "test_output", "reihe_modi")
os.makedirs(AUS, exist_ok=True)
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
SERVER = f"http://127.0.0.1:{CFG['port']}"
H = {"Authorization": f"Bearer {CFG['api_key']}"}
JOBDATEI = os.path.join(AUS, "job.json")

GROESSEN = [1024, 1280, 1536, 1664, 2048]  # 2048 seit 03.12.2026, eigener Job (einreihen_2048)
GROESSEN_BASIS = [1024, 1280, 1536, 1664]
MODI_2048 = ("v6 ohne", "v6 w8a8", "hd", "quality", "speed", "superspeed")  # Linien der Uebersicht
JOBDATEI_2048 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_output", "reihe_modi", "job_2048.json")
MODI = {  # Name -> (flash, turbo)
    "v6 ohne": ("v6", None), "v6 w8a8": ("v6", "w8a8"), "v6 voll": ("v6", "voll"),
    "v7 w8a8": ("v7", "w8a8"), "v7 voll": ("v7", "voll"),
    # benannte Turbo-Stufen (02.12.2026), eigener Job: python test_reihe_modi.py einreihen_stufen (nur v4ext2)
    "hd": ("v7", "hd"), "quality": ("v7", "quality"), "speed": ("v7", "speed"), "superspeed": ("v7", "superspeed"),
}
STUFEN_MODI = ("hd", "quality", "speed", "superspeed")
JOBDATEI_STUFEN = os.path.join(AUS, "job_stufen.json")
LORAS = {"v4ext2": "endst__train_walk3x3dru_v4ext2_deosz_XL64_1024",
         "z35": "endst__train_walk3x3dru_v5test_z35_deosz_S32_512"}
FIGUREN = {"zauberer": "an old wizard with a long white beard and a purple robe",
           "ritter": "a knight in silver armor with a red cape",
           "frosch": "a Frog wearing a black leather jacket, a stonewashed bluejeans and white hightop sneakers and sunglasses"}
VORLAGE = ("A pixel art spritesheet of {} on a solid magenta background. The spritesheet is a 3 by 3 grid of three rows "
           "of three frames - first row is 3 walking frames facing down, second row is 3 walking frames facing right, "
           "third row is 3 walking frames back view facing up.")


def kennung(p):
    """(lora, figur, groesse, modus) aus den Auftragsparametern."""
    lora = next(k for k, v in LORAS.items() if p["loras"] and p["loras"][0]["id"] == v)
    figur = next(k for k, v in FIGUREN.items() if VORLAGE.format(v) == p["prompt"])
    modus = next(k for k, (fl, tu) in MODI.items() if p.get("flash") == fl and (p.get("turbo") or None) == tu)
    return lora, figur, p["width"], modus


def einreihen(nur_stufen=False, nur_2048=False):
    items = []
    loras = {"v4ext2": LORAS["v4ext2"]} if (nur_stufen or nur_2048) else LORAS
    modi = {m: v for m, v in MODI.items() if (m in MODI_2048 if nur_2048 else (m in STUFEN_MODI) == nur_stufen)}
    for lora, lid in loras.items():  # nach LoRA gruppiert (Worker behalten sie im Cache), darin nach Groesse
        for g in ([2048] if nur_2048 else GROESSEN_BASIS):
            for figur, text in FIGUREN.items():
                for modus, (flash, turbo) in modi.items():
                    it = {"prompt": VORLAGE.format(text), "seed": 11, "width": g, "height": g, "steps": 20,
                          "guidance": 5.0, "flash": flash, "loras": [{"id": lid, "weight": 1.0}]}
                    if turbo:
                        it["turbo"] = turbo
                    items.append(it)
    name = ("Reihe 2048 px" if nur_2048 else
            "Reihe Turbo-Stufen x Aufloesungen" if nur_stufen else "Reihe Modi x Aufloesungen")
    r = requests.post(f"{SERVER}/api/jobs", json={"items": items, "name": name, "skip_existing": False}, headers=H,
                      timeout=60)
    if r.status_code != 200:
        sys.exit(f"HTTP {r.status_code}: {r.text[:400]}")
    j = r.json()
    with open(JOBDATEI_2048 if nur_2048 else JOBDATEI_STUFEN if nur_stufen else JOBDATEI, "w", encoding="utf-8") as f:
        json.dump({"job_id": j["job_id"]}, f)
    print(f"Job {j['job_id']}: {j['tasks']} Auftraege eingereiht")


def job():
    """Beide Jobs (Modi und, falls eingereiht, Turbo-Stufen) als ein Ergebnis."""
    ds = []
    for datei in (JOBDATEI, JOBDATEI_STUFEN, JOBDATEI_2048):
        if os.path.exists(datei):
            with open(datei, encoding="utf-8") as f:
                jid = json.load(f)["job_id"]
            ds.append(requests.get(f"{SERVER}/api/jobs/{jid}", headers=H, timeout=60).json())
    d = dict(ds[0])
    d["tasks"] = [t for x in ds for t in x["tasks"]]
    d["job_id"] = " + ".join(x["job_id"] for x in ds)
    d["status"] = " / ".join(x["status"] for x in ds)
    d["counts"] = [x["counts"] for x in ds]
    d["total"] = sum(x["total"] for x in ds)
    return d


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def diagramm(zeiten, pfad):
    """Linien: Entrauschen je Modus ueber der Aufloesung (Mittel ueber LoRAs und Figuren)."""
    farben = {"v6 ohne": (120, 120, 120), "v6 w8a8": (66, 133, 244), "v6 voll": (52, 168, 83),
              "v7 w8a8": (234, 67, 53), "v7 voll": (251, 188, 5), "hd": (0, 150, 136), "quality": (156, 39, 176),
              "speed": (255, 112, 67), "superspeed": (63, 81, 181)}
    B, Hh, L, R, O, U = 1000, 620, 80, 160, 40, 70
    bild = Image.new("RGB", (B, Hh), "white")
    z = ImageDraw.Draw(bild)
    ymax = max(max(v.values()) for v in zeiten.values()) * 1.1
    x_von = lambda g: L + (g - GROESSEN[0]) / (GROESSEN[-1] - GROESSEN[0]) * (B - L - R)  # noqa: E731
    y_von = lambda s: Hh - U - s / ymax * (Hh - U - O)  # noqa: E731
    for t in range(0, int(ymax) + 1, 50):
        z.line([(L, y_von(t)), (B - R, y_von(t))], fill=(230, 230, 230))
        z.text((L - 40, y_von(t) - 6), f"{t} s", fill="black")
    for g in GROESSEN:
        z.line([(x_von(g), O), (x_von(g), Hh - U)], fill=(230, 230, 230))
        z.text((x_von(g) - 14, Hh - U + 8), f"{g} px", fill="black")
    for i, (modus, werte) in enumerate(zeiten.items()):
        pkt = [(x_von(g), y_von(werte[g])) for g in GROESSEN if g in werte]
        z.line(pkt, fill=farben[modus], width=3)
        for x, y in pkt:
            z.ellipse([x - 4, y - 4, x + 4, y + 4], fill=farben[modus])
        z.rectangle([B - R + 15, O + 22 * i, B - R + 35, O + 22 * i + 12], fill=farben[modus])
        z.text((B - R + 42, O + 22 * i), modus, fill="black")
    z.text((L, 12), "Entrauschen je Bild (Base, 20 Schritte, Mittel ueber LoRAs/Figuren), eine Karte", fill="black")
    bild.save(pfad)


def auswerten():
    d = job()
    print(f"Job {d['job_id']}: {d['status']} {d['counts']}")
    eintraege = {}
    for t in d["tasks"]:
        if t["status"] != "done" or "image" not in t:
            continue
        k = kennung(t["params"])
        ziel = os.path.join(AUS, "{}_{}_{}_{}.png".format(k[0], k[1], k[2], k[3].replace(" ", "_")))
        if not os.path.exists(ziel):
            png = requests.get(SERVER + t["image"]["url"], headers=H, timeout=120).content
            with open(ziel, "wb") as f:
                f.write(png)
        meta = json.loads(Image.open(ziel).text["unsloth"])
        eintraege[k] = (ziel, meta["timings"])
    # Zeiten
    zeilen, zeiten = [], {m: {} for m in MODI}
    with open(os.path.join(AUS, "zeiten.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["lora", "figur", "groesse", "modus", "entrauschen_s", "gesamt_s", "psnr_zu_v6_ohne_db"])
        for k, (pfad, z) in sorted(eintraege.items()):
            ref = eintraege.get((k[0], k[1], k[2], "v6 ohne"))
            p = ""
            if ref and k[3] != "v6 ohne":
                a = np.asarray(Image.open(pfad).convert("RGB"), dtype=np.float64)
                b = np.asarray(Image.open(ref[0]).convert("RGB"), dtype=np.float64)
                p = f"{psnr(a, b):.1f}"
            w.writerow([*k, z["denoise_s"], z["total_s"], p])
    for modus in MODI:
        for g in GROESSEN:
            werte = [z["denoise_s"] for (l, f_, gg, m), (_, z) in eintraege.items() if m == modus and gg == g]
            if werte:
                zeiten[modus][g] = statistics.mean(werte)
    kopf = f"{'Modus':<9}" + "".join(f"{g:>12}" for g in GROESSEN)
    zeilen += ["Entrauschen je Bild, Mittel ueber LoRAs und Figuren (eine Karte):", kopf]
    for modus in MODI:
        zeile = f"{modus:<9}"
        for g in GROESSEN:
            if g in zeiten[modus]:
                basis = zeiten["v6 ohne"].get(g)
                rel = f" ({zeiten[modus][g] / basis - 1:+.0%})" if basis and modus != "v6 ohne" else ""
                zeile += f"{zeiten[modus][g]:7.1f} s{rel:>7}" if rel else f"{zeiten[modus][g]:10.1f} s"
            else:
                zeile += f"{'-':>12}"
        zeilen.append(zeile)
    text = "\n".join(zeilen)
    print(text)
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if any(zeiten.values()):
        diagramm({m: v for m, v in zeiten.items() if v}, os.path.join(AUS, "diagramm_zeit.png"))
    # Vergleichsboegen: je LoRA und Figur Zeilen = Groessen, Spalten = Modi (je 384 px), PSNR zur Referenz
    K = 384
    for lora in LORAS:
        for figur in FIGUREN:
            zeilen_da = [g for g in GROESSEN if any((lora, figur, g, m) in eintraege for m in MODI)]
            if not zeilen_da:
                continue
            bogen = Image.new("RGB", (len(MODI) * (K + 6), len(zeilen_da) * (K + 22) + 22), "white")
            z = ImageDraw.Draw(bogen)
            for s, modus in enumerate(MODI):
                z.text((s * (K + 6) + 4, 4), modus, fill="black")
            for r, g in enumerate(zeilen_da):
                y = 22 + r * (K + 22)
                ref = eintraege.get((lora, figur, g, "v6 ohne"))
                for s, modus in enumerate(MODI):
                    e = eintraege.get((lora, figur, g, modus))
                    if not e:
                        continue
                    b = Image.open(e[0]).convert("RGB")
                    bogen.paste(b.resize((K, K), Image.LANCZOS), (s * (K + 6), y))
                    info = f"{g} px, {e[1]['denoise_s']:.0f} s"
                    if ref and modus != "v6 ohne":
                        info += f", {psnr(np.asarray(b, dtype=np.float64), np.asarray(Image.open(ref[0]).convert('RGB'), dtype=np.float64)):.1f} dB"
                    z.text((s * (K + 6) + 4, y + K + 4), info, fill="black")
            bogen.save(os.path.join(AUS, f"bogen_{lora}_{figur}.png"))
    print("Boegen und Diagramm in", AUS)


befehl = sys.argv[1] if len(sys.argv) > 1 else "status"
if befehl == "einreihen":
    einreihen()
elif befehl == "einreihen_stufen":
    einreihen(nur_stufen=True)
elif befehl == "einreihen_2048":
    einreihen(nur_2048=True)
elif befehl == "status":
    d = job()
    print(f"Job {d['job_id']}: {d['status']} {d['counts']} von {d['total']}")
else:
    auswerten()
