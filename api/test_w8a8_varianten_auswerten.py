r"""Auswertung von test_w8a8_varianten.py (ohne torch): Tempo gegen Naehe zu Gold je Variante, Vergleichsboegen.
  ..\venv-zluda\Scripts\python.exe test_w8a8_varianten_auswerten.py
Ausgaben in test_output\w8a8_varianten\: ergebnis.txt, tempo_gegen_gold.png, bogen_<figur>.png, bogen_pavillon_50.png"""
import csv
import glob
import json
import os
import statistics

import numpy as np
from PIL import Image, ImageDraw

import test_referenz_auswerten as ra

API = os.path.dirname(os.path.abspath(__file__))
AUS = os.path.join(API, "test_output", "w8a8_varianten")
FIGUREN = ["zauberer", "ritter", "frosch"]
# Spalten in Reihenfolge: Name -> (Titel, Gruppe)
SPALTEN = {
    "gold": ("Gold (alles fp32)", "ref"),
    "v7_ohne": ("v7 ohne", "ref"),
    "v7_w8a8": ("v7 + w8a8", "heute"),
    "v7_voll": ("v7 + voll", "heute"),
    "sim_w8": ("nur Gewichte int8 (Sim.)", "sim"),
    "sim_a8": ("nur Aktivierungen int8 (Sim.)", "sim"),
    "smooth": ("w8a8 + SmoothQuant", "neu"),
    "schutz": ("w8a8, 10 % Schichten fp16", "neu"),
    "fp16_4": ("4 Schritte fp16, dann w8a8", "neu"),
    "fp16_8": ("8 Schritte fp16, dann w8a8", "neu"),
    "voll_fp16_4": ("4 Schritte fp16, dann voll", "neu"),
    "smooth_fp16_4": ("4 fp16, dann w8a8 + Smooth", "neu"),
    "smooth_fp16_8": ("8 fp16, dann w8a8 + Smooth", "neu"),
    "smooth_voll": ("voll + SmoothQuant", "neu"),
}
BF16 = os.path.join(API, "test_output", "bf16")
GRUPPE_FARBE = {"ref": "#52514e", "heute": "#2a78d6", "sim": "#a3a19b", "neu": "#eb6834"}
GRUPPE_TEXT = {"ref": "ohne Quantisierung", "heute": "heutige Modi", "sim": "Simulation (Zeit ohne Aussage)",
               "neu": "neue Varianten"}


def bildpfad(figur, s):
    if s == "gold":
        return os.path.join(ra.REF, "reihe", f"v4ext2_{figur}_1024_gold.png")
    if s in ("v7_w8a8", "v7_voll"):
        return os.path.join(ra.MODI, f"v4ext2_{figur}_1024_{s}.png")
    return os.path.join(AUS, f"v4ext2_{figur}_1024_{s}.png")


def zeiten():
    z = {}
    for d in glob.glob(os.path.join(AUS, "ergebnisse_*.jsonl")):
        for line in open(d, encoding="utf-8"):
            e = json.loads(line)
            z[(e["name"], e["variante"])] = e["denoise_s"]
    for e in ra.lade_jsonl():
        if e["satz"] == "reihe" and e["stufe"] == "gold" and e["groesse"] == 1024:
            z[(e["name"], "gold")] = e["denoise_s"]
    with open(os.path.join(ra.MODI, "zeiten.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["lora"] == "v4ext2" and r["groesse"] == "1024" and r["modus"] in ("v7 w8a8", "v7 voll"):
                z[(f"v4ext2_{r['figur']}_1024", r["modus"].replace(" ", "_"))] = float(r["entrauschen_s"])
    return z


def streudiagramm(werte, pfad):
    """x = Entrauschen [s], y = Rauschabstand zu Gold [dB]; eine Achse je Richtung, Punkte direkt beschriftet."""
    B, H, L, R, O, U = 1200, 720, 80, 40, 110, 70
    bild = Image.new("RGB", (B, H), ra.FLAECHE)
    z = ImageDraw.Draw(bild)
    z.text((L - 50, 20), "Tempo gegen Naehe zu Gold (Lauf-Sheets 1024 px, 20 Schritte, Mittel ueber 3 Figuren)",
           font=ra.F_TITEL, fill=ra.TINTE)
    z.text((L - 50, 46), "rechts oben = schnell und nah an Gold. Gold selbst: 210 s. Simulationen rechnen langsam, nur ihr "
                         "dB-Wert zaehlt.", font=ra.F_KLEIN, fill=ra.TINTE2)
    xs = [w["s"] for w in werte.values()]
    ys = [w["db"] for w in werte.values()]
    x_lo, x_hi = 50, max(130, max(xs) + 10)
    y_lo, y_hi = 20, max(45, max(ys) + 3)
    xv = lambda s: B - R - (s - x_lo) / (x_hi - x_lo) * (B - L - R)  # noqa: E731  (schneller = rechts)
    yv = lambda d: H - U - (d - y_lo) / (y_hi - y_lo) * (H - U - O)  # noqa: E731
    for d in range(int(y_lo), int(y_hi) + 1, 5):
        z.line([(L, yv(d)), (B - R, yv(d))], fill=ra.GITTER)
        z.text((L - 8, yv(d)), f"{d}", font=ra.F_KLEIN, fill=ra.TINTE2, anchor="rm")
    for s in range(int(x_lo), int(x_hi) + 1, 10):
        z.line([(xv(s), O), (xv(s), H - U)], fill=ra.GITTER)
        z.text((xv(s), H - U + 8), f"{s}", font=ra.F_KLEIN, fill=ra.TINTE2, anchor="mt")
    z.text((B - R, H - U + 30), "Entrauschen je Bild [s]  (nach rechts schneller)", font=ra.F_KLEIN, fill=ra.TINTE2,
           anchor="rt")
    z.text((L, O - 22), "Rauschabstand zu Gold [dB]", font=ra.F_KLEIN, fill=ra.TINTE2)
    for i, (g, t) in enumerate(GRUPPE_TEXT.items()):
        x = L + i * 260
        z.ellipse([x, 78, x + 10, 88], fill=GRUPPE_FARBE[g])
        z.text((x + 16, 83), t, font=ra.F_KLEIN, fill=ra.TINTE, anchor="lm")
    belegt = []
    for s, w in sorted(werte.items(), key=lambda kv: -kv[1]["db"]):
        x, y = xv(w["s"]), yv(w["db"])
        z.ellipse([x - 7, y - 7, x + 7, y + 7], fill=ra.FLAECHE)
        z.ellipse([x - 5, y - 5, x + 5, y + 5], fill=GRUPPE_FARBE[SPALTEN[s][1]])
        belegt.append((x - 16, y - 12, x + 16, y + 12))  # Abstand, damit kein Text an einem fremden Punkt klebt
    for s, w in sorted(werte.items(), key=lambda kv: -kv[1]["db"]):  # Beschriftung ohne Ueberlappung
        x, y = xv(w["s"]), yv(w["db"])
        text = SPALTEN[s][0]
        eigen = (x - 16, y - 12, x + 16, y + 12)
        for dx, dy, anker in ((10, 0, "lm"), (10, 18, "lm"), (10, -18, "lm"), (-10, 0, "rm"), (-10, 18, "rm"),
                              (-10, -18, "rm"), (10, 36, "lm"), (-10, 36, "rm"), (10, -36, "lm"), (-10, -36, "rm"),
                              (10, 54, "lm"), (-10, 54, "rm"), (10, -54, "lm"), (-10, -54, "rm")):
            box = z.textbbox((x + dx, y + dy), text, font=ra.F_KLEIN, anchor=anker)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
                       for b in belegt if b != eigen):
                break
        if dy:
            z.line([(x, y), (x + dx * 0.6, y + dy)], fill=ra.TINTE2)
        z.text((x + dx, y + dy), text, font=ra.F_KLEIN, fill=ra.TINTE, anchor=anker)
        belegt.append(box)
    bild.save(pfad)


def bogen(figur, z, pfad):
    K = 300
    da = [s for s in SPALTEN if os.path.exists(bildpfad(figur, s))]
    gold = ra.rgb(bildpfad(figur, "gold"))
    bogen_ = Image.new("RGB", (len(da) * (K + 6), 2 * K + 90), "white")
    d = ImageDraw.Draw(bogen_)
    for i, s in enumerate(da):
        a = ra.rgb(bildpfad(figur, s))
        b = Image.fromarray(a.astype(np.uint8))
        x = i * (K + 6)
        d.text((x + 3, 3), SPALTEN[s][0], font=ra.F_KLEIN, fill="black")
        bogen_.paste(b.resize((K, K), Image.LANCZOS), (x, 22))
        bogen_.paste(b.crop((0, 0, 341, 341)).resize((K, K), Image.LANCZOS), (x, 26 + K))  # oben links, Details
        t = z.get((f"v4ext2_{figur}_1024", s))
        info = (f"{t:.0f} s" if t else "") + ("" if s == "gold" else f", {ra.psnr(a, gold):.1f} dB / grob "
                                                                    f"{ra.psnr(ra.grob(a), ra.grob(gold)):.1f}")
        d.text((x + 3, 30 + 2 * K), info, font=ra.F_KLEIN, fill="black")
    bogen_.save(pfad)


def pavillon(pfad):
    spalten = [("Original 23.11. (bf16, musubi)", glob.glob(os.path.join(ra.SAMPLES, "*171512*"))[0], "50 Schritte"),
               ("Gold", os.path.join(AUS, "pavillon_s1234_50_gold.png"), "50 Schritte"),
               ("v7 ohne", os.path.join(AUS, "pavillon_s1234_50_v7_ohne.png"), "50 Schritte"),
               ("v7 + voll", os.path.join(AUS, "pavillon_s1234_50_v7_voll.png"), "50 Schritte"),
               ("Gold", os.path.join(ra.REF, "samples", "pavillon_s1234_20_gold.png"), "20 Schritte"),
               ("v7 + voll", os.path.join(ra.REF, "samples", "pavillon_s1234_20_v7_voll.png"), "20 Schritte"),
               ("bf16 heute (math)", os.path.join(BF16, "pavillon_bf16_math.png"), "50 Schritte"),
               ("bf16 heute (Flash)", os.path.join(BF16, "pavillon_bf16_flash.png"), "50 Schritte")]
    spalten = [s for s in spalten if os.path.exists(s[1])]
    K = 420
    # Jede Spalte gegen Gold mit derselben Schrittzahl (20 Schritte gegen Gold 20, nicht gegen Gold 50: das waere
    # ein Schrittzahl-Vergleich, kein Rechenweg-Vergleich - so stand es bis 02.12.2026 21 Uhr im Bogen)
    gold = {"50 Schritte": os.path.join(AUS, "pavillon_s1234_50_gold.png"),
            "20 Schritte": os.path.join(ra.REF, "samples", "pavillon_s1234_20_gold.png")}
    gref = {k: ra.rgb(v) for k, v in gold.items() if os.path.exists(v)}
    b_ = Image.new("RGB", (len(spalten) * (K + 6), 2 * K + 70), "white")
    d = ImageDraw.Draw(b_)
    for i, (titel, p, schritte) in enumerate(spalten):
        a = ra.rgb(p)
        im = Image.fromarray(a.astype(np.uint8))
        x = i * (K + 6)
        d.text((x + 3, 3), f"{titel}, {schritte}", font=ra.F_KLEIN, fill="black")
        b_.paste(im.resize((K, K), Image.LANCZOS), (x, 22))
        b_.paste(im.crop((380, 380, 800, 800)), (x, 26 + K))  # 1:1 Innenraum
        if schritte in gref and p != gold[schritte]:
            d.text((x + 3, 30 + 2 * K), f"zu Gold {schritte.split()[0]}: {ra.psnr(a, gref[schritte]):.1f} dB",
                   font=ra.F_KLEIN, fill="black")
    b_.save(pfad)


def main():
    z = zeiten()
    zeilen = ["Lauf-Sheets 1024 px, 20 Schritte: Entrauschen und Rauschabstand zu Gold (voll / grob 64x64)",
              f"{'Variante':<32}{'Zeit':>8}" + "".join(f"{f:>18}" for f in FIGUREN) + f"{'Mittel':>16}"]
    werte = {}
    for s in SPALTEN:
        if s == "gold":
            continue
        t, dbs, grobs, teile = [], [], [], []
        for figur in FIGUREN:
            p = bildpfad(figur, s)
            if not os.path.exists(p):
                teile.append(f"{'-':>18}")
                continue
            a, g = ra.rgb(p), ra.rgb(bildpfad(figur, "gold"))
            dbs.append(ra.psnr(a, g))
            grobs.append(ra.psnr(ra.grob(a), ra.grob(g)))
            teile.append(f"{dbs[-1]:9.1f} / {grobs[-1]:5.1f}")
            if (f"v4ext2_{figur}_1024", s) in z:
                t.append(z[(f"v4ext2_{figur}_1024", s)])
        if not dbs:
            continue
        mt = statistics.mean(t) if t else float("nan")
        werte[s] = {"s": mt, "db": statistics.mean(dbs), "grob": statistics.mean(grobs)}
        zeilen.append(f"{SPALTEN[s][0]:<32}{mt:7.1f}s" + "".join(teile)
                      + f"{statistics.mean(dbs):9.1f} / {statistics.mean(grobs):4.1f}")
    pav = {k[1]: v for k, v in z.items() if k[0] == "pavillon_s1234_50"}
    if pav:
        zeilen += ["", "Pavillon 50 Schritte, Entrauschen: " + ", ".join(f"{k} {v:.1f} s" for k, v in pav.items())]
        g50 = os.path.join(AUS, "pavillon_s1234_50_gold.png")
        orig = glob.glob(os.path.join(ra.SAMPLES, "*171512*"))[0]
        if os.path.exists(g50):
            g = ra.rgb(g50)
            for titel, p in (("Original 171512", orig), ("v7 ohne", os.path.join(AUS, "pavillon_s1234_50_v7_ohne.png")),
                             ("v7 voll", os.path.join(AUS, "pavillon_s1234_50_v7_voll.png")),
                             ("Gold 20 Schritte", os.path.join(ra.REF, "samples", "pavillon_s1234_20_gold.png")),
                             ("bf16 heute math", os.path.join(BF16, "pavillon_bf16_math.png")),
                             ("bf16 heute Flash", os.path.join(BF16, "pavillon_bf16_flash.png"))):
                if os.path.exists(p):
                    a = ra.rgb(p)
                    zeilen.append(f"  {titel:<18} zu Gold 50: {ra.psnr(a, g):5.1f} dB, grob {ra.psnr(ra.grob(a), ra.grob(g)):5.1f} dB")
        paare = (("bf16 math", os.path.join(BF16, "pavillon_bf16_math.png"), "Original 171512", orig),
                 ("bf16 Flash", os.path.join(BF16, "pavillon_bf16_flash.png"), "Original 171512", orig),
                 ("bf16 math", os.path.join(BF16, "pavillon_bf16_math.png"), "bf16 Flash",
                  os.path.join(BF16, "pavillon_bf16_flash.png")))
        for t1, p1, t2, p2 in paare:
            if os.path.exists(p1) and os.path.exists(p2):
                a, b = ra.rgb(p1), ra.rgb(p2)
                gleich = "pixelgleich" if np.array_equal(a, b) else f"{ra.psnr(a, b):5.1f} dB"
                zeilen.append(f"  {t1} zu {t2}: {gleich}")
    kal = os.path.join(AUS, "kalibrierung.txt")
    if os.path.exists(kal):
        zeilen += ["", "Groesster int8-Fehler je Schicht (Kalibrierung, * = bleibt bei 'schutz' fp16):"]
        zeilen += [l.rstrip() for l in open(kal, encoding="utf-8").readlines()[:16]]
    text = "\n".join(zeilen)
    print(text)
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    streudiagramm({k: v for k, v in werte.items() if v["s"] == v["s"]}, os.path.join(AUS, "tempo_gegen_gold.png"))
    for figur in FIGUREN:
        bogen(figur, z, os.path.join(AUS, f"bogen_{figur}.png"))
    pavillon(os.path.join(AUS, "bogen_pavillon_50.png"))


if __name__ == "__main__":
    main()
