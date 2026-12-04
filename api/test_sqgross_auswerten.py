r"""Auswertung der grossen SmoothQuant-Reihe (Satz sqgross, test_referenz.py, 03./04.12.2026).
Fall = Motiv x Seed x Groesse. Je Fall Rauschabstand jeder Stufe zu Gold (voll und grob 64x64).
SQ-Gewinn = speed - v7_w8a8 bzw. superspeed - v7_voll (positiv = mit SmoothQuant naeher an Gold).
Robustheit: Mittel, Median, 10-%-gestutztes Mittel, Bootstrap-Intervall des Medians, Vorzeichen, Median je Motiv
(ueber die Seeds) und Ausreisser (|Gewinn| > 3 dB) einzeln gelistet.
Aufruf: python test_sqgross_auswerten.py
Ergebnis: test_output\referenz\sqgross_ergebnis.txt und sqgross_faelle.json (Einzelwerte fuer die Uebersicht)"""
import json
import os
import statistics
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
AUS = os.path.join(API, "test_output", "referenz")
REF = os.path.join(AUS, "sqreihe")
quelle = open(os.path.join(API, "test_referenz.py"), encoding="utf-8").read()
_block = quelle.split("SQ_MOTIVE = OrderedDict([")[1].split("])")[0]
MOTIVE = {}
for z in _block.splitlines():
    z = z.strip()
    if z.startswith('("'):
        name = z.split('"')[1]
        art = z.split('"')[3]
        seed = int(z.rstrip("),").split(",")[-1])
        MOTIVE[name] = (art, seed)
GROESSEN = [1024, 1280, 1536, 1664, 2048]
SEEDS = {1024: 5}
STUFEN = ["v7_w8a8", "speed", "v7_voll", "superspeed", "hd", "quality"]
PAARE = [("speed", "v7_w8a8"), ("superspeed", "v7_voll")]
AUSREISSER = 3.0


def rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 99.0 if m == 0 else float(10 * np.log10(255.0 ** 2 / m))


def grob(a):
    h, w = a.shape[0] // 64, a.shape[1] // 64
    return a[:h * 64, :w * 64].reshape(64, h, 64, w, 3).mean(axis=(1, 3))


def faelle():
    for g in GROESSEN:
        for k in range(SEEDS.get(g, 1)):
            for m, (art, seed) in MOTIVE.items():
                s = seed + 1000 * k
                basis = f"sq_{m}_{g}" if k == 0 else f"sq_{m}_s{s}_{g}"
                yield dict(motiv=m, art=art, seed=s, groesse=g, basis=basis)


def bewerte(f):
    endung = "_tausch_stueck" if f["groesse"] == 2048 else ""
    pg = os.path.join(REF, f"{f['basis']}_gold.png")
    if not os.path.exists(pg):
        return None
    gold = rgb(pg)
    gg = grob(gold)
    f = dict(f, voll={}, grob={})
    for st in STUFEN:
        p = os.path.join(REF, f"{f['basis']}_{st}{endung}.png")
        if not os.path.exists(p):
            continue
        b = rgb(p)
        f["voll"][st] = psnr(b, gold)
        f["grob"][st] = psnr(grob(b), gg)
    return f


def kennzahlen(w, rng):
    w = sorted(w)
    n = len(w)
    k = int(n * 0.1)
    gestutzt = statistics.mean(w[k:n - k]) if n - 2 * k > 0 else statistics.mean(w)
    boot = [float(np.median(rng.choice(w, n))) for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (f"{statistics.mean(w):+6.2f} {statistics.median(w):+6.2f} {gestutzt:+6.2f}  [{lo:+5.2f},{hi:+5.2f}] "
            f"{w[0]:+6.1f} {w[-1]:+6.1f}  {sum(x > 0 for x in w):>3}/{n:<3}")


def main():
    with ProcessPoolExecutor(max_workers=8) as ex:
        ergebnis = [f for f in ex.map(bewerte, list(faelle()), chunksize=4) if f]
    rng = np.random.default_rng(0)
    z = [f"SmoothQuant-Reihe gross: {len(ergebnis)} Faelle (Motiv x Seed x Groesse), Rauschabstand zu Gold [dB]",
         "SQ-Gewinn = mit SQ minus ohne SQ (speed - v7_w8a8, superspeed - v7_voll); 2048 px ueber Tausch+Stuecke", ""]
    kopf = f"  {'Gruppe':<22} {'Mittel':>6} {'Median':>6} {'gest.':>6}  {'95%-KI Median':<15} {'Min':>6} {'Max':>6}  pos/n"

    def gewinne(auswahl, mit, ohne, art="voll"):
        return [f[art][mit] - f[art][ohne] for f in auswahl if mit in f[art] and ohne in f[art]]

    # 1) Gewinn je Groesse, alle / sheet / foto, voll und grob
    for art in ("voll", "grob"):
        z.append(f"== SQ-Gewinn [{art}] ==")
        z.append(kopf)
        for mit, ohne in PAARE:
            for g in GROESSEN + ["alle"]:
                for gruppe in ("alle", "sheet", "foto"):
                    sel = [f for f in ergebnis if (g == "alle" or f["groesse"] == g)
                           and (gruppe == "alle" or f["art"] == gruppe)]
                    w = gewinne(sel, mit, ohne, art)
                    if w:
                        z.append(f"  {mit + ' ' + str(g) + ' ' + gruppe:<22} " + kennzahlen(w, rng))
            z.append("")
    # 2) Ohne Ausreisser
    z.append(f"== SQ-Gewinn [voll] ohne Faelle mit |Gewinn| > {AUSREISSER} dB in einer der beiden Stufen ==")
    z.append(kopf)
    for mit, ohne in PAARE:
        for g in GROESSEN + ["alle"]:
            sel = [f for f in ergebnis if (g == "alle" or f["groesse"] == g)
                   and all(abs(f["voll"].get(a, 0) - f["voll"].get(b, 0)) <= AUSREISSER for a, b in PAARE)]
            w = gewinne(sel, mit, ohne)
            if w:
                z.append(f"  {mit + ' ' + str(g):<22} " + kennzahlen(w, rng))
    z.append("")
    # 3) 1024: Median je Motiv ueber 5 Seeds (ein Motiv = eine Stimme)
    z.append("== 1024 px: Median je Motiv ueber die 5 Seeds [voll] ==")
    z.append(f"  {'Motiv':<11} {'Art':<5} {'speed':>7} {'superspeed':>10}   Einzelwerte speed | superspeed")
    je_motiv = {p[0]: [] for p in PAARE}
    for m, (art, _) in MOTIVE.items():
        sel = [f for f in ergebnis if f["groesse"] == 1024 and f["motiv"] == m]
        teile, einzel = [], []
        for mit, ohne in PAARE:
            w = gewinne(sel, mit, ohne)
            med = statistics.median(w) if w else float("nan")
            je_motiv[mit].append(med)
            teile.append(med)
            einzel.append(" ".join(f"{x:+4.1f}" for x in w))
        z.append(f"  {m:<11} {art:<5} {teile[0]:+7.2f} {teile[1]:+10.2f}   {einzel[0]} | {einzel[1]}")
    for mit, _ in PAARE:
        w = je_motiv[mit]
        z.append(f"  Motiv-Mediane {mit:<10}: Median {statistics.median(w):+5.2f}, positiv {sum(x > 0 for x in w)}/{len(w)}")
    z.append("")
    # 4) Ausreisser einzeln
    z.append(f"== Faelle mit |Gewinn| > {AUSREISSER} dB [voll] ==")
    for f in ergebnis:
        for mit, ohne in PAARE:
            if mit in f["voll"] and ohne in f["voll"]:
                d = f["voll"][mit] - f["voll"][ohne]
                if abs(d) > AUSREISSER:
                    z.append(f"  {f['basis']:<24} {mit:<10} {d:+5.1f}  (ohne {f['voll'][ohne]:.1f}, mit {f['voll'][mit]:.1f}, "
                             f"grob ohne {f['grob'][ohne]:.1f}, mit {f['grob'][mit]:.1f})")
    z.append("")
    # 5) Abstand jeder Stufe zu Gold je Groesse (fuer die Uebersicht)
    z.append("== Rauschabstand der Stufen zu Gold je Groesse: Median (Mittel) [voll | grob] ==")
    z.append(f"  {'Groesse':<8} " + " ".join(f"{s:>22}" for s in STUFEN))
    for g in GROESSEN:
        sel = [f for f in ergebnis if f["groesse"] == g]
        teile = []
        for s in STUFEN:
            v = [f["voll"][s] for f in sel if s in f["voll"]]
            gr = [f["grob"][s] for f in sel if s in f["grob"]]
            teile.append(f"{statistics.median(v):4.1f}({statistics.mean(v):4.1f})|{statistics.median(gr):4.1f}"
                         f"({statistics.mean(gr):4.1f})" if v else "-")
        z.append(f"  {g:<8} " + " ".join(f"{t:>22}" for t in teile) + f"   n={len(sel)}")
    text = "\n".join(z) + "\n"
    print(text)
    with open(os.path.join(AUS, "sqgross_ergebnis.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.join(AUS, "sqgross_faelle.json"), "w", encoding="utf-8") as fh:
        json.dump(ergebnis, fh, indent=1)


if __name__ == "__main__":
    main()
