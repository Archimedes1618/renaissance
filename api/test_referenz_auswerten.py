r"""Auswertung zu test_referenz.py (02.12.2026): Uebersicht (Zeit, Speicher, TFLOPS, Rauschabstand zu Gold),
Vergleichsboegen der Reihe, Historie (alte Server-Bilder) und Proben vom 23.11.
Die heutigen Modi (v6_ohne ... v7_voll) der Reihe kommen aus test_output\reihe_modi (test_reihe_modi.py, Server).
Aufruf: python test_referenz_auswerten.py   Ergebnisse: test_output\referenz\*.png, ergebnis.txt"""
import csv
import glob
import json
import math
import os
import statistics

import numpy as np
from PIL import Image, ImageDraw, ImageFont

API = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(API, "test_output", "referenz")
MODI = os.path.join(API, "test_output", "reihe_modi")
OUTPUTS = os.path.join(API, "outputs")
SAMPLES = r"C:\flux-train\output\samples"
STUFEN = ["gold", "alt", "v6_w8a8_vaealt", "v6_ohne", "v6_w8a8", "v6_voll", "v7_w8a8", "v7_voll",
          "hd", "quality", "speed", "superspeed"]
TITEL = {"gold": "Gold (alles fp32)", "alt": "Stand 24.11. (alt)", "v6_w8a8_vaealt": "v6 + w8a8, VAE alt",
         "v6_ohne": "v6 ohne", "v6_w8a8": "v6 + w8a8", "v6_voll": "v6 + voll", "v7_w8a8": "v7 + w8a8",
         "v7_voll": "v7 + voll", "hd": "Turbo HD (v7 ohne)", "quality": "Turbo Quality",
         "speed": "Turbo Speed", "superspeed": "Turbo Superspeed"}
# Uebersicht (seit 02.12.2026 abends): hoechstens 8 Linien - Gold, Stand 24.11., v6 ohne (Server-Standard), v6 + w8a8
# (bisherige Turbo-Stufe) und die vier benannten Turbo-Stufen. Die uebrigen Zwischenstaende stehen in ergebnis.txt
# und in den Boegen. Farben: dataviz-Referenzpalette, Reihenfolge so, dass Nachbarn trennbar bleiben (validate_palette:
# alles PASS, Kontrast-WARN fuer Gruen/Gelb/Rosa -> Legende + Tabelle); Gold in neutraler Tinte als Bezug.
# Seit 03.12.2026 zusaetzlich v7 + w8a8 und v7 + voll (= speed / superspeed ohne SmoothQuant): gleiche Farbe wie die
# Stufe mit SmoothQuant, aber gestrichelt und mit hohlen Punkten (doppelte Kodierung statt 9./10. Farbton).
# Seit 05.12.2026 sind speed/superspeed im Server ohne SmoothQuant (= v7 + w8a8 / v7 + voll, MESSWERTE.md 4.7):
# durchgezogen jetzt die heutigen Stufen, gestrichelt/hohl die alten Stufen mit SmoothQuant (bis 04.12.2026).
UEBERSICHT = ["gold", "alt", "v6_ohne", "v6_w8a8", "hd", "quality", "v7_w8a8", "speed", "v7_voll", "superspeed"]
GESTRICHELT = {"speed": "v7_w8a8", "superspeed": "v7_voll"}
LEGENDE = {"v7_w8a8": "Turbo Speed (v7 + w8a8)", "v7_voll": "Turbo Superspeed (v7 + voll)",
           "speed": "Speed mit SmoothQuant (bis 04.12.)", "superspeed": "Superspeed mit SQ (bis 04.12.)"}
FARBE = {"gold": "#52514e", "alt": "#2a78d6", "v6_ohne": "#1baf7a", "v6_w8a8": "#eda100", "hd": "#e87ba4",
         "quality": "#008300", "v7_w8a8": "#6250d6", "v7_voll": "#eb6834"}
FARBE.update({k: FARBE[v] for k, v in GESTRICHELT.items()})
FLAECHE, TINTE, TINTE2, GITTER = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
GROESSEN = [1024, 1280, 1536, 1664, 2048]
FIGUREN = ["zauberer", "ritter", "frosch"]


def schrift(n, fett=False):
    for name in (("segoeuib.ttf" if fett else "segoeui.ttf"), "arial.ttf"):
        try:
            return ImageFont.truetype(name, n)
        except OSError:
            pass
    return ImageFont.load_default()


F, F_KLEIN, F_TITEL = schrift(15), schrift(13), schrift(17, True)


def historie():
    """HISTORIE aus test_referenz.py lesen, ohne es zu importieren (das laedt torch/ZLUDA)."""
    import ast
    with open(os.path.join(API, "test_referenz.py"), encoding="utf-8") as f:
        baum = ast.parse(f.read())
    for knoten in baum.body:
        if isinstance(knoten, ast.Assign) and getattr(knoten.targets[0], "id", "") == "HISTORIE":
            return dict(ast.literal_eval(knoten.value.args[0]))
    return {}


def original(bid):
    treffer = glob.glob(os.path.join(OUTPUTS, "*", bid + ".png"))
    return treffer[0] if treffer else None


def lade_jsonl():
    zeilen = []
    for p in glob.glob(os.path.join(REF, "ergebnisse_*.jsonl")):
        with open(p, encoding="utf-8") as f:
            zeilen += [json.loads(z) for z in f if z.strip()]
    return zeilen


def rgb(pfad):
    return np.asarray(Image.open(pfad).convert("RGB"), dtype=np.float64)


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def grob(a):
    return np.asarray(Image.fromarray(a.astype(np.uint8)).resize((64, 64), Image.BOX), dtype=np.float64)


def sqgross_psnr():
    """Seit 05.12.2026: Rauschabstand der Turbo-Stufen (und v7 ohne SQ) aus der grossen SmoothQuant-Reihe
    (test_sqgross_auswerten.py, 20 Motive, 1024 px mit 5 Seeds, sonst 1 Seed): Median je Groesse, voll und grob.
    Liefert ({stufe: {groesse: dB}}, {stufe: {groesse: dB}}, Fallzahl je Groesse) oder None."""
    p = os.path.join(REF, "sqgross_faelle.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        faelle = json.load(f)
    voll, grob_, n = {}, {}, {}
    for s in ("hd", "quality", "speed", "v7_w8a8", "superspeed", "v7_voll"):
        for g in GROESSEN:
            sel = [x for x in faelle if x["groesse"] == g and s in x["voll"]]
            if sel:
                voll.setdefault(s, {})[g] = statistics.median(x["voll"][s] for x in sel)
                grob_.setdefault(s, {})[g] = statistics.median(x["grob"][s] for x in sel)
                n[g] = len(sel)
    return voll, grob_, n


def feld(z, box, titel, einheit, daten, ymin=None, unter=None):
    """Liniendiagramm in box=(x0,y0,x1,y1): daten {stufe: {groesse: wert}}; eine Achse, Gitter dezent."""
    x0, y0, x1, y1 = box
    z.text((x0, y0), f"{titel} [{einheit}]", font=F_TITEL, fill=TINTE)
    if unter:
        z.text((x0, y0 + 22), unter, font=F_KLEIN, fill=TINTE2)
    L, R, O, U = x0 + 52, x1 - 12, y0 + 44, y1 - 34
    werte = [w for s, d in daten.items() if s in UEBERSICHT for w in d.values()]
    if not werte:
        z.text((L, O + 40), "noch keine Daten", font=F, fill=TINTE2)
        return
    hi = max(werte)
    lo = ymin if ymin is not None else min(0, min(werte))
    schritt = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500) if (hi - lo) / s <= 6)
    lo = math.floor(lo / schritt) * schritt
    hi = math.ceil(hi * 1.05 / schritt) * schritt
    yv = lambda w: U - (w - lo) / (hi - lo) * (U - O)  # noqa: E731
    xv = lambda g: L + (g - GROESSEN[0]) / (GROESSEN[-1] - GROESSEN[0]) * (R - L)  # noqa: E731
    w = lo
    while w <= hi + 1e-9:
        z.line([(L, yv(w)), (R, yv(w))], fill=GITTER, width=1)
        z.text((L - 8, yv(w)), f"{w:g}", font=F_KLEIN, fill=TINTE2, anchor="rm")
        w += schritt
    for g in GROESSEN:
        z.text((xv(g), U + 8), f"{g}", font=F_KLEIN, fill=TINTE2, anchor="mt")
    z.line([(L, U), (R, U)], fill=TINTE2, width=1)
    for stufe in UEBERSICHT:
        d = daten.get(stufe)
        if not d:
            continue
        pkt = [(xv(g), yv(d[g])) for g in GROESSEN if g in d]
        if len(pkt) > 1:
            if stufe in GESTRICHELT:
                for a, b in zip(pkt, pkt[1:]):
                    strich(z, a, b, FARBE[stufe])
            else:
                z.line(pkt, fill=FARBE[stufe], width=2, joint="curve")
        for x, y in pkt:  # 2px Flaechenring um die Markierung, damit sich Punkte nicht verschmelzen
            punkt(z, x, y, stufe)


def strich(z, a, b, farbe, an=7, aus=5):
    """gestrichelte Linie von a nach b"""
    lang = math.hypot(b[0] - a[0], b[1] - a[1])
    if not lang:
        return
    t = 0.0
    while t < lang:
        t1 = min(t + an, lang)
        z.line([(a[0] + (b[0] - a[0]) * t / lang, a[1] + (b[1] - a[1]) * t / lang),
                (a[0] + (b[0] - a[0]) * t1 / lang, a[1] + (b[1] - a[1]) * t1 / lang)], fill=farbe, width=2)
        t += an + aus


def punkt(z, x, y, stufe):
    z.ellipse([x - 6, y - 6, x + 6, y + 6], fill=FLAECHE)
    if stufe in GESTRICHELT:  # hohl
        z.ellipse([x - 4.5, y - 4.5, x + 4.5, y + 4.5], fill=FLAECHE, outline=FARBE[stufe], width=2)
    else:
        z.ellipse([x - 4.5, y - 4.5, x + 4.5, y + 4.5], fill=FARBE[stufe])


def legende(z, x, y, stufen):
    for i, s in enumerate(stufen):
        xx = x + (i % 5) * 326
        yy = y + (i // 5) * 24
        if s in GESTRICHELT:
            strich(z, (xx, yy + 9), (xx + 22, yy + 9), FARBE[s], an=5, aus=3)
        else:
            z.line([(xx, yy + 9), (xx + 22, yy + 9)], fill=FARBE[s], width=2)
        punkt(z, xx + 11, yy + 9, s)
        z.text((xx + 30, yy), LEGENDE.get(s, TITEL[s]), font=F, fill=TINTE)


def reihe_daten(zeilen):
    """{(figur, groesse, stufe): {"pfad", "denoise_s", "flops"}} aus Referenzlauf und Reihe Modi x Aufloesungen."""
    d = {}
    flops = {}
    for r in zeilen:
        if r["satz"] == "reihe":
            _, figur, g = r["name"].split("_")
            d[(figur, int(g), r["stufe"])] = {"pfad": r.get("pfad") or os.path.join(REF, "reihe", f"{r['name']}_{r['stufe']}.png"),
                                              "denoise_s": r["denoise_s"]}
            flops[(figur, int(g))] = r["flops"]
    csvp = os.path.join(MODI, "zeiten.csv")
    if os.path.exists(csvp):
        with open(csvp, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter=";"):
                if r["lora"] != "v4ext2":
                    continue
                stufe = r["modus"].replace(" ", "_")
                d[(r["figur"], int(r["groesse"]), stufe)] = {
                    "pfad": os.path.join(MODI, f"v4ext2_{r['figur']}_{r['groesse']}_{stufe}.png"),
                    "denoise_s": float(r["entrauschen_s"])}
    # Zeilen mit "variante" (z. B. SmoothQuant Tausch + Stuecke, test_referenz_tausch.py) gehen den Server-Zeiten vor
    for r in zeilen:
        if r["satz"] == "reihe" and r.get("variante"):
            _, figur, g = r["name"].split("_")
            d[(figur, int(g), r["stufe"])] = {"pfad": r["pfad"], "denoise_s": r["denoise_s"]}
    for (figur, g, s), e in d.items():
        e["flops"] = flops.get((figur, g))
    return d


def mittel(d, fn):
    """{stufe: {groesse: Mittel ueber Figuren von fn(eintrag, figur, groesse)}}"""
    aus = {}
    for s in STUFEN:
        for g in GROESSEN:
            w = [fn(d[(f, g, s)], f, g) for f in FIGUREN if (f, g, s) in d]
            w = [x for x in w if x is not None]
            if w:
                aus.setdefault(s, {})[g] = statistics.mean(w)
    return aus


def main():
    zeilen = lade_jsonl()
    d = reihe_daten(zeilen)
    cache = {}

    def bild(p):
        if p not in cache:
            cache[p] = rgb(p)
        return cache[p]

    def zu_gold(e, f, g, grob_=False):
        gold = d.get((f, g, "gold"))
        if not gold or e is gold or not os.path.exists(e["pfad"]):
            return None
        a, b = bild(e["pfad"]), bild(gold["pfad"])
        return psnr(grob(a), grob(b)) if grob_ else psnr(a, b)

    zeit = mittel(d, lambda e, f, g: e["denoise_s"])
    tf = mittel(d, lambda e, f, g: e["flops"] / e["denoise_s"] / 1e12 if e.get("flops") else None)
    ps = mittel(d, lambda e, f, g: zu_gold(e, f, g))
    psg = mittel(d, lambda e, f, g: zu_gold(e, f, g, True))
    ps3, psg3 = {k: dict(v) for k, v in ps.items()}, {k: dict(v) for k, v in psg.items()}  # 3 Figuren, fuer die Tabelle
    sqg = sqgross_psnr()
    unter_ps = None
    if sqg:
        ps.update(sqg[0])
        psg.update(sqg[1])
        unter_ps = f"Turbo/v7: Median 20 Motive (bei 1024: {sqg[2].get(1024, 0)} Faelle); alt/v6: 3 Figuren"
    sp_e, sp_d = {}, {}
    for r in zeilen:
        if r["satz"] == "speicher":
            sp_e.setdefault(r["stufe"], {})[r["groesse"]] = r["spitze_entr_gb"]
            sp_d.setdefault(r["stufe"], {})[r["groesse"]] = r["spitze_dec_gb"]

    # Uebersicht 3 x 2 Felder
    B, H = 1680, 1084
    img = Image.new("RGB", (B, H), FLAECHE)
    z = ImageDraw.Draw(img)
    z.text((24, 16), "FLUX.2-klein-base-4B auf MI50 (gfx906): Entwicklungsstufen von Gold bis heute", font=schrift(22, True),
           fill=TINTE)
    z.text((24, 48), "Lauf-Sheets v4ext2-Endstand (Zauberer, Ritter, Frosch), Seed 11, 20 Schritte, Guidance 5, eine Karte; "
                     "Mittel ueber 3 Figuren. Speicher: Spitze mit 2 Schritten; "
                     + ("SmoothQuant-Stufen mit Satz bei Bedarf."
                        if any(r.get("stufe") == "speed" and r["satz"] == "speicher" for r in zeilen)
                        else "Speicher der Turbo-Stufen noch nicht gemessen."), font=F, fill=TINTE2)
    z.text((24, 70), "Seit 05.12.2026 rechnen Speed/Superspeed ohne SmoothQuant (durchgezogen). Gestrichelt: der alte Stand "
                     "mit SmoothQuant, bei 2048 px mit getauschtem Satz und Glaettung in Stuecken.", font=F, fill=TINTE2)
    legende(z, 24, 98, UEBERSICHT)
    w, h = (B - 48) // 3, (H - 174) // 2
    felder = [("Entrauschen je Bild", "s", zeit, None), ("Effektive Rechenleistung (DiT)", "TFLOPS", tf, None),
              ("Spitzen-Grafikspeicher Entrauschen", "GB", sp_e, None),
              ("Spitzen-Grafikspeicher VAE-Decode", "GB", sp_d, None),
              ("Rauschabstand zu Gold, volle Aufloesung", "dB", ps, None),
              ("Rauschabstand zu Gold, grob 64x64 (Layout)", "dB", psg, None)]
    for i, (t, e, daten, ymin) in enumerate(felder):
        x0, y0 = 24 + (i % 3) * w, 164 + (i // 3) * h
        feld(z, (x0, y0, x0 + w - 24, y0 + h - 16), t, e, daten, ymin, unter_ps if e == "dB" else None)
    img.save(os.path.join(REF, "uebersicht.png"))

    # Tabelle
    txt = []
    for titel, daten, fmt in (("Entrauschen je Bild [s]", zeit, "{:8.1f}"), ("Effektive TFLOPS (DiT)", tf, "{:8.2f}"),
                              ("Spitze Entrauschen [GB]", sp_e, "{:8.1f}"), ("Spitze VAE-Decode [GB]", sp_d, "{:8.1f}"),
                              ("PSNR zu Gold [dB], Mittel 3 Figuren", ps3, "{:8.1f}"),
                              ("PSNR grob 64x64 zu Gold [dB], Mittel 3 Figuren", psg3, "{:8.1f}"),
                              ("PSNR zu Gold [dB], Uebersicht (Turbo/v7: Median 20 Motive)", ps, "{:8.1f}"),
                              ("PSNR grob 64x64 zu Gold [dB], Uebersicht", psg, "{:8.1f}")):
        txt += ["", titel, f"{'Stufe':<16}" + "".join(f"{g:>8}" for g in GROESSEN)]
        for s in STUFEN:
            if s in daten:
                txt.append(f"{s:<16}" + "".join(fmt.format(daten[s][g]) if g in daten[s] else f"{'-':>8}" for g in GROESSEN))
    # Reihe: Pruefbild in-Prozess gegen Server
    a = os.path.join(REF, "pruef", "v4ext2_zauberer_1024_v6_ohne.png")
    b = os.path.join(MODI, "v4ext2_zauberer_1024_v6_ohne.png")
    if os.path.exists(a) and os.path.exists(b):
        txt += ["", f"Pruefbild in-Prozess gegen Server (v6 ohne, 1024 px): {psnr(rgb(a), rgb(b)):.1f} dB "
                    f"({'pixelgleich' if np.array_equal(rgb(a), rgb(b)) else 'NICHT pixelgleich'})"]

    # Vergleichsboegen der Reihe: je Figur Zeilen = Groessen, Spalten = Stufen
    K = 300
    for f in FIGUREN:
        bogen = Image.new("RGB", (len(STUFEN) * (K + 6), len(GROESSEN) * (K + 40) + 30), "white")
        zb = ImageDraw.Draw(bogen)
        for s_i, s in enumerate(STUFEN):
            zb.text((s_i * (K + 6) + 4, 6), TITEL[s], font=F, fill=TINTE)
        for r_i, g in enumerate(GROESSEN):
            y = 30 + r_i * (K + 40)
            for s_i, s in enumerate(STUFEN):
                e = d.get((f, g, s))
                if not e or not os.path.exists(e["pfad"]):
                    continue
                bogen.paste(Image.open(e["pfad"]).convert("RGB").resize((K, K), Image.LANCZOS), (s_i * (K + 6), y))
                info = f"{g} px, {e['denoise_s']:.0f} s"
                p1, p2 = zu_gold(e, f, g), zu_gold(e, f, g, True)
                if p1 is not None:
                    info += f"\n{p1:.1f} dB, grob {p2:.1f} dB"
                zb.multiline_text((s_i * (K + 6) + 4, y + K + 2), info, font=F_KLEIN, fill=TINTE, spacing=1)
        bogen.save(os.path.join(REF, f"bogen_reihe_{f}.png"))

    # Historie: Originale (Server 24./28.11.) und alle Stufen neu
    for name, (ids, id32) in historie().items():
        spalten = [(f"Original {os.path.basename(os.path.dirname(original(i)))[5:]}", original(i)) for i in ids]
        spalten.append(("fp32-Bild 28.11.", original(id32)))
        spalten += [(TITEL[s], os.path.join(REF, "historie", f"{name}_{s}.png")) for s in STUFEN]
        spalten = [(t, p) for t, p in spalten if p and os.path.exists(p)]
        gold = os.path.join(REF, "historie", f"{name}_gold.png")
        alt_neu = os.path.join(REF, "historie", f"{name}_alt.png")
        K2 = 256
        bogen = Image.new("RGB", (len(spalten) * (K2 + 6), K2 + 64), "white")
        zb = ImageDraw.Draw(bogen)
        for i, (t, p) in enumerate(spalten):
            bogen.paste(Image.open(p).convert("RGB").resize((K2, K2), Image.LANCZOS), (i * (K2 + 6), 20))
            zb.text((i * (K2 + 6) + 2, 2), t, font=F_KLEIN, fill=TINTE)
            zeile = []
            if os.path.exists(gold) and p != gold:
                zeile.append(f"Gold {psnr(rgb(p), rgb(gold)):.1f} dB")
            if os.path.exists(alt_neu) and p != alt_neu:
                zeile.append(f"alt neu {psnr(rgb(p), rgb(alt_neu)):.1f}")
            zb.text((i * (K2 + 6) + 2, K2 + 24), ", ".join(zeile), font=F_KLEIN, fill=TINTE)
        bogen.save(os.path.join(REF, f"bogen_historie_{name}.png"))
        orig = [original(i) for i in ids]
        txt += ["", f"Historie {name}:"]
        paare = [psnr(rgb(a), rgb(b)) for i, a in enumerate(orig) for b in orig[i + 1:]]
        if paare:
            txt.append(f"  Originale untereinander (gleicher Auftrag, damals mit Atomics): {min(paare):.1f}-{max(paare):.1f} dB")
        for s in STUFEN:
            p = os.path.join(REF, "historie", f"{name}_{s}.png")
            if os.path.exists(p):
                zu_o = [psnr(rgb(p), rgb(o)) for o in orig]
                zg = f", zu Gold {psnr(rgb(p), rgb(gold)):.1f} dB" if os.path.exists(gold) and s != "gold" else ""
                txt.append(f"  {s:<16} zu den Originalen {min(zu_o):.1f}-{max(zu_o):.1f} dB{zg}")
        if os.path.exists(gold):
            txt.append(f"  fp32-Bild 28.11. (fp16-Attention) zu Gold {psnr(rgb(original(id32)), rgb(gold)):.1f} dB")

    # Proben vom 23.11.
    # Originale mit gleicher Schrittzahl (Logs in C:\flux-train\downloads). Bis 02.12.2026 21 Uhr stand hier bei
    # s1234_5 auch 171512 - das sind aber 50 Schritte (gen1024_run1.log), also kein Vergleich mit 5-Schritte-Bildern.
    probe = {"pavillon_s1234_5": [("20261123-200614-113_1234__000.png", "fp32"),
                                  ("20261123-232007-964_1234__000.png", "mixed")],
             "pavillon_s99_5": [("20261123-171744-149_99__000.png", "bf16")], "pavillon_s1234_20": [],
             "kamera_s1234_28": [("20261123-162901-105_1234__000.png", "Pipeline-Test")]}
    for name, origs in probe.items():
        spalten = [(f"23.11. {o[9:15]} ({art})", os.path.join(SAMPLES, o)) for o, art in origs]
        spalten += [(TITEL[s], os.path.join(REF, "samples", f"{name}_{s}.png")) for s in STUFEN]
        spalten = [(t, p) for t, p in spalten if os.path.exists(p)]
        if len(spalten) <= len(origs):
            continue
        gold = os.path.join(REF, "samples", f"{name}_gold.png")
        K2 = 320
        bogen = Image.new("RGB", (len(spalten) * (K2 + 6), K2 + 44), "white")
        zb = ImageDraw.Draw(bogen)
        for i, (t, p) in enumerate(spalten):
            bogen.paste(Image.open(p).convert("RGB").resize((K2, K2), Image.LANCZOS), (i * (K2 + 6), 20))
            zb.text((i * (K2 + 6) + 2, 2), t, font=F_KLEIN, fill=TINTE)
            if os.path.exists(gold) and p != gold:
                zb.text((i * (K2 + 6) + 2, K2 + 24), f"zu Gold {psnr(rgb(p), rgb(gold)):.1f} dB", font=F_KLEIN, fill=TINTE)
        bogen.save(os.path.join(REF, f"bogen_samples_{name}.png"))

    text = "\n".join(txt)
    print(text)
    with open(os.path.join(REF, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
