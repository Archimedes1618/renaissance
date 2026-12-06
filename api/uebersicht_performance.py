r"""Uebersicht Branch "performance" (06.12.2026): neue Stufen und Gewinne gegenueber main als Balkendiagramme.
Werte aus MESSWERTE.md (4.4, 4.7, 4.8, 4.10, 4.11, 8) und docs\zusammenfassung_presets.md, hier fest eingetragen;
alle direkt gemessen (keine zusammengesetzten Werte). Tabellarische Fassung: docs\zusammenfassung_presets.md.
Aufruf: python uebersicht_performance.py   Ergebnis: docs\results\uebersicht_performance.png"""
import os

from PIL import Image, ImageDraw, ImageFont

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIEL = os.path.join(WURZEL, "docs", "results", "uebersicht_performance.png")
FLAECHE, TINTE, TINTE2, GITTER = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
# Kategoriefarben (dataviz-Referenzpalette, geprueft mit validate_palette.js: alles PASS; Orange/Aqua unter 3:1 zum
# Hintergrund -> jeder Balken traegt seinen Wert als Beschriftung)
MAIN, PERF, REFC = "#f47230", "#257de0", "#00b894"
P512, P1024 = "#6a4ce2", "#008a17"
LORA_FLOPS = 1.39e15  # Lauf-Sheet 1024 px, 20 Schritte, CFG (MESSWERTE 4.4)


def schrift(n, fett=False):
    for name in (("segoeuib.ttf" if fett else "segoeui.ttf"), "arial.ttf"):
        try:
            return ImageFont.truetype(name, n)
        except OSError:
            pass
    return ImageFont.load_default()


F, F_KLEIN, F_TITEL, F_GROSS = schrift(15), schrift(13), schrift(17, True), schrift(22, True)


def zahl(w, fmt):
    return fmt.format(w).replace(".", ",")


def strich_linie(z, a, b, farbe, an=7, aus=5):
    """gestrichelte Linie von a nach b (2 px)"""
    lang = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
    t = 0.0
    while lang and t < lang:
        t1 = min(t + an, lang)
        z.line([(a[0] + (b[0] - a[0]) * t / lang, a[1] + (b[1] - a[1]) * t / lang),
                (a[0] + (b[0] - a[0]) * t1 / lang, a[1] + (b[1] - a[1]) * t1 / lang)], fill=farbe, width=2)
        t += an + aus


def umbrechen(z, text, breite):
    zeilen, zeile = [], ""
    for wort in text.split():
        probe = (zeile + " " + wort).strip()
        if z.textlength(probe, font=F_KLEIN) <= breite:
            zeile = probe
        else:
            zeilen.append(zeile)
            zeile = wort
    return zeilen + ([zeile] if zeile else [])


def balken(z, box, titel, unter, gruppen, serien, fmt="{:.0f}", fehlt=None, nulllinie=False):
    """Gruppierte Saeulen in box. serien: [(name, farbe, [wert|None je Gruppe], [beschriftung|None])].
    fehlt: {gruppen_index: text} unter leeren Plaetzen. nulllinie: Werte duerfen negativ sein (Basis 0)."""
    x0, y0, x1, y1 = box
    z.text((x0, y0), titel, font=F_TITEL, fill=TINTE)
    zeilen = umbrechen(z, unter or "", x1 - x0)
    for i, zeile in enumerate(zeilen):
        z.text((x0, y0 + 22 + 16 * i), zeile, font=F_KLEIN, fill=TINTE2)
    # Legende (immer, da >= 2 Serien; bei einer Serie nennt der Titel sie)
    lx, ly = x0, y0 + 26 + 16 * len(zeilen)
    if len(serien) > 1:
        for name, farbe, _, _ in serien:
            z.rounded_rectangle([lx, ly + 3, lx + 12, ly + 15], radius=3, fill=farbe)
            z.text((lx + 18, ly), name, font=F_KLEIN, fill=TINTE)
            lx += 26 + z.textlength(name, font=F_KLEIN)
    L, R, O, U = x0 + 46, x1 - 8, ly + 34, y1 - 40
    werte = [w for _, _, ws, _ in serien for w in ws if w is not None]
    hi, lo = max(werte + [0]), min(werte + [0])
    spanne = (hi - lo) or 1
    schritt = next(s for s in (0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100) if spanne / s <= 5)
    lo = (lo // schritt) * schritt if lo < 0 else 0
    hi = -(-hi * 1.18 // schritt) * schritt  # Platz fuer die Wertbeschriftung
    if nulllinie and lo < 0:
        lo -= schritt * 0.5
    yv = lambda w: U - (w - lo) / (hi - lo) * (U - O)  # noqa: E731
    w = lo
    while w <= hi + 1e-9:
        z.line([(L, yv(w)), (R, yv(w))], fill=GITTER, width=1)
        z.text((L - 8, yv(w)), zahl(w, "{:g}"), font=F_KLEIN, fill=TINTE2, anchor="rm")
        w += schritt
    basis = yv(0)
    z.line([(L, basis), (R, basis)], fill=TINTE2, width=1)
    band = (R - L) / len(gruppen)
    dicke = 24
    for gi, g in enumerate(gruppen):
        mitte = L + band * (gi + 0.5)
        z.text((mitte, U + 10), g, font=F, fill=TINTE, anchor="mt")
        # nur vorhandene Balken, mittig; Abstand 2 px (Flaechenluecke), breiter, wenn die Beschriftungen es brauchen
        aktiv = [s for s in serien if s[2][gi] is not None]
        texte = [(s[3][gi] if s[3] and s[3][gi] else zahl(s[2][gi], fmt)) for s in aktiv]
        teilung = max([dicke + 2] + [z.textlength(t, font=F_KLEIN) + 6 for t in texte])
        breite = len(aktiv) * teilung - (teilung - dicke)
        for k, (name, farbe, ws, labels) in enumerate(aktiv):
            wert = ws[gi]
            bx = mitte - breite / 2 + k * teilung
            yt = yv(wert)
            oben, unten = (yt, basis) if wert >= 0 else (basis, yt)
            if abs(unten - oben) < 1:
                z.line([(bx, basis), (bx + dicke, basis)], fill=farbe, width=3)
            elif wert >= 0:  # runde Ecken am Datenende, eckig an der Basis
                z.rounded_rectangle([bx, oben, bx + dicke, unten], radius=4, fill=farbe,
                                    corners=(True, True, False, False))
            else:
                z.rounded_rectangle([bx, oben, bx + dicke, unten], radius=4, fill=farbe,
                                    corners=(False, False, True, True))
            text = texte[k]
            if wert >= 0:
                z.text((bx + dicke / 2, yt - 4), text, font=F_KLEIN, fill=TINTE, anchor="mb")
            else:
                z.text((bx + dicke / 2, yt + 4), text, font=F_KLEIN, fill=TINTE, anchor="mt")
        if fehlt and gi in fehlt:
            z.text((mitte, basis - 6), fehlt[gi], font=F_KLEIN, fill=TINTE2, anchor="mb")


def main():
    stufen = ["hd", "hdfast", "quality", "speed", "superspeed"]
    B, H = 1680, 1130
    img = Image.new("RGB", (B, H), FLAECHE)
    z = ImageDraw.Draw(img)
    z.text((24, 16), "FLUX.2-klein-base-4B auf MI50/MI60 (gfx906): Branch „performance“ gegenüber main",
           font=F_GROSS, fill=TINTE)
    z.text((24, 48), "Bild: eine Karte, 20 Schritte, Entrauschen. Neu: Stufe hdfast (LoRA-Merge + Fusionskernel), hd bitgleich "
                     "zu main, Fusionskernel in allen übrigen Stufen, Referenz-Cache als Option.", font=F, fill=TINTE2)
    z.text((24, 70), "Training: LoRA dim 16, mixed, 30 Schritte. Werte: MESSWERTE.md 4.4–4.11 und 8, Tabelle in "
                     "docs/zusammenfassung_presets.md.", font=F, fill=TINTE2)
    w, h = (B - 48) // 3, (H - 112) // 2
    felder = []

    # 1: Entrauschen ohne LoRA (alle gemessen)
    main_s = [104.3, None, 77.6, 59.9, 56.2]
    perf_s = [104.2, 98.5, 71.5, 53.5, 50.1]
    felder.append(("Entrauschen je Bild, 1024 px, ohne LoRA [s]",
                   "6 Fotomotive (MESSWERTE 4.10), hd: Oldtimer; hdfast gibt es in main nicht",
                   stufen, [("main", MAIN, main_s, None), ("performance", PERF, perf_s, None)], "{:.0f}", {1: ""}, False))
    # 2: Aktions-Sheet mit Referenzbild
    felder.append(("Entrauschen Aktions-Sheet 1024 px mit Referenz [s]",
                   "Actionsheet-LoRA. main: Server 01.12.; performance hd = main (bitgleich, nicht neu gemessen); Cache: speed N=2, superspeed N=4 (Option ref_cache)",
                   stufen, [("main", MAIN, [219.2, None, None, 156.9, 142.3], None),
                            ("performance", PERF, [None, 195.3, 156.8, 131.4, 118.6], None),
                            ("+ Referenz-Cache", REFC, [None, None, None, 101.4, 78.0], None)], "{:.0f}", None, False))
    # 3: aequivalente TFLOPS ohne LoRA
    tf = lambda xs: [None if x is None else LORA_FLOPS / x / 1e12 for x in xs]  # noqa: E731
    felder.append(("Äquivalente Rechenleistung, 1024 px [TFLOPS]",
                   "1,39 PFLOP je Bild (volle Referenzrechnung) / Zeit aus Feld 1; Spitze fp16 21,8 TF, int8 43,5 TOPS",
                   stufen, [("main", MAIN, tf(main_s), None), ("performance", PERF, tf(perf_s), None)], "{:.1f}", None,
                   False))
    # 4: Aenderung des Abstands zu Gold
    felder.append(("Abstand zu Gold: Änderung gegenüber main [dB]",
                   "Median; hd bitgleich; hdfast 6 Bilder (4 mit LoRA); übrige: alle Kernel, 6 Fotos (Intervalle schließen 0 ein)",
                   stufen, [("performance", PERF, [0.0, 0.35, -0.25, 0.30, -1.02],
                             ["±0", "+0,35", "−0,25", "+0,30", "−1,02"])], "{:+.2f}", None, True))
    # 5: Training Zeit je Schritt relativ
    tr = ["main", "Standard", "quality", "speed"]
    felder.append(("Training: Zeit je Schritt (main = 100 %) [%]",
                   "Standard: Checkpointing auto; quality: -W8A8 vor; speed: -W8A8 voll (Beschriftung: Sekunden)",
                   tr, [("512 px", P512, [100, 68.6, 53.3, 47.0], ["3,38 s", "2,32 s", "1,80 s", "1,59 s"]),
                        ("1024 px", P1024, [100, 100, 81.6, 75.1], ["12,2 s", "12,2 s", "9,96 s", "9,16 s"])],
                   "{:.0f}", None, False))
    # 6: Training Speicher
    felder.append(("Training: Spitzen-Grafikspeicher [GB]",
                   "512 px ohne Checkpointing mehr Speicher, int8 legt die Block-Gewichte in fp16 ab (1024: ~Werte)",
                   tr, [("512 px", P512, [16.3, 27.9, 17.9, 21.3], None),
                        ("1024 px", P1024, [18.7, 18.7, 15.4, 18.8], None)], "{:.1f}", None, False))

    for i, (titel, unter, gruppen, serien, fmt, fehlt, null) in enumerate(felder):
        x0, y0 = 24 + (i % 3) * w, 104 + (i // 3) * h
        balken(z, (x0, y0, x0 + w - 28, y0 + h - 18), titel, unter, gruppen, serien, fmt, fehlt, null)
    os.makedirs(os.path.dirname(ZIEL), exist_ok=True)
    img.save(ZIEL)
    print(ZIEL)


if __name__ == "__main__":
    main()
