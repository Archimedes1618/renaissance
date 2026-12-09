r"""FLUNG 8B: Qualitaetsvergleich fp16 gegen unsere int8-Wege (09.12.2026).

Ein Modus je Prozess (scripts\flung_probe.py liefert Laden und Optimierungen):
  fp16       Referenz auf gfx906: fp16-Gewichte, fp32-Residual, sonst der Referenzcode von BFL
  int8       W8A8 in allen Bloecken + Zeitbedingung je Block, Top-k-Nucleus, fusionierte Kernel, Modulations-Cache
  int8kopf   wie int8, dazu der Ausgabekopf (Vokabular) in int8
Aufgaben (output\bench_daten, von Hugging Face): GSM8K-Test (die ersten N_GSM) und HumanEval (die ersten N_HE).
GSM8K wird ueber das Endergebnis bewertet (\boxed{} bzw. letzte Zahl). HumanEval wird NICHT ausgefuehrt; gespeichert
wird der Code, die Auswertung vergleicht ihn mit dem fp16-Lauf und prueft nur die Syntax (ast.parse, ohne
Ausfuehrung).

Start:  $env:FT_FLASH = "1"; scripts\auf_karte.ps1 -Karte 0 -Skript flung_bench.py -Teile int8
Auswertung:  python scripts\flung_bench.py --auswerten
"""
import ast
import json
import os
import re
import sys
import time

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATEN = os.path.join(WURZEL, "output", "bench_daten")
AUS = os.path.join(WURZEL, "output")
N_GSM = int(os.environ.get("FT_BENCH_GSM", "100"))       # GSM8K-Aufgaben VON .. N_GSM - 1
VON_GSM = int(os.environ.get("FT_BENCH_GSM_VON", "0"))
VON_HE = int(os.environ.get("FT_BENCH_HE_VON", "0"))      # HumanEval-Aufgaben VON .. N_HE - 1
ZUSATZ = os.environ.get("FT_BENCH_DATEI", "")              # eigene Ergebnisdatei je Teil (zwei Karten parallel)
N_HE = int(os.environ.get("FT_BENCH_HE", "40"))
GSM_ANHANG = "\nPlease reason step by step, and put your final answer within \\boxed{}."
MODI = {"fp16": "", "int8": "zeit,topk,qkrope,fusion", "int8kopf": "zeit,topk,qkrope,fusion,kopf8",
        # Modulation gefaltet, ohne flow_velocity_head,
        # Modulations-Linears fp16 statt int8; dazu 32 Schritte bzw. mlp2 in fp16
        "neu": "zeit,topk,qkrope,fusion,falten,ohneflow", "neu_s32": "zeit,topk,qkrope,fusion,falten,ohneflow",
        "neu_m2": "zeit,topk,qkrope,fusion,falten,ohneflow,m2fp16",
        "neu_kopf8": "zeit,topk,qkrope,fusion,falten,ohneflow,kopf8",
        "neu_kopf8_s32": "zeit,topk,qkrope,fusion,falten,ohneflow,kopf8",
        # A/B der Hadamard-Rotation, beide ohne fusionierten Block (der kennt die Rotation noch nicht)
        "unfus_kopf8": "zeit,topk,qkrope,ohneflow,kopf8", "had_kopf8": "zeit,topk,qkrope,ohneflow,kopf8,had",
        "neu_had": "zeit,topk,qkrope,fusion,falten,ohneflow,kopf8,had"}
SCHRITTE = {"neu_s32": 32, "neu_kopf8_s32": 32}


def zahl(text):
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    kand = m[-1] if m else text
    zahlen = re.findall(r"-?\d[\d,]*\.?\d*", kand)
    if not zahlen:
        return None
    try:
        return float(zahlen[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def code_aus(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return (m[0] if m else text).strip()


def lauf(modus):
    os.environ["FT_FLUNG_OPT"] = MODI[modus]
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import flung_probe as fp
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    import flash_gfx906
    flash_gfx906.pruefe_geraet(device)
    flash_gfx906.waehle("v7")
    modell, tok = fp.laden(device)
    fp.residual_fp32(modell)
    opt = [o for o in MODI[modus].split(",") if o]
    fp.optimieren(modell, opt, device)
    if modus != "fp16":
        fp.int8_einbauen(modell, opt, device)
    steps = SCHRITTE.get(modus, 64)
    gsm = json.load(open(os.path.join(DATEN, "gsm8k_test_200.json"), encoding="utf-8"))[:N_GSM]
    he = json.load(open(os.path.join(DATEN, "humaneval_164.json"), encoding="utf-8"))[:N_HE]
    ziel = os.path.join(AUS, f"flung_bench_{modus}{'@' + ZUSATZ if ZUSATZ else ''}.jsonl")
    fertig = {z["id"] for z in _lesen(modus)}  # fortsetzen: alles, was in irgendeiner Datei des Modus steht
    t_start = time.time()
    with open(ziel, "a", encoding="utf-8") as f:
        aufgaben = [("gsm", i, r["question"] + GSM_ANHANG, r) for i, r in enumerate(gsm) if i >= VON_GSM] + \
                   [("he", i, "Complete the following Python function. Return the complete function in one "
                               "```python code block.\n\n```python\n" + r["prompt"] + "```", r) for i, r in enumerate(he) if i >= VON_HE]
        for art, i, frage, r in aufgaben:
            aid = f"{art}{i}"
            if aid in fertig:
                continue
            torch.cuda.synchronize()
            t0 = time.time()
            out = modell.generate_chat([{"role": "user", "content": frage}], tok, max_new_tokens=512, steps=steps)
            torch.cuda.synchronize()
            dauer = time.time() - t0
            zeile = {"id": aid, "art": art, "text": out["text"], "tokens": out["n_tokens"],
                     "nfe_per_block": out["nfe_per_block"], "s": round(dauer, 2)}
            if art == "gsm":
                gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
                zeile.update(gold=gold, pred=zahl(out["text"]))
                zeile["richtig"] = zeile["pred"] is not None and abs(zeile["pred"] - gold) < 1e-6
            else:
                zeile.update(task_id=r["task_id"], entry_point=r["entry_point"], code=code_aus(out["text"]))
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
            f.flush()
            fp.log(f"{modus} {aid}: {out['n_tokens']} Token in {dauer:.1f} s"
                   + (f", richtig {zeile['richtig']}" if art == "gsm" else ""))
    fp.log(f"{modus} fertig in {time.time() - t_start:.0f} s")


def _lesen(modus):
    """Alle Ergebniszeilen eines Modus (Hauptdatei und Teile flung_bench_<modus>@<teil>.jsonl)."""
    import glob
    pfade = [os.path.join(AUS, f"flung_bench_{modus}.jsonl")]
    pfade += sorted(glob.glob(os.path.join(AUS, f"flung_bench_{modus}@*.jsonl")))
    zeilen = []
    for pfad in pfade:
        if os.path.exists(pfad):
            zeilen += [json.loads(z) for z in open(pfad, encoding="utf-8") if z.strip()]
    return zeilen


def auswerten():
    import difflib
    erg = {}
    for modus in MODI:
        z = {v["id"]: v for v in _lesen(modus)}
        if z:
            erg[modus] = z
    ref = erg.get("fp16", {})
    print(f"{'Modus':10} {'GSM8K':>14} {'gleich wie fp16':>16} {'HE Syntax ok':>13} {'HE Code = fp16':>15} "
          f"{'HE Aehnl.':>10} {'tok/s':>7} {'Fwd/Block':>10}")
    for modus, z in erg.items():
        g = [v for v in z.values() if v["art"] == "gsm"]
        h = [v for v in z.values() if v["art"] == "he"]
        richtig = sum(v["richtig"] for v in g)
        gleich = sum(1 for v in g if v["id"] in ref and v["pred"] == ref[v["id"]]["pred"])
        syntax = 0
        for v in h:
            try:
                baum = ast.parse(v["code"])  # nur parsen, nichts ausfuehren
                syntax += any(isinstance(n, ast.FunctionDef) and n.name == v["entry_point"] for n in ast.walk(baum))
            except SyntaxError:
                pass
        code_gleich = sum(1 for v in h if v["id"] in ref and v["code"] == ref[v["id"]]["code"])
        aehnl = [difflib.SequenceMatcher(None, v["code"], ref[v["id"]]["code"]).ratio() for v in h if v["id"] in ref]
        tok = sum(v["tokens"] for v in z.values())
        sek = sum(v["s"] for v in z.values())
        fwd = sum(v["nfe_per_block"] for v in z.values()) / max(1, len(z))
        print(f"{modus:10} {richtig:>4}/{len(g):<3} {100 * richtig / max(1, len(g)):5.1f} % {gleich:>11}/{len(g):<4}"
              f" {syntax:>8}/{len(h):<4} {code_gleich:>10}/{len(h):<4} {sum(aehnl) / max(1, len(aehnl)):9.3f}"
              f" {tok / max(sek, 1e-9):7.1f} {fwd:10.1f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--auswerten":
        auswerten()
    else:
        lauf(sys.argv[1] if len(sys.argv) > 1 else "int8")
