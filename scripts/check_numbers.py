"""Controlla che ogni numero decimale del testo del paper compaia (arrotondato) in un file di risultati o in una tabella generata."""
import csv, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = [ROOT / "paper/generated" / f for f in ("abstract.tex", "results_text.tex", "ops_text.tex", "limitations_text.tex",
                                                 "conclusion_text.tex", "appendix_text.tex")]
TEXT += sorted((ROOT / "paper/sections").glob("*.tex"))
SOURCES = list((ROOT / "reports").glob("*.csv")) + list((ROOT / "reports_v2").glob("*.csv")) + [ROOT / "results/runs_index.csv"] + list((ROOT / "paper/generated").glob("table_*.tex")) + list((ROOT / "paper/generated").glob("v2_table_*.tex"))
NUM = re.compile(r"(?<![\w.])[-−+]?\d*\.\d+")


def values():
    vals = set()
    for f in SOURCES:
        for tok in NUM.findall(f.read_text(errors="ignore")):
            try:
                x = float(tok.replace("−", "-"))
            except ValueError:
                continue
            for v in (x, -x, x * 100):
                for d in (1, 2, 3, 4):
                    vals.add(round(v, d))
    return vals


def main():
    vals, bad = values(), []
    for f in TEXT:
        if not f.exists():
            continue
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            for tok in NUM.findall(line):
                x = float(tok.replace("−", "-"))
                d = len(tok.split(".")[1])
                if round(x, d) not in vals and round(-x, d) not in vals:
                    bad.append(f"{f.relative_to(ROOT)}:{i}: {tok}   | {line.strip()[:110]}")
    print("\n".join(bad) or "tutti i numeri trovati nelle fonti")
    print(f"{len(bad)} numeri senza corrispondenza diretta (da verificare a mano)", file=sys.stderr)


if __name__ == "__main__":
    main()
