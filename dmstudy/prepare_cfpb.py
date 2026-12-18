"""CFPB (protocol_v2.md, addendum 7): reclami reali di consumatori, con la categoria scelta da chi ha scritto il reclamo.

Fonti (in data_raw/cfpb/, non nel repository; hash in data/cfpb/source.json):
- testi: copia pubblica del Consumer Complaint Database del CFPB con le narrazioni, estratta a febbraio 2024
  (Hugging Face BEE-spoke-data/consumer-finance-complaints, configurazione has-text, CC0); dal 2026 il file ufficiale non
  contiene più le narrazioni;
- verifica: file ufficiale https://files.consumerfinance.gov/ccdb/complaints.csv.zip scaricato il 16/12/2026; ogni reclamo usato
  deve esistere nel file ufficiale con lo stesso Complaint ID, data, prodotto e categoria (Issue), altrimenti è scartato.

Compito: tre prodotti vicini al customer service bancario (conto corrente o di risparmio, carta di credito, trasferimenti di denaro e
portafogli digitali); classe = prodotto + Issue; classi con almeno 60 esempi di addestramento e 20 di test.
Divisione temporale: addestramento = reclami ricevuti dal 2023-07-01 al 2023-10-31 (al massimo 300 per classe, seed 20261216);
test = reclami ricevuti dal 2023-11-01 in poi, campione stratificato di al massimo 40 per classe.
Testo: le prime 1.000 battute della narrazione (tagliate a fine parola), uguali per tutti i sistemi; i mascheramenti "XXXX" del CFPB
restano come sono.

  python -m dmstudy.prepare_cfpb
"""
import glob
import hashlib
import json
import random
import zipfile

from .common import DATA, ROOT, write_jsonl

RAW = ROOT / "data_raw" / "cfpb"
SEED, TRAIN_CAP, TEST_CAP, MIN_TRAIN, MIN_TEST, MAXCH = 20261216, 300, 40, 60, 20, 1000
PRODUCTS = {"Checking or savings account": "checking or savings account",
            "Credit card": "credit card",
            "Money transfer, virtual currency, or money service": "money transfer or digital wallet"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def clip(t):
    t = " ".join(str(t).split())
    if len(t) <= MAXCH:
        return t
    cut = t[:MAXCH]
    return cut[:cut.rfind(" ")] if " " in cut else cut


def main():
    import pandas as pd
    files = sorted(glob.glob(str(RAW / "hastext_*.parquet")))
    cols = ["Date received", "Product", "Issue", "Consumer complaint narrative", "Complaint ID"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files])
    df["d"] = df["Date received"].astype(str).str[:10]
    df = df[df["Product"].isin(PRODUCTS) & (df["d"] >= "2023-07-01")].copy()
    df["label"] = df["Product"].map(PRODUCTS) + ": " + df["Issue"].str.strip()
    df["id_cfpb"] = df["Complaint ID"].astype(str)

    # verifica sul file ufficiale (stesso ID, data, prodotto, categoria)
    z = zipfile.ZipFile(RAW / "complaints.csv.zip")
    with z.open("complaints.csv") as f:
        off = pd.read_csv(f, usecols=["Date received", "Product", "Issue", "Complaint ID"], dtype=str)
    off = off[off["Complaint ID"].isin(set(df["id_cfpb"]))].set_index("Complaint ID")
    ok = []
    for r in df.itertuples():
        o = off.loc[r.id_cfpb] if r.id_cfpb in off.index else None
        if o is None or isinstance(o, pd.DataFrame):
            ok.append(False); continue
        ok.append(o["Date received"][:10] == r.d and o["Product"] == r.Product and str(o["Issue"]).strip() == r.Issue.strip())
    df["verified"] = ok
    n_all, n_ok = len(df), int(df["verified"].sum())
    df = df[df["verified"]]

    tr_all, te_all = df[df["d"] < "2023-11-01"], df[df["d"] >= "2023-11-01"]
    keep = sorted(l for l in df["label"].unique()
                  if (tr_all["label"] == l).sum() >= MIN_TRAIN and (te_all["label"] == l).sum() >= MIN_TEST)
    rng = random.Random(SEED)
    train, test = [], []
    for l in keep:
        a = tr_all[tr_all["label"] == l].sort_values("id_cfpb")
        b = te_all[te_all["label"] == l].sort_values("id_cfpb")
        ia = rng.sample(range(len(a)), min(TRAIN_CAP, len(a)))
        ib = rng.sample(range(len(b)), min(TEST_CAP, len(b)))
        train += [{"text": clip(a.iloc[i]["Consumer complaint narrative"]), "label": l, "cfpb_id": a.iloc[i]["id_cfpb"],
                   "date": a.iloc[i]["d"]} for i in ia]
        test += [{"text": clip(b.iloc[i]["Consumer complaint narrative"]), "label": l, "cfpb_id": b.iloc[i]["id_cfpb"],
                  "date": b.iloc[i]["d"]} for i in ib]
    rng.shuffle(train)
    rng.shuffle(test)
    out = DATA / "cfpb"
    write_jsonl(out / "train_full.jsonl", train)
    write_jsonl(out / "test.jsonl", test)
    json.dump(keep, open(out / "labels.json", "w"), indent=1)
    json.dump({"texts": "BEE-spoke-data/consumer-finance-complaints (has-text), snapshot of the CFPB Consumer Complaint Database, Feb 2024, CC0",
               "verification": "https://files.consumerfinance.gov/ccdb/complaints.csv.zip, downloaded 2026-12-16",
               "sha256": {p.split("/")[-1]: sha(p) for p in files + [str(RAW / "complaints.csv.zip")]},
               "candidates": n_all, "verified": n_ok, "classes": len(keep), "train_size": len(train), "test_size": len(test),
               "train_period": "2023-07-01..2023-10-31", "test_period": "2023-11-01..2024-02-09", "max_chars": MAXCH,
               "seed": SEED, "train_cap": TRAIN_CAP, "test_cap": TEST_CAP}, open(out / "source.json", "w"), indent=1)
    from .make_splits import build
    build("cfpb", ["cfpb"])
    print(f"cfpb: candidati {n_all}, verificati {n_ok}; classi {len(keep)}; train {len(train)}; test {len(test)}")


if __name__ == "__main__":
    main()
