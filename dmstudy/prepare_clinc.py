"""CLINC150 (protocol_v2.md, addendum 4): copia derivata in data/clinc150/ e manifest congelato.

Fonte: clinc/clinc_oos, configurazione "plus" (Larson et al., 2019; CC BY 3.0), conversione parquet di Hugging Face.
- train_full.jsonl: tutto il train (15.250 messaggi, 150 intenti x 100 + 250 fuori tema);
- test.jsonl: campione stratificato e congelato del test (seed 20261216): 7 messaggi per intento (1.050) + 200 fuori tema;
- labels.json: 151 classi nell'ordine del dataset; "oos" è rinominato "out_of_scope" (nome leggibile nella condizione N).
Il manifest (few-shot annidati 5/10/20/50, full_val, permutazioni) è costruito con le stesse funzioni degli altri dataset.

  python -m dmstudy.prepare_clinc
"""
import hashlib
import io
import json
import random
import urllib.request
from collections import defaultdict

from .common import DATA, MANIFESTS, write_jsonl

URL = "https://huggingface.co/datasets/clinc/clinc_oos/resolve/refs%2Fconvert%2Fparquet/plus/{split}/0000.parquet"
INFO = "https://datasets-server.huggingface.co/info?dataset=clinc/clinc_oos&config=plus"
SEED, PER_INTENT, N_OOS = 20261216, 7, 200


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main():
    import pandas as pd
    names = json.loads(fetch(INFO))["dataset_info"]["features"]["intent"]["names"]
    lab = ["out_of_scope" if n == "oos" else n for n in names]
    out = DATA / "clinc150"
    hashes = {}
    frames = {}
    for split in ("train", "test"):
        raw = fetch(URL.format(split=split))
        hashes[split] = hashlib.sha256(raw).hexdigest()
        frames[split] = pd.read_parquet(io.BytesIO(raw))
    train = [{"text": t, "label": lab[i]} for t, i in zip(frames["train"]["text"], frames["train"]["intent"])]
    by = defaultdict(list)
    for t, i in zip(frames["test"]["text"], frames["test"]["intent"]):
        by[lab[i]].append(t)
    rng = random.Random(SEED)
    test = []
    for l in lab:  # ordine canonico, poi mescolato
        k = N_OOS if l == "out_of_scope" else PER_INTENT
        test += [{"text": t, "label": l} for t in rng.sample(by[l], k)]
    rng.shuffle(test)
    write_jsonl(out / "train_full.jsonl", train)
    write_jsonl(out / "test.jsonl", test)
    json.dump(lab, open(out / "labels.json", "w"), indent=1)
    json.dump({"source": "clinc/clinc_oos (plus), Hugging Face parquet conversion", "license": "CC BY 3.0",
               "citation": "Larson et al. (2019), An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction",
               "parquet_sha256": hashes, "seed": SEED, "test_per_intent": PER_INTENT, "test_oos": N_OOS,
               "train_size": len(train), "test_size": len(test)}, open(out / "source.json", "w"), indent=1)
    from .make_splits import build
    build("clinc150", ["clinc150"])
    print(f"clinc150: train={len(train)} test={len(test)} classi={len(lab)}")


if __name__ == "__main__":
    main()
