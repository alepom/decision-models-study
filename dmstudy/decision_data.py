"""Blocco D della v2 (protocol_v2.md, addendum 2): set di addestramento "generale" per decisioni a scelta multipla.

Otto dataset pubblici di classificazione, NESSUNO di intent (esclusi Banking77, MASSIVE, CLINC, HWU64, SNIPS e simili) e
nessun dato Ottavo. Per ogni dataset: fino a 2.000 esempi dallo split di train, campionati con seed fisso, con l'elenco
completo delle categorie (nomi leggibili) e un'istruzione che dice che cosa classificare.

  python -m dmstudy.decision_data            # scrive data/decision_train/train.jsonl e manifest.json
"""
import hashlib
import io
import json
import random
import urllib.request

import pandas as pd

from .common import DATA

OUT = DATA / "decision_train"
PER_SOURCE = 2000
SEED = 20261216
PARQUET = "https://huggingface.co/datasets/{ds}/resolve/refs%2Fconvert%2Fparquet/{cfg}/train/0000.parquet"

LANGS = {"ar": "Arabic", "bg": "Bulgarian", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "fr": "French",
         "hi": "Hindi", "it": "Italian", "ja": "Japanese", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ru": "Russian",
         "sw": "Swahili", "th": "Thai", "tr": "Turkish", "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese"}

SOURCES = [
    dict(name="ag_news", ds="fancyzhx/ag_news", cfg="default", text=["text"], label="label",
         names=["World", "Sports", "Business", "Science and technology"],
         instruction="Classify the topic of this news article."),
    dict(name="dbpedia_14", ds="fancyzhx/dbpedia_14", cfg="dbpedia_14", text=["title", "content"], label="label",
         names=["company", "educational institution", "artist", "athlete", "office holder", "means of transportation",
                "building", "natural place", "village", "animal", "plant", "album", "film", "written work"],
         instruction="Classify the type of entity described in this text."),
    dict(name="yahoo_answers_topics", ds="community-datasets/yahoo_answers_topics", cfg="yahoo_answers_topics",
         text=["question_title", "question_content"], label="topic",
         names=["society and culture", "science and mathematics", "health", "education and reference",
                "computers and internet", "sports", "business and finance", "entertainment and music",
                "family and relationships", "politics and government"],
         instruction="Classify the topic of this question."),
    dict(name="emotion", ds="dair-ai/emotion", cfg="split", text=["text"], label="label",
         names=["sadness", "joy", "love", "anger", "fear", "surprise"],
         instruction="Classify the emotion expressed in this text."),
    dict(name="go_emotions", ds="google-research-datasets/go_emotions", cfg="simplified", text=["text"], label="labels",
         names=["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
                "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
                "joy", "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness",
                "surprise", "neutral"],
         instruction="Classify the emotion expressed in this text.", single_label=True),
    dict(name="trec", ds="SetFit/TREC-QC", cfg="default", text=["text"], label="label_text", names=None,
         instruction="Classify what kind of answer this question is asking for."),
    dict(name="tweet_sentiment_it", ds="mteb/tweet_sentiment_multilingual", cfg="italian", text=["text"], label="label",
         names=["negative", "neutral", "positive"], instruction="Classify the sentiment of this message."),
    dict(name="language_id", ds="papluca/language-identification", cfg="default", text=["text"], label="labels",
         names=None, mapping=LANGS, instruction="Classify the language of this text."),
]
EXCLUDED_ON_PURPOSE = ["banking77", "massive", "clinc150", "hwu64", "snips", "atis", "ottavo"]


def load(src):
    url = PARQUET.format(ds=src["ds"], cfg=src["cfg"])
    raw = urllib.request.urlopen(url, timeout=120).read()
    return pd.read_parquet(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest(), url


def rows_of(src):
    df, sha, url = load(src)
    out = []
    for _, r in df.iterrows():
        text = " ".join(str(r[c]).strip() for c in src["text"] if isinstance(r[c], str) and r[c].strip())
        lab = r[src["label"]]
        if src.get("single_label"):
            if len(lab) != 1:
                continue
            lab = lab[0]
        if src.get("mapping"):
            lab = src["mapping"][lab]
        elif src["names"] is not None:
            lab = src["names"][int(lab)]
        if text and 3 <= len(text) <= 1000:
            out.append((text, str(lab)))
    names = src["names"] or sorted({l for _, l in out})
    return out, names, sha, url


def main():
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    data, manifest = [], {"seed": SEED, "per_source": PER_SOURCE, "excluded_on_purpose": EXCLUDED_ON_PURPOSE, "sources": []}
    for src in SOURCES:
        rows, names, sha, url = rows_of(src)
        rng.shuffle(rows)
        rows = rows[:PER_SOURCE]
        for text, lab in rows:
            data.append(dict(source=src["name"], instruction=src["instruction"], text=text, label=lab, options=names))
        manifest["sources"].append(dict(name=src["name"], dataset=src["ds"], config=src["cfg"], parquet=url,
                                        parquet_sha256=sha, n=len(rows), n_options=len(names)))
        print(f"{src['name']:22s} {len(rows):5d} esempi, {len(names):3d} opzioni")
    rng.shuffle(data)
    with open(OUT / "train.jsonl", "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    manifest["n_total"] = len(data)
    json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
    print(f"totale {len(data)} esempi -> {OUT / 'train.jsonl'}")


if __name__ == "__main__":
    main()
