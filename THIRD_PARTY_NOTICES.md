# Third-party notices

## Datasets
- **Banking77** — Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders". Licence: CC BY 4.0.
  Copies in `data/banking77*` were obtained from the Hugging Face dataset `mteb/banking77`.
- **MASSIVE** — FitzGerald et al. (2022). Licence: CC BY 4.0. Italian (it-IT) split obtained from `mteb/amazon_massive_intent` (config `it`).
  Files in `data/massive_it*` are derived JSONL copies (text and intent label only).
- **CLINC150** (version 2) — Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction".
  Licence: CC BY 3.0. Configuration "plus"; files in `data/clinc150*` are derived JSONL copies (text and intent label only).
- **CFPB Consumer Complaint Database** (version 2) — U.S. Consumer Financial Protection Bureau. Narratives from the Hugging Face
  snapshot `BEE-spoke-data/consumer-finance-complaints` (configuration `has-text`, February 2024, CC0), checked against the official
  `complaints.csv.zip`; files in `data/cfpb*` contain the first 1,000 characters of each narrative and the product + issue label.

- **Block-D training sources (version 2; used for training only, not redistributed):** AG News (`fancyzhx/ag_news`), DBpedia-14
  (`fancyzhx/dbpedia_14`, CC BY-SA 3.0), Yahoo Answers topics (`community-datasets/yahoo_answers_topics`), Emotion (`dair-ai/emotion`),
  GoEmotions (`google-research-datasets/go_emotions`, Apache-2.0), TREC (`SetFit/TREC-QC`), Italian tweet sentiment
  (`mteb/tweet_sentiment_multilingual`, CC BY 3.0), language identification (`papluca/language-identification`). Licences as stated on
  the Hugging Face dataset cards in December 2026; the others state none or "unknown/other".

## Models used (not redistributed)
- Qwen3-0.6B, Qwen3-1.7B, Qwen3-8B — Qwen Team, Apache-2.0.
- Qwen3.5-9B, Qwen3.5-27B (version 2), Qwen3.5-0.8B (code test only) — Qwen Team, Apache-2.0.
- mmBERT-base — JHU CLSP, MIT.
- intfloat/multilingual-e5-base — Microsoft, MIT.
- Elephant-1 and Mammoth-1 — Base Labs, used through Baseten Model APIs (weights released under MIT).
- OpenAI Decisions (`gpt-6-luna`) — used through the OpenAI API under OpenAI's terms.
- Gemini Decision 1 and 2 (`gemini-decision-1`, `gemini-decision-2`, version 2) — used through the Gemini API under Google's terms.
- Jev (`jev-1.13.0`, version 2) — used through the Typesafe API under its terms.

## Software
Python packages listed in `requirements.lock` keep their own licences.
