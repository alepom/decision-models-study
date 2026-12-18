# v2.0.0 — Decision model study, version 2

Release accompanying version 2 of the preprint *Do You Still Need a Decision Model? When Local Open-Weight Models Can Take
Over* (Alessio Pomaro, 2026; version 1 was titled *When Are Decision Models Worth It?*). Version 1 remains available as tag `v1.0.0`;
its results are unchanged.

## What is new
- **Decision APIs:** Gemini Decision 1 and 2 (Gemini Decisions API) and Jev (`jev-1.13.0`), plus a re-run of OpenAI Decisions,
  Elephant-1 and Mammoth-1 two months after version 1.
- **Datasets:** CLINC150 (with out-of-scope requests) and real consumer complaints from the U.S. CFPB (26 product–issue classes,
  temporal split; narratives from a CC0 snapshot checked against the official file).
- **Local open-weight models:** Qwen3.5-9B (LoRA; 5, 20, 50 examples per class and full data; three seeds; two pre-declared
  recipes) and Qwen3.5-27B (QLoRA; full data; three seeds), fine-tuned on an NVIDIA A100-SXM4 80 GB; Qwen3-0.6B on the new datasets.
- **Combining the routes:** distillation (9B and 0.6B students trained only on Mammoth-1's labels; on CFPB also a 9B student of
  Gemini Decision 1, exploratory), cascades, and the measured serving throughput of the students.
- **Block D:** a home-made decision model (Qwen3.5-9B post-trained on 15,839 examples from eight non-intent datasets) and an
  untrained pointwise reference.
- **Statistics:** protocol `protocol_v2.md` with eight addenda, each committed before the runs it governs; families V1–V6, W1–W3,
  Z, J, R, T (paired bootstrap, Holm within families); post-hoc analyses requested by internal reviews (provider selection on held-out
  halves, borderline contrasts with 20,000 replicates, cascade details, endpoint drift, per-seed scores, CFPB truncation check).
- Per-example predictions and metrics for all version-2 runs (`results_v2/`), analysis outputs (`reports_v2/`).

## Not included
Raw API request/response caches; model weights and the block-D LoRA adapter; the block-D training set (rebuilt from public sources
by `python -m dmstudy.decision_data`; `data/decision_train/manifest.json` records the SHA-256 of each source file used); the raw
CFPB files (rebuilt by `python -m dmstudy.prepare_cfpb`; `data/cfpb/source.json` records their SHA-256).

## Reproduce the paper's tables and figures
`python -m dmstudy.analysis && python -m dmstudy.robustness && python -m dmstudy.extras` (version 1) and
`python -m dmstudy.analysis_v2 && python -m dmstudy.analysis_v2 robust && PYTHONPATH=. python scripts/review_posthoc.py && python scripts/paper_v2.py`
(version 2); no GPU, no API keys.
