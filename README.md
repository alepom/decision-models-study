# Do You Still Need a Decision Model?

**When local open-weight models can take over.** Version 1 of this study was titled *When Are Decision Models Worth It?*
Alessio Pomaro, 2026. Preprint, not peer reviewed. **Version 2** (December 2026).

> Paper (latest version): [doi:10.5281/zenodo.23652644](https://doi.org/10.5281/zenodo.23652644) ·
> Archived code and predictions (latest version): [doi:10.5281/zenodo.23652763](https://doi.org/10.5281/zenodo.23652763) ·
> How to cite: `CITATION.cff`
>
> This repository contains the code, version-controlled protocols, data manifests, datasets and **per-example predictions** needed
> to reproduce every number in the paper. Version 1 (October 2026) is the tag [`v1.0.0`](../../tree/v1.0.0); version 2 is the tag
> `v2.0.0`.

## Question

"Decision models" (decision APIs) return a probability for each option of a closed list without generating text, and need no
task-specific training. When should they classify incoming messages, when should they label data for a local open-weight model,
and when should you simply train your own? We compare six decision APIs (Gemini Decision 1 and 2, OpenAI Decisions, Jev, Base Labs
Elephant-1 and Mammoth-1) with classifiers trained on 5 examples per class up to the full training set, from TF-IDF to Qwen3.5-27B,
on Banking77, Italian MASSIVE, CLINC150, real consumer complaints from the U.S. CFPB and a synthetic Italian customer-service task.
We also test distillation (a local model trained only on a decision API's labels), cascades (a local model answers when confident,
the API otherwise) and a home-made decision model.

## Main results (macro-F1)

| | Banking77 | MASSIVE-it | Ottavo (synthetic) | Ottavo stress | CLINC150 | CFPB complaints |
|---|---:|---:|---:|---:|---:|---:|
| Best decision API, zero-shot, label names only | 0.932 (Mammoth-1) | 0.856 (Mammoth-1) | 0.990 (Gemini 2) | 0.980 (Gemini 2) | 0.976 (Mammoth-1) | 0.453 (Gemini 1) |
| Qwen3.5-9B LoRA, 20 examples/class | 0.891 | 0.782 | 0.958 | 0.961 | 0.914 | 0.279 |
| Qwen3.5-9B LoRA, 50 examples/class | 0.925 | 0.821 | 0.979 | 0.978 | – | – |
| Qwen3.5-9B LoRA, full training set | 0.950 | 0.853 | 0.981 | 0.983 | 0.960 | 0.495 |
| Qwen3.5-27B QLoRA, full training set | 0.954 | 0.865 | 0.989 | 0.984 | – | – |
| Qwen3.5-9B student of Mammoth-1 (no reference labels) | 0.938 | 0.845 | 0.978 | 0.971 | – | 0.383 |
| Qwen3.5-9B student of Gemini Decision 1 (exploratory) | – | – | – | – | – | 0.428 |
| Cascade: 9B at 20/class + Mammoth-1 (share answered locally) | 0.930 (77%) | 0.849 (51%) | 0.972 (96%) | 0.966 (97%) | 0.975 (64%) | 0.381 (42%) |

Trained values are means over three seeds. Paired bootstrap intervals and every contrast, with Holm correction within families, are
in `reports/contrasts.csv` (version 1) and `reports_v2/contrasts_v2.csv` (version 2). In short:

- **Few labels: the API wins.** At 20 examples per class the best names-only API scored above Qwen3.5-9B on all six test sets
  (significantly on five). Choosing the API on one half of each test set instead of retrospectively cost at most 0.1 points on
  average (post hoc).
- **50 labels: no significant difference.** Gaps still favoured the best API by 0.2–3.4 points on three tasks, none significant;
  equivalence is not established.
- **All data: it depends on the task.** The 9B model led the best API by 4.2 points on the CFPB complaints; Mammoth-1 led the 9B
  model by 1.6 points on CLINC150, largely through out-of-scope requests (post hoc). On Banking77 the training recipe alone moved
  the 9B model by 2.2 points.
- **Distillation: the student follows its teacher.** Where Mammoth-1 agreed with the reference labels on 91–97% of training
  messages, its 9B student came within 1.2 points of the model trained on those labels, at an estimated 4.2 USD per million
  Banking77 messages on a fully used NVIDIA A100-SXM4 80 GB against 38.8–115.4 USD via the APIs. On CFPB (37.2% agreement) the
  student stayed 11.2 points below; a better teacher (Gemini Decision 1, 48.5%) gave a better student, still below both.
- **Cascades** with the 9B model at 20 examples per class answered 42–97% of messages locally without a significant loss.
- **Home-made decision model:** a cheap post-training of Qwen3.5-9B, the base checkpoint of Elephant-1, stayed 7–24 points
  below Elephant-1.

## Main limitations

The Italian data are synthetic (written and validated by Claude models); the only real messages are the English CFPB complaints,
labelled by the consumers who wrote them, not by experts; public benchmarks may be contaminated; endpoints are moving targets; test
samples of about 1,000 messages do not resolve differences of about one point; most test sets had been observed in version 1, and
addenda 3–8 were written after the first version-2 results (each before its own runs). See the paper's Limitations section.

## Repository layout

| Path | Content |
|---|---|
| `dmstudy/` | all experiment and analysis code (API runner, trainers, zero-shot scorer, block-D trainer, statistics, figures) |
| `protocol.md`, `protocol_v2.md`, `reports/contrasts_primary.md` | version-controlled protocols (v2 with eight addenda) and pre-declared contrasts |
| `data/manifests/` | frozen splits, few-shot subsets, API subsets, option permutations (by example ID) |
| `data/descriptions/`, `data/*/labels.json` | category descriptions (condition D) |
| `data/ottavo*/` | synthetic Ottavo datasets with generation prompts (`data/ottavo/generation/`) |
| `data/banking77*`, `data/massive_it*`, `data/clinc150*`, `data/cfpb*` | derived copies of the public datasets (CC BY 4.0, CC BY 3.0, CC0) |
| `data/teacher/` | labels assigned by the teachers (Mammoth-1; Gemini Decision 1 on CFPB) to the training sets, used to train the students |
| `data/decision_train/manifest.json` | sources and hashes of the block-D training set (the set itself is rebuilt, not redistributed) |
| `results/`, `results_v2/` | one JSON (config, provenance, metrics) and one JSONL (per-example predictions) per run, for v1 and v2 |
| `reports/`, `reports_v2/` | contrasts, robustness, selective prediction, costs, per-run tables |
| `paper/` | LaTeX sources, generated tables and figures |
| `notebooks/`, `scripts/` | Colab notebooks (v1), API and A100-instance runners (v2), publication tools |

## Install and reproduce

See [`README_reproduction.md`](README_reproduction.md). Minimal example (no GPU, no API key), regenerating all tables and figures from
the saved predictions:

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scikit-learn matplotlib pandas
.venv/bin/python -m dmstudy.analysis && .venv/bin/python -m dmstudy.robustness && .venv/bin/python -m dmstudy.extras
.venv/bin/python -m dmstudy.analysis_v2 && .venv/bin/python -m dmstudy.analysis_v2 robust
PYTHONPATH=. .venv/bin/python scripts/review_posthoc.py && .venv/bin/python scripts/paper_v2.py
```

## Hardware

Version 1: free Google Colab Tesla T4 (16 GB) and an RTX 4050 laptop GPU (6 GB). Version 2: one NVIDIA A100-SXM4 80 GB. API prices
and the estimated serving cost of the trained models are in the paper (Section on calibration, latency and cost).

## AI assistance

The experiments were designed and run, and the paper drafted, by an AI coding agent (Claude Code) under the author's direction; the
synthetic data were written and validated by Claude models. Details in the paper.

## Citation and licences

Please cite the paper (see `CITATION.cff`, which GitHub shows as *Cite this repository*). Code: MIT. Paper, documentation, synthetic
data and predictions: CC BY 4.0. Third-party datasets keep their licences: see `LICENSES.md` and `THIRD_PARTY_NOTICES.md`.
