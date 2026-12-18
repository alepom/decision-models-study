# Changelog

## v2.0.0 — 2026-12 (release date set at publication)
- Paper version 2, new title: "Do You Still Need a Decision Model? When Local Open-Weight Models Can Take Over". Version-1 results
  are unchanged.
- Protocol `protocol_v2.md` with eight addenda, each committed before the runs it governs.
- Decision APIs: Gemini Decisions (`gemini1`, `gemini2`) and Jev (`jev`) in `dmstudy/decisions.py`, with per-provider API budget and
  `--split train` for teacher labelling.
- Datasets: CLINC150 (`dmstudy/prepare_clinc.py`) and CFPB complaints (`dmstudy/prepare_cfpb.py`).
- Qwen3.5-9B and Qwen3.5-27B classifiers (`dmstudy/train_hf.py`), distillation (`--teacher-file`, `scripts/export_teacher.py`),
  throughput measurement (`--throughput`), GPU plans in `dmstudy/queue.py`, GPU-instance runner (`scripts/v2_runpod.py`,
  `scripts/v2_pod.sh`).
- Block D: training-set builder (`dmstudy/decision_data.py`) and option-marker decision model (`dmstudy/general_decision.py`).
- Analysis: `dmstudy/analysis_v2.py` (families V1–V6, W1–W3, Z, J, R, T; cascades), `scripts/review_posthoc.py`,
  `scripts/cfpb_truncation_posthoc.py`, `scripts/clinc_inscope_posthoc.py`, `scripts/paper_v2.py`; results in `results_v2/` and
  `reports_v2/`.

## v1.0.0 — 2026-10 (release date set at publication)
- First public release: code, protocol, manifests, synthetic data, per-example predictions, paper sources.
