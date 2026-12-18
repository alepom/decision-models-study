# Experimental protocol, version 2 (frozen before the v2 runs)

Frozen on 2026-12-16, before any of the v2 evaluations listed here were run (git tag `protocol-frozen-v2`).
Version 1 of the study (protocol `protocol.md`, tag `protocol-frozen-v1`, preprint doi:10.5281/zenodo.23652645) is the baseline:
its data, splits, seeds, metrics and statistics are reused unchanged unless this document says otherwise.
All test sets were already observed in v1; this is declared in the v2 paper.

## Questions added in v2

1. How do newer decision models (Gemini Decision 1 and 2) compare with the v1 decision models and with compact classifiers?
2. Does a larger task-adapted open model close the gap left in v1? In particular, how does the base checkpoint of a decision
   model compare when it is fine-tuned on the task instead of post-trained for decisions in general (Qwen3.5-9B vs Elephant-1)?
3. Is the v1 sensitivity to the training recipe confirmed when both recipes are applied by design rather than post hoc?

## Data

Unchanged from v1: banking77 (1,000), massive_it (996), ottavo (960), ottavo_adv (601) historical test samples and
ottavo_r (312) for the decision models. Few-shot subsets, `full_val` splits and seeds {17, 42, 123} from `data/manifests/`.
Labels N and D as in v1; D for banking77 and massive_it was written from labelled training examples, so zero-label comparisons
use N (family P2N in v1).

## Systems

### Decision APIs (block A)

| System | Requested model id | Notes |
|---|---|---|
| Gemini Decision 1 | `gemini-decision-1` | Gemini Decisions API, `POST /v1beta/decisions` |
| Gemini Decision 2 | `gemini-decision-2` | same API; released 2026-12-15 |
| OpenAI Decisions | `gpt-6-luna` | same requested id as v1; re-run measures endpoint drift |
| Elephant-1 | `decision-models/baseten-elephant-9b-latest` | Baseten "latest" alias; date of the calls recorded |
| Mammoth-1 | `decision-models/baseten-mammoth-27b-latest` | idem |

Same instruction text as v1. Conditions: N and D, canonical option order, zero-shot, on all historical test samples above.
The Gemini API sorts option keys internally before evaluation (documented), so option-order permutations are not informative
for Gemini and are not run; for the other APIs order sensitivity was measured in v1 and is not repeated.
Probabilities: the per-option distribution returned by the API, renormalised over the valid options; `confidence` is stored, not used.

### Task-adapted open models (blocks B and C)

| Block | Model | Adaptation | Budgets | Seeds | Recipes |
|---|---|---|---|---|---|
| B | `Qwen/Qwen3.5-9B` (base of Elephant-1) | LoRA r=16, alpha=32, linear classification head | k=20, full | 17, 42, 123 | see below |
| C | `Qwen/Qwen3.5-27B` | QLoRA NF4, same adapters and head | full | 42 | exploratory recipe |

Recipes, both declared in advance (v1 showed that the recipe matters):
- **protocol recipe** (v1 "corrected"): constant learning rate after 10 warm-up steps; for k=20 learning rate and duration chosen by
  3-fold CV inside the budget on seed 17, frozen for the other seeds; for full, epoch chosen on `full_val` (best of 4).
- **exploratory recipe** (v1 "original"): one-cycle schedule, epochs = clamp(ceil(4000/n), 3, 40), whole training set.

Block B runs the exploratory recipe on all budgets and seeds, and the protocol recipe on all budgets with seed 42 only
(recipe contrast on identical subsets). k=5 is not run for decoders: v1 showed a collapse with both recipes; SetFit remains the
k=5 reference from v1. Block C runs ottavo and banking77 first, then massive_it if the budget allows (see stop rules).

### Out of scope for this freeze

Block D (training a general "decision" model on many public classification tasks and evaluating it zero-shot) will get its own
protocol addendum before it is run, including the list of training datasets; all intent datasets (Banking77, MASSIVE, CLINC,
HWU64, SNIPS and similar) and Ottavo will be excluded from its training data.

## Primary contrasts (paired bootstrap, 2,000 replicates, seed 20261024, Holm within each family)

| ID | Contrast |
|---|---|
| V1 | each v2 decision model minus each v1 decision model result (N and D), per dataset |
| V2 | best decision model with N minus Qwen3.5-9B (each budget, exploratory recipe), per dataset |
| V3 | Elephant-1 (N and D) minus Qwen3.5-9B full (exploratory recipe): same base checkpoint, decision post-training vs task fine-tuning |
| V4 | Mammoth-1 (N and D) minus Qwen3.5-27B full |
| V5 | Qwen3.5-9B exploratory minus protocol recipe, seed 42, per budget and dataset |

A difference whose interval includes zero is reported as not resolved, never as equivalence.

## Budget and stop rules

- Total spend cap 20 USD: API calls 6 USD, GPU rental 14 USD (prepaid credit is the hard limit).
- API spend is tracked per call from reported input tokens and listed prices (Gemini 0.10, OpenAI 0.10, Mammoth-1 0.10,
  Elephant-1 0.035 USD per 1M input tokens); a run stops before exceeding the API cap.
- GPU: one rented pod, stopped automatically at the end of each queue; if the projected GPU cost exceeds the cap, block C on
  massive_it is dropped first, then the protocol-recipe runs of block B on massive_it.
- Any dropped run is reported as not run, with the reason.

## Addendum 1 (2026-12-16, before the GPU queue was launched)

A smoke test on the rented pod (Qwen3.5-9B, ottavo, k=20, one epoch; results discarded) measured about 0.6 s per training step
after kernel compilation. Community Cloud A100s were unavailable, so the pod runs on Secure Cloud at 2.19 USD/h instead of the
planned ~1.4 USD/h. To stay within the 14 USD GPU cap, before any v2 GPU run:
- the protocol recipe is run only on the full training set (seed 42); its k=20 runs and the k=20 cross-validation are dropped,
  so contrast V5 is computed on the full training set only;
- the 9B and 27B models are not evaluated on the full official test sets (banking77_official, massive_it_official), which are
  secondary analyses; ottavo_adv and ottavo_r are still evaluated.
Everything else is unchanged. The smoke-test run is not used in any analysis.

## Addendum 2 (2026-12-16, before any block-D run): a general "decision" model built from the Elephant-1 base

Question: does post-training the base checkpoint for decisions in general (no intent data, no task data) approach Elephant-1,
and how does it compare with the same checkpoint fine-tuned on the task (block B)?

- Training data: `data/decision_train/train.jsonl` (15,839 examples), built by `python -m dmstudy.decision_data` from eight public
  non-intent classification datasets (AG News, DBpedia-14, Yahoo Answers topics, Emotion, GoEmotions single-label, TREC fine,
  Italian tweet sentiment, language identification), at most 2,000 training examples each, seed 20261216; parquet hashes in
  `data/decision_train/manifest.json`. Excluded on purpose: all intent datasets (Banking77, MASSIVE, CLINC150, HWU64, SNIPS,
  ATIS) and Ottavo.
- Model (`dmstudy/general_decision.py`): Qwen3.5-9B + LoRA (r=16, alpha=32, dropout 0.05, all language-model linear layers).
  Instruction, message and the full option list in one input; a marker token after each option; a shared linear head on the
  last-layer state at each marker gives the option score; cross-entropy over the options. Option order shuffled at every example.
- Fixed recipe, no tuning: AdamW, lr 1e-4, weight decay 0.01, batch 8, 50 warm-up steps then cosine decay, one epoch, bf16,
  one training seed (20261216).
- Evaluation: zero-shot, label names only (N), the v1 instruction, on ottavo, ottavo_adv, ottavo_r, banking77, massive_it;
  probabilities averaged over the four option orders of the manifests (permutations 0-3); agreement across orders reported.
- Untrained reference: the same Qwen3.5-9B scored pointwise ("does this category correctly classify the message? yes/no",
  log P(yes) - log P(no), softmax over categories), because the option head does not exist without training.
- Contrasts (family V6, Holm within the family): trained general model minus untrained pointwise reference; Elephant-1 N minus
  trained general model; trained general model minus Qwen3.5-9B fine-tuned on all task data (block B, exploratory recipe).
- Budget: at most 4 USD of GPU (credit already available); a code smoke test with Qwen3.5-0.8B on the pod precedes the run
  and is discarded.
- Known limits declared in advance: single training seed; the model reads left to right, so later options see earlier ones but
  not vice versa (mitigated by shuffling and order averaging); the untrained reference uses a different scoring method.

## Addendum 3 (2026-12-16, before any of the runs below): distillation, cascades, label curve, serving cost

Motivation: version 2 left the practical question only partly answered. These analyses were planned after seeing the version-2
results (all test sets have been observed), so they are confirmatory for the stated families only in the sense that the
procedures, families and operating points are fixed here, before the corresponding runs and analyses.

- **W1, distillation without human labels.** Teacher: Mammoth-1 with label names (N), zero-shot, canonical order, on every
  message of the full training set of banking77, massive_it and ottavo (`python -m dmstudy.decisions --split train`). Students
  trained on the teacher's predicted labels only (gold training labels are not used; messages without a valid teacher answer are
  dropped and counted): Qwen3.5-9B LoRA and Qwen3-0.6B LoRA, exploratory recipe, all teacher-labelled data, seeds 17/42/123 (the
  0.6B student uses the same recipe as its version-1 exploratory runs). Contrasts per dataset: student 9B minus teacher; student
  0.6B minus teacher; student 9B minus Qwen3.5-9B trained on gold labels (block B). Holm within W1.
- **W2, cascades (analysis only, saved predictions).** A local model answers when its top probability is at least t, otherwise the
  message goes to Mammoth-1 (N, version 2). Local models: Qwen3-0.6B trained on all data (version 1, protocol recipe, three seeds),
  Qwen3.5-9B trained with 20 examples per class and on all data (exploratory recipe, three seeds), and the W1 9B student. Operating
  point: t chosen by cross-fitting on halves of the test set (same halves as the version-1 selective analysis) as the smallest t
  whose cascade accuracy on the selection half is at least that of Mammoth-1 alone; reported: share of messages kept local and
  macro-F1 on the evaluation halves. Contrast: cascade minus Mammoth-1 alone, per dataset and local model; Holm within W2. Full
  deferral curves are reported descriptively.
- **W3, label curve.** Qwen3.5-9B LoRA, exploratory recipe, 5 and 50 examples per class (frozen subsets of the manifests), seeds
  17/42/123, on banking77, massive_it and ottavo (+ ottavo_adv, ottavo_r). Contrast: best decision model with N minus 9B, per
  budget and dataset (extends V2; Holm within W3).
- **W4, recipe seeds.** The protocol-recipe runs of Qwen3.5-9B on all data are repeated with seeds 17 and 123 (lr and epoch as for
  seed 42), so V5 can be recomputed on three seeds (reported as V5 with three seeds; the single-seed V5 stays in the paper).
- **W5, serving throughput (descriptive).** Messages per second of the trained Qwen3.5-9B and Qwen3-0.6B classifiers on the rented
  A100 (bf16, batch 64, Banking77 test, after one warm-up pass), converted to USD per million messages at the hourly price paid;
  compared with the API prices and measured token counts. Electricity, idle time and engineering costs are not included.
- **Order of runs and budget.** API: teacher labelling (estimated 2.1 USD). GPU (additional prepaid credit about 13.6 USD): W1
  students, W5, W3, then W4 last; W4 is dropped if the credit would run out. Dropped runs are reported as not run.

## Addendum 4 (2026-12-16, before any CLINC150 run): a third public benchmark with out-of-scope messages

No real customer messages are available. To widen external validity, a third public dataset of human-written requests is added:
CLINC150 (Larson et al., 2019; `clinc/clinc_oos`, configuration "plus", CC BY 3.0), English, 150 intents plus an out-of-scope class.
This test set has not been observed before this addendum.

- Data (`python -m dmstudy.prepare_clinc`): training set = the full "plus" train (15,250 messages, including 250 out-of-scope);
  test = frozen stratified sample of the official test (seed 20261216): 7 messages per intent and 200 out-of-scope (1,250). The
  out-of-scope class is an ordinary 151st option named "out of scope" for every system. Manifest built with the same procedure as
  the other datasets (`data/manifests/clinc150.json`).
- Decision models: Gemini Decision 1 and 2, OpenAI Decisions, Elephant-1, Mammoth-1; label names only (N), canonical order,
  zero-shot. No descriptions are written for CLINC150 (condition D not run). An API that rejects 151 options is reported as
  infeasible.
- Trained: Qwen3.5-9B LoRA, exploratory recipe, 20 examples per class and all data, seeds 17/42/123; Qwen3-0.6B LoRA, exploratory
  recipe, all data, seeds 17/42/123 (compact reference).
- Metrics: macro-F1 over the 151 classes (primary, as elsewhere); out-of-scope recall and precision and in-scope accuracy
  (secondary, descriptive).
- Contrasts (family Z, Holm within Z): best decision model with N minus Qwen3.5-9B (20 per class; all data); Elephant-1 minus
  Qwen3.5-9B all data; Mammoth-1 minus Qwen3.5-9B all data; best decision model minus Qwen3-0.6B all data. The W2 cascade analysis
  of addendum 3 is also applied to CLINC150 (local models: Qwen3-0.6B and Qwen3.5-9B trained here), within family W2.
- Budget: API about 0.5 USD (cap raised to 9 USD for addenda 3 and 4); GPU about 2.6 USD within the additional prepaid credit
  (now about 18.6 USD in all for addenda 3 and 4). Queue order: W1 9B students, CLINC150, W1 0.6B students, W3, W4.

## Addendum 5 (2026-12-16, before any Jev run): Jev

Jev (TypeSafe AI), excluded in version 1 because access required a waiting list, is now available through a public API
(`POST https://api.typesafe.ai/v1/systemone`, the same System One interface as the Baseten models). Model pinned to `jev-1.13.0`
(the version `jev-latest` resolved to on 2026-12-16), listed price 0.042 USD per million input tokens.

- Runs: zero-shot, canonical order, same instruction and option texts as the other decision models; conditions N and D on banking77,
  massive_it, ottavo, ottavo_adv and ottavo_r, and N on clinc150.
- Contrasts (family J, Holm within J): Jev minus each other decision model (version-2 runs), per dataset and condition; Jev with
  N minus Qwen3.5-9B trained on all data (exploratory recipe), per dataset. Jev is also included as a candidate in the "best decision
  model with N" of families V2/W3/Z: because this changes which system is "best" only if Jev is the best, the V2/W3/Z results are
  reported both with and without Jev among the candidates.
- Budget: about 0.6 USD; API cap raised to 10 USD.

## Addendum 6 (2026-12-16, before the runs below): three seeds for the remaining single-seed comparisons

After additional prepaid credit was added, two sets of runs are added so that no primary comparison rests on one training seed:
- W4 is restored (it had been dropped under the stop rule of addendum 3 before any of its runs started): protocol-recipe runs of
  Qwen3.5-9B on all data with seeds 17 and 123. V5 is then reported with three seeds (the single-seed V5 remains in the record).
- Qwen3.5-27B QLoRA, exploratory recipe, all data, seeds 17 and 123 (training seed = seed), on banking77, ottavo (+ ottavo_adv,
  ottavo_r) and massive_it. V4 is then recomputed with the mean over three seeds (reported as V4 with three seeds; the single-seed
  V4 remains in the record).
Queue order: after the W1 students. No other change.

## Addendum 7 (2026-12-16, before any CFPB evaluation): real customer complaints

To test the systems on real messages with real (consumer-chosen) categories, a fourth benchmark is built from the Consumer Complaint
Database of the U.S. Consumer Financial Protection Bureau (`python -m dmstudy.prepare_cfpb`). Since 2026 the official bulk file no
longer contains the complaint narratives; the texts come from a public CC0 snapshot of the database with narratives (February 2024,
Hugging Face `BEE-spoke-data/consumer-finance-complaints`, configuration `has-text`), and every complaint used is checked against
the official file downloaded on 2026-12-16 (same Complaint ID, date received, product and issue; mismatches are discarded).

- Task: complaints about three products close to retail-banking customer service (checking or savings account, credit card, money
  transfer or digital wallet); class = product + issue as chosen by the consumer; classes with at least 60 training and 20 test
  complaints. Labels are consumer-chosen and therefore noisy; this is a property of the benchmark, not corrected.
- Temporal split: training = complaints received 2023-07-01 to 2023-10-31 (at most 300 per class); test = complaints received from
  2023-11-01 (stratified, at most 40 per class); seed 20261216. Text: the first 1,000 characters of the narrative (cut at a word
  boundary), identical for every system; the CFPB masking ("XXXX") is kept.
- Systems: all six decision models with label names (N), zero-shot, canonical order (no descriptions); Qwen3.5-9B LoRA (20 per
  class and all data) and Qwen3-0.6B LoRA (all data), exploratory recipe, seeds 17/42/123; distillation as in W1 (Mammoth-1 N labels
  the training set; 9B and 0.6B students, three seeds); cascades as in W2.
- Contrasts (family R, Holm within R): best decision model with N minus Qwen3.5-9B (20 per class; all data); Mammoth-1 minus
  Qwen3.5-9B all data; best decision model minus Qwen3-0.6B all data; 9B student minus Mammoth-1; 9B student minus 9B trained on
  the consumers' labels. Cascades are added to family W2.
- Contamination: the narratives are public since 2015-2024 and may be in the pre-training data of every model; the temporal split
  does not remove this. Declared as a limitation.

## Addendum 8 (2026-12-17, before any run below): a second teacher on CFPB (exploratory)

An internal review asked whether the quality of a distilled student follows the quality of its teacher; W1 and R use one teacher
only (Mammoth-1). One second teacher is added on CFPB, the task where the first teacher was weak.
- Teacher: Gemini Decision 1 with label names (N), zero-shot, canonical order, on the CFPB training set (`--split train`); failed
  or invalid answers are dropped from training as in W1. Its agreement with the consumer-chosen training labels is reported.
- Student: Qwen3.5-9B LoRA, exploratory recipe, all training data, seeds 17/42/123 (training seed = seed), trained only on the
  teacher's labels (same procedure as W1; teacher file `data/teacher/cfpb-gemini1.jsonl`). No 0.6B student.
- Family T (Holm within T): Gemini-1 student minus Mammoth-1 student; Gemini-1 student minus Gemini Decision 1 (its teacher);
  Gemini-1 student minus Qwen3.5-9B trained on the consumers' labels.
- Status: exploratory. Gemini Decision 1 was chosen after seeing that it had the highest CFPB test score among the decision models,
  so the choice of teacher is informed by test results. Two teachers on one task cannot establish a threshold of teacher quality.
No other change.
