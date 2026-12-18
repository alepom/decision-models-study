"""Analisi della v2 (protocol_v2.md): risultati v1 (results/) e v2 (results_v2/) insieme, confronti V1-V6.

Stessa statistica della v1: differenze di macro-F1 appaiate sugli stessi messaggi, IC 95% bootstrap (2.000 repliche,
seed 20261024, pesi multinomiali), media sui seed per i sistemi supervisionati, Holm dentro ogni famiglia.

  python -m dmstudy.analysis_v2      # -> reports_v2/contrasts_v2.csv, reports_v2/main_table_v2.csv
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import analysis as A
from .common import ROOT, read_jsonl

V1, V2 = ROOT / "results", ROOT / "results_v2"
OUT = ROOT / "reports_v2"
TASKS = ["banking77", "massive_it", "ottavo", "ottavo_adv"]
TABLE_TASKS = TASKS + ["clinc150", "cfpb"]  # addenda 4 e 7
DMS_V1, DMS_V2 = ["openai", "elephant", "mammoth"], ["gemini1", "gemini2", "openai", "elephant", "mammoth"]
DMS_ALL = DMS_V2 + ["jev"]  # addendum 5


def _distill_tag(teacher):
    """'' senza maestro; '-distill' per Mammoth-1 (file <task>.jsonl); '-distill-<maestro>' per <task>-<maestro>.jsonl (addendum 8)."""
    if not teacher:
        return ""
    stem = Path(teacher["file"]).stem
    return "-distill" + (f"-{stem.split('-', 1)[1]}" if "-" in stem else "")


def load(root, version):
    runs = []
    for p in sorted((root / "metrics").glob("*.json")):
        d = json.load(open(p))
        if "run_id" not in d or not (root / "predictions" / f"{d['run_id']}.jsonl").exists():
            continue
        c, kind = d["config"], d["config"].get("kind")
        if kind == "decision_api":
            if c["perm"] != 0 or c["shots"] != "0" or c["subset"] != "full" or c["repeat"] != 0 or c.get("split", "test") != "test":
                continue
            key = dict(family="decision", system=c["provider"], labels=c["labels"])
        elif kind == "supervised":
            key = dict(family="supervised", system=c["model"], budget=str(c["budget"]), seed=c["seed"],
                       recipe=c.get("recipe", "corrected") + _distill_tag(c.get("teacher")))
        elif kind == "zeroshot_lm":
            if c["perm"] != 0 or c["subset"] != "full":
                continue
            key = dict(family="generalist", system=c["model"], labels=c["labels"])
        elif kind in ("general_decision", "pointwise_zero_shot"):
            key = dict(family=kind, system=c["system"], labels="N")
        else:
            continue
        rid = d["run_id"]
        A._pred_cache[rid] = {r["example_id"]: r for r in read_jsonl(root / "predictions" / f"{rid}.jsonl")}
        runs.append(dict(run_id=rid, task=c["task"], version=version, f1=d["metrics"]["macro_f1"], **key))
    return runs


def latest(runs, **kw):
    """Run che corrispondono ai filtri; fra ripetizioni della stessa configurazione (stesso seed) vale la più recente."""
    sel = [r for r in runs if all(r.get(k) == v for k, v in kw.items())]
    by = {}
    for r in sorted(sel, key=lambda r: r["run_id"]):
        by[(r["task"], r["system"], r.get("labels"), r.get("budget"), r.get("seed"), r.get("recipe"), r["version"])] = r
    return list(by.values())


def _enc1(task, rid):
    ids = sorted(A.preds(rid))
    g, P, k = A.encode(task, ids, [rid])
    return g, P[0], k


def cascade(task, local_rid, dm_rid):
    """W2: soglia sulla probabilità massima del modello locale scelta in cross-fitting sulle stesse metà della v1 (crossfit_accept):
    la più bassa con accuratezza della cascata >= accuratezza di Mammoth-1 sulla metà di selezione; applicata all'altra metà.
    Registra le predizioni della cascata come run sintetico; ritorna (run_id, quota di messaggi tenuti in locale)."""
    L, M = A.preds(local_rid), A.preds(dm_rid)
    ids = sorted(set(L) & set(M))
    conf = np.array([max(L[i]["probs"]) for i in ids])
    lp = np.array([L[i]["predicted_label"] for i in ids], dtype=object)
    mp = np.array([M[i]["predicted_label"] for i in ids], dtype=object)
    gold = np.array([L[i]["gold_label"] for i in ids], dtype=object)
    rng = np.random.default_rng(A.BOOT_SEED)
    half = rng.permutation(len(ids)) < len(ids) // 2
    local = np.zeros(len(ids), bool)
    for sel, ev in ((half, ~half), (~half, half)):
        target = (mp[sel] == gold[sel]).mean()
        best = 1.01
        for t in np.unique(conf[sel]):  # crescente: la prima che soddisfa è la più bassa
            use = conf[sel] >= t
            acc = np.where(use, lp[sel] == gold[sel], mp[sel] == gold[sel]).mean()
            if acc >= target:
                best = t
                break
        local[ev] = conf[ev] >= best
    pred = np.where(local, lp, mp)
    rid = f"cascade::{local_rid}::{dm_rid}"
    A._pred_cache[rid] = {i: {"example_id": i, "gold_label": g, "predicted_label": p} for i, g, p in zip(ids, gold, pred)}
    return rid, float(local.mean())


def main():
    OUT.mkdir(exist_ok=True)
    runs = load(V1, "v1") + load(V2, "v2")
    rows = []

    def add(fam, task, a_desc, b_desc, ra, rb):
        if not ra or not rb:
            rows.append(dict(id=fam, task=task, a=a_desc, b=b_desc, status="missing"))
            return
        ids = sorted(set(A.preds(ra[0]["run_id"])) & set(A.preds(rb[0]["run_id"])))
        d, lo, hi, p = A.paired_bootstrap(task, ids, [r["run_id"] for r in ra], [r["run_id"] for r in rb])
        rows.append(dict(id=fam, task=task, a=a_desc, b=b_desc, n=len(ids), a_runs=len(ra), b_runs=len(rb),
                         a_f1=round(np.mean([r["f1"] for r in ra]), 4), b_f1=round(np.mean([r["f1"] for r in rb]), 4),
                         diff=round(d, 5), ci_lo=round(lo, 5), ci_hi=round(hi, 5), p_boot=round(p, 4), status="ok"))

    dm = lambda task, s, lab, v: latest(runs, task=task, family="decision", system=s, labels=lab, version=v)
    nine = lambda task, b, rec, seed=None: [r for r in latest(runs, task=task, family="supervised", system="qwen3.5-9b",
                                                               budget=b, recipe=rec, version="v2")
                                            if seed is None or r["seed"] == seed]
    for task in TASKS:
        # V1: nuovi decision model contro quelli della v1, e deriva degli endpoint già testati (stessa richiesta, v2 - v1)
        for lab in ("N", "D"):
            for g in ("gemini1", "gemini2"):
                for s in DMS_V1:
                    add("V1", task, f"{g} {lab} (v2)", f"{s} {lab} (v1)", dm(task, g, lab, "v2"), dm(task, s, lab, "v1"))
            for s in DMS_V1:
                add("V1", task, f"{s} {lab} (v2, re-run)", f"{s} {lab} (v1)", dm(task, s, lab, "v2"), dm(task, s, lab, "v1"))
        # V2: miglior decision model con N (v2) contro Qwen3.5-9B adattato (ricetta esplorativa)
        cands = {s: dm(task, s, "N", "v2") for s in DMS_V2}
        cands = {s: r for s, r in cands.items() if r}
        if cands:
            best = max(cands, key=lambda s: cands[s][0]["f1"])
            for b in ("20", "full"):
                add("V2", task, f"{best} N (best DM, v2)", f"qwen3.5-9b k={b} expl.", cands[best], nine(task, b, "original"))
        # V3: Elephant-1 contro la stessa base adattata al compito
        for lab in ("N", "D"):
            add("V3", task, f"elephant {lab}", "qwen3.5-9b full expl.", dm(task, "elephant", lab, "v2"), nine(task, "full", "original"))
        # V4: Mammoth-1 contro Qwen3.5-27B adattato
        big = latest(runs, task=task, family="supervised", system="qwen3.5-27b", budget="full", version="v2")
        for lab in ("N", "D"):
            add("V4", task, f"mammoth {lab}", "qwen3.5-27b full expl.", dm(task, "mammoth", lab, "v2"), big)
            add("V4-seed42", task, f"mammoth {lab}", "qwen3.5-27b full expl. seed42", dm(task, "mammoth", lab, "v2"),
                [r for r in big if r["seed"] == 42])
        # V5: ricetta esplorativa contro ricetta del protocollo, seed 42, tutti i dati
        add("V5", task, "qwen3.5-9b full expl. seed42", "qwen3.5-9b full prot. seed42",
            nine(task, "full", "original", 42), nine(task, "full", "corrected", 42))
        # V6: il "decision model fatto in casa" (blocco D)
        gd = latest(runs, task=task, family="general_decision", system="qwen3.5-9b-gd", version="v2")
        pw = latest(runs, task=task, family="pointwise_zero_shot", system="qwen3.5-9b-pointwise", version="v2")
        add("V6", task, "qwen3.5-9b general (D-train)", "qwen3.5-9b untrained pointwise", gd, pw)
        add("V6", task, "elephant N", "qwen3.5-9b general (D-train)", dm(task, "elephant", "N", "v2"), gd)
        add("V6", task, "qwen3.5-9b general (D-train)", "qwen3.5-9b full expl.", gd, nine(task, "full", "original"))
        # X1 (post hoc, non dichiarato): stesso confronto contro la base usata zero-shot con le lettere delle opzioni (v1),
        # il miglior uso zero-shot della base disponibile; esiste solo per Ottavo (<= 26 opzioni) con N
        zs = latest(runs, task=task, family="generalist", system="qwen3.5-9b", labels="N", version="v1")
        if zs:
            add("X1", task, "qwen3.5-9b general (D-train)", "qwen3.5-9b zero-shot letters N (v1)", gd, zs)

    # ---------------- addendum 3 e 4
    sup = lambda task, model, b, rec, seed=None: [r for r in latest(runs, task=task, family="supervised", system=model, budget=b,
                                                                    recipe=rec, version="v2") if seed is None or r["seed"] == seed]
    mam = lambda task: dm(task, "mammoth", "N", "v2")
    for task in TASKS:
        # W1: distillazione senza etichette umane (maestro Mammoth-1 N)
        add("W1", task, "9B student (Mammoth labels)", "mammoth N (teacher)", sup(task, "qwen3.5-9b", "full", "original-distill"), mam(task))
        add("W1", task, "0.6B student (Mammoth labels)", "mammoth N (teacher)", sup(task, "qwen0.6b", "full", "original-distill"), mam(task))
        add("W1", task, "9B student (Mammoth labels)", "9B gold labels, full expl.", sup(task, "qwen3.5-9b", "full", "original-distill"),
            sup(task, "qwen3.5-9b", "full", "original"))
        # W3: curva delle etichette
        cands = {s_: dm(task, s_, "N", "v2") for s_ in DMS_V2}
        cands = {k: v for k, v in cands.items() if v}
        if cands:
            best = max(cands, key=lambda k: cands[k][0]["f1"])
            for b in ("5", "50"):
                add("W3", task, f"{best} N (best DM, v2)", f"qwen3.5-9b k={b} expl.", cands[best], sup(task, "qwen3.5-9b", b, "original"))
        # V5 con tre seed (W4)
        add("V5-3seeds", task, "qwen3.5-9b full expl. (3 seeds)", "qwen3.5-9b full prot. (3 seeds)",
            sup(task, "qwen3.5-9b", "full", "original"), sup(task, "qwen3.5-9b", "full", "corrected"))
    # Z: CLINC150
    t = "clinc150"
    cands = {s_: dm(t, s_, "N", "v2") for s_ in DMS_V2}
    cands = {k: v for k, v in cands.items() if v}
    if cands:
        best = max(cands, key=lambda k: cands[k][0]["f1"])
        for b in ("20", "full"):
            add("Z", t, f"{best} N (best DM, v2)", f"qwen3.5-9b k={b} expl.", cands[best], sup(t, "qwen3.5-9b", b, "original"))
        add("Z", t, "elephant N", "qwen3.5-9b full expl.", dm(t, "elephant", "N", "v2"), sup(t, "qwen3.5-9b", "full", "original"))
        add("Z", t, "mammoth N", "qwen3.5-9b full expl.", dm(t, "mammoth", "N", "v2"), sup(t, "qwen3.5-9b", "full", "original"))
        add("Z", t, f"{best} N (best DM, v2)", "qwen0.6b full expl.", cands[best], sup(t, "qwen0.6b", "full", "original"))
    # R (addendum 7): reclami reali CFPB
    t = "cfpb"
    cands = {s_: dm(t, s_, "N", "v2") for s_ in DMS_ALL}
    cands = {k: v for k, v in cands.items() if v}
    if cands:
        best = max(cands, key=lambda k: cands[k][0]["f1"])
        for b in ("20", "full"):
            add("R", t, f"{best} N (best DM)", f"qwen3.5-9b k={b} expl.", cands[best], sup(t, "qwen3.5-9b", b, "original"))
        add("R", t, "mammoth N", "qwen3.5-9b full expl.", dm(t, "mammoth", "N", "v2"), sup(t, "qwen3.5-9b", "full", "original"))
        add("R", t, f"{best} N (best DM)", "qwen0.6b full expl.", cands[best], sup(t, "qwen0.6b", "full", "original"))
        add("R", t, "9B student (Mammoth labels)", "mammoth N (teacher)", sup(t, "qwen3.5-9b", "full", "original-distill"), mam(t))
        add("R", t, "9B student (Mammoth labels)", "9B consumer labels, full expl.", sup(t, "qwen3.5-9b", "full", "original-distill"),
            sup(t, "qwen3.5-9b", "full", "original"))
        # T (addendum 8, esplorativo): secondo maestro, Gemini Decision 1
        g1s = sup(t, "qwen3.5-9b", "full", "original-distill-gemini1")
        if g1s:
            add("T", t, "9B student (Gemini 1 labels)", "9B student (Mammoth labels)", g1s, sup(t, "qwen3.5-9b", "full", "original-distill"))
            add("T", t, "9B student (Gemini 1 labels)", "gemini1 N (teacher)", g1s, dm(t, "gemini1", "N", "v2"))
            add("T", t, "9B student (Gemini 1 labels)", "9B consumer labels, full expl.", g1s, sup(t, "qwen3.5-9b", "full", "original"))

    # W2: cascate (modello locale sicuro -> risponde; altrimenti Mammoth-1)
    casc_rows = []
    locals_ = lambda task: [("0.6B full (v1, protocol)", latest(runs, task=task, family="supervised", system="qwen0.6b", budget="full",
                                                                 recipe="corrected", version="v1")),
                            ("0.6B full (expl.)", sup(task, "qwen0.6b", "full", "original") if task in ("clinc150", "cfpb") else []),
                            ("9B k=20 expl.", sup(task, "qwen3.5-9b", "20", "original")),
                            ("9B full expl.", sup(task, "qwen3.5-9b", "full", "original")),
                            ("9B student", sup(task, "qwen3.5-9b", "full", "original-distill"))]
    for task in TASKS + ["clinc150", "cfpb"]:
        teacher = mam(task)
        if not teacher:
            continue
        for name, loc in locals_(task):
            if not loc:
                continue
            ids_c, kept = [], []
            for r in loc:
                rid, share = cascade(task, r["run_id"], teacher[0]["run_id"])
                ids_c.append(rid); kept.append(share)
            cr = [dict(run_id=x, f1=float(A.macro_f1_idx(*_enc1(task, x)))) for x in ids_c]
            add("W2", task, f"cascade {name} + mammoth N", "mammoth N alone", cr, teacher)
            rows[-1]["kept_local"] = round(float(np.mean(kept)), 4)

    # J (addendum 5): Jev contro ogni altro decision model e contro il 9B addestrato; "miglior DM" anche con Jev fra i candidati
    for task in TASKS + ["clinc150", "cfpb"]:
        jv = {lab: dm(task, "jev", lab, "v2") for lab in ("N", "D")}
        for lab in ("N", "D"):
            for o in DMS_V2:
                add("J", task, f"jev {lab}", f"{o} {lab}", jv[lab], dm(task, o, lab, "v2"))
        add("J", task, "jev N", "qwen3.5-9b full expl.", jv["N"], sup(task, "qwen3.5-9b", "full", "original"))
        c_all = {k: dm(task, k, "N", "v2") for k in DMS_ALL}
        c_all = {k: v for k, v in c_all.items() if v}
        if "jev" in c_all and max(c_all, key=lambda k: c_all[k][0]["f1"]) == "jev":
            fam_ = "Z-withJev" if task == "clinc150" else "V2W3-withJev"
            for b_ in ("5", "20", "50", "full"):
                add(fam_, task, "jev N (best DM incl. Jev)", f"qwen3.5-9b k={b_} expl.", c_all["jev"], sup(task, "qwen3.5-9b", b_, "original"))

    fam = defaultdict(list)
    for i, r in enumerate(rows):
        if r["status"] == "ok":
            fam[r["id"]].append(i)
    for f, idx in fam.items():
        for i, a in zip(idx, A.holm(np.array([rows[i]["p_boot"] for i in idx]))):
            rows[i]["p_holm"] = round(float(a), 4)
    keys = ["id", "task", "a", "b", "n", "a_runs", "b_runs", "a_f1", "b_f1", "diff", "ci_lo", "ci_hi", "p_boot", "p_holm", "status",
            "kept_local"]
    with open(OUT / "contrasts_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    # tabella principale: media di macro-F1 per sistema e dataset (v1 e v2)
    table = defaultdict(dict)
    groups = defaultdict(list)
    for r in runs:
        if r["task"] not in TABLE_TASKS:
            continue
        name = (r["version"], r["family"], r["system"], r.get("labels"), r.get("budget"), r.get("recipe"))
        groups[(name, r["task"])].append(r)
    for (name, task), rs in groups.items():
        last = latest(rs)
        table[name][task] = (round(float(np.mean([r["f1"] for r in last])), 4), len(last))
    with open(OUT / "main_table_v2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "family", "system", "labels", "budget", "recipe"] + [f"{t}_f1" for t in TABLE_TASKS]
                   + [f"{t}_runs" for t in TABLE_TASKS])
        for name in sorted(table, key=lambda x: tuple(str(v) for v in x)):
            w.writerow(list(name) + [table[name].get(t, ("", ""))[0] for t in TABLE_TASKS]
                       + [table[name].get(t, ("", ""))[1] for t in TABLE_TASKS])
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"{len(runs)} run caricati, {ok} confronti calcolati ({len(rows) - ok} mancanti) -> {OUT}")


def robust():
    """Ottavo-R per fenomeno (stessa analisi della v1, dmstudy.robustness) per i sistemi della v2."""
    from .robustness import analyse
    runs = load(V2, "v2")
    sel = [("Gemini Decision 1", "zero-shot, D", latest(runs, task="ottavo_r", family="decision", system="gemini1", labels="D")),
           ("Gemini Decision 2", "zero-shot, D", latest(runs, task="ottavo_r", family="decision", system="gemini2", labels="D")),
           ("Mammoth-1", "zero-shot, D (v2 re-run)", latest(runs, task="ottavo_r", family="decision", system="mammoth", labels="D")),
           ("Elephant-1", "zero-shot, D (v2 re-run)", latest(runs, task="ottavo_r", family="decision", system="elephant", labels="D")),
           ("OpenAI Decisions", "zero-shot, D (v2 re-run)", latest(runs, task="ottavo_r", family="decision", system="openai", labels="D")),
           ("Jev", "zero-shot, D", latest(runs, task="ottavo_r", family="decision", system="jev", labels="D")),
           ("Qwen3.5-9B general decision", "zero-shot, N", latest(runs, task="ottavo_r", family="general_decision")),
           ("Qwen3.5-9B pointwise", "zero-shot, N", latest(runs, task="ottavo_r", family="pointwise_zero_shot")),
           ("Qwen3.5-9B LoRA", "trained on Ottavo, k=20, expl.", latest(runs, task="ottavo_r", family="supervised", system="qwen3.5-9b", budget="20", recipe="original")),
           ("Qwen3.5-9B LoRA", "trained on Ottavo, full, expl.", latest(runs, task="ottavo_r", family="supervised", system="qwen3.5-9b", budget="full", recipe="original")),
           ("Qwen3.5-9B LoRA", "trained on Ottavo, full, prot.", latest(runs, task="ottavo_r", family="supervised", system="qwen3.5-9b", budget="full", recipe="corrected")),
           ("Qwen3.5-27B QLoRA", "trained on Ottavo, full, expl.", latest(runs, task="ottavo_r", family="supervised", system="qwen3.5-27b", budget="full"))]
    rows = []
    for name, setting, rs in sel:
        if rs:
            out = analyse([r["run_id"] for r in rs])
            rows.append(dict(system=name, setting=setting, runs=len(rs), macro_f1=round(float(np.mean([r["f1"] for r in rs])), 4),
                             **{k: round(v, 4) for k, v in out.items()}))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    keys = keys[:4] + sorted(keys[4:])
    with open(OUT / "robustness_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} righe -> {OUT / 'robustness_v2.csv'}")


if __name__ == "__main__":
    import sys
    robust() if sys.argv[1:] == ["robust"] else main()
