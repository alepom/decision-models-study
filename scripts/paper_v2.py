"""Tabelle e figura della sezione v2 del paper, generate da reports_v2/*.csv e dalle predizioni salvate.

  python scripts/paper_v2.py   -> paper/generated/v2_table_*.tex, paper/figures/v2_overview.pdf
Richiede che `python -m dmstudy.analysis_v2` e `python -m dmstudy.analysis_v2 robust` siano già stati eseguiti.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dmstudy import analysis as A  # noqa: E402
from dmstudy import analysis_v2 as V  # noqa: E402

GEN, FIG, REP = ROOT / "paper" / "generated", ROOT / "paper" / "figures", ROOT / "reports_v2"
TASKS = ["banking77", "massive_it", "ottavo", "ottavo_adv"]
ALL6 = TASKS + ["clinc150", "cfpb"]
TNAME = {"banking77": "Banking77", "massive_it": "MASSIVE-it", "ottavo": "Ottavo", "ottavo_adv": "Ottavo stress",
         "clinc150": "CLINC150", "cfpb": "CFPB"}
DM = {"gemini1": "Gemini Decision 1", "gemini2": "Gemini Decision 2", "openai": "OpenAI Decisions",
      "elephant": "Elephant-1", "mammoth": "Mammoth-1", "jev": "Jev"}


def f3(x):
    return "--" if x in ("", None) else f"{float(x):.3f}"


def main_table():
    rows = {tuple(r[k] for k in ("version", "family", "system", "labels", "budget", "recipe")): r
            for r in csv.DictReader(open(REP / "main_table_v2.csv"))}
    out = ["\\begin{tabular}{ll" + "r" * len(ALL6) + "}", "\\toprule",
           "System & Labels used & " + " & ".join(TNAME[t] for t in ALL6) + " \\\\", "\\midrule"]

    def line(name, used, key):
        r = rows.get(key)
        if r:
            out.append(f"{name} & {used} & " + " & ".join(f3(r.get(f'{t}_f1')) for t in ALL6) + " \\\\")

    for s_ in ["gemini1", "gemini2", "jev", "openai", "elephant", "mammoth"]:
        note = " (re-run)" if s_ in ("openai", "elephant", "mammoth") else ""
        for lab in ["N", "D"]:
            line(f"{DM[s_]}{note} ({lab})", "0" if lab == "N" else "0$^\\dagger$", ("v2", "decision", s_, lab, "", ""))
    out.append("\\midrule")
    line("Qwen3.5-9B, post-trained for decisions (N)", "0", ("v2", "general_decision", "qwen3.5-9b-gd", "N", "", ""))
    line("Qwen3.5-9B, untrained, pointwise (N)", "0", ("v2", "pointwise_zero_shot", "qwen3.5-9b-pointwise", "N", "", ""))
    out.append("\\midrule")
    line("Qwen3.5-9B student of Mammoth-1", "0$^\\ddagger$", ("v2", "supervised", "qwen3.5-9b", "", "full", "original-distill"))
    line("Qwen3-0.6B student of Mammoth-1", "0$^\\ddagger$", ("v2", "supervised", "qwen0.6b", "", "full", "original-distill"))
    out.append("\\midrule")
    for b_, used in (("5", "5/class"), ("20", "20/class"), ("50", "50/class"), ("full", "full")):
        line("Qwen3.5-9B LoRA, exploratory recipe", used, ("v2", "supervised", "qwen3.5-9b", "", b_, "original"))
    line("Qwen3.5-9B LoRA, protocol recipe", "full", ("v2", "supervised", "qwen3.5-9b", "", "full", "corrected"))
    line("Qwen3.5-27B QLoRA, exploratory recipe", "full", ("v2", "supervised", "qwen3.5-27b", "", "full", "original"))
    line("Qwen3-0.6B LoRA, exploratory recipe", "full", ("v2", "supervised", "qwen0.6b", "", "full", "original"))
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "v2_table_main.tex").write_text("\n".join(out) + "\n")


def contrasts_table():
    """Due tabelle: compatta nel testo (differenza e famiglia) e completa in appendice (intervallo e p corretto con Holm)."""
    rows = [r for r in csv.DictReader(open(REP / "contrasts_v2.csv")) if r["status"] == "ok"]

    def find(fams, task, a, b):
        r = [x for x in rows if x["id"] in fams and x["task"] == task and x["a"].startswith(a) and x["b"].startswith(b)]
        return r[0] if r else None

    def short(r):
        if not r:
            return "--"
        star = "$^{*}$" if float(r["p_holm"]) < 0.05 else ""
        return f"{100 * float(r['diff']):+.1f}{star}"

    def full(r):
        if not r:
            return "--"
        ph = float(r["p_holm"])
        pt = "$\\diamond$" if ph < 0.001 else f"{ph:.3f}"
        return f"{100 * float(r['diff']):+.1f} [{100 * float(r['ci_lo']):+.1f}, {100 * float(r['ci_hi']):+.1f}] {pt}"

    B = ("V2", "W3", "Z", "R")
    spec = [
        ("Best DM (N) $-$ 9B, 5/class", B, "", "qwen3.5-9b k=5"),
        ("Best DM (N) $-$ 9B, 20/class", B, "", "qwen3.5-9b k=20"),
        ("Best DM (N) $-$ 9B, 50/class", B, "", "qwen3.5-9b k=50"),
        ("Best DM (N) $-$ 9B, all data", B, "", "qwen3.5-9b k=full"),
        ("Best DM (N) $-$ 0.6B, all data", ("Z", "R"), "", "qwen0.6b full"),
        None,
        ("Elephant-1 (N) $-$ 9B, all data", ("V3", "Z"), "elephant N", "qwen3.5-9b full"),
        ("Elephant-1 (D) $-$ 9B, all data", ("V3",), "elephant D", "qwen3.5-9b full"),
        ("Mammoth-1 (N) $-$ 27B, all data", ("V4",), "mammoth N", "qwen3.5-27b full expl."),
        ("Mammoth-1 (D) $-$ 27B, all data", ("V4",), "mammoth D", "qwen3.5-27b full expl."),
        None,
        ("9B, all data: exploratory $-$ protocol recipe", ("V5-3seeds",), "qwen3.5-9b full expl. (3", "qwen3.5-9b full prot. (3"),
        None,
        ("9B student $-$ Mammoth-1 (teacher)", ("W1", "R"), "9B student", "mammoth N (teacher)"),
        ("9B student $-$ 9B on reference labels", ("W1", "R"), "9B student (Mammoth", "9B "),
        ("0.6B student $-$ Mammoth-1 (teacher)", ("W1",), "0.6B student", "mammoth N (teacher)"),
        ("9B student of Gemini~1 $-$ student of Mammoth-1$^{\\dagger}$", ("T",), "9B student (Gemini", "9B student (Mammoth"),
        ("9B student of Gemini~1 $-$ Gemini~1 (teacher)$^{\\dagger}$", ("T",), "9B student (Gemini", "gemini1 N"),
        ("9B student of Gemini~1 $-$ 9B on reference labels$^{\\dagger}$", ("T",), "9B student (Gemini", "9B consumer"),
        None,
        ("Cascade 9B 20/class + Mammoth-1 $-$ Mammoth-1", ("W2",), "cascade 9B k=20", "mammoth N alone"),
        ("Cascade 0.6B all data + Mammoth-1 $-$ Mammoth-1", ("W2",), "cascade 0.6B full", "mammoth N alone"),
        None,
        ("9B for decisions $-$ 9B untrained (pointwise)", ("V6",), "qwen3.5-9b general", "qwen3.5-9b untrained"),
        ("Elephant-1 (N) $-$ 9B for decisions", ("V6",), "elephant N", "qwen3.5-9b general"),
        ("9B for decisions $-$ 9B untrained, letters$^{\\S}$", ("X1",), "qwen3.5-9b general", "qwen3.5-9b zero-shot letters"),
    ]
    for fn, fmt, cols, tasks in (("v2_table_contrasts.tex", short, "c", ALL6), ("v2_table_contrasts_full_a.tex", full, "l", ALL6[:3]),
                                 ("v2_table_contrasts_full_b.tex", full, "l", ALL6[3:])):
        out = ["\\begin{tabular}{ll" + cols * len(tasks) + "}", "\\toprule",
               "Contrast (A $-$ B) & Family & " + " & ".join(TNAME[t] for t in tasks) + " \\\\", "\\midrule"]
        for row in spec:
            if row is None:
                out.append("\\addlinespace"); continue
            name, fams, a, b = row
            found = [find(fams, t, a, b) for t in tasks]
            fam = "/".join(dict.fromkeys(r["id"] for r in found if r)) or "--"
            out.append(f"{name} & {fam} & " + " & ".join(fmt(r) for r in found) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}"]
        (GEN / fn).write_text("\n".join(out) + "\n")


def hybrid_table():
    """Distillazione e cascate: macro-F1 e quota di messaggi tenuti in locale."""
    con = [r for r in csv.DictReader(open(REP / "contrasts_v2.csv")) if r["status"] == "ok"]
    mt = {tuple(r[k] for k in ("version", "family", "system", "labels", "budget", "recipe")): r
          for r in csv.DictReader(open(REP / "main_table_v2.csv"))}
    f = lambda key, t: f3(mt.get(key, {}).get(f"{t}_f1"))

    def casc(t, name):
        r = [x for x in con if x["id"] == "W2" and x["task"] == t and x["a"].startswith(f"cascade {name}")]
        return f"{float(r[0]['a_f1']):.3f} ({(lambda k: f'{k:.1f}' if 99.5 <= k < 100 else f'{k:.0f}')(100 * float(r[0]['kept_local']))}\\%)" if r else "--"
    out = ["\\begin{tabular}{l" + "r" * len(ALL6) + "}", "\\toprule", "System & " + " & ".join(TNAME[t] for t in ALL6) + " \\\\",
           "\\midrule",
           "Mammoth-1 (N), teacher & " + " & ".join(f(("v2", "decision", "mammoth", "N", "", ""), t) for t in ALL6) + " \\\\",
           "Qwen3.5-9B student (no reference labels) & " + " & ".join(f(("v2", "supervised", "qwen3.5-9b", "", "full", "original-distill"), t) for t in ALL6) + " \\\\",
           "Qwen3-0.6B student (no reference labels) & " + " & ".join(f(("v2", "supervised", "qwen0.6b", "", "full", "original-distill"), t) for t in ALL6) + " \\\\",
           "Gemini Decision~1 (N), second teacher$^{\\dagger}$ & " + " & ".join(f(("v2", "decision", "gemini1", "N", "", ""), t) if t == "cfpb" else "--" for t in ALL6) + " \\\\",
           "Qwen3.5-9B student of Gemini Decision~1$^{\\dagger}$ & " + " & ".join(f(("v2", "supervised", "qwen3.5-9b", "", "full", "original-distill-gemini1"), t) for t in ALL6) + " \\\\",
           "Qwen3.5-9B on reference labels, all data & " + " & ".join(f(("v2", "supervised", "qwen3.5-9b", "", "full", "original"), t) for t in ALL6) + " \\\\",
           "\\midrule",
           "Cascade: 9B 20/class + Mammoth-1 & " + " & ".join(casc(t, "9B k=20") for t in ALL6) + " \\\\",
           "Cascade: 0.6B all data + Mammoth-1 & " + " & ".join(casc(t, "0.6B full") for t in ALL6) + " \\\\",
           "\\bottomrule", "\\end{tabular}"]
    (GEN / "v2_table_hybrid.tex").write_text("\n".join(out) + "\n")


def posthoc_tables():
    """Tabelle dell'appendice dalle analisi post hoc della revisione interna (scripts/review_posthoc.py)."""
    import pandas as pd
    if not (REP / "seeds_v2.csv").exists():
        return
    sd = pd.read_csv(REP / "seeds_v2.csv")
    spec = [("Qwen3.5-9B, 5/class, expl.", "qwen3.5-9b", "5", "original"), ("Qwen3.5-9B, 20/class, expl.", "qwen3.5-9b", "20", "original"),
            ("Qwen3.5-9B, 50/class, expl.", "qwen3.5-9b", "50", "original"), ("Qwen3.5-9B, all, expl.", "qwen3.5-9b", "full", "original"),
            ("Qwen3.5-9B, all, protocol", "qwen3.5-9b", "full", "corrected"), ("Qwen3.5-27B, all, expl.", "qwen3.5-27b", "full", "original"),
            ("Qwen3-0.6B, all, expl.", "qwen0.6b", "full", "original"),
            ("9B student of Mammoth-1", "qwen3.5-9b", "full", "original-distill"),
            ("0.6B student of Mammoth-1", "qwen0.6b", "full", "original-distill"),
            ("9B student of Gemini~1$^{\\dagger}$", "qwen3.5-9b", "full", "original-distill-gemini1")]
    out = ["\\begin{tabular}{l" + "c" * len(ALL6) + "}", "\\toprule", "System & " + " & ".join(TNAME[t] for t in ALL6) + " \\\\",
           "\\midrule"]
    for name, m, b, rec in spec:
        cells = []
        for t in ALL6:
            x = sd[(sd.task == t) & (sd.system == m) & (sd.budget.astype(str) == b) & (sd.recipe == rec)].sort_values("seed")
            cells.append("/".join(f"{v:.3f}".lstrip("0") for v in x.macro_f1) if len(x) else "--")
        out.append(f"{name} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "v2_table_seeds.tex").write_text("\n".join(out) + "\n")

    se = pd.read_csv(REP / "posthoc_selection.csv")
    NAME = {"mammoth": "Mammoth-1", "elephant": "Elephant-1", "gemini1": "Gemini~1", "gemini2": "Gemini~2", "openai": "OpenAI", "jev": "Jev"}
    out = ["\\begin{tabular}{lllccc}", "\\toprule",
           "Test set & Chosen on the other half & Best on the half & Loss from choosing & Chosen $-$ 9B, 20/class & Chosen $-$ 9B, all \\\\",
           "\\midrule"]
    for t in ALL6:
        x = se[se.task == t]
        if not len(x):
            continue
        f0 = x.drop_duplicates("fold").sort_values("fold")
        loss = 100 * (f0.best_f1_eval - f0.chosen_f1_eval).mean()
        d = lambda b: 100 * (x[x.budget.astype(str) == b].chosen_f1_eval - x[x.budget.astype(str) == b].nine_f1_eval).mean()
        out.append(f"{TNAME[t]} & {' / '.join(NAME[c] for c in f0.chosen_on_select)} & {' / '.join(NAME[c] for c in f0.best_on_eval)} & "
                   f"{loss:.1f} & {d('20'):+.1f} & {d('full'):+.1f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "v2_table_selection.tex").write_text("\n".join(out) + "\n")

    ca = pd.read_csv(REP / "posthoc_cascade.csv")
    x = ca[ca.local == "9B k=20"]
    out = ["\\begin{tabular}{lcccccc}", "\\toprule",
           "Test set & Threshold (range) & Local & Acc.\\ cascade & Acc.\\ Mammoth-1 & Macro-F1 cascade & Macro-F1 Mammoth-1 \\\\", "\\midrule"]
    for t in ALL6:
        y = x[x.task == t]
        if not len(y):
            continue
        out.append(f"{TNAME[t]} & {y.threshold.min():.2f}--{min(y.threshold.max(), 1.0):.2f} & {100 * y.kept_local.mean():.0f}\\% & "
                   f"{y.cascade_acc.mean():.3f} & {y.mammoth_acc.mean():.3f} & {y.cascade_f1.mean():.3f} & {y.mammoth_f1.mean():.3f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "v2_table_cascade_detail.tex").write_text("\n".join(out) + "\n")


def robust_table():
    rows = list(csv.DictReader(open(REP / "robustness_v2.csv")))
    cols = [("macro_f1", "F1"), ("acc_negation", "Neg."), ("acc_intent_correction", "Corr."), ("acc_lexical_distractor", "Distr."),
            ("acc_colloquial_short", "Short"), ("acc_typo_pair", "Typos"), ("typo_consistency", "Cons."), ("multi_any", "Multi"),
            ("review_ambiguous", "Amb.$\\to$rev."), ("review_oos", "OOS$\\to$rev."), ("review_inscope", "In-scope$\\to$rev.")]
    out = ["\\begin{tabular}{ll" + "r" * len(cols) + "}", "\\toprule",
           "System & Setting & " + " & ".join(c for _, c in cols) + " \\\\", "\\midrule"]
    for r in rows:
        out.append(f"{r['system']} & {r['setting']} & " + " & ".join(("--" if not r.get(k) else f"{float(r[k]):.2f}") for k, _ in cols) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "v2_table_robust.tex").write_text("\n".join(out) + "\n")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6})
    runs = V.load(V.V1, "v1") + V.load(V.V2, "v2")
    systems = [
        ("Gemini Decision 2 (names)", dict(family="decision", system="gemini2", labels="N", version="v2"), 0),
        ("Mammoth-1 (names)", dict(family="decision", system="mammoth", labels="N", version="v2"), 0),
        ("Elephant-1 (names)", dict(family="decision", system="elephant", labels="N", version="v2"), 0),
        ("Qwen3.5-9B trained for decisions", dict(family="general_decision", version="v2"), 1),
        ("Qwen3.5-9B untrained, pointwise", dict(family="pointwise_zero_shot", version="v2"), 1),
        ("Qwen3.5-9B LoRA, 20/class", dict(family="supervised", system="qwen3.5-9b", budget="20", recipe="original", version="v2"), 2),
        ("Qwen3.5-9B LoRA, all data", dict(family="supervised", system="qwen3.5-9b", budget="full", recipe="original", version="v2"), 2),
        ("Qwen3.5-27B QLoRA, all data", dict(family="supervised", system="qwen3.5-27b", budget="full", version="v2"), 2),
    ]
    ink = {0: "#2a78d6", 1: "#7a7a7a", 2: "#eb6834"}  # stessi slot della palette v1: decision model, controlli, addestrati
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    ys = np.arange(len(systems))[::-1]
    for ax, t in zip(axes, TASKS):
        for y, (name, kw, grp) in zip(ys, systems):
            rs = V.latest(runs, task=t, **kw)
            if not rs:
                continue
            ids = sorted(A.preds(rs[0]["run_id"]))
            lo, hi = A.bootstrap_ci(t, ids, [r["run_id"] for r in rs])
            m = np.mean([r["f1"] for r in rs])
            ax.plot([lo, hi], [y, y], color=ink[grp], lw=2, solid_capstyle="round")
            ax.plot(m, y, "o", ms=4.5, color=ink[grp], mec="white", mew=0.8, zorder=3)
        ax.set_title(TNAME[t])
        ax.set_xlim(0.6, 1.0)
        ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.axhline(4.5, color="#bbbbbb", lw=0.6)
        ax.axhline(2.5, color="#bbbbbb", lw=0.6)
        ax.set_xlabel("macro-F1")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([s[0] for s in systems])
    axes[0].tick_params(axis="y", length=0)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=0.6)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "v2_overview.pdf")
    fig.savefig(ROOT / "reports_v2" / "v2_overview.png", dpi=160)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": False})
    return plt


def fig_crossover():
    """Figura condivisibile: chi è avanti a ogni budget (miglior decision model con i nomi meno Qwen3.5-9B), con significatività."""
    plt = _mpl()
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    rows = [r for r in csv.DictReader(open(REP / "contrasts_v2.csv")) if r["status"] == "ok" and r["id"] in ("V2", "W3", "Z", "R")]
    budgets = [("5", "5"), ("20", "20"), ("50", "50"), ("full", "all")]
    tasks = ["banking77", "massive_it", "ottavo", "ottavo_adv", "clinc150", "cfpb"]
    BLUE, ORANGE, MID = "#2a78d6", "#eb6834", "#f3f3f1"
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, MID, BLUE])
    lim = 8.0
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for i, t in enumerate(tasks):
        for j, (b, lab) in enumerate(budgets):
            r = [x for x in rows if x["task"] == t and x["b"].startswith(f"qwen3.5-9b k={b} ")]
            if not r:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="#d9d9d6", hatch="////", lw=0.6))
                ax.text(j + 0.5, i + 0.5, "not run", ha="center", va="center", fontsize=6.5, color="#9a9a96")
                continue
            d, sig = 100 * float(r[0]["diff"]), float(r[0]["p_holm"]) < 0.05
            c = np.array(cmap((np.clip(d, -lim, lim) + lim) / (2 * lim))[:3])
            if not sig:
                c = 0.35 * c + 0.65 * np.array(to_rgb(MID))
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=c, edgecolor="white", lw=2))
            txt = f"{d:+.1f}" + ("*" if sig else "")
            lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=8.5 if sig else 7.5,
                    fontweight="bold" if sig else "normal", color="white" if lum < 0.5 else ("#222222" if sig else "#6b6b67"))
    ax.set_xlim(0, len(budgets)); ax.set_ylim(len(tasks), 0)
    ax.set_xticks([j + 0.5 for j in range(len(budgets))], [lab for _, lab in budgets])
    ax.set_yticks([i + 0.5 for i in range(len(tasks))], [TNAME[t] for t in tasks])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("labelled examples per class used to train Qwen3.5-9B")
    ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
    fig.text(0.99, 0.02, "blue: best decision API ahead (label names only)   orange: trained 9B ahead\n"
                         "bold*: significant after Holm correction; pale: not significant; values in macro-F1 points",
             ha="right", va="bottom", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "v2_crossover.pdf")
    fig.savefig(REP / "v2_crossover.png", dpi=200)


def fig_teacher():
    """Figura condivisibile: lo studente segue il maestro. Distanza di maestro e studente dal 9B addestrato sulle etichette di
    riferimento, per compito e maestro, ordinata per accordo del maestro con le etichette di riferimento."""
    plt = _mpl()
    con = [r for r in csv.DictReader(open(REP / "contrasts_v2.csv")) if r["status"] == "ok"]
    ag = {(r["teacher"], r["task"]): float(r["agreement"]) for r in csv.DictReader(open(REP / "teacher_agreement.csv"))}
    mt = {(r["version"], r["family"], r["system"], r["labels"], r["budget"], r["recipe"]): r
          for r in csv.DictReader(open(REP / "main_table_v2.csv"))}
    f1 = lambda key, t: float(mt[key][f"{t}_f1"])
    ref = lambda t: f1(("v2", "supervised", "qwen3.5-9b", "", "full", "original"), t)
    items = []
    for t in ("ottavo", "banking77", "massive_it", "cfpb"):
        st = [r for r in con if r["id"] in ("W1", "R") and r["task"] == t and r["a"].startswith("9B student (Mammoth") and r["b"].startswith("9B ")]
        items.append((f"{TNAME[t]}, Mammoth-1", ag[("mammoth", t)], 100 * (f1(("v2", "decision", "mammoth", "N", "", ""), t) - ref(t)), st[0]))
    st = [r for r in con if r["id"] == "T" and r["b"].startswith("9B consumer")]
    if st:
        items.append(("CFPB, Gemini Decision 1", ag[("gemini1", "cfpb")], 100 * (f1(("v2", "decision", "gemini1", "N", "", ""), "cfpb") - ref("cfpb")), st[0]))
    items.sort(key=lambda x: -x[1])
    BLUE, GREEN, GRAY = "#2a78d6", "#1baf7a", "#8a8984"
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for i, (name, a, teach, r) in enumerate(items):
        s, lo, hi = 100 * float(r["diff"]), 100 * float(r["ci_lo"]), 100 * float(r["ci_hi"])
        ax.plot([teach, s], [i, i], color="#cfcfcb", lw=2, zorder=1)
        ax.errorbar([s], [i], xerr=[[s - lo], [hi - s]], fmt="none", ecolor=GREEN, elinewidth=1, capsize=2, zorder=2)
        ax.scatter([teach], [i], s=36, color=BLUE, zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter([s], [i], s=90, marker="*", color=GREEN, zorder=4, edgecolor="white", linewidth=0.6)

    ax.axvline(0, color="#444444", lw=1)
    ax.text(0.2, -0.75, "9B trained on reference labels", fontsize=6.5, color="#444444", va="bottom")
    ax.set_ylim(len(items) - 0.5, -0.9)
    ax.set_yticks(range(len(items)), [f"{n}\nteacher agrees on {100 * a:.1f}%" for n, a, _, _ in items], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-15, 2)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("macro-F1 points relative to the 9B model trained on reference labels")
    ax.grid(axis="x", color="#ececea", lw=0.6)
    h = [plt.Line2D([], [], marker="o", color=BLUE, ls="", ms=5), plt.Line2D([], [], marker="*", color=GREEN, ls="", ms=8)]
    fig.legend(h, ["teacher (decision API, zero-shot)", "9B student trained on its labels (95% CI)"], loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "v2_teacher.pdf")
    fig.savefig(REP / "v2_teacher.png", dpi=200)


def curve():
    """Figura principale: macro-F1 contro esempi etichettati per classe (0, 5, 20, 50, tutti), cinque dataset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6})
    mt = list(csv.DictReader(open(REP / "main_table_v2.csv")))
    get = lambda **kw: [r for r in mt if all(r[k] == v for k, v in kw.items())]
    runs = list(csv.DictReader(open(REP / "runs_v2.csv")))
    tasks = ["banking77", "massive_it", "ottavo", "clinc150", "cfpb"]
    X = {"0": 0, "5": 1, "20": 2, "50": 3, "full": 4}
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 2.9))
    BLUE, ORANGE, DARK, GREEN, GRAY, PURPLE = "#2a78d6", "#eb6834", "#a8431a", "#1baf7a", "#8a8984", "#7b4fc9"
    for ax, t in zip(axes, tasks):
        col = f"{t}_f1"
        dms = [(float(r[col]), r["system"]) for r in get(version="v2", family="decision", labels="N") if r.get(col)]
        if dms:
            v, name = max(dms)
            ax.axhline(v, color=BLUE, ls="--", lw=1.2)
        xs, ys, lo, hi = [], [], [], []
        for b in ("5", "20", "50", "full"):
            vals = [float(r["macro_f1"]) for r in runs if r["system"] == "qwen3.5-9b" and r["task"] == t and r["budget"] == b
                    and r["recipe"] == "original" and r["kind"] == "supervised" and "distill" not in r["run_id"]]
            if vals:
                xs.append(X[b]); ys.append(np.mean(vals)); lo.append(min(vals)); hi.append(max(vals))
        ax.plot(xs, ys, "-o", color=ORANGE, ms=3.5, lw=1.4)
        ax.fill_between(xs, lo, hi, color=ORANGE, alpha=0.18, lw=0)
        big = [float(r["macro_f1"]) for r in runs if r["system"] == "qwen3.5-27b" and r["task"] == t and r["budget"] == "full"]
        if big:
            ax.plot([X["full"]], [np.mean(big)], "^", color=DARK, ms=5)
        st = [r for r in get(version="v2", family="supervised", system="qwen3.5-9b", budget="full", recipe="original-distill") if r.get(col)]
        if st:  # lo studente usa tutti i messaggi di addestramento con le etichette del maestro: accanto ad "all", non a 0
            ax.plot([X["full"] + 0.3], [float(st[0][col])], "*", color=GREEN, ms=8, mec="white", mew=0.5)
        st2 = [r for r in get(version="v2", family="supervised", system="qwen3.5-9b", budget="full", recipe="original-distill-gemini1") if r.get(col)]
        if st2:
            ax.plot([X["full"] + 0.3], [float(st2[0][col])], "D", color=PURPLE, ms=4.5, mec="white", mew=0.5)
        if t in ("banking77", "massive_it", "ottavo"):  # v1: miglior classificatore compatto (ricetta del protocollo) per budget
            pts = []
            for b in ("5", "20", "full"):
                vv = [float(r[col]) for r in get(version="v1", family="supervised", budget=b, recipe="corrected") if r.get(col)]
                if vv:
                    pts.append((X[b], max(vv)))
            ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], ":s", color=GRAY, ms=2.8, lw=1)
        ax.set_xticks(range(5), ["0", "5", "20", "50", "all"])
        ax.set_xlim(-0.4, 4.7)
        ax.set_title(TNAME[t])
        ax.minorticks_off()
    axes[0].set_ylabel("macro-F1")
    fig.supxlabel("labelled examples per class (reference labels)", fontsize=8, y=0.01)
    h = [plt.Line2D([], [], color=BLUE, ls="--", lw=1.2), plt.Line2D([], [], color=ORANGE, marker="o", ms=3.5, lw=1.4),
         plt.Line2D([], [], color=DARK, marker="^", ls="", ms=5), plt.Line2D([], [], color=GREEN, marker="*", ls="", ms=8),
         plt.Line2D([], [], color=PURPLE, marker="D", ls="", ms=4.5), plt.Line2D([], [], color=GRAY, marker="s", ls=":", ms=2.8)]
    fig.legend(h, ["best decision model, label names only", "Qwen3.5-9B trained (3 seeds, band = range)", "Qwen3.5-27B trained",
                   "9B student of Mammoth-1 (all messages, teacher labels)", "9B student of Gemini Decision 1 (CFPB only)",
                   "best compact classifier (version 1)"],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0.04, 1, 0.78), w_pad=0.4)
    fig.savefig(FIG / "v2_curve.pdf")
    fig.savefig(REP / "v2_curve.png", dpi=170)


def extra_csv():
    """File di supporto per i numeri citati nel testo: run singoli (seed), ordini delle opzioni del blocco D, costi."""
    import json
    rows = []
    for p in sorted((V.V2 / "metrics").glob("*.json")):
        d = json.load(open(p)); c, m = d["config"], d["metrics"]
        if c.get("kind") in ("supervised", "general_decision", "pointwise_zero_shot"):
            rows.append(dict(run_id=d["run_id"], kind=c["kind"], system=c.get("model", c.get("system")), task=c["task"],
                             budget=c.get("budget", ""), seed=c.get("seed", ""), recipe=c.get("recipe", ""),
                             macro_f1=round(m["macro_f1"], 4), train_s=m.get("train_s", ""), peak_vram_gb=m.get("peak_vram_gb", ""),
                             order_agreement=round(m["order_agreement"], 3) if m.get("order_agreement") is not None else "",
                             single_order_macro_f1=" ".join(f"{x:.3f}" for x in m.get("single_order_macro_f1") or [])))
    with open(REP / "runs_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    info = json.load(open(V.V2 / "gd_adapter" / "train_info.json"))
    # GPU: credito prepagato RunPod 20 USD; saldo letto dall'API prima del blocco D (5.836) e alla fine (3.605)
    cost = [("gpu_price_usd_per_h", 2.19), ("block_D_train_examples", 15839), ("block_D_steps", info["steps"]),
             ("block_D_train_minutes", round(info["train_s"] / 60, 1))]
    # costo per milione di messaggi: API (prezzo di listino x token misurati, condizione N) e modelli locali (A100, batch 64)
    serv = []
    for p_ in sorted((V.V2 / "metrics").glob("api-*-p0-s0-full-r0-*.json")):
        d = json.load(open(p_)); c, m = d["config"], d["metrics"]
        if c.get("split", "test") == "test" and c["labels"] == "N" and m.get("cost_usd") and c["task"] in ALL6:
            serv.append(dict(system=c["provider"], task=c["task"], usd_per_million=round(m["cost_usd"] / m["n"] * 1e6, 1),
                             source="API list price x measured input tokens"))
    # se una configurazione ha più run (ripresa dopo errori, risposte riusate dalla cache), vale quello che ha pagato tutte le chiamate
    best = {}
    for x in serv:
        k = (x["system"], x["task"])
        if k not in best or x["usd_per_million"] > best[k]["usd_per_million"]:
            best[k] = x
    serv = list(best.values())
    for r in rows:
        thr = None
        mp = V.V2 / "metrics" / f"{r['run_id']}.json"
        if mp.exists():
            thr = json.load(open(mp))["metrics"].get("throughput")
        if thr:
            serv.append(dict(system=r["system"] + (" (student)" if "distill" in r["run_id"] else ""), task=r["task"],
                             usd_per_million=round(2.19 / (thr["msg_per_s"] * 3600) * 1e6, 2),
                             source=f"A100 at 2.19 USD/h, {thr['msg_per_s']} msg/s, batch {thr['batch']}"))
    with open(REP / "serving_cost.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(serv[0])); w.writeheader(); w.writerows(serv)
    with open(REP / "costs_v2.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item", "value"]); w.writerows(cost)


if __name__ == "__main__":
    extra_csv(); main_table(); contrasts_table(); hybrid_table(); robust_table(); posthoc_tables(); curve(); fig_crossover(); fig_teacher()
    print("tabelle e figura v2 scritte")
