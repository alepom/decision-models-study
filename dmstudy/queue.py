"""Coda di job riprendibile (GPU locale o Colab): esegue in sequenza, salta i job già completati.

  python -m dmstudy.queue --plan local      # RTX 4050
  python -m dmstudy.queue --plan colab      # T4 (lanciata dal notebook)
  python -m dmstudy.queue --plan local --list

Ogni job completato lascia results/done/<chiave>.json (comando, durata, esito): rilanciare riprende da dove era rimasta.
La selezione della ricetta (CV sul seed 17) precede i run finali, che leggono results/selection/*.json.
Prima di ogni job controlla lo spazio disco libero (minimo 50 GB).
"""
import argparse
import json
import shutil
import subprocess
import sys
import time

from .common import RESULTS, ROOT

SEEDS = [17, 42, 123]
LRS = {"mmbert": [2e-5, 5e-5], "qwen0.6b": [5e-5, 2e-4], "qwen1.7b": [5e-5, 2e-4], "qwen8b": [1e-4],
       "qwen3.5-9b": [5e-5, 2e-4]}
# durate valutate (epoche) per budget: annidate grazie al learning rate costante
CKPTS = {"5": [5, 10, 20], "20": [3, 6, 12]}
FULL_EPOCHS = {"banking77": 4, "massive_it": 4, "ottavo": 6}
FULL_LR = {"mmbert": 5e-5, "qwen0.6b": 2e-4, "qwen1.7b": 2e-4, "qwen8b": 1e-4, "qwen3.5-9b": 1e-4, "qwen3.5-27b": 1e-4}
ALSO = {"ottavo": ["ottavo_adv", "ottavo_r"], "banking77": ["banking77_official"], "massive_it": ["massive_it_official"]}


def py(*args):
    return [sys.executable, "-m", *args]


def hf_jobs(task, model, seeds=SEEDS, budgets=("5", "20", "full"), original=False, original_seeds=SEEDS):
    jobs = []
    also = ["--also", *ALSO[task]]
    for b in budgets:
        if b == "full":
            continue
        jobs.append((f"cv-{task}-{model}-k{b}", py("dmstudy.train_hf", "--task", task, "--model", model, "--budget", b,
                                                    "--seed", "17", "--cv", "3", "--lrs", *map(str, LRS[model]),
                                                    "--checkpoints", *map(str, CKPTS[b]))))
    for s in seeds:
        for b in budgets:
            key = f"{task}-{model}-k{b}-seed{s}"
            if b == "full":
                jobs.append((key, py("dmstudy.train_hf", "--task", task, "--model", model, "--budget", "full", "--seed", str(s),
                                     "--lr", str(FULL_LR[model]), "--epochs", str(FULL_EPOCHS[task]), *also)))
            else:
                jobs.append((key, ["@selected", task, model, b, str(s), *also]))
            if original and b != "full" and s in original_seeds:
                jobs.append((key + "-original", py("dmstudy.train_hf", "--task", task, "--model", model, "--budget", b,
                                                   "--seed", str(s), "--recipe", "original", *also)))
    return jobs


def classic_jobs(task, budgets=("5", "20", "full"), seeds=SEEDS):
    also = ["--also", *ALSO[task]]
    return [(f"{task}-{m}-k{b}-seed{s}", py("dmstudy.classic", "--method", m, "--task", task, "--budget", b, "--seed", str(s), *also))
            for m in ("tfidf", "setfit") for s in seeds for b in budgets]


ALSO_V2 = {"ottavo": ["ottavo_adv", "ottavo_r"], "banking77": [], "massive_it": [], "clinc150": [], "cfpb": []}  # addendum 1: niente test ufficiali completi


def v2_jobs(task, model, budgets, protocol=True):
    """v2 (protocol_v2.md, addendum 1): ricetta esplorativa su tutti i seed (seed di training = seed),
    ricetta del protocollo solo con tutti i dati, seed 42."""
    also = ["--also", *ALSO_V2[task]] if ALSO_V2[task] else []
    jobs = []
    for b in budgets:
        for s in SEEDS:
            jobs.append((f"v2-{task}-{model}-k{b}-seed{s}-original",
                         py("dmstudy.train_hf", "--task", task, "--model", model, "--budget", b, "--seed", str(s),
                            "--recipe", "original", "--train-seed", str(s), *also)))
        if not protocol:
            continue
        if b == "full":
            jobs.append((f"v2-{task}-{model}-kfull-seed42-corrected",
                         py("dmstudy.train_hf", "--task", task, "--model", model, "--budget", "full", "--seed", "42",
                            "--lr", str(FULL_LR[model]), "--epochs", str(FULL_EPOCHS[task]), *also)))
    return jobs


def plan(name):
    if name == "gpu_v2":  # GPU a noleggio, ordine = priorità del protocollo v2 (i run sacrificabili per ultimi)
        nine, big = "qwen3.5-9b", "qwen3.5-27b"
        one = lambda task: [(f"v2-{task}-{big}-kfull-seed42-original",
                             py("dmstudy.train_hf", "--task", task, "--model", big, "--budget", "full", "--seed", "42",
                                "--recipe", "original", "--train-seed", "42",
                                *(["--also", *ALSO_V2[task]] if ALSO_V2[task] else [])))]
        jobs = v2_jobs("ottavo", nine, ("20", "full")) + v2_jobs("banking77", nine, ("20", "full"))
        jobs += one("ottavo") + one("banking77")
        jobs += v2_jobs("massive_it", nine, ("20", "full"), protocol=False)
        jobs += [j for j in v2_jobs("massive_it", nine, ("20", "full")) if j[0].endswith("corrected")]
        jobs += one("massive_it")
        return jobs
    if name == "gpu_v3_nodistill":  # mentre il maestro etichetta: tutto tranne gli studenti (cambia solo l'ordine)
        return [j for j in plan("gpu_v3") if "-distill-" not in j[0]]
    if name == "gpu_v3":  # addendum 3: W1 studenti (9B, poi 0.6B), W5 nel primo run di ciascuno, W3 curva, W4 semi per ultimi
        jobs = []
        for model in ("qwen3.5-9b", "qwen0.6b"):
            for task in ("banking77", "massive_it", "ottavo"):
                also = ["--also", *ALSO_V2[task]] if ALSO_V2[task] else []
                for s in SEEDS:
                    thr = ["--throughput"] if (task == "banking77" and s == 42) else []
                    jobs.append((f"v3-distill-{task}-{model}-seed{s}",
                                 py("dmstudy.train_hf", "--task", task, "--model", model, "--budget", "full", "--seed", str(s),
                                    "--recipe", "original", "--train-seed", str(s), "--teacher-file", f"data/teacher/{task}.jsonl",
                                    *thr, *also)))
        # addendum 4: CLINC150 dopo gli studenti 9B
        clinc = v2_jobs("clinc150", "qwen3.5-9b", ("20", "full"), protocol=False)
        clinc += [(f"v3-clinc150-qwen0.6b-kfull-seed{s}-original",
                   py("dmstudy.train_hf", "--task", "clinc150", "--model", "qwen0.6b", "--budget", "full", "--seed", str(s),
                      "--recipe", "original", "--train-seed", str(s))) for s in SEEDS]
        n9 = 9  # i primi 9 job sono gli studenti 9B
        jobs = jobs[:n9] + clinc + jobs[n9:]
        for b in ("50", "5"):
            for task in ("banking77", "massive_it", "ottavo"):
                jobs += [j for j in v2_jobs(task, "qwen3.5-9b", (b,), protocol=False)]
        # W4 (semi 17 e 123 della ricetta del protocollo): tolto per il credito e ripristinato dopo la ricarica (addendum 6)
        for task in ("banking77", "massive_it", "ottavo"):
            also = ["--also", *ALSO_V2[task]] if ALSO_V2[task] else []
            for s in (17, 123):
                jobs.append((f"v3-{task}-qwen3.5-9b-kfull-seed{s}-corrected",
                             py("dmstudy.train_hf", "--task", task, "--model", "qwen3.5-9b", "--budget", "full", "--seed", str(s),
                                "--lr", str(FULL_LR["qwen3.5-9b"]), "--epochs", str(FULL_EPOCHS[task]), *also)))
        # addendum 7: CFPB (reclami reali); gli studenti distillati alla fine della coda, quando le etichette del maestro ci sono
        cf = v2_jobs("cfpb", "qwen3.5-9b", ("20", "full"), protocol=False)
        cf += [(f"v3-cfpb-qwen0.6b-kfull-seed{s}-original",
                py("dmstudy.train_hf", "--task", "cfpb", "--model", "qwen0.6b", "--budget", "full", "--seed", str(s),
                   "--recipe", "original", "--train-seed", str(s))) for s in SEEDS]
        jobs = jobs[:9] + cf + jobs[9:]
        # addendum 6: Qwen3.5-27B con i semi 17 e 123 (ricetta esplorativa, tutti i dati), per avere V4 su tre semi
        for s in (17, 123):
            for task in ("banking77", "ottavo", "massive_it"):
                also = ["--also", *ALSO_V2[task]] if ALSO_V2[task] else []
                jobs.append((f"v3-{task}-qwen3.5-27b-kfull-seed{s}-original",
                             py("dmstudy.train_hf", "--task", task, "--model", "qwen3.5-27b", "--budget", "full", "--seed", str(s),
                                "--recipe", "original", "--train-seed", str(s), *also)))
        for model in ("qwen3.5-9b", "qwen0.6b"):
            for s in SEEDS:
                jobs.append((f"v3-distill-cfpb-{model}-seed{s}",
                             py("dmstudy.train_hf", "--task", "cfpb", "--model", model, "--budget", "full", "--seed", str(s),
                                "--recipe", "original", "--train-seed", str(s), "--teacher-file", "data/teacher/cfpb.jsonl")))
        return jobs
    if name == "gpu_v4":  # addendum 8: studenti 9B di Gemini Decision 1 su CFPB
        return [(f"v4-distill-cfpb-gemini1-qwen3.5-9b-seed{s}",
                 py("dmstudy.train_hf", "--task", "cfpb", "--model", "qwen3.5-9b", "--budget", "full", "--seed", str(s),
                    "--recipe", "original", "--train-seed", str(s), "--teacher-file", "data/teacher/cfpb-gemini1.jsonl"))
                for s in SEEDS]
    if name == "local":  # portatile: solo TF-IDF (CPU); i modelli su GPU girano su Colab (T4)
        return [j for task in ["ottavo", "banking77", "massive_it"] for j in classic_jobs(task) if "-tfidf-" in j[0]]
    if name == "colab":
        zs = lambda key, *a: (key, py("dmstudy.zeroshot_lm", *a))
        jobs = [
            # E04: progenitore di Elephant (prova di fattibilità, poi test completi) e controllo Qwen3-8B
            zs("probe-qwen3.5-9b", "--model", "qwen3.5-9b", "--task", "ottavo", "--probe", "5"),
            zs("zs-qwen3.5-9b-ottavo-D", "--model", "qwen3.5-9b", "--task", "ottavo", "--labels", "D"),
            zs("zs-qwen3.5-9b-ottavo_adv-D", "--model", "qwen3.5-9b", "--task", "ottavo_adv", "--labels", "D"),
            zs("zs-qwen3-8b-ottavo-D", "--model", "qwen3-8b", "--task", "ottavo", "--labels", "D"),
            zs("zs-qwen3-8b-ottavo_adv-D", "--model", "qwen3-8b", "--task", "ottavo_adv", "--labels", "D"),
            zs("zs-qwen3-8b-ottavo-N", "--model", "qwen3-8b", "--task", "ottavo", "--labels", "N"),
            zs("zs-qwen3.5-9b-ottavo-N", "--model", "qwen3.5-9b", "--task", "ottavo", "--labels", "N"),
            zs("zs-qwen3-8b-ottavo_r-D", "--model", "qwen3-8b", "--task", "ottavo_r", "--labels", "D"),
            zs("zs-qwen3.5-9b-ottavo_r-D", "--model", "qwen3.5-9b", "--task", "ottavo_r", "--labels", "D"),
        ]
        jobs += [zs(f"zs-qwen3-8b-ottavo-D-perm{p}", "--model", "qwen3-8b", "--task", "ottavo", "--labels", "D",
                    "--perm", str(p), "--subset", "api") for p in (1, 2, 3)]
        # Ottavo: tutte le famiglie supervisionate; poi i dataset pubblici
        jobs += [j for j in classic_jobs("ottavo") if "-setfit-" in j[0]]
        jobs += hf_jobs("ottavo", "mmbert") + hf_jobs("ottavo", "qwen0.6b", original=True)
        jobs += [j for j in hf_jobs("ottavo", "qwen8b", original=True, original_seeds=(42,)) if j not in jobs]
        jobs += hf_jobs("ottavo", "qwen1.7b")
        for task in ["banking77", "massive_it"]:
            jobs += [j for j in classic_jobs(task) if "-setfit-" in j[0]]
            jobs += hf_jobs(task, "mmbert") + hf_jobs(task, "qwen0.6b")
        seen, out = set(), []
        for k, c in jobs:  # niente duplicati, ordine di priorità preservato
            if k not in seen:
                seen.add(k); out.append((k, c))
        return out
    if name == "colab_sensitivity":  # E02: lo 0,940 storico di Qwen3-0.6B su Banking77 dipende dalla ricetta?
        base = ["--task", "banking77", "--model", "qwen0.6b", "--budget", "full", "--recipe", "original", "--also", "banking77_official"]
        return [(f"banking77-qwen0.6b-kfull-original-trainseed{t}",
                 py("dmstudy.train_hf", *base, "--seed", str(t if t else 42), "--train-seed", str(t)))
                for t in (0, 17, 42, 123)]
    raise SystemExit(name)


def resolve(cmd):
    if cmd[0] != "@selected":
        return cmd
    _, task, model, b, s, *also = cmd
    path = RESULTS / "selection" / f"{task}__{model}__k{b}__seed17.json"
    if not path.exists():
        return None  # la selezione della ricetta non è riuscita: il job viene saltato, non blocca la coda
    sel = json.load(open(path))
    return py("dmstudy.train_hf", "--task", task, "--model", model, "--budget", b, "--seed", s,
              "--lr", str(sel["best_lr"]), "--epochs", str(sel["best_epochs"]), *also)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    done_dir = RESULTS / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    jobs = plan(a.plan)
    todo = [(k, c) for k, c in jobs if not (done_dir / f"{k}.json").exists()]
    print(f"{len(jobs)} job, {len(jobs) - len(todo)} già completati, {len(todo)} da fare", flush=True)
    if a.list:
        for k, _ in todo:
            print(" ", k)
        return
    import os
    me = os.getpid()
    while any(p.isdigit() and int(p) != me and any(m in open(f"/proc/{p}/cmdline", "rb").read().decode(errors="ignore")
                                                    for m in ("dmstudy.train_hf", "dmstudy.classic", "dmstudy.zeroshot_lm"))
              for p in os.listdir("/proc") if os.path.exists(f"/proc/{p}/cmdline")):
        print("attendo la fine di un job ancora in esecuzione...", flush=True)
        time.sleep(30)
    for i, (key, cmd) in enumerate(todo, 1):
        free = shutil.disk_usage(ROOT).free / 1e9
        min_free = float(os.environ.get("MIN_FREE_GB", "50"))
        if free < min_free:
            raise SystemExit(f"spazio libero {free:.0f} GB < {min_free:.0f} GB: mi fermo")
        cmd = resolve(cmd)
        if cmd is None:
            print(f"[{i}/{len(todo)}] {key}: SALTATO (manca la selezione della ricetta)", flush=True)
            continue
        print(f"[{i}/{len(todo)}] {key}: {' '.join(cmd[2:])}", flush=True)
        t0 = time.time()
        log = RESULTS / "logs" / f"{key}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            code = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if code != 0 and "dmstudy.train_hf" in cmd and "NaN" in log.read_text(errors="ignore"):
            print("    NaN in fp16: ripeto in fp32", flush=True)
            with open(log, "a") as f:
                code = subprocess.call(cmd + ["--precision", "fp32"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if code != 0:  # mostra la causa direttamente nell'output della coda
            print("".join(log.read_text(errors="ignore").splitlines(keepends=True)[-12:]), flush=True)
        dur = time.time() - t0
        print(f"    {'ok' if code == 0 else 'ERRORE'} in {dur / 60:.1f} min", flush=True)
        if code == 0:
            json.dump({"cmd": cmd, "seconds": round(dur, 1), "finished": time.strftime("%F %T")},
                      open(done_dir / f"{key}.json", "w"))


if __name__ == "__main__":
    main()
