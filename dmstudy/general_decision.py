"""Blocco D della v2 (protocol_v2.md, addendum 2): un "decision model" fatto in casa.

Qwen3.5-9B (la base di Elephant-1) + LoRA, addestrato su compiti di classificazione pubblici NON di intent
(data/decision_train, da dmstudy.decision_data) e valutato zero-shot, con i soli nomi delle categorie (N), sui test storici.

Architettura ("tutte le opzioni insieme"): istruzione, messaggio ed elenco delle opzioni in un unico testo; dopo ogni opzione
un token segnaposto; lo stato nascosto dell'ultimo strato su ciascun segnaposto passa per una testa lineare condivisa che dà un
punteggio; softmax sui punteggi = probabilità delle opzioni. Una passata per ordine delle opzioni. Il modello legge da sinistra
a destra, quindi l'ordine conta: in addestramento le opzioni sono rimescolate a ogni esempio, in valutazione si fa la media su
4 ordini (permutazioni 0-3 del manifest) e si misura l'accordo fra gli ordini.

Punto di partenza senza addestramento ("sì/no"): lo stesso Qwen3.5-9B, per ogni categoria la domanda "questa categoria
classifica correttamente il messaggio? sì/no"; punteggio = log P(sì) - log P(no); softmax sulle categorie.

  python -m dmstudy.general_decision train      # addestra e salva l'adattatore in $CLS_RESULTS/gd_adapter
  python -m dmstudy.general_decision eval       # valuta il modello addestrato sui 5 test
  python -m dmstudy.general_decision baseline   # punto di partenza "sì/no" sui 5 test
  (--model qwen3.5-0.8b --limit N per una prova veloce su CPU)
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np

from .common import DATA, RESULTS, descriptions, labels, manifest, new_run_id, save_run, test_set
from .metrics import evaluate

MODELS = {"qwen3.5-9b": "Qwen/Qwen3.5-9B", "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B"}  # 0.8b: solo prova del codice
INSTRUCTION_EVAL = "Classify the user's message into the single most appropriate intent."  # identica alla v1
TASKS = ["ottavo", "ottavo_adv", "ottavo_r", "banking77", "massive_it"]
MARKER_CANDIDATES = ["<|box_end|>", "<|object_ref_end|>", "<|quad_end|>", "<|vision_pad|>"]
RECIPE = dict(lr=1e-4, epochs=1, batch=8, warmup=50, lora_r=16, lora_alpha=32, lora_dropout=0.05, max_text_tokens=256,
              seed=20261216, eval_orders=4)


def load_base(model_id, dtype):
    try:
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except (ValueError, KeyError):
        from transformers import AutoModelForMultimodalLM
        return AutoModelForMultimodalLM.from_pretrained(model_id, dtype=dtype)


class OptionScorer:
    def __init__(self, model_name, train=True, adapter=None):
        import torch
        from torch import nn
        from transformers import AutoTokenizer
        from .train_hf import LMHeadClassifier
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.dev == "cuda" else torch.float32
        mid = MODELS[model_name]
        self.tok = AutoTokenizer.from_pretrained(mid)
        self.marker = next(t for t in MARKER_CANDIDATES if self.tok.convert_tokens_to_ids(t) not in (None, self.tok.unk_token_id))
        self.marker_id = self.tok.convert_tokens_to_ids(self.marker)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        base = load_base(mid, self.dtype)
        from peft import LoraConfig, PeftModel, get_peft_model
        if adapter:
            base = PeftModel.from_pretrained(base, adapter)
        else:
            base = get_peft_model(base, LoraConfig(r=RECIPE["lora_r"], lora_alpha=RECIPE["lora_alpha"],
                                                   lora_dropout=RECIPE["lora_dropout"],
                                                   target_modules=LMHeadClassifier.lora_targets(base)))
        hidden = base.config.get_text_config().hidden_size
        self.base = base.to(self.dev)
        self.head = nn.Linear(hidden, 1, bias=True).to(self.dev).float()
        if adapter:
            self.head.load_state_dict(torch.load(os.path.join(adapter, "head.pt"), map_location=self.dev))
        for p in self.base.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.base.train(train)

    def encode(self, instruction, text, options):
        t = self.tok
        msg = t(text, add_special_tokens=False)["input_ids"][:RECIPE["max_text_tokens"]]
        ids = t(f"{instruction}\n\nMessage: ", add_special_tokens=False)["input_ids"] + msg + \
            t("\n\nOptions:", add_special_tokens=False)["input_ids"]
        pos = []
        for o in options:
            ids += t(f"\n- {o}", add_special_tokens=False)["input_ids"]
            pos.append(len(ids))
            ids.append(self.marker_id)
        return ids, pos

    def scores(self, batch):
        """batch: lista di (ids, posizioni) -> tensore [B, max_opzioni] (padding = -inf)."""
        import torch
        L = max(len(i) for i, _ in batch)
        K = max(len(p) for _, p in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for b, (i, _) in enumerate(batch):
            ids[b, :len(i)] = torch.tensor(i)
            att[b, :len(i)] = 1
        ids, att = ids.to(self.dev), att.to(self.dev)
        with torch.autocast(self.dev, dtype=self.dtype, enabled=self.dev == "cuda"):
            out = self.base(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1]
        s = torch.full((len(batch), K), float("-inf"), device=self.dev)
        for b, (_, p) in enumerate(batch):
            s[b, :len(p)] = self.head(h[b, p].float()).squeeze(-1)
        return s


def train(args):
    import torch
    rng = random.Random(RECIPE["seed"])
    torch.manual_seed(RECIPE["seed"])
    rows = [json.loads(l) for l in open(DATA / "decision_train" / "train.jsonl", encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    m = OptionScorer(args.model, train=True)
    params = [p for p in m.base.parameters() if p.requires_grad] + list(m.head.parameters())
    opt = torch.optim.AdamW(params, lr=RECIPE["lr"], weight_decay=0.01)
    steps = math.ceil(len(rows) / RECIPE["batch"]) * RECIPE["epochs"]
    warm = min(RECIPE["warmup"], max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    t0, step, hist = time.perf_counter(), 0, []
    for ep in range(RECIPE["epochs"]):
        rng.shuffle(rows)
        for i in range(0, len(rows), RECIPE["batch"]):
            batch, gold = [], []
            for r in rows[i:i + RECIPE["batch"]]:
                opts = list(r["options"])
                rng.shuffle(opts)  # ordine nuovo a ogni esempio: il modello non deve dipendere dalla posizione
                batch.append(m.encode(r["instruction"], r["text"], opts))
                gold.append(opts.index(r["label"]))
            s = m.scores(batch)
            loss = torch.nn.functional.cross_entropy(s, torch.tensor(gold, device=m.dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0 or step == steps:
                hist.append({"step": step, "loss": round(loss.item(), 4), "s": round(time.perf_counter() - t0, 1)})
                print(json.dumps(hist[-1]), flush=True)
    out = RESULTS / ("gd_adapter" if not args.limit else "gd_adapter_test")
    m.base.save_pretrained(out)
    torch.save(m.head.state_dict(), out / "head.pt")
    json.dump(dict(model=args.model, model_id=MODELS[args.model], recipe=RECIPE, n_train=len(rows), steps=steps,
                   marker=m.marker, train_s=round(time.perf_counter() - t0, 1), history=hist),
              open(out / "train_info.json", "w"), indent=1)
    print(f"adattatore salvato in {out}")


def orders(task, lab, k):
    try:
        perms = manifest(task)["permutations"]
        return [perms[str(i)] for i in range(k)]
    except (KeyError, FileNotFoundError):
        rng = random.Random(RECIPE["seed"])
        out = [list(lab)]
        while len(out) < k:
            o = list(lab); rng.shuffle(o); out.append(o)
        return out


def evaluate_trained(args):
    import torch
    adapter = RESULTS / ("gd_adapter" if not args.limit else "gd_adapter_test")
    info = json.load(open(adapter / "train_info.json"))
    m = OptionScorer(info["model"], train=False, adapter=str(adapter))
    names = None
    for task in TASKS:
        lab = labels(task)
        desc = descriptions(task, "N")  # soli nomi: condizione a zero etichette
        tests = test_set(task)[:args.limit or None]
        ords = orders(task, lab, RECIPE["eval_orders"])
        probs = np.zeros((len(tests), len(lab)))
        per_order = []
        t0 = time.perf_counter()
        for o in ords:
            idx = [lab.index(l) for l in o]
            preds = []
            with torch.no_grad():
                for i in range(0, len(tests), 8):
                    chunk = tests[i:i + 8]
                    s = m.scores([m.encode(INSTRUCTION_EVAL, r["text"], [desc[l] for l in o]) for r in chunk])
                    p = torch.softmax(s, -1).float().cpu().numpy()
                    for b in range(len(chunk)):
                        probs[i + b, idx] += p[b, :len(o)] / len(ords)
                        preds.append(o[int(p[b, :len(o)].argmax())])
            per_order.append(preds)
        wall = time.perf_counter() - t0
        rows = []
        for j, r in enumerate(tests):
            rows.append(dict(example_id=r["id"], split=task, gold_label=r["label"], predicted_label=lab[int(probs[j].argmax())],
                             probs=probs[j].tolist(), status="ok", order_predictions=[po[j] for po in per_order]))
        met = evaluate(rows, lab)
        agree = float(np.mean([len(set(po[j] for po in per_order)) == 1 for j in range(len(tests))]))
        met.update(order_agreement=agree, wall_s=round(wall, 1),
                   single_order_macro_f1=[evaluate([dict(rr, predicted_label=po[j]) for j, rr in enumerate(rows)], lab)["macro_f1"]
                                          for po in per_order])
        config = dict(kind="general_decision", family="general_decision", system=f"{info['model']}-gd", task=task, labels="N",
                      perm=0, shots="0", subset="full", repeat=0, adapter_train=info, instruction=INSTRUCTION_EVAL,
                      orders=len(ords), marker=info["marker"])
        rid = new_run_id(f"gd-{info['model']}-{task}-N")
        save_run(rid, config, rows, met)
        print(json.dumps({"run_id": rid, "macro_f1": round(met["macro_f1"], 4), "order_agreement": round(agree, 3),
                          "single_order": [round(x, 4) for x in met["single_order_macro_f1"]]}), flush=True)


def baseline(args):
    """Punto di partenza senza addestramento: sì/no per ogni (messaggio, categoria)."""
    import torch
    from transformers import AutoTokenizer
    mid = MODELS[args.model]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(mid)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_base(mid, torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    yes = [i for w in ("yes", "Yes") for i in tok(w, add_special_tokens=False)["input_ids"][:1]]
    no = [i for w in ("no", "No") for i in tok(w, add_special_tokens=False)["input_ids"][:1]]

    def prompt(text, name):
        q = (f"{INSTRUCTION_EVAL}\n\nMessage: {text}\nCategory: {name}\n"
             "Does this category correctly classify the message? Answer yes or no.")
        return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    for task in TASKS:
        lab = labels(task)
        desc = descriptions(task, "N")
        tests = test_set(task)[:args.limit or None]
        pairs = [(j, k, prompt(r["text"], desc[l])) for j, r in enumerate(tests) for k, l in enumerate(lab)]
        score = np.zeros((len(tests), len(lab)))
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(pairs), 64):
                chunk = pairs[i:i + 64]
                enc = tok([p for _, _, p in chunk], return_tensors="pt", padding=True).to(dev)
                try:
                    logits = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
                except TypeError:
                    logits = model(**enc, use_cache=False).logits[:, -1].float()
                lp = torch.log_softmax(logits, -1)
                s = torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)
                for (j, k, _), v in zip(chunk, s.cpu().numpy()):
                    score[j, k] = v
        wall = time.perf_counter() - t0
        p = np.exp(score - score.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        rows = [dict(example_id=r["id"], split=task, gold_label=r["label"], predicted_label=lab[int(p[j].argmax())],
                     probs=p[j].tolist(), status="ok") for j, r in enumerate(tests)]
        met = evaluate(rows, lab)
        met.update(wall_s=round(wall, 1), pairs=len(pairs))
        config = dict(kind="pointwise_zero_shot", family="generalist", system=f"{args.model}-pointwise", task=task,
                      labels="N", perm=0, shots="0", subset="full", repeat=0, instruction=INSTRUCTION_EVAL, model_id=mid)
        rid = new_run_id(f"pw-{args.model}-{task}-N")
        save_run(rid, config, rows, met)
        print(json.dumps({"run_id": rid, "macro_f1": round(met["macro_f1"], 4), "wall_s": round(wall, 1)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "eval", "baseline"])
    ap.add_argument("--model", choices=list(MODELS), default="qwen3.5-9b")
    ap.add_argument("--limit", type=int, default=0, help="solo per prove del codice")
    a = ap.parse_args()
    {"train": train, "eval": evaluate_trained, "baseline": baseline}[a.step](a)


if __name__ == "__main__":
    main()
