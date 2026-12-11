"""LoRA fine-tuning. Usage: python lora.py stage [stage ...]

A job trains one adapter and scores its evaluation set with the same prompt it was trained on:
  split tune: train on a premise-grouped sample of n_train pairs of the CV pool, evaluate on the
              tuning-set sample of run.py (all LoRA choices are made here);
  split fold: train on a sample of that fold's training part, evaluate on the held-out fold
              (the folds of projects 1 and 2); the adapter is kept for the robustness tests.

The loss is the conditional LM loss of the slides, -log p(response | prompt), on the answer tokens
("answer", default) or, as in the course's script, on every token of the chat ("all"). Training
uses our own loop instead of trl's SFTTrainer so that the loss mask, the evaluation curve and the
time and memory measurements are explicit. Outputs: results/lora/<key>.json (metrics, curve),
results/preds/<key>.npz (per-item option log-probabilities) and, for fold jobs, lora/<key>/.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model

import run
from llm import prompts as P
from llm.data import subsample_premises
from llm.lm import LM

OUT = run.RESULTS / "lora"
TARGETS = {"attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
           "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
# Starting point: the course's settings (r 8, alpha 16, dropout 0.05, attention projections,
# lr 2e-4, 1 epoch) with the answer-only loss and the framing chosen in Q1.
BASE = dict(model="qwen2.5-0.5b", framing="yesno", r=8, alpha=16, dropout=0.05, targets="attn", lr=2e-4,
            epochs=1, batch_size=32, n_train=16000, loss="answer", warmup=0.03, seed=0)
CURVE_N, CURVE_POINTS = 600, 8
FINAL = dict(r=32, alpha=64, targets="all")        # from lora2 at 64k pairs: 84.7 vs 83.9 (attention only), 83.0 (base)


def job(split, **changes):
    return dict(BASE, **changes, split=split)


def stages():
    s = {}
    T = run.TUNE
    seeds = run.SEEDS
    # Q2 step 1: one change at a time from the base, 3 seeds each
    changes = [{}, dict(r=2, alpha=4), dict(r=32, alpha=64), dict(r=128, alpha=256), dict(r=32, alpha=16),
               dict(targets="all"), dict(lr=5e-5), dict(lr=1e-4), dict(lr=5e-4), dict(lr=1e-3),
               dict(epochs=2), dict(epochs=3), dict(loss="all"), dict(dropout=0.1), dict(batch_size=64),
               dict(framing="letter"), dict(framing="word")]
    s["lora1"] = [job(T, seed=sd, **c) for c in changes for sd in seeds]
    # training-set size (the cost axis), base settings
    s["lorasize"] = [job(T, seed=sd, n_train=n) for n in (1000, 4000, 64000, 256000) for sd in seeds]
    # Q2 step 2: training size mattered far more than any single setting (16k -> 256k pairs: +3.4 pp;
    # every one-at-a-time change within 0.7 pp of the base), so the best changes are combined at 64k
    s["lora2"] = [job(T, seed=sd, n_train=64000, **c) for c in
                  ({}, dict(r=32, alpha=64), dict(r=32, alpha=64, targets="all"), dict(r=32, alpha=64, framing="letter"))
                  for sd in seeds]
    # Q3: the chosen setting trained on each fold's whole training part (about 282k pairs), scored on
    # the held-out fold; the adapters of fold 0 (seeds 0-2) are reused for the robustness tests
    s["lora-cv"] = [job({"name": "fold", "seed": sd, "fold": f}, **FINAL, n_train=10**9, seed=sd)
                    for sd in seeds for f in range(run.K)]
    # blog post: how the shortcut grows with the data. The chosen setting on fold 0 (CV seeds 0-2) with
    # fewer pairs; the full-fold adapters of lora-cv are the last point of the curve
    s["size-fold"] = [job({"name": "fold", "seed": sd, "fold": 0}, **FINAL, n_train=n, seed=sd)
                      for n in (1000, 4000, 16000, 64000) for sd in seeds]
    s["smoke"] = [job(T, n_train=640, seed=0)]
    s["rate"] = [job(T, n_train=8000, seed=0), job(T, n_train=8000, seed=0, batch_size=64)]
    return s


def examples(lm: LM, framing: str, prem, hyp, y, loss: str):
    answers = P.FRAMINGS[framing]["answers"]
    out = []
    for p, h, lab in zip(prem, hyp, y):
        msgs = P.messages(framing, p, h)
        prompt = lm.prompt_ids(msgs)
        ans = lm.answer_ids(msgs, answers[lab])
        ids = prompt + ans
        labels = ([-100] * len(prompt) if loss == "answer" else prompt) + ans
        out.append((ids, labels))
    return out


def batches(exs, batch_size, rng):
    """Shuffle, then sort by length within windows of 50 batches (less padding, still random)."""
    order = rng.permutation(len(exs))
    window = 50 * batch_size
    out = []
    for start in range(0, len(order), window):
        w = sorted(order[start:start + window], key=lambda i: len(exs[i][0]))
        out += [w[i:i + batch_size] for i in range(0, len(w), batch_size)]
    return [out[i] for i in rng.permutation(len(out))]


def collate(exs, rows, pad_id, device):
    """Left padding, so the answer tokens are the last positions of every row."""
    width = max(len(exs[i][0]) for i in rows)
    ids = torch.full((len(rows), width), pad_id)
    labels = torch.full((len(rows), width), -100)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for r, i in enumerate(rows):
        a, b = exs[i]
        ids[r, width - len(a):], labels[r, width - len(b):], mask[r, width - len(a):] = torch.tensor(a), torch.tensor(b), 1
    return ids.to(device), labels.to(device), mask.to(device)


def lm_loss(model, ids, labels, mask, answer_only: bool):
    """Mean -log p of the labelled tokens. With the answer-only loss only the last positions need
    logits (left padding), which avoids a (batch x length x vocabulary) float32 tensor."""
    if not answer_only:
        return model(input_ids=ids, attention_mask=mask, labels=labels).loss
    keep = int((labels != -100).sum(1).max()) + 1
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits[:, :-1].float()
    tgt = labels[:, -keep + 1:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)


def accuracy(lm, framing, prem, hyp, y):
    msgs = [P.messages(framing, p, h) for p, h in zip(prem, hyp)]
    lp = lm.score(msgs, list(P.FRAMINGS[framing]["answers"])).numpy()
    norm = lp - np.logaddexp.reduce(lp, 1, keepdims=True)
    return lp, float((lp.argmax(1) == y).mean()), float(-norm[np.arange(len(y)), y].mean())


def run_job(j, data: run.Data):
    torch.manual_seed(j["seed"])
    rng = np.random.default_rng(j["seed"])
    prem_all, hyp_all, y_all = (data.mnli["train"][c].to_numpy() for c in ("premise", "hypothesis", "label"))
    prem, hyp, y, idx, source = data.eval_set(j["split"])
    frac = min(1.0, j["n_train"] / len(source))
    tr = subsample_premises(data.groups, source, frac, j["seed"])
    lm = LM(j["model"])
    lm.tok.padding_side = "left"
    t0 = time.time()
    exs = examples(lm, j["framing"], prem_all[tr], hyp_all[tr], y_all[tr], j["loss"])
    cfg = LoraConfig(r=j["r"], lora_alpha=j["alpha"], lora_dropout=j["dropout"], target_modules=TARGETS[j["targets"]],
                     bias="none", task_type="CAUSAL_LM")
    lm.model = get_peft_model(lm.model, cfg)
    n_trainable = sum(p.numel() for p in lm.model.parameters() if p.requires_grad)
    params = [p for p in lm.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=j["lr"], weight_decay=0.0)
    steps_per_epoch = math.ceil(len(exs) / j["batch_size"])
    total = steps_per_epoch * j["epochs"]
    warm = max(1, int(j["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / (total - warm))))
    curve_at = set(np.linspace(0, total, CURVE_POINTS + 1).astype(int)[1:])
    c_prem, c_hyp, c_y = prem[:CURVE_N], hyp[:CURVE_N], y[:CURVE_N]
    tr_c = tr[:CURVE_N]
    curve, losses, step, tokens = [], [], 0, 0
    torch.cuda.reset_peak_memory_stats()
    t_train = 0.0
    for epoch in range(j["epochs"]):
        lm.model.train()
        for rows in batches(exs, j["batch_size"], rng):
            t = time.time()
            ids, labels, mask = collate(exs, rows, lm.tok.pad_token_id, lm.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lm_loss(lm.model, ids, labels, mask, j["loss"] == "answer")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t_train += time.time() - t
            losses.append(loss.item())
            tokens += int(mask.sum())
            step += 1
            if step in curve_at:
                lm.model.eval()
                _, acc, nll = accuracy(lm, j["framing"], c_prem, c_hyp, c_y)
                _, tr_acc, tr_nll = accuracy(lm, j["framing"], prem_all[tr_c], hyp_all[tr_c], y_all[tr_c])
                curve.append(dict(step=step, epoch=round(step / steps_per_epoch, 2), train_loss=float(np.mean(losses[-50:])),
                                  heldout_acc=acc, heldout_nll=nll, train_acc=tr_acc, train_nll=tr_nll))
                print(json.dumps(curve[-1]), flush=True)
                lm.model.train()
    peak_train = torch.cuda.max_memory_allocated() / 2**30
    lm.model.eval()
    t = time.time()
    lp, acc, nll = accuracy(lm, j["framing"], prem, hyp, y)
    t_eval = time.time() - t
    from sklearn.metrics import f1_score
    m = dict(accuracy=acc, nll=nll, macro_f1=float(f1_score(y, lp.argmax(1), average="macro")),
             n=int(len(y)), n_train=int(len(tr)), n_trainable=int(n_trainable), steps=step, curve=curve,
             train_seconds=round(t_train, 1), train_examples_per_s=round(len(exs) * j["epochs"] / t_train, 1),
             train_tokens=tokens, eval_seconds=round(t_eval, 1), seconds_total=round(time.time() - t0, 1),
             peak_train_gb=round(peak_train, 2), gpu=torch.cuda.get_device_name(0),
             pred_dist=np.bincount(lp.argmax(1), minlength=3).tolist())
    return m, dict(idx=idx.astype(np.int32), logp=lp.astype(np.float32)), lm


def main(names):
    all_stages = stages()
    jobs = [j for n in names for j in all_stages[n]]
    OUT.mkdir(parents=True, exist_ok=True)
    (run.RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    (run.RESULTS / "locks").mkdir(parents=True, exist_ok=True)
    data = None
    for j in jobs:
        k = run.key(j)
        if (OUT / f"{k}.json").exists() or not run.claim(run.RESULTS / "locks" / k):
            continue
        try:
            data = data or run.Data()
            m, out, lm = run_job(j, data)
            np.savez_compressed(run.RESULTS / "preds" / f"{k}.npz", **out)
            if j["split"]["name"] == "fold":
                lm.model.save_pretrained(Path("lora") / k)
                lm.tok.save_pretrained(Path("lora") / k)
            (OUT / f"{k}.json").write_text(json.dumps(dict(job=run.canonical(j), **m)))
            print(k, json.dumps({x: m[x] for x in ("accuracy", "train_seconds", "train_examples_per_s", "peak_train_gb")}),
                  {x: j[x] for x in BASE if j[x] != BASE[x]}, flush=True)
            del lm
            torch.cuda.empty_cache()
        except Exception as e:          # one failing job must not stop the worker; it is retried on the next run
            import traceback
            traceback.print_exc()
            print("FAILED", k, json.dumps(run.canonical(j)), repr(e), flush=True)
            torch.cuda.empty_cache()
        finally:
            (run.RESULTS / "locks" / k).unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1:])
