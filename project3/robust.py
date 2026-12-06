"""Robustness sets (Q4). Usage: python robust.py paraphrase | check

load(name) returns a DataFrame with premise, hypothesis, label (0 entailment, 1 neutral,
2 contradiction; for HANS 0 entailment, 1 non-entailment) and set-specific columns:
  snli                 SNLI test (image captions; a different domain, same labels)
  anli                 ANLI rounds 1-3 test (written to fool BERT/RoBERTa models trained on MNLI etc.)
  hans                 HANS evaluation set (McCoy et al., 2019): every hypothesis is built from the
                       premise's words, so lexical overlap does not indicate entailment
  para-<side>-<lex>    a balanced sample of validation_matched with the premise (side p) or the
                       hypothesis (side h) paraphrased by Dipper at lexical diversity <lex>
  para-orig            the same sample, unchanged (the reference for the paraphrase sets)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

DATA = Path("data")
PARA_N = 400            # per label, from validation_matched
LEX = (40, 80)          # Dipper lexical diversity (the course used 40); order diversity 20 as in the course


def load(name: str) -> pd.DataFrame:
    if name == "snli":
        df = load_dataset("stanfordnlp/snli")["test"].to_pandas()
        return df[df.label >= 0].reset_index(drop=True)
    if name == "anli":
        d = load_dataset("facebook/anli")
        return pd.concat([d[f"test_r{r}"].to_pandas().assign(round=r) for r in (1, 2, 3)], ignore_index=True)
    if name == "hans":
        return load_dataset("jhu-cogsci/hans", revision="refs/convert/parquet")["validation"].to_pandas()
    if name.startswith("para-"):
        df = pd.read_json(DATA / "paraphrases.jsonl", lines=True)
        if name == "para-orig":
            return df
        _, side, lex = name.split("-")
        col = "premise" if side == "p" else "hypothesis"
        return df.assign(**{col: df[f"{side}{lex}"]})
    raise ValueError(name)


def para_sample() -> pd.DataFrame:
    from llm.data import load_mnli
    df = load_mnli()["validation_matched"]
    rng = np.random.default_rng(2026)
    idx = np.concatenate([rng.choice(np.flatnonzero(df.label.to_numpy() == y), PARA_N, replace=False) for y in range(3)])
    return df.iloc[np.sort(idx)][["promptID", "premise", "hypothesis", "genre", "label"]].reset_index(names="val_idx")


def paraphrase(batch_size: int = 24):
    """Dipper (Krishna et al., 2023), batched; one sampled paraphrase per text and setting."""
    import torch
    from nltk.tokenize import sent_tokenize
    from transformers import T5ForConditionalGeneration, T5Tokenizer
    torch.manual_seed(0)
    tok = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
    model = T5ForConditionalGeneration.from_pretrained("kalpeshk2011/dipper-paraphraser-xxl", dtype=torch.float16).cuda().eval()
    df = para_sample()
    for side, col in (("p", "premise"), ("h", "hypothesis")):
        for lex in LEX:
            texts = [" ".join(t.split()) for t in df[col]]
            # Dipper paraphrases windows of up to 3 sentences; almost all MNLI texts are one window
            windows = [" ".join(sent_tokenize(t)[:3]) if len(sent_tokenize(t)) <= 3 else t for t in texts]
            inputs = [f"lexical = {100 - lex}, order = {100 - 20} <sent> {w} </sent>" for w in windows]
            outs = []
            for start in range(0, len(inputs), batch_size):
                enc = tok(inputs[start:start + batch_size], return_tensors="pt", padding=True).to("cuda")
                with torch.inference_mode():
                    o = model.generate(**enc, do_sample=True, top_p=0.75, max_length=512)
                outs += [" ".join(s.split()) for s in tok.batch_decode(o, skip_special_tokens=True)]
                print(side, lex, start + len(enc["input_ids"]), "/", len(inputs), flush=True)
            df[f"{side}{lex}"] = outs
    DATA.mkdir(exist_ok=True)
    df.to_json(DATA / "paraphrases.jsonl", orient="records", lines=True)


def check():
    """Does a paraphrase keep the meaning? Mutual entailment between original and paraphrase under a
    strong NLI model that is not one of our systems (DeBERTa-v3-large trained on MNLI, FEVER, ANLI,
    LingNLI and WANLI). A paraphrase counts as faithful when it entails and is entailed by the
    original. Also reports surface change (share of the original's word types missing)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    mid = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForSequenceClassification.from_pretrained(mid).cuda().eval()
    ent = model.config.label2id.get("entailment", 0)
    df = pd.read_json(DATA / "paraphrases.jsonl", lines=True)
    out = {}

    def p_ent(a, b):
        probs = []
        for s in range(0, len(a), 64):
            enc = tok(a[s:s + 64], b[s:s + 64], return_tensors="pt", padding=True, truncation=True).to("cuda")
            with torch.inference_mode():
                probs.append(torch.softmax(model(**enc).logits.float(), -1)[:, ent].cpu().numpy())
        return np.concatenate(probs)

    for side, col in (("p", "premise"), ("h", "hypothesis")):
        for lex in LEX:
            a, b = df[col].tolist(), df[f"{side}{lex}"].tolist()
            fwd, bwd = p_ent(a, b), p_ent(b, a)
            df[f"{side}{lex}_mutual"] = (fwd > 0.5) & (bwd > 0.5)
            words = lambda t: set(t.lower().split())
            df[f"{side}{lex}_changed"] = [1 - len(words(x) & words(y)) / max(1, len(words(x))) for x, y in zip(a, b)]
            out[f"{side}{lex}"] = dict(mutual_entailment=float(df[f"{side}{lex}_mutual"].mean()),
                                       words_changed=float(df[f"{side}{lex}_changed"].mean()),
                                       identical=float(np.mean([x == y for x, y in zip(a, b)])))
    df.to_json(DATA / "paraphrases.jsonl", orient="records", lines=True)
    Path("results").mkdir(exist_ok=True)
    (Path("results") / "paraphrase_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"paraphrase": paraphrase, "check": check}[sys.argv[1]]()
