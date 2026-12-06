"""A chat LLM used as a classifier, in two ways.

score():    the probability of each complete answer string given the prompt (one forward pass
            over prompt + answer for every option). The prediction is the most probable option,
            so every item gets a valid label, and the scores are probabilities we can calibrate
            and threshold. This is the "constrained decoder" of the tutorial slides, reduced to
            a closed list of answers.
generate(): the tutorial's route: decode a free response (greedy or sampled) and parse it.

An option's score is log p(answer tokens + end-of-turn token | prompt), so "neutral" means the
response is exactly "neutral", not a response that merely starts with it.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODELS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "llama3.2-1b": "meta-llama/Llama-3.2-1B-Instruct",
    "llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "olmo2-1b": "allenai/OLMo-2-0425-1B-Instruct",
    # newer Qwen generations, for a check that the Q1 picture does not depend on the generation
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
}


# Inference runs with float32 weights and TF32 matrix products. In bfloat16 (the course's choice) an
# item's option log-probabilities changed by up to 1.1 nats (0.11 in probability) with the padding of
# the batch it fell in, and 1.6% of predictions flipped (test_lm.py); with TF32 the largest change
# against full float32 is 0.02 nats, at twice bfloat16's time on the A40.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class LM:
    def __init__(self, name: str, adapter: str | None = None, device: str = "cuda", dtype=torch.float32):
        mid = MODELS.get(name, name)
        self.tok = AutoTokenizer.from_pretrained(adapter or mid)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.to(device).eval()
        self.device = device

    # ---- prompts -------------------------------------------------------------------------
    def _ids(self, messages, generation_prompt: bool) -> list[int]:
        # enable_thinking=False: Qwen3's templates otherwise let the model reason before answering;
        # other templates ignore the variable
        out = self.tok.apply_chat_template(messages, add_generation_prompt=generation_prompt, tokenize=True,
                                           enable_thinking=False)
        if hasattr(out, "keys"):          # BatchEncoding in transformers 5
            out = out["input_ids"]
        if hasattr(out, "tolist"):
            out = out.tolist()
        return out[0] if out and isinstance(out[0], list) else list(out)

    def prompt_ids(self, messages) -> list[int]:
        return self._ids(messages, True)

    def answer_ids(self, messages, answer: str) -> list[int]:
        """Tokens of the assistant turn `answer` up to and including its end-of-turn marker."""
        prompt = self._ids(messages, True)
        full = self._ids(messages + [{"role": "assistant", "content": answer}], False)
        if full[:len(prompt)] != prompt:
            raise ValueError("chat template is not prefix-consistent; cannot score answers")
        suffix = full[len(prompt):]
        while suffix and not self.tok.decode(suffix[-1:]).strip():
            suffix = suffix[:-1]          # drop a trailing newline after the end-of-turn token
        return suffix

    # ---- scoring -------------------------------------------------------------------------
    @torch.inference_mode()
    def score(self, prompts: list[list[dict]], answers: list[str], tokens_per_batch: int = 8000,
              attention_budget: float = 1.2e7) -> torch.Tensor:
        """log p(answer_k | prompt_i), shape (n, K).

        Each prompt is run once; its key/value cache is then copied K times and the answers'
        remaining tokens are run on top, so the cost is about one forward pass per item instead of
        K. Same numbers as score_full up to rounding (checked by test_lm.py). Answers' tokens
        are computed once from the first prompt (they depend on the template, not the content)."""
        if getattr(self, "no_cache_copy", False):
            return self.score_full(prompts, answers, tokens_per_batch=2 * tokens_per_batch)
        suffixes = [self.answer_ids(prompts[0], a) for a in answers]
        n, k = len(prompts), len(answers)
        width_s = max(map(len, suffixes))
        all_ids = [self.prompt_ids(p) for p in prompts]
        order = sorted(range(n), key=lambda i: len(all_ids[i]))
        out = torch.empty(n, k)
        first = torch.tensor([s[0] for s in suffixes], device=self.device)
        # rest[k] = suffix_k[1:] right-padded; inputs are suffix_k[:-1] (the tokens that predict them)
        inp = torch.full((k, width_s - 1), self.tok.pad_token_id, device=self.device)
        tgt = torch.zeros((k, width_s - 1), dtype=torch.long, device=self.device)
        tmask = torch.zeros((k, width_s - 1), device=self.device)
        for j, s in enumerate(suffixes):
            if len(s) > 1:
                inp[j, :len(s) - 1] = torch.tensor(s[:-1])
                tgt[j, :len(s) - 1] = torch.tensor(s[1:])
                tmask[j, :len(s) - 1] = 1
        start = 0
        while start < n:
            try:
                start = self._score_batch(start, n, order, all_ids, tokens_per_batch, attention_budget, out, k, width_s,
                                          first, inp, tgt, tmask)
            except AttributeError as e:        # hybrid models (Qwen3.5: linear-attention layers) cannot copy
                if "batch_repeat_interleave" not in str(e):   # their cache: score each answer in full instead
                    raise
                self.no_cache_copy = True
                return self.score_full(prompts, answers, tokens_per_batch=2 * tokens_per_batch)
            except torch.OutOfMemoryError:      # the GPU is shared: halve the batch and retry
                torch.cuda.empty_cache()
                if tokens_per_batch < 500:
                    raise
                tokens_per_batch, attention_budget = tokens_per_batch // 2, attention_budget / 2
                print(f"[score: out of memory, token budget now {tokens_per_batch}]", flush=True)
        return out

    def _score_batch(self, start, n, order, all_ids, tokens_per_batch, attention_budget, out, k, width_s, first, inp, tgt,
                     tmask):
        if True:
            end = start + 1
            # batch size limited by tokens (activations) and by tokens x width (attention matrices)
            while end < n and (end - start + 1) * len(all_ids[order[end]]) <= tokens_per_batch \
                    and (end - start + 1) * len(all_ids[order[end]]) ** 2 <= attention_budget:
                end += 1
            rows = order[start:end]
            width = len(all_ids[rows[-1]])
            ids = torch.full((len(rows), width), self.tok.pad_token_id)
            mask = torch.zeros_like(ids)
            for r, i in enumerate(rows):
                ids[r, width - len(all_ids[i]):] = torch.tensor(all_ids[i])
                mask[r, width - len(all_ids[i]):] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            o = self.model(input_ids=ids, attention_mask=mask, use_cache=width_s > 1, logits_to_keep=1)
            lp = torch.log_softmax(o.logits[:, -1].float(), -1)[:, first]          # (b, K)
            if width_s > 1:
                b = len(rows)
                cache = o.past_key_values
                cache.batch_repeat_interleave(k)
                s_ids = inp.repeat(b, 1)                                            # (b*K, L)
                s_mask = torch.cat([mask.repeat_interleave(k, 0), (inp != -1).long().repeat(b, 1)], 1)
                o2 = self.model(input_ids=s_ids, attention_mask=s_mask, past_key_values=cache)
                lp2 = torch.log_softmax(o2.logits.float(), -1).gather(-1, tgt.repeat(b, 1)[..., None])[..., 0]
                lp = lp + (lp2 * tmask.repeat(b, 1)).sum(1).view(b, k)
            out[torch.tensor(rows)] = lp.cpu()
        return end

    @torch.inference_mode()
    def score_full(self, prompts: list[list[dict]], answers: list[str], tokens_per_batch: int = 48000) -> torch.Tensor:
        """Reference implementation of score() (one sequence per prompt and answer). Answers' tokens are computed once from the
        first prompt (they depend on the template, not on the content). Sequences are sorted by
        length and batched by a token budget, so padding is small; the result is in input order."""
        suffixes = [self.answer_ids(prompts[0], a) for a in answers]
        n, k = len(prompts), len(answers)
        seqs, lens = [], []
        for p in prompts:
            ids = self.prompt_ids(p)
            seqs.extend(ids + s for s in suffixes)
            lens.extend(len(s) for s in suffixes)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        flat = torch.empty(len(seqs))
        start = 0
        while start < len(order):
            width = len(seqs[order[start]])
            end = start
            while end < len(order) and (end - start + 1) * len(seqs[order[end]]) <= tokens_per_batch:
                end += 1
            end = max(end, start + 1)
            chunk = order[start:end]
            width = len(seqs[chunk[-1]])
            ids = torch.full((len(chunk), width), self.tok.pad_token_id)
            mask = torch.zeros_like(ids)
            for row, i in enumerate(chunk):
                ids[row, width - len(seqs[i]):] = torch.tensor(seqs[i])
                mask[row, width - len(seqs[i]):] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            keep = max(lens[i] for i in chunk) + 1      # only the positions that predict answer tokens
            logits = self.model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits[:, :-1].float()
            logp = torch.log_softmax(logits, -1).gather(-1, ids[:, -keep + 1:, None])[..., 0]
            for row, i in enumerate(chunk):
                flat[i] = logp[row, -lens[i]:].sum().cpu()
            start = end
        return flat.view(n, k)

    # ---- free generation -----------------------------------------------------------------
    @torch.inference_mode()
    def generate(self, prompts: list[list[dict]], max_new_tokens: int = 20, temperature: float = 0.0,
                 top_p: float = 1.0, top_k: int = 0, seed: int = 0, batch_size: int = 64) -> list[str]:
        """Prompts are run sorted by length (less padding); the texts come back in input order.
        A sampled response therefore depends on the batch it fell in, but the seed fixes it."""
        set_seed(seed)
        all_ids = [self.prompt_ids(p) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: len(all_ids[i]))
        texts = [None] * len(prompts)
        for start in range(0, len(prompts), batch_size):
            rows = order[start:start + batch_size]
            batch = [all_ids[i] for i in rows]
            enc = self.tok.pad({"input_ids": batch}, padding=True, return_tensors="pt").to(self.device)
            kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k or None) if temperature > 0 \
                else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id, **kw)
            for i, t in zip(rows, self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                texts[i] = t
        return texts
