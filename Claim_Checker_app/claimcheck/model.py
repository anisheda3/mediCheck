"""The one language model of the system: Qwen3-4B-Instruct-2507 with the fine-tuned contrastive LoRA judge adapter.

* Judge agent     : the model WITH the adapter, scoring the three answers SUPPORT / CONTRADICT / NEI (log-probabilities).
* Evidence agent  : the same model with the adapter switched off, scoring "Yes" for every sentence of an abstract.
* Explainer       : the same model with the adapter switched off, generating two plain-English sentences.

Scores are read from the model's own token probabilities (no free text is parsed), exactly as in the notebook, and every
call is cached on disk under the notebook's own key (model + adapter + prompt). The app reads the notebook's caches, so the
300 frozen test claims are answered without running the model; anything new is computed and cached in data/cache/.

The model is loaded only when a call is not cached. On a GPU with less than ~12 GB (e.g. an 8 GB laptop GPU) part of the
fp16 model is kept in CPU RAM and streamed to the GPU (same results, slower); on a Colab T4 it fits entirely.
"""
import hashlib
import json
import threading
from functools import lru_cache
from pathlib import Path

from . import config

_lock = threading.RLock()
_state = {"model": None, "where": "not loaded"}


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.LLM_NAME)


def chat(system: str, user: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tokenizer().apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@lru_cache(maxsize=1)
def adapter_hash() -> str:
    return hashlib.sha1((config.ADAPTER_DIR / "adapter_model.safetensors").read_bytes()).hexdigest()[:10]


def device():
    import torch
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model():
    """Qwen3-4B (fp16) + the all-CV LoRA adapter. Whole model on the GPU when it fits, else GPU + CPU offload."""
    with _lock:
        if _state["model"] is not None:
            return _state["model"]
        import torch
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
        if not torch.cuda.is_available():
            base = AutoModelForCausalLM.from_pretrained(config.LLM_NAME, dtype=torch.bfloat16, device_map={"": "cpu"}).eval()
            model = PeftModel.from_pretrained(base, str(config.ADAPTER_DIR)).eval()
            _state.update(model=model, where="CPU (slow)")
            return model
        total = torch.cuda.get_device_properties(0).total_memory / 2**30; name = torch.cuda.get_device_name(0)
        if total >= 12 and not config.GPU_MEMORY_GB:                       # e.g. a Colab T4: the whole model on the GPU
            base = AutoModelForCausalLM.from_pretrained(config.LLM_NAME, dtype=torch.float16, device_map={"": 0}).eval()
            model = PeftModel.from_pretrained(base, str(config.ADAPTER_DIR)).eval()
            _state.update(model=model, where=f"GPU ({name})")
            return model
        # Smaller GPU (e.g. 8 GB): build the model in RAM, then place it ourselves. The embeddings, the final norm and as many
        # decoder layers as fit go on the GPU; the other layers stay in RAM and are streamed to the GPU to run (accelerate
        # offload). Every block gets its own device hook, so calling the inner decoder (as the scorer does) works too.
        from accelerate import dispatch_model
        budget = config.GPU_MEMORY_GB or max(total - 1.8, 1.0)
        base = AutoModelForCausalLM.from_pretrained(config.LLM_NAME, dtype=torch.float16, device_map={"": "cpu"}).eval()
        model = PeftModel.from_pretrained(base, str(config.ADAPTER_DIR)).eval()
        layers = base.model.layers
        per_layer = sum(p.numel() * p.element_size() for p in layers[0].parameters()) / 2**30
        fixed = base.get_input_embeddings().weight.numel() * 2 / 2**30 + 0.4                 # embeddings (tied head) + margin
        n_gpu = max(0, min(len(layers), int((budget - fixed) / per_layer)))
        p = "base_model.model."
        device_map = {p + "model.embed_tokens": 0, p + "model.norm": 0, p + "model.rotary_emb": 0, p + "lm_head": 0,
                      **{f"{p}model.layers.{i}": (0 if i < n_gpu else "cpu") for i in range(len(layers))}}
        model = dispatch_model(model, device_map=device_map, main_device=0)
        _state.update(model=model, where=f"GPU {n_gpu}/{len(layers)} layers + {len(layers) - n_gpu} streamed from RAM ({name}, {total:.1f} GiB)")
        return model


def status() -> str:
    return _state["where"]


class ChoiceScorer:
    """log P(answer | prompt) for a fixed set of answers, with a disk cache keyed like the notebook's."""

    def __init__(self, name: str, cache_files: list, write_file: Path, adapter_on: bool):
        self.name, self.adapter_on, self.write_file, self.cache = name, adapter_on, write_file, {}
        for f in cache_files + [write_file]:
            if Path(f).exists():
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            k, v = json.loads(line); self.cache[k] = v
                        except ValueError:
                            pass                        # a line cut off by a disconnect
        self.hits = self.misses = 0

    def key(self, prompt: str, choices: list) -> str:
        return hashlib.sha1(json.dumps([self.name, prompt, choices]).encode()).hexdigest()

    def _store(self, key, val):
        self.cache[key] = val
        self.write_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.write_file, "a", encoding="utf-8") as f: f.write(json.dumps([key, val]) + "\n")

    def _context(self, model):
        import contextlib
        return contextlib.nullcontext() if self.adapter_on else model.disable_adapter()

    def score(self, prompt: str, choices: list) -> list:
        """Multi-token answers (the judge): the prompt is run once and each answer continues from its KV cache."""
        k = self.key(prompt, choices)
        if k in self.cache:
            self.hits += 1; return self.cache[k]
        import torch
        with _lock, torch.no_grad():
            self.misses += 1; model = load_model(); tok = tokenizer(); dev = device()
            with self._context(model):
                base = model.get_base_model(); dec, head = base.get_decoder(), base.get_output_embeddings()
                p_ids = tok(prompt, add_special_tokens=False).input_ids
                c_ids = [tok(c, add_special_tokens=False).input_ids for c in choices]
                out = dec(input_ids=torch.tensor([p_ids], device=dev), use_cache=True)
                first = torch.log_softmax(head(out.last_hidden_state[0, -1]).float(), -1)
                res = [float(first[c[0]]) for c in c_ids]
                m = max(len(c) for c in c_ids) - 1
                if m > 0:
                    cache = out.past_key_values; cache.batch_repeat_interleave(len(c_ids))
                    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
                    inp = torch.tensor([c[:-1] + [pad] * (m - len(c) + 1) for c in c_ids], device=dev)
                    h = dec(input_ids=inp, past_key_values=cache, use_cache=False).last_hidden_state
                    for i, c in enumerate(c_ids):
                        if len(c) > 1:
                            lp = torch.log_softmax(head(h[i, :len(c) - 1]).float(), -1)
                            res[i] += float(lp[torch.arange(len(c) - 1, device=lp.device), torch.tensor(c[1:], device=lp.device)].sum())
            self._store(k, res)
        return res

    def score_next_token(self, prompts: list, choices: list, bs: int = 16) -> list:
        """Single-token answers (the evidence agent's Yes / No), batched over the prompts that are not cached."""
        keys = [self.key(p, choices) for p in prompts]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        self.hits += len(prompts) - len(todo)
        if todo:
            import torch
            with _lock, torch.no_grad():
                self.misses += len(todo); model = load_model(); tok = tokenizer(); dev = device()
                c_ids = [tok(c, add_special_tokens=False).input_ids[0] for c in choices]
                enc = {i: tok(prompts[i], add_special_tokens=False).input_ids for i in todo}
                todo.sort(key=lambda i: len(enc[i]))
                with self._context(model):
                    base = model.get_base_model(); dec, head = base.get_decoder(), base.get_output_embeddings()
                    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
                    for b in range(0, len(todo), bs):
                        idx = todo[b:b + bs]; L = max(len(enc[i]) for i in idx)
                        ids = torch.tensor([enc[i] + [pad] * (L - len(enc[i])) for i in idx], device=dev)
                        att = torch.tensor([[1] * len(enc[i]) + [0] * (L - len(enc[i])) for i in idx], device=dev)
                        h = dec(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                        last = torch.tensor([len(enc[i]) - 1 for i in idx], device=h.device)
                        logp = torch.log_softmax(head(h[torch.arange(len(idx), device=h.device), last]).float(), -1)
                        for j, i in enumerate(idx): self._store(keys[i], [float(logp[j, c]) for c in c_ids])
        return [self.cache[k] for k in keys]


@lru_cache(maxsize=1)
def judge_scorer() -> ChoiceScorer:
    ah = adapter_hash(); d = config.ADAPTER_DIR.name
    fname = f"cache_{config.ADAPTER_KEY}_{d}_{ah}.jsonl"
    return ChoiceScorer(f"{config.ADAPTER_KEY}:{d}:{ah}", [config.ARTEFACTS_DIR / fname], config.CACHE_DIR / fname, adapter_on=True)


@lru_cache(maxsize=1)
def evidence_scorer() -> ChoiceScorer:
    return ChoiceScorer(config.LLM_NAME, [config.ARTEFACTS_DIR / "cache_qwen3-4b.jsonl"], config.CACHE_DIR / "cache_qwen3-4b.jsonl",
                        adapter_on=False)


_GEN = {"cache": None}


def _gen_cache() -> dict:
    if _GEN["cache"] is None:
        _GEN["cache"] = {}
        f = config.CACHE_DIR / "generations.jsonl"
        if f.exists():
            for line in open(f, encoding="utf-8"):
                try:
                    k, v = json.loads(line); _GEN["cache"][k] = v
                except ValueError:
                    pass
    return _GEN["cache"]


def generate(prompt: str, max_new_tokens: int = 90) -> str:
    """Greedy generation with the adapter switched off (the explainer), cached on disk."""
    k = hashlib.sha1(json.dumps([config.LLM_NAME, "generate", max_new_tokens, prompt]).encode()).hexdigest()
    cache = _gen_cache()
    if k in cache:
        return cache[k]
    import torch
    with _lock, torch.no_grad():
        model = load_model(); tok = tokenizer()
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device())
        with model.disable_adapter():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    cache[k] = text
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.CACHE_DIR / "generations.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps([k, text]) + "\n")
    return text
