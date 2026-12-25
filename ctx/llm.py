"""One small local chat model, behind one small interface.

    llm = get_llm()
    llm.chat([{"role": "user", "content": "Hello"}]).text

The default is Qwen3-1.7B. It needs about 3.5 GB of memory and no API key. Set CTX_MODEL
to use another Hugging Face chat model:

    CTX_MODEL=Qwen/Qwen3-0.6B uv run jupyter lab      # 8 GB laptop
    CTX_MODEL=Qwen/Qwen3-4B   uv run jupyter lab      # 16 GB or more

Greedy decoding is the default, so a call gives the same answer each time. Greedy answers
are stored in `data/llm_cache/`. The second run of a notebook is therefore fast. Each stored
answer keeps the time of the call that produced it, so a latency in a table is a real one.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "llm_cache"
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"


@dataclass
class Reply:
    text: str
    n_in: int                       # prompt tokens
    n_out: int                      # generated tokens
    seconds: float                  # wall-clock time of the original call
    tool_calls: list = field(default_factory=list)
    cached: bool = False


TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict]:
    """Every <tool_call> block that contains a JSON object with a name."""
    calls = []
    for raw in TOOL_RE.findall(text):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", {})
            calls.append({"name": obj["name"], "arguments": args if isinstance(args, dict) else {}})
    return calls


class LLM:
    def __init__(self, name: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()
        CACHE.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(CACHE / (name.replace("/", "--") + ".sqlite"))
        self.db.execute("create table if not exists c (k text primary key, v text)")

    # -- rendering ---------------------------------------------------------------

    def render(self, messages, tools=None, think=False, prefill="") -> str:
        """The exact string that the model reads. Print it when a prompt surprises you."""
        s = self.tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=think)
        return s + prefill

    def count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    # -- generation --------------------------------------------------------------

    def chat(self, messages, **kw) -> Reply:
        return self.chat_many([messages], **kw)[0]

    def chat_many(self, batch, tools=None, max_tokens=256, temperature=0.0, seed=0,
                  think=False, prefill="", batch_size=16) -> list[Reply]:
        """Answer many conversations. Greedy unless temperature > 0."""
        if batch and isinstance(batch[0], dict):
            batch = [batch]
        prompts = [self.render(m, tools, think, prefill) for m in batch]
        out: list[Reply | None] = [None] * len(prompts)
        keys = [hashlib.sha256(json.dumps([p, max_tokens, temperature,
                                           seed if temperature else 0]).encode()).hexdigest()
                for p in prompts]
        todo = []
        for i, k in enumerate(keys):
            row = self.db.execute("select v from c where k=?", (k,)).fetchone()
            if row:
                out[i] = self._reply(prefill, cached=True, **json.loads(row[0]))
            else:
                todo.append(i)
        todo.sort(key=lambda i: len(prompts[i]))            # less padding per batch
        for s in range(0, len(todo), batch_size):
            idx = todo[s:s + batch_size]
            for i, r in zip(idx, self._generate([prompts[i] for i in idx], max_tokens,
                                                temperature, seed + s)):
                self.db.execute("insert or replace into c values (?,?)", (keys[i], json.dumps(r)))
                out[i] = self._reply(prefill, **r)
            self.db.commit()
        return out

    def _reply(self, prefill, text, n_in, n_out, seconds, cached=False) -> Reply:
        full = prefill + text
        clean = THINK_RE.sub("", full).strip()
        return Reply(TOOL_RE.sub("", clean).strip() if TOOL_RE.search(clean) else clean,
                     n_in, n_out, seconds, parse_tool_calls(full), cached)

    def _generate(self, prompts, max_tokens, temperature, seed) -> list[dict]:
        import torch
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       add_special_tokens=False).to(self.device)
        torch.manual_seed(seed)
        kw = dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=0) if temperature \
            else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = self.model.generate(**enc, max_new_tokens=max_tokens,
                                      pad_token_id=self.tok.pad_token_id, **kw)
        dt = (time.perf_counter() - t0) / len(prompts)
        gen = gen[:, enc["input_ids"].shape[1]:].tolist()
        res = []
        for i, ids in enumerate(gen):
            stop = {self.tok.eos_token_id, self.tok.pad_token_id}
            n = next((j for j, t in enumerate(ids) if t in stop), len(ids))
            res.append(dict(text=self.tok.decode(ids[:n], skip_special_tokens=True),
                            n_in=int(enc["attention_mask"][i].sum()), n_out=n, seconds=dt))
        return res

    # -- scoring -----------------------------------------------------------------

    def choose(self, messages, options, prefill=""):
        """Log-probability of each option as the complete answer. Returns a list of floats.

        This makes a classifier from a language model. The answer is always one of the
        options, because the model never gets the chance to write anything else.
        """
        return self.choose_many([messages], options, prefill)[0]

    def choose_many(self, batch, options, prefill=""):
        """The model reads each prompt one time. All options then share its KV cache."""
        import torch
        opts = [self.tok(o, add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
                for o in options]
        width = max(map(len, opts))
        ids = torch.tensor([o + [self.tok.pad_token_id] * (width - len(o)) for o in opts])
        real = torch.tensor([[1] * len(o) + [0] * (width - len(o)) for o in opts])
        result = []
        for m in batch:
            text = self.render(m, prefill=prefill)
            key = hashlib.sha256(json.dumps(["choose", text, list(options)]).encode()).hexdigest()
            row = self.db.execute("select v from c where k=?", (key,)).fetchone()
            if row:
                result.append(json.loads(row[0]))
                continue
            p = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            with torch.no_grad():
                first = self.model(p.to(self.device), use_cache=True, logits_to_keep=1)
                kv = first.past_key_values
                kv.batch_repeat_interleave(len(opts))
                mask = torch.cat([torch.ones(len(opts), p.shape[1], dtype=torch.long), real], 1)
                rest = self.model(ids.to(self.device), cache=kv,
                                  attention_mask=mask.to(self.device)).logits
            logits = torch.cat([first.logits.expand(len(opts), -1, -1), rest[:, :-1]], 1)
            lp = logits.float().log_softmax(-1).cpu().gather(2, ids[..., None])[..., 0]
            scores = (lp * real).sum(1).tolist()
            self.db.execute("insert or replace into c values (?,?)", (key, json.dumps(scores)))
            self.db.commit()
            result.append(scores)
        return result


_LOADED: dict[str, LLM] = {}


def get_llm(name: str | None = None) -> LLM:
    """Load a model one time, then return the same object."""
    name = name or os.environ.get("CTX_MODEL", DEFAULT_MODEL)
    if name not in _LOADED:
        _LOADED[name] = LLM(name)
    return _LOADED[name]
