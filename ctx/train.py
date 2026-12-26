"""A small training loop for causal language models. Notebook 06 builds it by hand."""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from ctx.embed import pick_device


def encode(tok, prompt: str, answer: str, mask_prompt=True):
    """Token ids and labels for one example. The label -100 means: no loss here."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, **NO_THINK)
    p = tok(text, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return p + a, ([-100] * len(p) if mask_prompt else p) + a


NO_THINK = {"enable_thinking": False}      # used by Qwen3 templates, ignored by the others


def collate(rows, pad):
    width = max(len(i) for i, _ in rows)
    ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in rows])
    labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in rows])
    mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in rows])
    return ids, labels, mask


def lm_loss(model, ids, labels, mask):
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
    return F.cross_entropy(logits.flatten(0, 1).float(), labels[:, 1:].flatten(), ignore_index=-100)


def fit(model, tok, data, epochs=3, lr=5e-5, batch_size=16, seed=0, log=None):
    """data: [(prompt, answer)]. Trains only the parameters with requires_grad."""
    dev = pick_device()
    rows = [encode(tok, p, a) for p, a in data]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = epochs * -(-len(rows) // batch_size)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * max(0.05, 1 - s / steps))
    rng, losses = random.Random(seed), []
    model.train()
    for _ in range(epochs):
        rng.shuffle(rows)
        for s in range(0, len(rows), batch_size):
            batch = [x.to(dev) for x in collate(rows[s:s + batch_size], tok.pad_token_id)]
            loss = lm_loss(model, *batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if log and len(losses) % log == 0:
                print(f"  step {len(losses):>4}/{steps}  loss {sum(losses[-log:]) / log:.3f}")
    model.eval()
    return losses


@torch.no_grad()
def answer(model, tok, prompts, max_new_tokens=24, batch_size=48):
    """Greedy answers to single-message prompts."""
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True, **NO_THINK) for p in prompts]
    out, side = [], tok.padding_side
    tok.padding_side = "left"
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tok.padding_side = side
    return [o.strip() for o in out]
