# %% md
# Notebook 15: Inside the transformer

Two questions that occur in many interviews:

1. Where does the KV cache live, and how do you see a hit or a miss?
2. Where do the weights of a LoRA fine-tuning go, and what stops the training from changing the
   pretrained weights?

You answer both by looking at a real model. It is small, and the notebook needs less than one minute.
Read [Prompt Caching](../book/prompts-and-rag.html#caching) and [Adapt the Model](../book/prompts-and-rag.html#adapt) in the book first.
# %%
import sys; sys.path.insert(0, "..")
import copy
import hashlib
import math

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ctx import record

NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).eval()
ids = tok("The KV cache is not a part of the weights. It belongs to one text.", return_tensors="pt").input_ids
print(model.model.layers[0])
# %% md
---
## Step 1: The cache is next to the model, and not in it

Read a text, and keep the cache. Then look for it in the parameters of the model.
# %%
def fingerprint(module):
    """One hash for each stored tensor of a module."""
    return {k: hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest() for k, v in module.state_dict().items()}


before = fingerprint(model)
with torch.no_grad(): out = model(ids, use_cache=True)
cache = out.past_key_values
keys, values = cache.layers[0].keys, cache.layers[0].values
print("layers with a cache :", len(cache.layers), "of", model.config.num_hidden_layers)
print("keys of layer 0     :", tuple(keys.shape), " = (texts, heads, tokens, numbers per head)")
print("in the state dict   :", any("cache" in k or "past" in k for k in model.state_dict()))
assert fingerprint(model) == before and keys.shape[2] == ids.shape[1]
record("ch15", layers=len(cache.layers), kv_heads=keys.shape[1], head_dim=keys.shape[3], tokens=ids.shape[1])
# %% md
Each layer has its own keys and values, with one place per token. The weights did not change. Two users
share the weights, but they never share a cache, except for an equal prefix.

One more token adds one place in each layer:
# %%
with torch.no_grad(): out = model(torch.tensor([[tok.eos_token_id]]), past_key_values=cache, use_cache=True)
print("tokens in the cache:", ids.shape[1], "->", out.past_key_values.layers[0].keys.shape[2])
# %% md
---
## Step 2: The correction is next to the frozen matrix

`LoRALinear` is the layer of notebook 07. Put it around `q_proj` and `v_proj` in each block.
# %%
class LoRALinear(nn.Module):
    def __init__(self, layer, r=8, alpha=16, cut=False):
        super().__init__()
        self.layer, self.scale, self.cut = layer, alpha / r, cut
        self.A = nn.Parameter(torch.empty(r, layer.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(layer.out_features, r))

    def forward(self, x):
        h = self.layer(x)
        if self.cut: h = h.detach()                       # wrong on purpose, for step 4
        return h + self.scale * (x @ self.A.T) @ self.B.T


def add_lora(freeze=True, cut=False):
    torch.manual_seed(0)
    m = copy.deepcopy(model)
    if freeze: m.requires_grad_(False)                    # switch 1: autograd makes no gradient for these
    for block in m.model.layers:
        for name in ("q_proj", "v_proj"):
            setattr(block.self_attn, name, LoRALinear(getattr(block.self_attn, name), cut=cut))
    return m


def base_weights(m):
    """The pretrained tensors, without A and B, under their old names."""
    return {k.replace(".layer.", "."): v for k, v in fingerprint(m).items() if not k.endswith((".A", ".B"))}


m = add_lora()
trainable = [p for p in m.parameters() if p.requires_grad]
print(m.model.layers[0].self_attn)
print(f"{len(trainable)} tensors with a gradient: A and B in 2 matrices of {len(m.model.layers)} blocks")
assert base_weights(m) == before
# %% md
---
## Step 3: Train, and prove that nothing else changed

There are two switches, and a good training uses both:

- `requires_grad_(False)`: autograd does not calculate a gradient for the matrix.
- The optimizer gets only the parameters that need a gradient.
# %%
text = tok("E-4412 is a defect of the grating motor.", return_tensors="pt").input_ids


def train(m, steps=5, lr=2e-3):
#: todo
    # TODO: AdamW with only the parameters that need a gradient (switch 2).
    #       In each step: loss = m(text, labels=text).loss, backward, opt.step, opt.zero_grad.
    #       Return the first and the last loss.
    raise NotImplementedError
#: solution
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    losses = []
    for _ in range(steps):
        loss = m(text, labels=text).loss
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return losses[0], losses[-1]
#: end


def changed(m):
    now = base_weights(m)
    return sum(now[k] != before[k] for k in before), len(before)


first, last = train(m)
q = m.model.layers[0].self_attn.q_proj
n_changed, n_base = changed(m)
print(f"loss {first:.2f} -> {last:.2f}")
print("gradient of the frozen W :", q.layer.weight.grad)
print("gradient of B            :", tuple(q.B.grad.shape), f"norm {q.B.grad.norm():.3f}")
print(f"pretrained tensors changed: {n_changed} of {n_base}")
assert n_changed == 0 and q.layer.weight.grad is None and last < first

open_model = add_lora(freeze=False)
train(open_model)
n_open, _ = changed(open_model)
print(f"without the freeze        : {n_open} of {n_base}")
record("ch15", loss_first=first, loss_last=last, n_changed=n_changed, n_base=n_base, n_open=n_open, n_trainable=len(trainable))
# %% md
---
## Step 4: Frozen does not mean cut

The gradient must still go **through** the frozen matrix to reach the blocks before it. A frequent error is to
run the frozen layer under `torch.no_grad()` or to `detach()` its output. Nothing fails, but the early blocks
get a wrong gradient. Compare the gradient of B in the first block:
# %%
def first_gradient(m):
    m(text, labels=text).loss.backward()
    return torch.cat([b.self_attn.q_proj.B.grad.flatten() for b in m.model.layers[:1]] + [m.model.layers[0].self_attn.v_proj.B.grad.flatten()])


good, wrong = first_gradient(add_lora()), first_gradient(add_lora(cut=True))
error = ((good - wrong).norm() / good.norm()).item()
print(f"relative error of the gradient in block 0: {error:.0%}")
assert good.norm() > 0 and error > 0.05
record("ch15", cut_error=error)
# %% md
---
## What you know now

- The weights are shared and read-only. The KV cache belongs to one text, with one part per layer.
- LoRA puts A and B next to a matrix, inside the block. The optimizer knows only A and B.
- "Frozen" stops the update of W. It does not stop the gradient that goes through W.
