# %% md
# Chapter 07: LoRA and QLoRA

Chapter 06 changed 135 million numbers to teach one small job. **LoRA** (low-rank adaptation)
leaves all of them alone. It adds a small correction next to some matrices and trains only
the correction. **QLoRA** also stores the frozen matrices in 4 bits.

You build:

- a LoRA layer, and a function that puts it into a real model
- a comparison with full fine-tuning on the same test
- a rank sweep
- a merge, and one base model with two adapters
- the NF4 number format, next to a simple 4-bit format
- QLoRA, and a check of your layer against the `peft` library

The model, the data and the test are those of Chapter 06. Read
[Chapter 07 of the book](../book/index.html#/ch07) first.
# %%
import sys; sys.path.insert(0, "..")
import copy
import gc
import math
import os
import tempfile
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ctx import load_results, record
from ctx.data import INTENTS, gsm8k, handbook_questions, intent_split
from ctx.embed import pick_device
from ctx.train import answer, fit

NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
dev = pick_device()
tok = AutoTokenizer.from_pretrained(NAME)
labels = list(INTENTS)
train, test = intent_split(per_class_train=80, per_class_test=20)


def fresh():
    gc.collect()
    if dev == "mps": torch.mps.empty_cache()
    return AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(dev).eval()


def accuracy(model):
    out = answer(model, tok, [t for t, _ in test])
    return np.mean([o == y for o, (_, y) in zip(out, test)])


@torch.no_grad()
def logits(model, text="The grating motor is stalled."):
    ids = tok(text, return_tensors="pt")["input_ids"].to(dev)
    return model(ids).logits[0].float().cpu()


base = fresh()
print(base.model.layers[0].self_attn)
# %% md
---
## Step 1: The layer

The frozen layer calculates $Wx$. LoRA adds a second path:

$$h = Wx + \frac{\alpha}{r}\,B(Ax)$$

$A$ has shape $r \times d_{in}$ and $B$ has shape $d_{out} \times r$. Start $B$ at zero. Then
the new model is exactly the old model before the first step.
# %%
class LoRALinear(nn.Module):
    def __init__(self, layer: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.layer, self.scale, self.on = layer, alpha / r, True
        d_out, d_in = layer.weight.shape
#: todo
        # TODO:
        #   self.A = nn.Parameter of shape (r, d_in), then
        #            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5)), like the paper's code
        #   self.B = nn.Parameter of shape (d_out, r), all zeros
        raise NotImplementedError
#: solution
        self.A = nn.Parameter(torch.empty(r, d_in, device=layer.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(d_out, r, device=layer.weight.device))
#: end

    def forward(self, x):
        h = self.layer(x)
#: todo
        # TODO: if self.on, add scale * B(Ax). x has shape (..., d_in). Multiply by A first. Why?
        raise NotImplementedError
#: solution
        return h + self.scale * (x @ self.A.T) @ self.B.T if self.on else h
#: end


def add_lora(model, r=8, alpha=16, targets=("q_proj", "v_proj")):
    """Freeze the model. Replace each target layer with a LoRALinear."""
    model.requires_grad_(False)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, r, alpha))
    return model


def loras(model): return [m for m in model.modules() if isinstance(m, LoRALinear)]


torch.manual_seed(0)
model = add_lora(fresh())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in base.parameters())
print(f"{len(loras(model))} LoRA layers, {trainable:,} trainable of {total:,} parameters: {trainable / total:.2%}")
change = (logits(model) - logits(base)).abs().max().item()
print("change of the logits before training:", change)
assert change < 1e-4
by_hand = 30 * (8 * (576 + 576) + 8 * (576 + 192))         # exercise 07.1
print("by hand:", by_hand); assert by_hand == trainable
record("ch07", trainable=trainable, total=total, share=trainable / total, n_layers=len(loras(model)))
# %% md
---
## Step 2: Train it

Use the same data and the same loop. Change one thing: the learning rate. The correction
starts at zero and is small, so it needs larger steps than the full model.
# %%
def train_lora(r=8, alpha=16, targets=("q_proj", "v_proj"), lr=2e-3, data=train, epochs=4, start=None):
    torch.manual_seed(0)
    m = add_lora(start if start is not None else fresh(), r, alpha, targets)
    t0 = time.perf_counter()
    losses = fit(m, tok, data, epochs=epochs, lr=lr)
    return m, losses, time.perf_counter() - t0


model, losses, secs = train_lora()
acc = accuracy(model)
full = load_results("ch06")
print(f"LoRA r=8:         accuracy {acc:.3f}, {trainable / 1e6:.2f} M trainable, {secs:.0f} s")
if full: print(f"full fine-tuning: accuracy {full['ft_acc']:.3f}, {total / 1e6:.2f} M trainable, {full['ft_seconds']:.0f} s")
record("ch07", acc_r8=acc, secs_r8=secs)
for lr in (1e-4, 2e-2):
    m, l, _ = train_lora(lr=lr); a = accuracy(m); del m
    print(f"  learning rate {lr:g}: accuracy {a:.3f}, last loss {np.mean(l[-10:]):.3f}")
    record("ch07", **{f"acc_lr{lr:g}".replace("-", "").replace(".", ""): a})
# %% md
---
## Step 3: The rank

The rank $r$ limits how complicated the correction can be. Sweep it. Then put LoRA on all of
the linear layers.
# %%
ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
print(f"{'variant':<26}{'trainable':>11}{'accuracy':>10}")
for key, r, targets in (("r1", 1, ("q_proj", "v_proj")), ("r4", 4, ("q_proj", "v_proj")),
                        ("r32", 32, ("q_proj", "v_proj")), ("all8", 8, ALL)):
    m, _, _ = train_lora(r=r, alpha=2 * r, targets=targets, lr=1e-3 if key in ("r32", "all8") else 2e-3)
    n, a = sum(p.numel() for p in m.parameters() if p.requires_grad), accuracy(m)
    print(f"{f'r = {r}, {len(targets)} kinds of layer':<26}{n:>11,}{a:>10.3f}")
    record("ch07", **{f"acc_{key}": a, f"n_{key}": n}); del m
# %% md
---
## Step 4: Merge

After training, you can add the correction to the weights: $W' = W + \frac{\alpha}{r}BA$. The
model is then an ordinary model with no extra cost.
# %%
def merge(model):
    """A copy with each LoRALinear replaced by a normal layer that contains the correction."""
    out = copy.deepcopy(model)
    for parent in list(out.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
#: todo
                # TODO: add scale * B @ A to child.layer.weight.data.
                #       Then put child.layer back in the parent with setattr.
                raise NotImplementedError
#: solution
                child.layer.weight.data += child.scale * (child.B @ child.A).data
                setattr(parent, name, child.layer)
#: end
    return out


merged = merge(model)
diff = (logits(merged) - logits(model)).abs().max().item()
size = logits(model).abs().max().item()
print(f"largest change of a logit after the merge: {diff:.1e} (the logits go up to {size:.0f})")
assert diff < 1e-2 and not loras(merged)

with tempfile.TemporaryDirectory() as d:
    torch.save({f"{i}.{k}": v for i, m in enumerate(loras(model)) for k, v in (("A", m.A), ("B", m.B))}, d + "/a.pt")
    torch.save(base.state_dict(), d + "/m.pt")
    ka, km = os.path.getsize(d + "/a.pt") / 1e6, os.path.getsize(d + "/m.pt") / 1e6
print(f"adapter file {ka:.1f} MB, model file {km:.0f} MB")
record("ch07", merge_diff=diff, adapter_mb=ka, model_mb=km)
del merged
# %% md
---
## Step 5: One model, two adapters

Do not merge. Keep the correction separate, and you can turn it off. The original model is
still there, exactly. But look at the loss on ordinary text while the adapter is *on*. LoRA does
not prevent forgetting. It makes forgetting reversible.
# %%
def switch(model, on):
    for m in loras(model): m.on = on


@torch.no_grad()
def nll(model, texts):
    v = []
    for t in texts:
        ids = tok(t, return_tensors="pt")["input_ids"].to(dev)
        v.append(model(ids, labels=ids).loss.item())
    return np.mean(v)


text = [q for q, _ in gsm8k(40)]
q = "What is the capital of France?"
n0 = nll(base, text)
switch(model, True);  on, n_on = answer(model, tok, [q])[0], nll(model, text)
switch(model, False); off, n_off = answer(model, tok, [q])[0], nll(model, text)
same = torch.equal(logits(model), logits(base)); switch(model, True)
print(f"adapter on : {on!r}\nadapter off: {off!r}   identical to the original: {same}")
print(f"loss on ordinary text: original {n0:.2f}, adapter off {n_off:.2f}, adapter on {n_on:.2f}"
      + (f", full fine-tuning {full['nll_after']:.2f}" if full else ""))
record("ch07", nll_base=n0, nll_on=n_on, off_identical=bool(same))

# A second adapter on the same frozen weights: answers in the style of the handbook.
state = [(m.A.data.clone(), m.B.data.clone()) for m in loras(model)]
pairs = [(x["q"], x["ref"]) for x in handbook_questions() if x["evidence"]]
for m in loras(model): nn.init.kaiming_uniform_(m.A, a=math.sqrt(5)); nn.init.zeros_(m.B)
_ = fit(model, tok, pairs, epochs=20, lr=2e-3, batch_size=8)
second = [(m.A.data.clone(), m.B.data.clone()) for m in loras(model)]


def load(adapter):
    for m, (A, B) in zip(loras(model), adapter): m.A.data.copy_(A); m.B.data.copy_(B)


load(state);  print("\nadapter 1:", answer(model, tok, ["I was charged two times for one coffee"])[0], f"  accuracy {accuracy(model):.3f}")
load(second); print("adapter 2:", answer(model, tok, ["What does E-4412 mean?"], 40)[0])
load(state)
# %% md
---
## Step 6: Four bits

A 4-bit number has 16 possible values. Divide the weights into blocks of 64. Store one scale
per block, and one 4-bit index per weight.

The simple format puts the values at equal distances. But weights are not spread equally.
Most are near zero. **NF4** puts its 16 values where a normal distribution has its weights.
# %%
LINEAR = torch.arange(-7, 8) / 7                                   # 15 equal steps


def nf4_levels():
    """The 16 values of NF4: quantiles of a normal distribution, scaled to [-1, 1]."""
    tail = 0.9677083
    pos = norm.ppf(np.linspace(tail, 0.5, 9)[:-1])                 # 8 positive values
    neg = -norm.ppf(np.linspace(tail, 0.5, 8)[:-1])                # 7 negative values
#: todo
    # TODO: join neg, 0 and pos. Sort them. Divide by the largest. Return a float32 tensor.
    raise NotImplementedError
#: solution
    v = np.sort(np.concatenate([neg, [0.0], pos]))
    return torch.tensor(v / v.max(), dtype=torch.float32)
#: end


NF4 = nf4_levels()
print("NF4:", np.round(NF4.numpy(), 3)); assert len(NF4) == 16 and NF4[7] == 0


def quantize(W, levels, block=64):
    """Quantize, then go back to float. The result has the error of the 4-bit storage."""
    w = W.flatten().cpu()
    pad = -len(w) % block
    b = torch.cat([w, torch.zeros(pad)]).view(-1, block)
#: todo
    # TODO:
    #   1. scale = the largest absolute value of each block, shape (blocks, 1)
    #   2. index = the nearest level for each b / scale.   (abs difference, then argmin)
    #   3. back  = levels[index] * scale
    raise NotImplementedError
#: solution
    scale = b.abs().amax(1, keepdim=True).clamp(min=1e-12)
    index = (b[..., None] / scale[..., None] - levels).abs().argmin(-1)
    back = levels[index] * scale
#: end
    return back.flatten()[:len(w)].view_as(W).to(W)


W = base.model.layers[10].mlp.down_proj.weight.data
err = {n: ((quantize(W, l) - W).pow(2).mean().sqrt() / W.std()).item() for n, l in (("linear", LINEAR), ("nf4", NF4))}
print(f"error / standard deviation of the weights: linear {err['linear']:.3f}, NF4 {err['nf4']:.3f}")
print(f"bits per weight: 4 + 32/64 = {4 + 32 / 64}, with a quantized scale 4 + 8/64 + 32/(64*256) = {4 + 8 / 64 + 32 / (64 * 256):.3f}")
record("ch07", err_linear=err["linear"], err_nf4=err["nf4"])
# %%
plt.figure(figsize=(6, 2.6))
z = (W.flatten().cpu().view(-1, 64) / W.flatten().cpu().view(-1, 64).abs().amax(1, keepdim=True)).flatten()
plt.hist(z.numpy(), 120, color="0.75"); plt.yticks([]); plt.xlabel("weight / scale of its block")
top = plt.ylim()[1]
plt.vlines(NF4, 0, top * .5, color="tab:blue", label="NF4"); plt.vlines(LINEAR, top * .55, top, color="tab:orange", label="linear")
plt.legend(); plt.show()
# %% md
---
## Step 7: QLoRA

Quantize each linear layer of the frozen model, and train the adapter on top. The adapter
stays in full precision. It learns the job, and it also learns to correct some of the damage.
# %%
def quantize_model(model, levels):
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in name: m.weight.data = quantize(m.weight.data, levels)
    return model


for key, name, lv in (("linear", "linear 4-bit", LINEAR), ("nf4", "NF4", NF4)):
    m = quantize_model(fresh(), lv); n = nll(m, text)
    m, _, _ = train_lora(start=m); a = accuracy(m)
    print(f"{name:<14} loss on ordinary text {n0:.3f} -> {n:.3f}   accuracy after LoRA {a:.3f}")
    record("ch07", **{f"nll_{key}": n, f"acc_q_{key}": a})
    if key == "nf4": qmodel = m
print(f"{'not quantized':<14} accuracy after LoRA {acc:.3f}")
# %% md
There is one trap. You trained the adapter against the *quantized* weights. People then merge
it into the *original* weights, because those are more exact. The result is a model that
nobody tested. Test it.
# %%
moved = add_lora(fresh())
#: todo
# TODO: copy A and B from each LoRA layer of qmodel into `moved`. Then print accuracy(moved).
raise NotImplementedError
#: solution
for a_, b_ in zip(loras(moved), loras(qmodel)):
    a_.A.data.copy_(b_.A.data); a_.B.data.copy_(b_.B.data)
a_moved = accuracy(moved)
print(f"adapter on the 4-bit model {accuracy(qmodel):.3f}, the same adapter on the original model {a_moved:.3f}")
record("ch07", acc_moved=a_moved)
#: end
del moved, qmodel
# %% md
---
## Step 8: Compare with `peft`

Put your trained $A$ and $B$ into the library that everybody uses. The logits must agree.
# %%
from peft import LoraConfig, get_peft_model

lib = get_peft_model(fresh(), LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
theirs = [m for m in lib.modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
for t, m in zip(theirs, loras(model)):
    t.lora_A["default"].weight.data.copy_(m.A.data); t.lora_B["default"].weight.data.copy_(m.B.data)
lib.eval()
d = (logits(lib) - logits(model)).abs().max().item()
print(f"{len(theirs)} layers, largest difference of a logit: {d:.1e}")
lib.print_trainable_parameters()
assert d < 1e-2
record("ch07", peft_diff=d)
# %% md
---
## Step 9: Will it fit?

Count the bytes for a model with 8 billion parameters, before you rent a machine. Full
fine-tuning stores a weight, a gradient and two Adam values for each parameter.
# %%
def memory_gb(n, method, adapter=0.005):
    """GB for weights and optimizer. Activations and the KV cache come on top."""
#: todo
    # TODO: return bytes / 1e9 for
    #   "full":  4 bytes x 4 values for each of the n parameters   (float32)
    #   "lora":  2 bytes for each frozen parameter, and 16 bytes for each adapter parameter
    #   "qlora": 0.516 bytes for each frozen parameter, and 16 bytes for each adapter parameter
    raise NotImplementedError
#: solution
    return {"full": 16 * n, "lora": 2 * n + 16 * adapter * n, "qlora": 0.516 * n + 16 * adapter * n}[method] / 1e9
#: end


print(f"{'parameters':<12}{'full':>8}{'LoRA':>8}{'QLoRA':>8}   (GB)")
for n in (1.7e9, 8e9, 32e9, 70e9):
    print(f"{n / 1e9:>5.1f} billion{memory_gb(n, 'full'):>8.0f}{memory_gb(n, 'lora'):>8.0f}{memory_gb(n, 'qlora'):>8.1f}")
assert round(memory_gb(8e9, "full")) == 128
# %% md
---
## What you built

- a LoRA layer that agrees with `peft`
- a comparison: 0.34 percent of the parameters gets most of the result, and 1.8 percent gets
  almost all of it
- one frozen model with two adapters, and an exact way back
- NF4, and a comparison that shows why its values are not equally spaced
- QLoRA, and a test of a merge into the original weights, which made the result worse

**Next:** [Chapter 08](../08_tools_mcp_a2a/prompt.ipynb) leaves the weights alone and gives the
model hands.
