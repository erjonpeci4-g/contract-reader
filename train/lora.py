"""Teaches Qwen3 the lawyers' judgement with LoRA, on a 6 GB card.

A section is read once and all its questions branch off it, each blind to the others,
so one pass teaches about twelve answers. The engine shares text the same way when it runs.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM

from reader.ask import closing, opening

BASE, OUT = Path("models/qwen3-1.7b"), Path("models/contract-reader")
RANK, SCALE, LR, GROUP, LONGEST = 16, 2.0, 1e-4, 4, 1700


class Lora(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        device = base.weight.device
        self.a = nn.Parameter(torch.randn(RANK, base.in_features, device=device) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device=device))

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            return self.base(x) + (F.linear(F.linear(x.float(), self.a), self.b) * SCALE).to(x.dtype)


def add_lora(model):
    for p in model.parameters():
        p.requires_grad_(False)
    layers = {}
    for name, m in list(model.named_modules()):
        if isinstance(m, nn.Linear) and name.endswith("_proj"):
            parent, _, child = name.rpartition(".")
            layers[name] = Lora(m)
            setattr(model.get_submodule(parent), child, layers[name])
    return layers


def build(example, encode):
    """Token ids, positions, attention mask and targets for a section with branching questions."""
    ids = encode(opening(example["sentences"]))
    shared = len(ids)
    pos, target, branch, weight = list(range(shared)), [-100] * shared, [0] * shared, [0.0] * shared
    for k, (question, answer) in enumerate(example["asked"], 1):
        q, a = encode(closing(question)), encode(answer)
        if answer not in ("Yes", "No"):  # only the first word is read there, so the ending doesn't matter
            a += encode("<|im_end|>")
        if len(ids) + len(q) + len(a) > LONGEST:
            break
        # Each token's target is the next one, only inside the answer.
        ids += q + a
        pos += range(shared, shared + len(q) + len(a))
        target += [-100] * (len(q) - 1) + a + [-100]
        weight += [0.0] * (len(q) - 1) + [1 / len(a)] * len(a) + [0.0]
        branch += [k] * (len(q) + len(a))
    b = torch.tensor(branch)
    n = len(ids)
    mask = torch.ones(n, n, dtype=torch.bool).tril() & ((b[None] == 0) | (b[None] == b[:, None]))
    return (torch.tensor(ids), torch.tensor(pos), mask, torch.tensor(target), torch.tensor(weight))


def loss_of(model, example, encode):
    ids, pos, mask, target, weight = (x.cuda() for x in build(example, encode))
    hidden = model.model(input_ids=ids[None], position_ids=pos[None], attention_mask=mask[None, None],
                         use_cache=False).last_hidden_state[0]
    keep = target != -100
    losses = F.cross_entropy(model.lm_head(hidden[keep]).float(), target[keep], reduction="none")
    return (losses * weight[keep]).sum() / weight[keep].sum()


def save(layers):
    """Adds what was learned into the original weights, in the same format."""
    OUT.mkdir(parents=True, exist_ok=True)
    state = {}
    for f in sorted(BASE.glob("*.safetensors")):
        state.update(load_file(f))
    for name, l in layers.items():
        change = (l.b.detach().double() @ l.a.detach().double() * SCALE).float().cpu()
        state[name + ".weight"] = (state[name + ".weight"].float() + change).to(torch.bfloat16)
    save_file({k: v.contiguous() for k, v in state.items()}, OUT / "model.safetensors", metadata={"format": "pt"})
    for name in ("config.json", "tokenizer.json", "LICENSE"):
        (OUT / name).write_bytes((BASE / name).read_bytes())


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    random.seed(0)
    torch.manual_seed(0)
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    encode = lambda t: tok.encode(t, add_special_tokens=False).ids
    data = json.load(open("data/train.json", encoding="utf-8"))
    held, data = data[:60], data[60:]  # to watch that it learns and does not just memorise
    data = data[:limit]
    model = Qwen3ForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    torch.cuda.empty_cache()
    layers = add_lora(model)
    model.gradient_checkpointing_enable()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps = len(data) // GROUP
    curve = lambda s: min(1, (s + 1) / 30) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / max(1, steps))))
    plan = torch.optim.lr_scheduler.LambdaLR(opt, curve)

    @torch.no_grad()
    def check():
        return sum(loss_of(model, x, encode).item() for x in held) / len(held)

    print(f"{len(data)} sections, {steps} steps, {sum(p.numel() for p in params) / 1e6:.1f}M trained numbers")
    print(f"start: held-out loss {check():.4f}", flush=True)
    t, recent = time.perf_counter(), []
    for step in range(steps):
        for x in data[step * GROUP:(step + 1) * GROUP]:
            loss = loss_of(model, x, encode)
            (loss / GROUP).backward()
            recent.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        plan.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 25 == 0 or step + 1 == steps:
            spent = time.perf_counter() - t
            print(f"step {step + 1}/{steps}  loss {sum(recent) / len(recent):.4f}  {spent:.0f} s, "
                  f"{spent / (step + 1) * (steps - step - 1) / 60:.0f} min left  "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
            recent = []
        if (step + 1) % 200 == 0 or step + 1 == steps:
            print(f"    held-out loss {check():.4f}", flush=True)
            save(layers)
