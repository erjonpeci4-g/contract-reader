"""Recovers the small add-on (the LoRA) from the merged trained weights.

Training saved only the merged model (4 GB). The change it learned is rank 16 by construction,
so the top 16 directions of (trained - original) give it back; the rest is bf16 rounding noise.
python -m train.extract  ->  models/contract-reader-lora.safetensors
"""
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE, TRAINED, OUT, RANK = Path("models/qwen3-1.7b"), Path("models/contract-reader/model.safetensors"), \
    Path("models/contract-reader-lora.safetensors"), 16


def base_tensors():
    files = sorted(BASE.glob("*.safetensors"))
    handles = [safe_open(f, "pt") for f in files]
    return {k: h for h in handles for k in h.keys()}


if __name__ == "__main__":
    where = base_tensors()
    out, kept = {}, []
    with safe_open(TRAINED, "pt") as trained:
        names = [k for k in trained.keys() if k.endswith("_proj.weight")]
        for name in names:
            change = trained.get_tensor(name).cuda().float() - where[name].get_tensor(name).cuda().float()
            u, s, vh = torch.linalg.svd(change, full_matrices=False)
            kept.append((s[:RANK] ** 2).sum().item() / (s ** 2).sum().item())
            root = s[:RANK].sqrt()
            out[name.removesuffix(".weight") + ".b"] = (u[:, :RANK] * root).to(torch.bfloat16).cpu().contiguous()
            out[name.removesuffix(".weight") + ".a"] = (root[:, None] * vh[:RANK]).to(torch.bfloat16).cpu().contiguous()
    save_file(out, OUT, metadata={"rank": str(RANK), "base": "Qwen/Qwen3-1.7B"})
    print(f"{len(names)} matrices, share of the change in the top {RANK} directions: "
          f"min {min(kept):.3f}, mean {sum(kept) / len(kept):.3f}; {OUT.stat().st_size / 2**20:.0f} MB")
