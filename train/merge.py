"""Builds the trained model from the original Qwen3-1.7B and the small add-on.
python -m train.merge [base folder] [add-on file] [out folder]
"""
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def merge(base: Path, lora: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    add = load_file(lora)
    state = {}
    for f in sorted(base.glob("*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                w = h.get_tensor(k)
                stem = k.removesuffix(".weight")
                if stem + ".a" in add:
                    change = add[stem + ".b"].double() @ add[stem + ".a"].double()
                    w = (w.float() + change.float()).to(torch.bfloat16)
                state[k] = w
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors", metadata={"format": "pt"})
    for name in ("config.json", "tokenizer.json", "LICENSE"):
        (out / name).write_bytes((base / name).read_bytes())


if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 3
    merge(Path(a[0] or "models/qwen3-1.7b"), Path(a[1] or "models/contract-reader-lora.safetensors"),
          Path(a[2] or "models/contract-reader-rebuilt"))
