"""Qwen3 written directly in PyTorch, reading and writing a paged KV cache."""
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True

    @classmethod
    def from_dict(cls, d):
        picked = {k: d[k] for k in cls.__dataclass_fields__ if d.get(k) is not None}
        rope = d.get("rope_parameters") or {}
        if "rope_theta" in rope:
            picked["rope_theta"] = rope["rope_theta"]
        return cls(**picked)


@dataclass
class Batch:
    """One forward pass. Padding tokens write to block 0, which nobody reads."""
    tokens: torch.Tensor  # [B, T]
    pos: torch.Tensor     # [B, T] position of each token in its own sequence
    slots: torch.Tensor   # [B, T] where each token's keys and values are stored
    table: torch.Tensor   # [B, M] blocks that hold each sequence, in order


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.kv, self.d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, self.h * self.d, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, self.kv * self.d, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, self.kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.h * self.d, c.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.d, c.rms_norm_eps)
        self.k_norm = RMSNorm(self.d, c.rms_norm_eps)

    def forward(self, x, cos, sin, mask, batch, pool_k, pool_v):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.h, self.d)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.kv, self.d)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv, self.d)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin).transpose(1, 2)

        # Store the new keys and values, then read back each sequence's blocks.
        pool_k.flatten(0, 1)[batch.slots] = k
        pool_v.flatten(0, 1)[batch.slots] = v
        k = pool_k[batch.table].flatten(1, 2).transpose(1, 2)
        v = pool_v[batch.table].flatten(1, 2).transpose(1, 2)
        # Several query heads share one key head. Lining the queries up side by side
        # avoids copying every key and value for each of them.
        n = self.h // self.kv
        q = q.reshape(B, self.kv, n * T, self.d)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.repeat(1, 1, n, 1))
        return self.o_proj(y.reshape(B, self.h, T, self.d).transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c)
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)

    def forward(self, x, *args):
        x = x + self.self_attn(self.input_layernorm(x), *args)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.num_hidden_layers))
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        if c.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @torch.inference_mode()
    def forward(self, batch, pool):
        """Returns the hidden state of every token. Call `logits` on the ones you need."""
        c, device = self.config, batch.tokens.device
        x = self.embed_tokens(batch.tokens)
        freq = torch.arange(0, c.head_dim, 2, device=device).float() / c.head_dim
        angle = batch.pos[..., None].float() / c.rope_theta ** freq
        angle = torch.cat((angle, angle), dim=-1)[:, None]
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        # A token sees its own sequence up to itself. Anything later is stale or empty.
        length = batch.table.shape[1] * pool.block_size
        mask = (torch.arange(length, device=device) <= batch.pos[..., None])[:, None]
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, mask, batch, pool.k[i], pool.v[i])
        return self.norm(x)

    @torch.inference_mode()
    def logits(self, hidden):
        return self.lm_head(hidden)

    def load_state(self, state):
        state = {k.removeprefix("model."): v for k, v in state.items()}
        if self.config.tie_word_embeddings:
            state["lm_head.weight"] = state["embed_tokens.weight"]
        self.load_state_dict(state, assign=True)
        return self

    @classmethod
    def from_folder(cls, folder, dtype=torch.bfloat16, device="cuda"):
        from safetensors import safe_open
        folder = Path(folder)
        with torch.device("meta"):
            model = cls(Config.from_dict(json.loads((folder / "config.json").read_text())))
        # One tensor at a time: a small card has no room for a second copy.
        state = {}
        for file in sorted(folder.glob("*.safetensors")):
            with safe_open(file, framework="pt") as f:
                for name in f.keys():
                    state[name] = f.get_tensor(name).to(device, dtype)
        return model.load_state(state).eval()
