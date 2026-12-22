"""Paged KV cache: GPU memory cut into blocks that sequences share when their text matches."""
import hashlib
from array import array
from collections import OrderedDict

import torch


class Pool:
    def __init__(self, config, num_blocks, block_size=32, dtype=torch.bfloat16, device="cuda"):
        shape = (config.num_hidden_layers, num_blocks, block_size,
                 config.num_key_value_heads, config.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.block_size, self.num_blocks = block_size, num_blocks
        self.free = list(range(num_blocks - 1, 0, -1))  # block 0 is for padding
        self.refs = [0] * num_blocks
        self.by_key, self.key_of = {}, {}
        self.idle = OrderedDict()  # unused blocks kept in case the same text comes back

    def available(self):
        return len(self.free) + len(self.idle)

    def take(self):
        """A fresh block, or None when every block is in use."""
        if self.free:
            b = self.free.pop()
        elif self.idle:
            b, _ = self.idle.popitem(last=False)  # forget the least recently used text
            del self.by_key[self.key_of.pop(b)]
        else:
            return None
        self.refs[b] = 1
        return b

    def share(self, key):
        """The block already holding this text, or None."""
        b = self.by_key.get(key)
        if b is not None:
            self.refs[b] += 1
            self.idle.pop(b, None)
        return b

    def publish(self, block, key):
        """Let later sequences reuse a block whose text is complete."""
        if key not in self.by_key and block not in self.key_of:
            self.by_key[key] = block
            self.key_of[block] = key

    def release(self, blocks):
        for b in reversed(blocks):  # a text's ending is forgotten before its beginning
            self.refs[b] -= 1
            if self.refs[b] == 0:
                if b in self.key_of:
                    self.idle[b] = None
                else:
                    self.free.append(b)


def next_key(previous, tokens):
    """Names a block by its tokens and everything before them."""
    return hashlib.sha256(previous + array("q", tokens).tobytes()).digest()
