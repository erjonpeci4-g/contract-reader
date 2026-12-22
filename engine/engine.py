"""Runs many requests at once: continuous batching, shared prefixes, speculative decoding."""
from collections import deque
from dataclasses import dataclass, field

import torch

from .cache import next_key
from .model import Batch


@dataclass(eq=False)
class Request:
    id: int
    tokens: list            # prompt followed by the answer so far
    prompt_len: int
    max_new: int
    compare: tuple = ()     # two tokens, e.g. Yes and No
    score: float = 0.0      # how much the model prefers the first for its first word
    cached: int = 0         # how many tokens are already in the KV cache
    blocks: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    ngrams: dict = field(default_factory=dict)
    indexed: int = 0

    @property
    def output(self):
        return self.tokens[self.prompt_len:]


class Engine:
    def __init__(self, model, pool, eos=(), max_batch=32, prefill_tokens=2048, chunk=512,
                 draft=0, ngram=3, share_prefixes=True):
        self.model, self.pool, self.eos = model, pool, set(eos)
        self.max_batch, self.prefill_tokens, self.chunk = max_batch, prefill_tokens, chunk
        self.draft, self.ngram, self.share_prefixes = draft, ngram, share_prefixes
        self.device = pool.k.device
        self.waiting, self.running, self.next_id = deque(), [], 0
        self.stats = dict(steps=0, prefilled=0, reused=0, generated=0,
                          drafted=0, accepted=0, preempted=0, padded=0)

    def add(self, prompt, max_new, compare=()):
        if not prompt or max_new < 1:
            raise ValueError("a request needs a prompt and max_new of at least 1")
        need = -(-(len(prompt) + max_new + self.draft) // self.pool.block_size)
        if need > self.pool.num_blocks - 1:
            raise ValueError("request is longer than the whole cache")
        r = Request(self.next_id, list(prompt), len(prompt), max_new, compare)
        self.next_id += 1
        self.waiting.append(r)
        return r

    def generate(self, prompts, max_new):
        requests = [self.add(p, max_new) for p in prompts]
        while self.waiting or self.running:
            self.step()
        return [r.output for r in requests]

    def clear(self):
        """Drops every request, for example after an error."""
        for r in self.running:
            self.pool.release(r.blocks)
        self.running.clear()
        self.waiting.clear()

    def step(self):
        """One forward pass. Returns the requests that finished."""
        self._admit()
        prefill = [r for r in self.running if len(r.tokens) - r.cached > 1]
        if prefill:
            # Rows are padded to the longest one, so only read pieces of similar length together.
            left = {r.id: min(len(r.tokens) - r.cached, self.chunk) for r in prefill}
            first = left[prefill[0].id]
            prefill = [r for r in prefill if first / 1.5 <= left[r.id] <= first * 1.5]
        plan, budget = [], self.prefill_tokens
        for r in prefill or self.running:
            if prefill:
                n = min(len(r.tokens) - r.cached, self.chunk, budget)
                if n <= 0:
                    break
                budget -= n
                plan.append((r, r.tokens[r.cached:r.cached + n], []))
            else:
                plan.append((r, r.tokens[-1:], self._guess(r)))
        plan = self._reserve(plan)
        return self._run(plan) if plan else []

    # Scheduling

    def _admit(self):
        size = self.pool.block_size
        # Text being read right now. Requests that need the same text wait for it.
        reading = {k for r in self.running for k in self._keys(r)[r.cached // size:]}
        reserved = sum(max(0, -(-len(r.tokens) // size) - len(r.blocks)) for r in self.running)
        skipped = deque()
        while self.waiting and len(self.running) < self.max_batch:
            r = self.waiting.popleft()
            keys = self._keys(r)
            hit = 0
            while hit < len(keys) and keys[hit] in self.pool.by_key:
                hit += 1
            if hit < len(keys) and keys[hit] in reading:
                skipped.append(r)
                continue
            # Reused idle blocks stop being available too, so count every block.
            need = len(r.tokens) // size + 1
            if self.running and need + reserved > self.pool.available():
                self.waiting.appendleft(r)
                break
            r.blocks = [self.pool.share(k) for k in keys[:hit]]
            r.cached = hit * size
            self.stats["reused"] += r.cached
            self.running.append(r)
            reserved += need - hit
            reading.update(keys[hit:])
        self.waiting.extendleft(reversed(skipped))

    def _keys(self, r):
        """Keys of full blocks, always leaving one token to compute."""
        if not self.share_prefixes:
            return []
        size = self.pool.block_size
        while (len(r.keys) + 1) * size < len(r.tokens):
            i = len(r.keys) * size
            r.keys.append(next_key(r.keys[-1] if r.keys else b"", r.tokens[i:i + size]))
        return r.keys

    def _reserve(self, plan):
        """Give every planned request the blocks it needs, pausing the newest ones if memory is full."""
        ready = []
        for r, feed, guess in plan:
            if r not in self.running:
                continue
            need = -(-(r.cached + len(feed) + len(guess)) // self.pool.block_size)
            while len(r.blocks) < need:
                b = self.pool.take()
                if b is not None:
                    r.blocks.append(b)
                    continue
                victim = self.running.pop()
                self.pool.release(victim.blocks)
                victim.blocks, victim.cached = [], 0
                self.waiting.appendleft(victim)
                self.stats["preempted"] += 1
                if victim is r:
                    break
            if r in self.running:
                ready.append((r, feed, guess))
        return [p for p in ready if p[0] in self.running]

    def _guess(self, r):
        """Answers quote the contract, so guess the words that followed the last time."""
        room = min(self.draft, r.max_new - len(r.output) - 1)
        if room <= 0:
            return []
        n, t = self.ngram, r.tokens
        for end in range(max(r.indexed, n), len(t)):  # every n-gram except the current one
            r.ngrams[tuple(t[end - n:end])] = end
        r.indexed = len(t)
        at = r.ngrams.get(tuple(t[-n:]))
        return t[at:at + room] if at else []

    # Forward pass

    def _run(self, plan):
        size = self.pool.block_size
        width = max(len(f) + len(g) for _, f, g in plan)
        depth = max(len(r.blocks) for r, _, _ in plan)
        tokens, pos, slots, table, want = [], [], [], [], []
        for row, (r, feed, guess) in enumerate(plan):
            fed = feed + guess
            pad = width - len(fed)
            where = range(r.cached, r.cached + len(fed))
            tokens.append(fed + [0] * pad)
            pos.append(list(where) + [0] * pad)
            slots.append([r.blocks[p // size] * size + p % size for p in where] + [0] * pad)
            table.append(r.blocks + [0] * (depth - len(r.blocks)))
            if r.cached + len(feed) == len(r.tokens):
                want += [row * width + i for i in range(len(feed) - 1, len(fed))]
        data = [torch.tensor(x, device=self.device) for x in (tokens, pos, slots, table)]
        hidden = self.model(Batch(*data), self.pool)
        best = []
        if want:
            picked = hidden.flatten(0, 1)[torch.tensor(want, device=self.device)]
            logits = self.model.logits(picked)
            best = logits.argmax(-1).tolist()
            self._compare(plan, logits)
        self.stats["steps"] += 1
        self.stats["padded"] += width * len(plan)

        done, at = [], 0
        for r, feed, guess in plan:
            last = r.cached + len(feed) == len(r.tokens)
            if len(feed) > 1 or not r.output:
                self.stats["prefilled"] += len(feed)
            r.cached += len(feed)
            if last:
                answers = best[at:at + 1 + len(guess)]
                at += len(answers)
                right = 0
                while right < len(guess) and guess[right] == answers[right]:
                    right += 1
                self.stats["drafted"] += len(guess)
                self.stats["accepted"] += right
                r.cached += right
                finished = False
                for token in answers[:right + 1]:
                    r.tokens.append(token)
                    self.stats["generated"] += 1
                    if token in self.eos or len(r.output) >= r.max_new:
                        finished = True
                        break
                r.cached = min(r.cached, len(r.tokens) - 1)
                if finished:
                    done.append(r)
            for i, key in enumerate(self._keys(r)[:r.cached // size]):
                self.pool.publish(r.blocks[i], key)
        for r in done:
            self.running.remove(r)
            self.pool.release(r.blocks)
            r.blocks = []
        return done

    def _compare(self, plan, logits):
        rows, first, second, at = [], [], [], 0
        for r, feed, guess in plan:
            if r.cached + len(feed) == len(r.tokens):
                if r.compare and not r.output:
                    rows.append((r, at))
                    first.append(r.compare[0])
                    second.append(r.compare[1])
                at += 1 + len(guess)
        if rows:
            i = torch.tensor([row for _, row in rows], device=self.device)
            a, b = torch.tensor([first, second], device=self.device)
            for (r, _), score in zip(rows, (logits[i, a] - logits[i, b]).float().tolist()):
                r.score = score
