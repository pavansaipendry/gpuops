"""Training data for the built-in job.

The corpus is generated from a small seeded grammar, so the job needs no
download and every run is reproducible. It has enough structure (words,
sentences, agreement) for the loss to fall in a realistic way.
"""

from __future__ import annotations

import random

SUBJECTS = ["the scheduler", "a worker", "the cluster", "an operator", "the queue", "every node", "the agent"]
VERBS = ["launches", "watches", "restarts", "drains", "checkpoints", "schedules", "reports", "recovers"]
OBJECTS = ["the job", "a run", "the gradients", "each shard", "the budget", "a checkpoint", "the logs"]
ADVERBS = ["quickly", "quietly", "again", "at dawn", "under load", "on time", "before noon"]
CONNECTORS = ["and then", "but first", "because", "while", "so"]


def make_corpus(n_chars: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    parts: list[str] = []
    size = 0
    while size < n_chars:
        clause = f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)} {rng.choice(ADVERBS)}"
        if rng.random() < 0.4:
            clause += f" {rng.choice(CONNECTORS)} {rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)}"
        sentence = clause[0].upper() + clause[1:] + ".\n"
        parts.append(sentence)
        size += len(sentence)
    return "".join(parts)[:n_chars]


class CharTokenizer:
    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)
