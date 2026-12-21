# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Prepare the token map and per-layer hash parameters for the device Engram lookup."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def find_next_prime(start: int, seen: set[int]) -> int:
    from sympy import isprime

    c = start + 1
    while not isprime(c) or c in seen:
        c += 1
    return c


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Token id -> compressed id (normalize: NFKC, NFD, strip accents, lowercase, collapse whitespace, strip; a token
    that is exactly whitespace keeps one space; a partial UTF-8 byte token keys by its raw form)."""
    from tokenizers import Regex, normalizers

    sentinel = ""
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def hash_multipliers(layer_ids, max_ngram_size: int, vocab_size: int) -> torch.Tensor:
    """[n_layers, max_ngram_size] odd int64 multipliers from a per-layer numpy RNG (seed 10007 * layer)."""
    bound = max(1, (np.iinfo(np.int64).max // vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        g = np.random.default_rng(10007 * layer_id)
        rows.append(torch.tensor(g.integers(low=0, high=bound, size=(max_ngram_size,), dtype=np.int64) * 2 + 1))
    return torch.stack(rows)


def bucket_primes(n_layers: int, max_ngram_size: int, n_heads: int, vocab_size: int) -> torch.Tensor:
    """[n_layers, max_ngram_size - 1, n_heads] distinct primes, drawn in order above vocab_size - 1 per (n, head)."""
    primes, seen = [], set()
    for _ in range(n_layers):
        per_n = []
        for _ in range(max_ngram_size - 1):
            sizes, cur = [], vocab_size - 1
            for _ in range(n_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                sizes.append(cur)
            per_n.append(sizes)
        primes.append(per_n)
    return torch.tensor(primes, dtype=torch.int64)


@dataclass
class EngramHasher:
    """Device hash parameters for the Engram layers. ``layer_ids`` in config order (the table index of a layer is its position)."""

    layer_ids: tuple[int, ...]
    max_ngram_size: int
    n_heads: int
    token_map: torch.Tensor  # [vocab] int64
    pad_id: int  # compressed id of the pad token
    multipliers: torch.Tensor  # [n_layers, max_ngram_size]
    primes: torch.Tensor  # [n_layers, max_ngram_size - 1, n_heads]
    offsets: torch.Tensor  # [n_layers, (max_ngram_size - 1) * n_heads]

    @classmethod
    def build(cls, args: dict, tokenizer) -> "EngramHasher":
        layer_ids = tuple(args["engram_layer_ids"])
        m, h = args["engram_max_ngram_size"], args["engram_n_heads"]
        token_map, vocab = build_compressed_token_map(tokenizer)
        assert vocab == args["engram_compressed_vocab_size"], (vocab, args["engram_compressed_vocab_size"])
        primes = bucket_primes(len(layer_ids), m, h, args["engram_vocab_size"])
        flat = primes.view(len(layer_ids), -1)
        offsets = torch.cat([torch.zeros(len(layer_ids), 1, dtype=torch.int64), flat[:, :-1].cumsum(-1)], dim=-1)
        return cls(
            layer_ids=layer_ids,
            max_ngram_size=m,
            n_heads=h,
            token_map=torch.tensor(token_map, dtype=torch.int64),
            pad_id=token_map[args.get("engram_pad_id", 2)],
            multipliers=hash_multipliers(layer_ids, m, vocab),
            primes=primes,
            offsets=offsets,
        )

    @property
    def tail_len(self) -> int:
        return self.max_ngram_size - 1
