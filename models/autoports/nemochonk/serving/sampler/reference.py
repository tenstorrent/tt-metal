# SPDX-License-Identifier: Apache-2.0
"""Host parameter packing and independent full-vocabulary sampler reference."""

import math
import secrets

import numpy as np
import torch

VOCAB = 262144
SCALE = 1 << 22
MASK = (1 << 32) - 1


def quantiles():
    """32 octaves on either side of the median, 128 intervals per octave."""
    edge = np.ldexp(1 + np.arange(129) / 128, np.arange(-33, -1)[:, None])
    u = np.stack((edge, 1 - edge))
    return np.rint(-np.log(-np.log(u)) * SCALE).astype(np.int32).reshape(-1)


def pack(params, previous=None, reset=True):
    """Each 4-word row is low seed, high seed, T/2^22 and T log(min_p)."""
    n = len(params.temperature)
    if not 1 <= n <= 16 or not all(len(x) == n for x in (params.seed, params.top_p, params.top_k, params.min_p)):
        raise ValueError("Expected row-aligned sampling parameters for 1 to 16 rows")
    if not reset and previous is None:
        raise ValueError("Initial upload must reset sampling state")
    values = np.zeros((16, 4), dtype=np.uint32) if previous is None else previous.copy()
    for i, (t, p, k, minimum, seed) in enumerate(
        zip(params.temperature, params.top_p, params.top_k, params.min_p, params.seed)
    ):
        if not (math.isfinite(t) and t >= 0 and 0 <= minimum <= 1):
            raise ValueError(f"Invalid temperature or min_p at row {i}")
        if t and (0 < k < VOCAB or p != 1):
            raise ValueError("Only unbounded top_k and top_p are supported on the stochastic path")
        if reset:
            seed = secrets.randbits(64) if seed is None else int(seed)
            values[i, :2] = [seed & MASK, (seed >> 32) & MASK]
        values.view(np.float32)[i, 2:] = [t / SCALE, t * math.log(minimum) if minimum else -np.inf]
    return values


def words(ids, position, lo, hi):
    x = np.asarray(ids, dtype=np.uint64)
    y = position ^ int(hi)
    key = (int(lo) + int(hi) * 0x85EBCA6B) & MASK
    for _ in range(10):
        product = x * np.uint64(0xD256D193)
        x, y = (product >> 32) ^ y ^ key, product & MASK
        key = (key + 0x9E3779B9) & MASK
    return x


def noise(q, exact=False):
    if exact:
        u = (q.astype(np.float64) + 0.5) / 2**32
        return -np.log(-np.log(u))
    return fixed_noise(q).astype(np.float32) / np.float32(SCALE)


def fixed_noise(q):
    side = q >> 31
    z = np.minimum(q, MASK - q) * 2 + 1
    exponents = np.frexp(z.astype(np.float64))[1] - 1
    bits = (z << (31 - exponents).astype(np.uint64)).astype(np.uint32)
    i = ((side * 32 + exponents) * 129 + ((bits >> 24) & 127)).astype(np.int32)
    frac = ((bits >> 11) & 8191).astype(np.int32)
    table = quantiles()
    g = table[i] + (((table[i + 1] - table[i]) * frac + 4096) >> 13)
    return g


def pick(logits, policy, positions, exact=False):
    out = torch.zeros(32, dtype=torch.int32)
    for i, (row, pos) in enumerate(zip(logits.numpy(), positions)):
        if int(pos) < 0:
            continue
        temperature, delta = policy[i].view(np.float32)[2:]
        if temperature == 0:
            out[i] = int(row.argmax())
            continue
        ids = np.flatnonzero(row >= row.max() + delta)
        q = words(ids, int(pos), *policy[i, :2])
        scores = row[ids] + (temperature * np.float32(SCALE)) * noise(q, exact)
        out[i] = int(ids[scores.argmax()])
    return out
