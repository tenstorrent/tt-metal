# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Request routing and work layout for exact full-vocabulary device sampling (Gumbel-max), without ttnn or torch.

TTSampling's top-k path samples from the top ``max_top_k`` (32) candidates of every row, so a row that asks
for no top-k filter (OpenAI defaults: temperature 1, top_p 1, no top_k) is not exact on it. The full-vocab
path (``tt_gumbel.GumbelSampler``) draws ``argmax_i(logits_i + T * G_i)`` over the whole vocabulary, with
``G_i`` i.i.d. Gumbel noise in FP32: that is an exact draw from ``softmax(logits / T)``, and with ``T = 0``
(no noise) it is the greedy argmax, lowest token id on ties. It covers exactly the rows below; anything else
keeps the top-k path (and, through the vLLM plugin, the host sampler):

* greedy rows: ``k == 1`` or ``p == 0`` after ``format_sampling_params`` (temperature 0 arrives as
  ``k = 1, p = 0, temp = 1``);
* full-vocab rows: no top-k filter (``k < 1`` or ``k >= vocab_size``), ``top_p == 1`` and a positive finite
  temperature. ``temp`` here is the formatted value, the inverse temperature ``1 / T``.

top_k in (1, vocab_size) and top_p < 1 need the sorted candidates and stay on the top-k path. Request seeds,
log-probs and anything the plugin keeps on the host are excluded by the caller (see ``batch_route``).

This module imports neither ttnn nor torch so its rules (routing, noise seeds, which device and core reads which
vocabulary ids) can be unit-tested anywhere.
"""

from __future__ import annotations

from typing import Iterable, Sequence

GREEDY = "greedy"
FULL_VOCAB = "full_vocab"
OTHER = "other"

# Canonical "no top-k filter" value that format_sampling_params(clamp_top_k=False) writes for k < 1.
NO_TOP_K = 0
TILE = 32

# Temperatures T the path takes: 2^-64 <= T <= 2^64 (any real request). The kernel scores (logit - M) + T * G in FP32.
# With T <= 2^64, T * G stays below 2^69, and a logit - M that overflows to -inf (logits near +-2^127) means a gap
# above 2^64 T, which softmax(logits / T) also gives probability 0. With T >= 2^-64, T * G stays far above the FP32
# subnormal range. Rows outside the range stay on the top-k path (the vLLM plugin samples them on the host).
MIN_TEMPERATURE = 2.0**-64
MAX_TEMPERATURE = 2.0**64

_MASK32 = 0xFFFFFFFF

# Meshes the path is validated on in hardware (ids, greedy exactness, statistics, trace replay): Blackhole, one row
# of exactly this many devices (P150, P300, QuietBox 2). TTSampling refuses the path elsewhere (unsupported_mesh_reason).
VALIDATED_DEVICE_COUNTS = (1, 2, 4)


def unsupported_mesh_reason(arch_name: str, cluster_shape) -> str | None:
    """Why the full-vocab path is not validated on this mesh, or None when it is.

    arch_name: ttnn.get_arch_name() ("blackhole", "wormhole_b0", ...); cluster_shape: (rows, cols) of the mesh.
    Wormhole (other SFPU log / log1p kernels), 1x3, 2D meshes and more devices (sampling_dp > 1, Galaxy) are not
    tested.
    """
    if "blackhole" not in str(arch_name).lower():
        return f"validated on Blackhole only, this device is {arch_name}"
    rows, cols = (int(d) for d in cluster_shape)
    if rows != 1 or cols not in VALIDATED_DEVICE_COUNTS:
        return f"validated on Blackhole meshes of 1x1, 1x2 and 1x4, this mesh is {rows}x{cols}"
    return None


def _as_list(values, n: int | None = None) -> list:
    if values is None:
        return [None] * (n or 0)
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (int, float)):
        return [values] * (n or 1)
    return list(values)


def classify_row(k, p, temp, vocab_size: int) -> str:
    """GREEDY, FULL_VOCAB or OTHER for one row of formatted sampling parameters.

    ``k`` must be the top-k before clamping to ``max_top_k`` (``format_sampling_params(clamp_top_k=False)``),
    ``temp`` the formatted inverse temperature. A full-vocab row needs a temperature in
    [MIN_TEMPERATURE, MAX_TEMPERATURE].
    """
    try:
        k = int(k)
        p = float(p)
        temp = float(temp)
    except (TypeError, ValueError):
        return OTHER
    if k == 1 or p == 0.0:
        return GREEDY
    unbounded_k = k < 1 or k >= vocab_size
    if unbounded_k and p == 1.0 and 1.0 / MAX_TEMPERATURE <= temp <= 1.0 / MIN_TEMPERATURE:
        return FULL_VOCAB
    return OTHER


def classify_rows(k, p, temp, vocab_size: int) -> list[str]:
    ks, ps, temps = _as_list(k), _as_list(p), _as_list(temp)
    n = max(len(ks), len(ps), len(temps))
    ks, ps, temps = (v * n if len(v) == 1 else v for v in (ks, ps, temps))
    if not len(ks) == len(ps) == len(temps):
        raise ValueError(f"k, p and temp describe different row counts: {len(ks)}, {len(ps)}, {len(temps)}")
    return [classify_row(k_, p_, t_, vocab_size) for k_, p_, t_ in zip(ks, ps, temps)]


def batch_route(kinds: Sequence[str], *, request_seeded: bool = False, log_probs: bool = False) -> bool:
    """True when the full-vocab path can sample the whole batch exactly.

    Every row must be greedy or full-vocab, at least one full-vocab. A batch with a request seed (the device
    noise does not follow request seeds) or with log-probs (the full-vocab path reports none) stays on the
    top-k path.
    """
    if request_seeded or log_probs:
        return False
    return FULL_VOCAB in kinds and all(kind in (GREEDY, FULL_VOCAB) for kind in kinds)


def noise_weights(kinds: Sequence[str], temp) -> list[float]:
    """Per-row Gumbel noise weight: the temperature ``T = 1 / temp`` for full-vocab rows, 0 for greedy rows.

    ``argmax(logits + T * G)`` equals ``argmax(logits / T + G)`` for ``T > 0``, so scaling the noise instead of
    the logits keeps the logits exact (no rounding of ``logits / T``) and lets greedy rows share the program
    (weight 0: plain argmax).
    """
    temps = _as_list(temp, len(kinds))
    if len(temps) == 1:
        temps = temps * len(kinds)
    return [1.0 / float(t) if kind == FULL_VOCAB else 0.0 for kind, t in zip(kinds, temps)]


def has_request_seed(seeds: Iterable | None) -> bool:
    """Any explicit request seed in formatted per-row seeds (None means unseeded)."""
    if seeds is None:
        return False
    return any(seed is not None for seed in _as_list(seeds))


def _mix32(x: int) -> int:
    """32-bit finalizer (lowbias32); the device kernel uses the same mix for its per-launch seed."""
    x &= _MASK32
    x ^= x >> 16
    x = (x * 0x7FEB352D) & _MASK32
    x ^= x >> 15
    x = (x * 0x846CA68B) & _MASK32
    x ^= x >> 16
    return x


def core_base_seeds(base_seed: int, vocab_shard: int, dp_group: int, num_cores: int) -> list[int]:
    """Base seeds of the noise cores of one device.

    Devices holding the same vocab shard for the same users (replicas along the non-sampling mesh axis when
    ``sampling_dp == 1``) must draw identical noise so they agree on the token; different shards and different
    user groups must draw independent noise.
    """
    shard_seed = _mix32(_mix32(base_seed ^ 0x9E3779B9) ^ (vocab_shard * 0x85EBCA6B) ^ (dp_group * 0xC2B2AE35))
    return [_mix32(shard_seed ^ _mix32(core + 1)) for core in range(num_cores)]


def launch_seed(core_seed: int, counter: int) -> int:
    """Seed a noise core gives its PRNG on launch number ``counter`` (mirrors kernels/gumbel_compute.cpp)."""
    return _mix32(core_seed ^ _mix32(counter))


def mesh_coords(cluster_shape) -> list[tuple[int, int]]:
    rows, cols = (int(x) for x in cluster_shape)
    return [(r, c) for r in range(rows) for c in range(cols)]


def vocab_shard_and_group(coord, cluster_shape, sampling_all_gather_axis: int, sampling_dp: int) -> tuple[int, int]:
    """(vocab shard index, user group index) of the device at ``coord``, as TTSampling lays out the logits:
    1-D meshes shard the vocab along the long axis; 2-D meshes along ``sampling_all_gather_axis``, the other axis
    holding replicas (``sampling_dp == 1``) or separate user groups (``sampling_dp > 1``)."""
    rows, cols = (int(x) for x in cluster_shape)
    r, c = coord
    if rows == 1 and cols == 1:
        return 0, 0
    if rows == 1:
        return c, 0
    if cols == 1:
        return r, 0
    shard, other = (r, c) if sampling_all_gather_axis == 0 else (c, r)
    return shard, (other if sampling_dp > 1 else 0)


def split_tiles(n_tiles: int, n_cores: int) -> list[tuple[int, int]]:
    """(first tile, tile count) of each core: contiguous ranges, the first ``n_tiles % n_cores`` one tile longer."""
    q, rem = divmod(n_tiles, n_cores)
    ranges, t0 = [], 0
    for i in range(n_cores):
        n = q + (1 if i < rem else 0)
        ranges.append((t0, n))
        t0 += n
    return ranges


def core_work(vocab_size: int, shard_width: int, shard: int, num_cores: int) -> list[tuple[int, int, int, int]]:
    """Work of each noise core of a device holding vocab shard ``shard`` (global ids ``shard * shard_width`` to
    ``(shard + 1) * shard_width - 1``): (first local tile, tile count, global id of that tile's column 0, columns
    scanned in the core's last tile). Only real ids (< ``vocab_size``) are covered: tiles past them are not read
    and the last real tile is cut at the last real id, so padded ids are never drawn whatever their logits."""
    real = max(0, min(vocab_size - shard * shard_width, shard_width))
    n_tiles = -(-real // TILE)
    last_cols = real - TILE * (n_tiles - 1) if n_tiles else TILE
    return [
        (t0, n, shard * shard_width + t0 * TILE, last_cols if n and t0 + n == n_tiles else TILE)
        for t0, n in split_tiles(n_tiles, num_cores)
    ]
