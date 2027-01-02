# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Test-side glue around the sparse-MLA CPU reference package (`reference.cpu_deepseek_v32`).

The package owns the model + weights API (see its `README.md`): a single canonical weights dict
(HF naming) constructs both `ttMLA` and `SparseMLAReference`, so device and truth are bit-identical
and PCC is meaningful. This module only adds what's specific to the test harness: deterministic input
generation, the per-variant disk cache for reference outputs, and a small weight-source helper.
"""

import hashlib
import os
from pathlib import Path
from typing import Callable, NamedTuple

import torch
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import (
    CANONICAL_WEIGHT_NAMES,
    IndexerPrecision,
    SparseMLAConfig,
    SparseMLAReference,
    Weights,
    pretrained_mla_weights,
    random_mla_weights,
)
from models.demos.deepseek_v3_d_p.tt.mla.indexer import INDEXER_WEIGHT_NAMES

# Boundary check: the package's canonical indexer weight names must match the ttnn contract
# (TtIndexer.WEIGHT_NAMES), so a device-side rename surfaces here instead of drifting silently.
_CONTRACT_INDEXER_KEYS = frozenset(f"{n}.weight" for n in INDEXER_WEIGHT_NAMES)
_EMITTED_INDEXER_KEYS = frozenset(k for k in CANONICAL_WEIGHT_NAMES if k.startswith("indexer."))
assert _EMITTED_INDEXER_KEYS == _CONTRACT_INDEXER_KEYS, (
    f"canonical indexer keys drifted from TtIndexer.WEIGHT_NAMES: "
    f"{sorted(_EMITTED_INDEXER_KEYS)} != {sorted(_CONTRACT_INDEXER_KEYS)}"
)


def cpu_ref_cache_dir(variant) -> Path:
    """Disk cache dir for this variant's CPU reference outputs (env override, else /tmp)."""
    env = variant.mla_ref_cache_env or "DEEPSEEK_V3_MLA_REF_CACHE"
    return Path(os.environ.get(env, f"/tmp/{variant.name}_mla_ref_cache"))


def build_weights(variant, config, *, seed=42, layer=None, checkpoint_path=None, repo=None) -> tuple[Weights, str]:
    """Canonical weights + a source tag (so random/pretrained ref caches never collide).

    Random by default; pretrained layer `layer` from a local `checkpoint_path` or HF `repo` (defaulting
    to the variant's own `hf_repo_id` — the test owns the repo, per the reference API). The same dict
    feeds both the device (`ttMLA`) and the CPU truth (`SparseMLAReference`).
    """
    if checkpoint_path is not None:
        return pretrained_mla_weights(config, layer=layer or 0, checkpoint_path=checkpoint_path), f"ckptL{layer or 0}"
    if layer is not None:
        return pretrained_mla_weights(config, layer=layer, repo=repo or variant.hf_repo_id), f"layer{layer}"
    return random_mla_weights(config, seed=seed), f"random_seed{seed}"


def make_hidden(seq_len, hidden_size, seed=42, input_path=None):
    """MLA/indexer input [1, seq, hidden] bf16: from `input_path` (.pt, sliced/checked) or randn(seed)."""
    if input_path:
        t = torch.load(input_path, weights_only=True)
        t = t["hidden_states"] if isinstance(t, dict) else t
        t = t.reshape(-1, t.shape[-1])  # [.., hidden] -> [tokens, hidden]
        assert (
            t.shape[0] >= seq_len and t.shape[-1] == hidden_size
        ), f"input {tuple(t.shape)} can't supply [{seq_len}, {hidden_size}]"
        return t[:seq_len].reshape(1, seq_len, hidden_size).to(torch.bfloat16)
    torch.manual_seed(seed)
    return torch.randn(1, seq_len, hidden_size, dtype=torch.bfloat16)


def _semantics_tag(config) -> str:
    """Reference semantics a config selects beyond the weights tag, so a cached truth is never reused across them.

    Empty for the DS-V3.2 / GLM defaults, which keeps their existing cache entries valid.
    """
    eps = getattr(config, "index_k_norm_eps", None)
    return "" if eps is None else f"_knormeps{eps:g}"


def run_cpu_reference(config, weights, hidden_states, seq_len, cache_dir, cache_tag):
    """Single-shot sparse-MLA CPU truth (indexer active). Disk-cached (output + KVPE + index) under `cache_dir`.

    Returns (ref_output [1, seq, dim], ref_kvpe [1, 1, seq, kv_lora_rank + rope],
    ref_index [1, seq, index_head_dim]).
    """
    cache_path = Path(cache_dir) / f"{cache_tag}{_semantics_tag(config)}_seq{seq_len}.pt"
    if cache_path.exists():
        logger.info(f"Loading cached CPU reference from {cache_path}")
        cached = torch.load(cache_path, weights_only=True)
        if "ref_index" in cached:  # pre-index caches lack it — fall through and recompute
            return cached["ref_output"], cached["ref_kvpe"], cached["ref_index"]
        logger.info(f"Cached reference at {cache_path} predates the index cache; recomputing")

    ref = SparseMLAReference(config, weights, seq_len=seq_len)
    ref_output = ref.forward(hidden_states)
    ref_kvpe = ref.kvpe_cache  # device layout [1, 1, seq, kv_lora_rank + rope]
    ref_index = ref.index_cache  # [1, seq, index_head_dim]

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    torch.save({"ref_output": ref_output, "ref_kvpe": ref_kvpe, "ref_index": ref_index}, cache_path)
    logger.info(f"Saved CPU reference to {cache_path}")
    return ref_output, ref_kvpe, ref_index


def run_cpu_reference_ragged(config, weights, hidden_states, seq_len, bounds, cache_dir, cache_tag):
    """Chunk-loop sparse-MLA CPU truth for a RAGGED chunk schedule. Disk-cached.

    ``bounds`` is a list of (actual_start, actual_end) covering the POPULATED prefix [0, bounds[-1][1]),
    which is shorter than ``seq_len`` when the schedule is ragged. A chunk may carry
    FEWER real tokens than the device's fixed chunk width. Each call passes only that chunk's real rows,
    so the reference never sees the device's pad tail -- which is the point: the device output is sliced
    to the same real rows before comparing, and anything the pad rows did must not have changed them.

    Returns (ref_output [1, seq, dim], ref_kvpe [1, seq, kv_lora_rank + rope],
    ref_index [1, seq, index_head_dim]).
    """
    shape_key = "-".join(f"{a}:{b}" for a, b in bounds[:2]) + f"-x{len(bounds)}"
    cache_path = Path(cache_dir) / f"ragged_{cache_tag}{_semantics_tag(config)}_seq{seq_len}_{shape_key}.pt"
    if cache_path.exists():
        logger.info(f"Loading cached ragged CPU reference from {cache_path}")
        cached = torch.load(cache_path, weights_only=True)
        if "ref_index" in cached:
            return cached["ref_output"], cached["ref_kvpe"], cached["ref_index"]
        logger.info(f"Cached ragged reference at {cache_path} predates the index cache; recomputing")

    ref = SparseMLAReference(config, weights, seq_len=seq_len)
    outs = [ref.forward(hidden_states[:, a:b], actual_start=a) for a, b in bounds]
    ref_output = torch.cat(outs, dim=1)
    ref_kvpe = ref.kvpe_cache.squeeze(1)
    ref_index = ref.index_cache

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    torch.save({"ref_output": ref_output, "ref_kvpe": ref_kvpe, "ref_index": ref_index}, cache_path)
    logger.info(f"Saved ragged CPU reference to {cache_path}")
    return ref_output, ref_kvpe, ref_index


class ChunkedReference(NamedTuple):
    output: torch.Tensor  # [1, seq, dim]
    kvpe: torch.Tensor  # [1, seq, kv_lora_rank + rope]
    index: torch.Tensor  # [1, seq, index_head_dim]
    topk: torch.Tensor | None  # [seq, k], -1 for absent keys


# Covers the chunked forward, index key quantization and causal selection convention.
_CHUNKED_REFERENCE_VERSION = 2


def _chunked_reference_path(
    config, weights, hidden_states, seq_len, chunk, cache_dir, cache_tag, indexer_precision, collect_topk
) -> Path:
    # Source tags alone cannot distinguish two checkpoints for the same layer.
    signature = SparseMLAReference.config_signature(config, seq_len)
    h = hashlib.sha256(repr((cache_tag, signature, indexer_precision, collect_topk)).encode())
    for name, tensor in [("hidden", hidden_states), *sorted(weights.items())]:
        h.update(repr((name, tensor.dtype, tensor.shape)).encode())
        h.update(memoryview(tensor.detach().contiguous().view(torch.uint8).numpy()))
    return Path(cache_dir) / f"chunked_v{_CHUNKED_REFERENCE_VERSION}_{h.hexdigest()}_seq{seq_len}_c{chunk}.pt"


def _load_chunked_reference(path: Path, collect_topk: bool) -> ChunkedReference | None:
    if not path.exists():
        return None
    cached = torch.load(path, weights_only=True)
    topk = cached.get("ref_topk") if collect_topk else None
    if "ref_index" not in cached or (collect_topk and topk is None):
        logger.info(f"Incomplete chunked CPU reference at {path}, recomputing")
        return None
    logger.info(f"Loaded chunked CPU reference from {path}")
    return ChunkedReference(cached["ref_output"], cached["ref_kvpe"], cached["ref_index"], topk)


def _save_chunked_reference(path: Path, result: ChunkedReference) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(ref_output=result.output, ref_kvpe=result.kvpe, ref_index=result.index, ref_topk=result.topk), path)
    logger.info(f"Saved chunked CPU reference to {path}")


def _normalize_topk(ids: torch.Tensor, start: int, k: int) -> torch.Tensor:
    # Until k causal keys exist, topk may return masked future positions or fewer than k columns.
    positions = torch.arange(start, start + len(ids))[:, None]
    causal = ids.masked_fill(ids > positions, -1)
    return torch.nn.functional.pad(causal.int(), (0, k - ids.shape[-1]), value=-1)


def run_cpu_reference_chunked(
    config: SparseMLAConfig,
    weights: Weights,
    hidden_states: torch.Tensor,
    seq_len: int,
    chunk: int,
    cache_dir: Path,
    cache_tag: str,
    *,
    indexer_precision: IndexerPrecision = IndexerPrecision(),
    collect_topk: bool = False,
) -> ChunkedReference:
    """Run chunked sparse MLA, optionally returning each query's causal index selection."""
    path = _chunked_reference_path(
        config, weights, hidden_states, seq_len, chunk, cache_dir, cache_tag, indexer_precision, collect_topk
    )
    cached = _load_chunked_reference(path, collect_topk)
    if cached is not None:
        return cached

    ref = SparseMLAReference(config, weights, seq_len=seq_len, indexer_precision=indexer_precision)
    outputs, selections = [], []
    for start in range(0, seq_len, chunk):
        outputs.append(ref.forward(hidden_states[:, start : start + chunk], actual_start=start))
        if collect_topk:
            selections.append(_normalize_topk(ref.indexer_topk[0], start, config.index_topk))

    result = ChunkedReference(
        output=torch.cat(outputs, dim=1),
        kvpe=ref.kvpe_cache.squeeze(1),
        index=ref.index_cache,
        topk=torch.cat(selections) if selections else None,
    )
    _save_chunked_reference(path, result)
    return result


class AttentionCase(NamedTuple):
    """One device chunk and its independent reference, both in logical token order."""

    module: object
    forward: Callable
    reference: Callable
    read_cache: Callable
    limits: dict
    projection: tuple = ()
    recall: tuple = ()
    k_block: int | None = None
    length_multiple: int = 1
    storage: tuple = ()


class DispatchCase(NamedTuple):
    """Stack construction and reference inputs for the two sparse KV transports."""

    stack: Callable
    chunk: int
    starts: tuple | list | range
    inputs: Callable
    parts: tuple[str, ...]
    presend: tuple[bool, ...] = ()
    prefix: tuple | None = None
