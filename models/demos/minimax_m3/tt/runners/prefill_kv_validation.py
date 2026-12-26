# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3 KV-cache golden PCC validation (bring-up only — never used in serving).

Per-layer K / V / index_k PCC: the device cache (one ``runtime.read_slot_kv`` read-back, un-rotated per
layer on host via ``naturalize_kv_block``) vs the golden trace written
by ``scripts/generate_golden_kv_cache.py`` (keys ``key/value/index_k_cache_layer_N``, HF layout). The
device stores K / index_k Meta-RoPE swizzled over the rotary slice (``ModelArgs.load_state_dict`` ->
``convert_hf_qkv_to_meta_format_partial``), so we permute the golden's rotary slice (HF half-split ->
Meta interleaved; identity tail) before comparing. V is raw (no swizzle).

Ported from ``tests/galaxy_prefill_kv_pcc.py::check_kv_pcc``. Reached via
``TtPrefillRuntime.kv_cache_pcc_check``, whose callers are all out-of-tree or bring-up scripts — the
prefill runner never PCCs. At <= 2048 tokens MSA == dense so the dense golden matches; above that the device's block-sparse
MSA diverges from the dense golden (see the m3-cpu-reference-model notes).
"""

import os
from pathlib import Path

import torch
from loguru import logger

from models.common.utility_functions import comp_pcc
from models.common.utils import blockcyclic_positions
from models.demos.common.prefill.runners.runner_utils import resolve_trace_dir


def naturalize_kv_block(
    block: torch.Tensor, n_tokens: int, sp_factor: int, chunk_size: int, max_seq_len: int
) -> torch.Tensor:
    """Un-rotate a host cache block from on-device block-cyclic seq order to NATURAL token order.

    ``block`` is ``[..., seq_cache, head_dim]`` (seq is dim -2), the ConcatMesh2dToTensor layout.
    Inverse of the ``update_padded_kv_cache`` writer. Returns ``[..., n_tokens, head_dim]``.
    """
    p = blockcyclic_positions(sp_factor, chunk_size, max_seq_len)
    nat = torch.empty_like(block)
    nat[..., p, :] = block
    return nat[..., :n_tokens, :]


def _hf_to_meta_rotary_perm(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Column permutation mapping the HF golden K's rotary slice (half-split) to the device's Meta
    interleaved layout; identity on the non-rotary tail."""
    half = rotary_dim // 2
    src = list(range(head_dim))
    for m in range(rotary_dim):
        src[m] = half * (m % 2) + (m // 2)
    return torch.tensor(src, dtype=torch.long)


# Image positions: layer 0 shows a missing or misplaced image (placed right: V PCC 0.9999). Deeper, their K/V drift from
# the fp32 golden even in plain bf16 (V PCC 0.72 on CPU, 0.545 on device), so there only a collapse fails (misplaced rows
# fall to about 0.1). Gated on V, where these were measured.
IMAGE_LAYER0_PCC = 0.99
IMAGE_FLOOR_PCC = 0.3


def image_spans(meta: dict) -> list:
    """[(start, end)] of the images in a golden trace's metadata.json."""
    return [(i["start_pos"], i["start_pos"] + i["num_tokens"]) for i in meta.get("images", [])]


def kv_regions(spans, n_tokens):
    """[(label, positions, is_image)] over [0, n_tokens): every text position as one region, then each image span."""
    if any(b <= a for a, b in spans):
        raise ValueError(f"empty image span in {spans}")
    spans = [(a, min(b, n_tokens)) for a, b in spans if a < n_tokens]
    is_image = torch.zeros(n_tokens, dtype=torch.bool)
    for a, b in spans:
        is_image[a:b] = True
    if is_image.all():
        raise ValueError(f"no text positions in the first {n_tokens} tokens")
    text = (~is_image).nonzero().flatten() if spans else slice(0, n_tokens)
    return [("text", text, False)] + [(f"image [{a}, {b})", slice(a, b), True) for a, b in spans]


class KvPccGate:
    """Per-layer K / V / index_k PCC over a golden's regions. The text positions are pooled and gated at the
    threshold; each image span is gated on V: IMAGE_LAYER0_PCC at layer 0, IMAGE_FLOOR_PCC deeper."""

    def __init__(self, spans, n_tokens):
        self.regions = kv_regions(spans, n_tokens)
        self.text_mins = {"K": 1.0, "V": 1.0, "index_k": 1.0}
        self.image_mins, self.image_failures, self.n_layers = {}, [], 0

    def add_layer(self, layer: int, pairs: dict) -> str:
        """PCC every region of one (global) layer; ``pairs`` maps K / V / index_k to (golden, device). Returns the
        layer's log line."""
        self.n_layers += 1
        line = f"  layer {layer:>2}:"
        for label, pos, is_image in self.regions:
            pccs = {n: float(comp_pcc(g[..., pos, :], d[..., pos, :], 0.0)[1]) for n, (g, d) in pairs.items()}
            if len(self.regions) > 1:
                line += f" | {label}"
            line += "".join(f" {n}={p:.5f}" for n, p in pccs.items())
            if not is_image:
                self.text_mins.update({n: min(self.text_mins[n], p) for n, p in pccs.items()})
                continue
            depth, bar = ("layer 0", IMAGE_LAYER0_PCC) if layer == 0 else ("deeper", IMAGE_FLOOR_PCC)
            self.image_mins[depth] = min(self.image_mins.get(depth, 1.0), pccs["V"])
            if pccs["V"] < bar:
                self.image_failures.append(f"layer {layer} {label} V={pccs['V']:.5f} < {bar}")
        return line

    def failures(self, threshold: float) -> list:
        """Log the minima; return why the check fails (empty: it passes)."""
        m = self.text_mins
        min_pcc = min(m.values())
        logger.info(
            f"[kv-pcc] min PCC across {self.n_layers} layers{', text positions' if self.image_mins else ''}: "
            f"K={m['K']:.5f} V={m['V']:.5f} index_k={m['index_k']:.5f} (overall {min_pcc:.5f}, threshold {threshold})"
        )
        if self.image_mins:
            logger.info(
                f"[kv-pcc] min V PCC at image positions: {', '.join(f'{k} {v:.5f}' for k, v in self.image_mins.items())}"
            )
        out = [f"KV-cache PCC {min_pcc:.5f} < threshold {threshold}"] if min_pcc < threshold else []
        if self.image_failures:
            out.append(
                f"KV-cache PCC at image positions, {len(self.image_failures)} below: {', '.join(self.image_failures[:3])}"
            )
        return out


def kv_cache_pcc_check(
    runtime, kv_cache, *, slot_id: int, n_chunks: int, trace_dir=None, first_layer_idx: int = 0, real_len=None
):
    """PCC the populated ``kv_cache`` (slot ``slot_id``) against the golden trace; return the min per-layer
    PCC across K / V / index_k at text positions and assert the KvPccGate passes (unless record-only). ``real_len`` further
    caps the compared extent to the real (non-pad) tokens (used by the migration validators).

    Env:
      PREFILL_STANDALONE_CHUNKED_PCC          min PCC threshold (default 0.88)
      PREFILL_STANDALONE_CHUNKED_RECORD_ONLY  "1" -> log PCC, skip the assert (record a new baseline)
    """
    from safetensors import safe_open

    hf_config = runtime.hf_config
    num_layers = runtime.config.num_layers
    chunk_size = runtime.config.chunk_size

    trace_dir = resolve_trace_dir(trace_dir or os.environ["PREFILL_TRACE_DIR"])
    import json

    with open(Path(trace_dir) / "metadata.json") as f:
        meta = json.load(f)
    token_ids = list(meta["token_ids"])
    # Compare only the real prompt tokens this run actually filled (chunk-aligned cap; real_len tightens it).
    n_tokens = min(len(token_ids), n_chunks * chunk_size)
    if real_len:
        n_tokens = min(n_tokens, real_len)

    head_dim = hf_config.head_dim
    rotary_dim = hf_config.rotary_dim
    src = _hf_to_meta_rotary_perm(head_dim, rotary_dim)

    kv_dir = Path(trace_dir) / "kv_cache"
    threshold = float(os.environ.get("PREFILL_STANDALONE_CHUNKED_PCC", "0.88"))
    record_only = os.environ.get("PREFILL_STANDALONE_CHUNKED_RECORD_ONLY", "0") == "1"

    logger.info(
        f"[kv-pcc] per-layer K / V / index_k vs golden ({trace_dir}) for slot={slot_id}, "
        f"{n_tokens} tokens, layers [{first_layer_idx}, {first_layer_idx + num_layers}):"
    )
    gate = KvPccGate(image_spans(meta), n_tokens)
    # One slot read-back (device-side slice + one mesh compose per cache); each layer is un-rotated on
    # host below. Reading per layer would re-copy the packed cache num_layers times over PCIe.
    k_blk, v_blk, ik_blk = runtime.read_slot_kv(kv_cache, slot_id)
    sp, chunk, seq = runtime.config.sp_factor, chunk_size, runtime.config.max_seq_len
    for L in range(num_layers):
        gL = first_layer_idx + L  # device layer L == global (golden) layer first_layer_idx + L
        dev_k = naturalize_kv_block(k_blk[L], n_tokens, sp, chunk, seq).unsqueeze(0)
        dev_v = naturalize_kv_block(v_blk[L], n_tokens, sp, chunk, seq).unsqueeze(0)
        dev_ik = naturalize_kv_block(ik_blk[L], n_tokens, sp, chunk, seq).unsqueeze(0)
        with safe_open(str(kv_dir / f"layer_{gL}.safetensors"), framework="pt") as h:
            keys = set(h.keys())
            g_k = h.get_tensor(f"key_cache_layer_{gL}").float()[:, :, :n_tokens, :][..., src]  # HF -> Meta
            g_v = h.get_tensor(f"value_cache_layer_{gL}").float()[:, :, :n_tokens, :]
            has_ik = f"index_k_cache_layer_{gL}" in keys
            g_ik = h.get_tensor(f"index_k_cache_layer_{gL}").float()[:, :, :n_tokens, :][..., src] if has_ik else None

        pairs = {"K": (g_k, dev_k), "V": (g_v, dev_v)} | ({"index_k": (g_ik, dev_ik)} if has_ik else {})
        logger.info(gate.add_layer(gL, pairs))

    failures = gate.failures(threshold)
    if record_only and failures:
        logger.warning(f"[kv-pcc] record-only, would fail: {'; '.join(failures)}")
    assert record_only or not failures, "; ".join(failures)
    return min(gate.text_mins.values())
