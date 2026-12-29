# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill resumed on a chunk boundary through the serving runtime's grouped forward, against a full recompute.

The runtime is built with ``moe_chunks`` 2 over layers 0-3 (three sliding layers and the first global one) and the
head, on the adapter's window-only cache, and every forward goes through its packed entry ``prefill_forward``, two
chunks per forward as the runner sends them. Slot 0 prefills the prompt ``[0, N)`` in one request: groups [0, 1] and
[2, 3], then chunk 4 alone (partial). Slot 1 prefills ``[0, P)`` in one request and resumes at ``P`` in a second one,
whose first forward loads the local slabs from the rings slot 1 exported at ``P``. At the even boundary ``P`` = 2
chunks, ``group_chunks`` forms the full prompt's groups, so every MoE sums the same rows in the same order: the global
layer's K/V over all ``N`` positions (which also covers the earlier layers' outputs), the sliding layers' exported
rings and the trailing chunk's logits must equal slot 0's bit for bit. At the odd boundary ``P`` = 3 chunks, slot 1
runs chunks 2, 3 and 4 alone, so its MoE sums differ; that case is logged for information and not gated.
"""

import json

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.common.prefill.prefill_chunk import PrefillChunk, pad_chunks
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    CHUNK_SIZE,
    DEVICE_PARAMS,
    MESH_SHAPE,
    MODEL_DIR,
    TOPOLOGY,
    TTFT_DOC,
)
from models.demos.ergo_d_p.tests.test_ergo_prefix_resume import _host_rows, _slot_rows
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.tt_prefill_runtime import ErgoPrefillRuntime
from models.demos.gpt_oss_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

NUM_LAYERS = 4
MOE_CHUNKS = 2
N_TOKENS = 4 * CHUNK_SIZE + CHUNK_SIZE // 3
FULL, RESUMED = 0, 1
CASES = [("even", 2 * CHUNK_SIZE, True), ("odd", 3 * CHUNK_SIZE, False)]


def forwards(begin: int, end: int) -> list[list[PrefillChunk]]:
    """One request's ``(start, end)`` chunks in forwards of ``MOE_CHUNKS`` consecutive chunks, as the runner packs."""
    chunks = [(a, min(a + CHUNK_SIZE, end)) for a in range(begin, end, CHUNK_SIZE)]
    return [chunks[i : i + MOE_CHUNKS] for i in range(0, len(chunks), MOE_CHUNKS)]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("name, resume_at, gated", CASES, ids=[name for name, _, _ in CASES])
@pytest.mark.timeout(1800)
def test_pair_resume_matches_full_recompute(mesh_device, device_params, name, resume_at, gated):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    ids = json.loads(TTFT_DOC.read_text())["ids"][:N_TOKENS]
    assert len(ids) == N_TOKENS, f"document has only {len(ids)} tokens"
    max_seq_len = (-(-N_TOKENS // CHUNK_SIZE) + 2) * CHUNK_SIZE
    padded = ids + [0] * (max_seq_len - N_TOKENS)
    runtime = ErgoPrefillRuntime(
        mesh_device,
        config,
        {},
        TtPrefillRuntimeConfig(
            num_layers=NUM_LAYERS,
            max_seq_len=max_seq_len,
            mesh_shape=MESH_SHAPE,
            default_chunk_size=CHUNK_SIZE,
            num_users=2,
            topology=TOPOLOGY,
            weight_cache_path=CACHE_ROOT,
            owns_kv_cache=False,
        ),
        moe_chunks=MOE_CHUNKS,
    )
    adapter = get_adapter("ergo_d_p")
    params = PrefillRunParams(
        mesh_shape=MESH_SHAPE,
        num_layers=NUM_LAYERS,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=max_seq_len,
        chunk_size=CHUNK_SIZE,
        num_users=2,
        capacity_factor=8,
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=False,
        weight_cache_path=CACHE_ROOT,
        forward_chunks=MOE_CHUNKS,
    )
    kv_caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=config, params=params)

    logits = {}
    schedule = [(FULL, forwards(0, N_TOKENS))]
    schedule += [(RESUMED, forwards(0, resume_at)), (RESUMED, forwards(resume_at, N_TOKENS))]
    for slot, request in schedule:
        for chunks in request:
            last = len(chunks) == 1 and chunks[0][1] == N_TOKENS
            inp = runtime.make_forward_input(
                [padded[a : a + CHUNK_SIZE] for a, _ in chunks] + [[0] * CHUNK_SIZE] * (MOE_CHUNKS - len(chunks)),
                [a for a, _ in chunks] + [0] * (MOE_CHUNKS - len(chunks)),
            )
            out = runtime.prefill_forward(
                inp,
                kv_caches,
                pad_chunks([PrefillChunk(slot, a, b) for a, b in chunks], MOE_CHUNKS),
                skip_lm_head=not last,
            )
            if last:
                ((start, end),) = chunks
                logits[slot] = _host_rows(mesh_device, out, tp_sharded=True)[: end - start, : config.vocab_size]
                out.deallocate(True)
    ttnn.synchronize_device(mesh_device)

    bounded, rings = kv_caches[0], kv_caches.rings
    keep = blockcyclic_positions(MESH_SHAPE[0], CHUNK_SIZE, max_seq_len) < N_TOKENS
    pairs = [] if len(logits) < 2 else [("trailing chunk logits", logits[FULL], logits[RESUMED])]
    for kv in ("k", "v"):
        for layer in range(NUM_LAYERS):
            sliding, ordinal, n_type = bounded.layer_map[layer]
            if not sliding:
                full, resumed = (
                    _slot_rows(mesh_device, getattr(bounded, kv), slot * n_type + ordinal)[:, keep]
                    for slot in (FULL, RESUMED)
                )
                pairs.append((f"L{layer} {kv}", full, resumed))
        shards = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(getattr(rings, kv))]
        pairs.append((f"rings {kv}", torch.stack([s[FULL] for s in shards]), torch.stack([s[RESUMED] for s in shards])))
    mismatched = []
    for stream, full, resumed in pairs:
        value = float(comp_pcc(full.float(), resumed.float(), 0.0)[1])
        err = (full.float() - resumed.float()).abs().max().item()
        logger.info(
            f"[ergo-pf] pair resume@{resume_at} ({name}) vs full recompute {stream}: pcc={value:.6f} max_abs_err={err:.4g}"
        )
        if not torch.equal(full, resumed):
            mismatched.append((stream, int((full != resumed).sum())))
    if len(logits) == 2:
        agree = (logits[FULL].argmax(-1) == logits[RESUMED].argmax(-1)).float().mean().item()
        logger.info(f"[ergo-pf] pair resume@{resume_at} ({name}) trailing chunk argmax agreement={agree:.4f}")
    logger.info(f"[ergo-pf] pair resume@{resume_at} ({name}) streams differing from the recompute: {mismatched}")
    if gated:
        assert len(logits) == 2, "the trailing chunk produced no logits"
        assert not mismatched, f"the resume differs from the full recompute (stream, differing elements): {mismatched}"
