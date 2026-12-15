# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PCC: MLA (DFlash2) drafter context latent (``TtDFlashMlaDrafter``) vs the torch port of blaze's ``latent_kv``.

    MESH_DEVICE=8x4 pytest models/demos/deepseek_v3_d_p/tests/dflash_prefill/test_dflash_mla.py -svv

Random (seeded, checkpoint-convention) weights for the prefill subset; the K3 DFlash2 preset config. Covers a
single chunk at offset 0 (finds rope/layout bugs first), multi-chunk streaming, a mid-sequence resume
(multi-turn: the first chunk is NOT rewritten), a non-zero slot, and both the TP-replicated and TP-deduped
latent cache. c_kv (cols 0-511) is checked before k_pe (512-575): c_kv never touches RoPE, so
c_kv-passes-while-k_pe-fails points at the rope table or pairing, not at the FC / taps / norm.
"""

import math
import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.runners.kv_bank_alignment import bank_aligned_seq_len_quantum
from models.demos.common.prefill.runners.migration import get_num_dram_banks
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.reference.dflash_prefill.mla_latent import (
    context_latents,
    synthetic_prefill_state_dict,
)
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import (
    DFlashDrafterConfig,
    kimi_k3_1_dflash2_mla_config,
    kimi_k3_dflash2_mla_config,
)
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_kv_validation import read_slot_dflash_latent
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_mla_drafter import TtDFlashMlaDrafter
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.utils import load_drafter_state_dict
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    allocate_dflash_mla_kv_cache,
    allocate_dflash_mla_sliding_window_kv_cache,
)
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from tt_py_test_utils_common.utils_for_testing import comp_pcc

PCC_THRESHOLD = 0.999
# PCC is scale-invariant; a missing YaRN amplitude or a gamma off by a constant would still pass it.
SCALE_TOL = 0.01
CHUNK_GLOBAL = PREFILL_CHUNK_TOKENS
CHUNK_GLOBAL_4X4 = 2560
K31_DFLASH2_DEFAULT = "/mnt/weka/model-cache/scratch/aling/moonshotai/Kimi-K3.1-Dflash2-Preview"
TRACE_REGION_SIZE = 64 * 1024 * 1024


def _bank_aligned_cache_seq(mesh_device, ctx_len: int, chunk_global: int, *, tp_shard_kv: bool) -> int:
    """Smallest cache depth >= ctx_len that is both a whole number of chunks and DRAM bank-aligned (production layout)."""
    sp, tp = tuple(mesh_device.shape)
    stripes = sp * (tp if tp_shard_kv else 1)
    quantum = math.lcm(chunk_global, bank_aligned_seq_len_quantum(stripes, get_num_dram_banks(mesh_device)))
    return ((ctx_len + quantum - 1) // quantum) * quantum


def _tap_chunk(mesh_device, drafter, cfg, taps, lo, chunk_global):
    """Feed one chunk's taps, TP-sharded on hidden and SP-sharded on seq (each chip taps its own slice)."""
    mesh_shape = tuple(mesh_device.shape)
    dims = [None, None]
    dims[1] = 3
    dims[0] = 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims)
    H = cfg.hidden_size
    drafter.reset()
    for tid, tap in zip(cfg.target_layer_ids, taps):
        h = tap[lo : lo + chunk_global].to(torch.bfloat16).reshape(1, 1, chunk_global, H)
        h_tt = ttnn.from_torch(
            h,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )
        drafter.tap(h_tt, tid)
        ttnn.deallocate(h_tt)


def _check(expected, actual, tag, *, kv_lora_rank: int):
    for i in range(expected.shape[0]):
        for part, cols in (("c_kv", slice(0, kv_lora_rank)), ("k_pe", slice(kv_lora_rank, None))):
            e, a = expected[i, :, cols], actual[i, :, cols]
            ok, pcc = comp_pcc(e, a, PCC_THRESHOLD)
            scale = (a.norm() / e.norm()).item()
            logger.info(f"{tag} layer {i} {part}: pcc={pcc} scale={scale:.4f}")
            assert ok, f"{tag} layer {i} {part}: PCC {pcc} < {PCC_THRESHOLD}"
            assert abs(scale - 1.0) <= SCALE_TOL, f"{tag} layer {i} {part}: ||dev||/||ref|| = {scale:.4f}"


@pytest.mark.timeout(0)
@pytest.mark.parametrize("tp_shard_kv", [False, True], ids=["tp-replicated", "tp-dedup"])
@pytest.mark.parametrize(
    "n_chunks, first_chunk, slot_idx, num_users",
    [
        pytest.param(1, 0, 0, 1, id="1chunk-offset0"),
        pytest.param(2, 0, 0, 1, id="2chunk"),
        pytest.param(3, 1, 0, 1, id="resume-at-chunk1"),
        pytest.param(2, 0, 1, 2, id="slot1-of-2"),
    ],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(fabric_payload_size=DeepSeekV3Config.FABRIC_PAYLOAD_SIZE),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_dflash_mla_latent_pcc(
    mesh_device, device_params, num_links, tp_shard_kv, n_chunks, first_chunk, slot_idx, num_users
):
    topology = per_axis_topology(device_params["fabric_config"])[1]
    cfg = kimi_k3_dflash2_mla_config()
    sd = synthetic_prefill_state_dict(cfg)
    ctx_len = n_chunks * CHUNK_GLOBAL
    cache_seq = _bank_aligned_cache_seq(mesh_device, ctx_len, CHUNK_GLOBAL, tp_shard_kv=tp_shard_kv)

    gen = torch.Generator().manual_seed(0)
    taps = [torch.randn(ctx_len, cfg.hidden_size, generator=gen) for _ in cfg.target_layer_ids]
    expected = context_latents(sd, taps, cfg)  # [layers, ctx_len, 576]

    drafter = TtDFlashMlaDrafter(
        mesh_device,
        cfg,
        state_dict=sd,
        sp_axis=0,
        tp_axis=1,
        max_seq_len=cache_seq,
        chunk_size=CHUNK_GLOBAL,
        num_links=num_links,
        topology=topology,
        tp_shard_kv=tp_shard_kv,
    )
    cache = allocate_dflash_mla_kv_cache(
        mesh_device, cfg, cache_seq, num_users=num_users, tp_shard_kv=tp_shard_kv, bank_aligned=True
    )
    for c in range(first_chunk, n_chunks):
        lo = c * CHUNK_GLOBAL
        _tap_chunk(mesh_device, drafter, cfg, taps, lo, CHUNK_GLOBAL)
        drafter.forward(cache, lo, slot_idx=slot_idx, actual_end=lo + CHUNK_GLOBAL)
    ttnn.synchronize_device(mesh_device)

    actual = read_slot_dflash_latent(
        mesh_device,
        cache,
        chunk_size_global=CHUNK_GLOBAL,
        num_layers=cfg.num_hidden_layers,
        slot_id=slot_idx,
        out_len=ctx_len,
    )
    lo = first_chunk * CHUNK_GLOBAL
    if lo:
        # A resumed slot must leave the prefix it did not rewrite untouched (here: still zero).
        assert actual[:, :lo].abs().max() == 0, "resume wrote below its kv_actual_global"
    _check(expected[:, lo:], actual[:, lo:], f"slot{slot_idx}", kv_lora_rank=cfg.kv_lora_rank)


def _k31_dflash2_checkpoint() -> Path | None:
    path = Path(os.environ.get("DFLASH_HF_MODEL") or K31_DFLASH2_DEFAULT)
    return path if (path / "config.json").is_file() and (path / "model.safetensors").is_file() else None


def _load_k31_dflash2(*, require_real: bool):
    ckpt = _k31_dflash2_checkpoint()
    if ckpt is not None:
        cfg = DFlashDrafterConfig.from_pretrained(str(ckpt))
        sd = load_drafter_state_dict(str(ckpt), attention_mode="mla")
        return cfg, sd, True
    if require_real:
        pytest.skip(f"Kimi-K3.1 DFlash2 checkpoint not found (set DFLASH_HF_MODEL; default {K31_DFLASH2_DEFAULT})")
    cfg = kimi_k3_1_dflash2_mla_config()
    return cfg, synthetic_prefill_state_dict(cfg), False


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "first_chunk, n_chunks, snapshot",
    [
        pytest.param(0, 2, False, id="ctx5k-offset0"),
        pytest.param(0, 2, True, id="ctx5k-snapshot"),
        # Resumes at 51,200 tokens (past YaRN original_max_position_embeddings=32,768) to validate real-weight
        # long-context RoPE and deep bank-aligned cache offsets without paying CPU reference cost for 0..51200.
        pytest.param(20, 22, False, id="ctx56k-resume51k"),
    ],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (4, 4),
            torus_x_device_params(fabric_payload_size=DeepSeekV3Config.FABRIC_PAYLOAD_SIZE),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_dflash_mla_k31_real_weights_4x4_pcc(mesh_device, device_params, num_links, first_chunk, n_chunks, snapshot):
    """Real Kimi-K3.1-Dflash2-Preview weights on the production 4x4 (SP=4, TP=4, chunk=2560, TP-deduped) stage."""
    cfg, sd, _ = _load_k31_dflash2(require_real=True)
    window = cfg.uniform_sliding_window if snapshot else None
    if snapshot:
        assert window == 1024
    topology = per_axis_topology(device_params["fabric_config"])[1]
    start_pos = first_chunk * CHUNK_GLOBAL_4X4
    ctx_len = n_chunks * CHUNK_GLOBAL_4X4
    active_len = ctx_len - start_pos
    cache_seq = _bank_aligned_cache_seq(mesh_device, ctx_len, CHUNK_GLOBAL_4X4, tp_shard_kv=True)

    gen = torch.Generator().manual_seed(first_chunk)
    taps = [torch.randn(active_len, cfg.hidden_size, generator=gen) for _ in cfg.target_layer_ids]
    expected = context_latents(sd, taps, cfg, start=start_pos)

    drafter = TtDFlashMlaDrafter(
        mesh_device,
        cfg,
        state_dict=sd,
        sp_axis=0,
        tp_axis=1,
        max_seq_len=cache_seq,
        chunk_size=CHUNK_GLOBAL_4X4,
        num_links=num_links,
        topology=topology,
        tp_shard_kv=True,
        sliding_window=window,
    )
    cache = (
        allocate_dflash_mla_sliding_window_kv_cache(mesh_device, cfg, window)
        if snapshot
        else allocate_dflash_mla_kv_cache(mesh_device, cfg, cache_seq, num_users=1, tp_shard_kv=True, bank_aligned=True)
    )
    for c in range(first_chunk, n_chunks):
        lo = c * CHUNK_GLOBAL_4X4
        _tap_chunk(mesh_device, drafter, cfg, taps, lo - start_pos, CHUNK_GLOBAL_4X4)
        drafter.forward(cache, lo, slot_idx=0, actual_end=lo + CHUNK_GLOBAL_4X4)
    ttnn.synchronize_device(mesh_device)

    actual = read_slot_dflash_latent(
        mesh_device,
        cache,
        chunk_size_global=CHUNK_GLOBAL_4X4,
        num_layers=cfg.num_hidden_layers,
        slot_id=0,
        out_len=ctx_len,
        sliding_window=window,
    )
    if snapshot:
        assert drafter._latent_gathered is not None
        _check(expected[:, -window:], actual, "k31-real-4x4-snapshot", kv_lora_rank=cfg.kv_lora_rank)
        return
    if start_pos:
        assert actual[:, :start_pos].abs().max() == 0, "resume wrote below start_pos"
    _check(expected, actual[:, start_pos:], f"k31-real-4x4-off{start_pos}", kv_lora_rank=cfg.kv_lora_rank)


@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "chunk_global",
    [
        pytest.param(2560, id="chunk2560"),
        pytest.param(5120, id="chunk5120"),
        pytest.param(10240, id="chunk10240"),
    ],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (4, 4),
            {
                **torus_x_device_params(fabric_payload_size=DeepSeekV3Config.FABRIC_PAYLOAD_SIZE),
                "trace_region_size": TRACE_REGION_SIZE,
            },
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_dflash_mla_k31_4x4_perf(mesh_device, device_params, num_links, chunk_global):
    """Traced 4x4 (SP=4, TP=4) perf of K3.1 DFlash2 across chunk sizes (2560, 5120, 10240): 1-tap FC and 5L tail."""
    cfg, sd, is_real = _load_k31_dflash2(require_real=False)
    topology = per_axis_topology(device_params["fabric_config"])[1]
    ctx_len = _bank_aligned_cache_seq(mesh_device, 2 * chunk_global, chunk_global, tp_shard_kv=True)
    mesh_shape = tuple(mesh_device.shape)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=(2, 3))

    def _time_traced(step_fn, warmup=5, iters=20):
        # Two eager warmup calls before capture: call 1 allocates persistent buffers (_reduced_accum,
        # _tap_scratch, _target_hidden_gathered); call 2 compiles the steady-state in-place (out=) programs.
        for _ in range(2):
            step_fn()
        ttnn.synchronize_device(mesh_device)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        step_fn()
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.synchronize_device(mesh_device)
        try:
            for _ in range(warmup):
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            samples = []
            for _ in range(iters):
                t0 = time.perf_counter()
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                samples.append((time.perf_counter() - t0) * 1000.0)
            return samples
        finally:
            ttnn.release_trace(mesh_device, tid)

    gen = torch.Generator().manual_seed(0)
    h_dev = ttnn.from_torch(
        torch.randn(1, 1, chunk_global, cfg.hidden_size, generator=gen, dtype=torch.bfloat16),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )

    # 1. Single-tap FC matmul + reduce-scatter (ranks R0, R2, R4, R5 on 4x4 PP8).
    tap_id = cfg.target_layer_ids[0]
    tap_only = TtDFlashMlaDrafter(
        mesh_device,
        cfg,
        state_dict=sd,
        sp_axis=0,
        tp_axis=1,
        max_seq_len=ctx_len,
        chunk_size=chunk_global,
        num_links=num_links,
        topology=topology,
        owned_target_layer_ids=(tap_id,),
        build_kv_tail=False,
        tp_shard_kv=True,
    )

    def _step_tap():
        tap_only.reset()
        tap_only.tap(h_dev, tap_id)

    tap_samples = _time_traced(_step_tap)

    # 2. Tail rank (Stage 7): 2 taps + hidden_norm + 5-layer MLA drafter KV build.
    tail_taps = cfg.target_layer_ids[-2:]
    tail_drafter = TtDFlashMlaDrafter(
        mesh_device,
        cfg,
        state_dict=sd,
        sp_axis=0,
        tp_axis=1,
        max_seq_len=ctx_len,
        chunk_size=chunk_global,
        num_links=num_links,
        topology=topology,
        owned_target_layer_ids=tail_taps,
        build_kv_tail=True,
        tp_shard_kv=True,
        sliding_window=cfg.uniform_sliding_window,
    )
    assert cfg.uniform_sliding_window == 1024
    cache = allocate_dflash_mla_sliding_window_kv_cache(mesh_device, cfg, cfg.uniform_sliding_window)

    def _step_tail():
        tail_drafter.reset()
        for tid in tail_taps:
            tail_drafter.tap(h_dev, tid)
        tail_drafter.forward(cache, 0, slot_idx=0, actual_end=chunk_global)

    tail_samples = _time_traced(_step_tail)
    ttnn.deallocate(h_dev)

    for key, title, samples in (
        (
            f"kimi_k3_1_dflash2_fc_tap_4x4_chunk{chunk_global}",
            f"Kimi-K3.1 DFlash2 1-tap FC matmul perf (4x4, chunk={chunk_global}, traced)",
            tap_samples,
        ),
        (
            f"kimi_k3_1_dflash2_tail_5l_4x4_chunk{chunk_global}",
            f"Kimi-K3.1 DFlash2 Stage-7 2-tap + 5L snapshot tail perf (4x4, chunk={chunk_global}, traced)",
            tail_samples,
        ),
    ):
        s = sorted(samples)
        med = s[len(s) // 2]
        logger.info(f"{key} (real={is_real}): min={s[0]:.3f}ms p50={med:.3f}ms max={s[-1]:.3f}ms")
        emit_perf_metrics(
            key,
            title,
            {
                "layout": "4x4",
                "mode": "traced",
                "weights": "real" if is_real else "synthetic",
                "chunk_tokens": chunk_global,
                "measured_ms": med,
                "min_ms": s[0],
                "samples_ms": samples,
            },
        )
