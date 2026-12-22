# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Unified Sol-Attn tests for MiniMax-H3 transformer block and 2-layer transformer on 4x8 Blackhole Galaxy.

Covers:
  1. `test_sol_transformer_block_vs_torch_ref`: single block with `tau=-1e4` vs Torch CPU reference
     (`PCC >= 0.9995`, `RMSE/std <= 0.03`), plus `tau=1.0` vs dense TT block on coherent tokens
     (`PCC >= 0.95`, valid density, bitwise call-to-call determinism).
  2. `test_sol_transformer_block_dynamic_length`: dynamic-length block serving `s4096` and `s2048` vs
     Torch CPU reference (`PCC >= 0.9995`, `RMSE/std <= 0.03`), plus flat program cache when varying
     `logical_n_tensor` (`4096 -> 3500 -> 4096`) at fixed padded length `4096`.
  3. `test_sol_transformer_vs_torch_ref`: 2-layer `MiniMaxH3Transformer3DModel` vs Torch CPU reference
     for `t2va_s2048` (contiguous prefix sink) and `ref2va_interleaved_gapped_sinks` (gapped text+audio
     sink ranges with `keep_video_reference_dense=False`), plus `tau=1.0` density & determinism check.
  4. `test_sol_transformer_traced`: traced 2-layer `MiniMaxH3Transformer3DModel` capture, replay,
     in-place `logical_n` update (`2048 -> 1800`), and `effective_sink_ranges` trace-key invalidation
     (`sink_tokens=768 -> 512`), verified against eager reference (`PCC >= 0.9999`).
  5. `test_sol_transformer_block_prod_timing`: warm single-block wall time on 4x8 Galaxy at 5s / 10s / 15s
     for dense, unified Sol-Attn lossless (`tau=1.0`), and unified Sol-Attn low-precision
     (`tau=1.0, low_precision=True`), with density probe off the timed loop.
"""

from __future__ import annotations

import time

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM, MiniMaxH3RotaryPosEmbed
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel as TorchMiniMaxH3Transformer,
)
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock as TorchMiniMaxH3Block
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from tt_py_test_utils_common.utils_for_testing import assert_program_cache_flat

from ....models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables
from ....models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig
from ....models.transformers.minimax_h3.transformer_block_minimax_h3 import MiniMaxH3TransformerBlock
from ....models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.minimax_h3.packing import padded_sequence_length
from ....pipelines.minimax_h3.pipeline_minimax_h3 import _row_runs
from ....utils.check import assert_quality
from ....utils.tensor import bf16_tensor_2dshard, from_torch, local_device_to_torch
from ....utils.test import ring_params_8k_req_exact_devices, skip_if_unsupported_num_links
from ....utils.tracing import Tracer
from .common import (
    GALAXY_RING,
    REAL_BLOCK_CONFIG,
    ROPE_FREQ_DIM,
    ROPE_THETA,
    TAG_AUDIO,
    TAG_TEXT,
    TAG_VIDEO,
    TT_BLOCK_CONFIG,
    grid_position_ids,
    packed_layout,
    randomize_norm_weights,
    upload_rope,
)
from .test_transformer_minimax_h3 import (
    ATTENTION_HEAD_DIM,
    AUDIO_IN_CHANNELS,
    HIDDEN_SIZE,
    NUM_LAYERS,
    TEXT_DIM,
    TIME_EMBED_DIM,
    TRANSFORMER_CONFIG,
    VIDEO_PATCH_DIM,
    _block_setup,
    _modality_metadata,
    _prepare_tt_inputs,
    logical_length_tensor,
)

KEEP_ALL_TAU = -1.0e4

# Rows per device on 4x8 (SP=8) and contiguous prefix sink (text + audio), matching test_sol_attn_minimax_h3.py.
PROD_CLIPS = {
    "5s": (4736, 453),
    "10s": (9184, 849),
    "15s": (13664, 1245),
}
TIMING_REPEATS = 5

_RING_8K_TRACED = {
    **ring_params_8k_req_exact_devices,
    "l1_small_size": 65536,
    "trace_region_size": 256 * 1024 * 1024,
}
GALAXY_RING_4X8_TRACED = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            _RING_8K_TRACED,
            ttnn.Topology.Ring,
            False,
            id="4x8sp1tp0nl2_ring_traced",
            marks=pytest.mark.skipif(not is_blackhole(), reason="Blackhole-only mesh configuration"),
        ),
    ],
    indirect=["mesh_device", "device_params"],
)


def _coherent_spatial(seq_len: int, hidden_size: int = HIDDEN_SIZE) -> torch.Tensor:
    """Block-coherent spatial activations (64-token repeated blocks + 0.2 * randn), shape (1, seq_len, hidden_size)."""
    blocks = torch.randn(1, -(-seq_len // 64), hidden_size, dtype=torch.float32)
    return blocks.repeat_interleave(64, dim=1)[:, :seq_len] + 0.2 * torch.randn(
        1, seq_len, hidden_size, dtype=torch.float32
    )


def _host_logical_length_tensor(mesh_device: ttnn.MeshDevice, value: int) -> ttnn.Tensor:
    """Host twin of `logical_length_tensor` for in-place `ttnn.copy_host_to_device_tensor` updates."""
    return from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.Layout.ROW_MAJOR,
        mesh_axes=[..., None, None],
        on_host=True,
    )


def _compose_replicated(mesh_device: ttnn.MeshDevice, t: ttnn.Tensor) -> torch.Tensor:
    """Compose both mesh axes and assert every replica is bitwise identical."""
    out = ttnn.to_torch(
        t,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=[0, 1], mesh_shape=tuple(mesh_device.shape)),
    )
    flat = out.reshape(-1, *out.shape[2:])
    for d in range(1, flat.shape[0]):
        torch.testing.assert_close(flat[0], flat[d], rtol=0, atol=0, msg=f"replica {d} diverged")
    return flat[:1]


def _compose_2d(mesh_device: ttnn.MeshDevice, t: ttnn.Tensor, sp_axis: int, tp_axis: int, seq_len: int) -> torch.Tensor:
    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 3
    out = ttnn.to_torch(
        t,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=concat_dims, mesh_shape=tuple(mesh_device.shape)),
    )
    return out[:, :, :seq_len, :]


def _upload_block_inputs(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    spatial_1ND: torch.Tensor,
    temb_input: torch.Tensor,
    position_ids: torch.Tensor,
    adaln_indices: torch.Tensor,
) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
    seq_len = spatial_1ND.shape[1]
    num_timesteps = temb_input.shape[0]
    rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    with torch.no_grad():
        rope_cos, rope_sin = rope(position_ids)
    tt_rope_cos_t, tt_rope_sin_t = prepare_rope_tables(rope_cos, rope_sin, ATTENTION_HEAD_DIM)
    tt_spatial = bf16_tensor_2dshard(
        spatial_1ND.unsqueeze(0), device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 3}
    )
    tt_temb = from_torch(
        temb_input.reshape(1, 1, num_timesteps, TIME_EMBED_DIM),
        device=mesh_device,
        dtype=ttnn.float32,
    )
    tt_adaln = from_torch(
        adaln_indices.to(torch.int32).reshape(1, 1, 1, seq_len),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.Layout.ROW_MAJOR,
        mesh_axes=[..., None, sp_axis],
    )
    tt_rope_cos, tt_rope_sin = upload_rope(tt_rope_cos_t, tt_rope_sin_t, mesh_device=mesh_device, sp_axis=sp_axis)
    return tt_spatial, tt_temb, tt_adaln, tt_rope_cos, tt_rope_sin


# ------------------------------------------------------------------ 1. single block vs torch ref


@GALAXY_RING
def test_sol_transformer_block_vs_torch_ref(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    """Single block with unified Sol-Attn: keep-all (`tau=-1e4`) matches Torch CPU ref (`PCC >= 0.9995`,
    `RMSE/std <= 0.03`), and `tau=1.0` on coherent tokens stays close to dense TT (`PCC >= 0.95`), reports valid
    density, and is bitwise deterministic call to call."""
    skip_if_unsupported_num_links(mesh_device, num_links)

    num_text, num_audio, num_video = 512, 256, 1280
    sink_tokens = num_text + num_audio  # 768
    fixture = _block_setup(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, num_text, num_audio, num_video)
    seq_len = fixture.seq_len
    assert seq_len == 2048

    # Part A: keep-all Sol-Attn block vs Torch CPU reference.
    keep_all_block = MiniMaxH3TransformerBlock(**fixture.block_kwargs, sol_config=MiniMaxH3SolConfig(tau=KEEP_ALL_TAU))
    keep_all_block.load_torch_state_dict(fixture.torch_model.state_dict())
    keep_all_block.attn.set_sol_request(padded_length=seq_len, logical_n=seq_len, sink_tokens=sink_tokens)
    tt_out_keep_all = fixture.run(keep_all_block)

    logger.info("Checking Sol-Attn block (tau=-1e4) vs Torch CPU reference")
    assert_quality(fixture.torch_out, tt_out_keep_all, pcc=0.9995, relative_rmse=0.03)
    del keep_all_block

    # Part B: tau=1.0 Sol-Attn block vs dense TT block on coherent tokens + density + determinism.
    position_ids, _, _ = packed_layout(num_text, num_audio, num_video)
    coherent_input = _coherent_spatial(seq_len)
    tt_spatial, tt_temb, tt_adaln, tt_rope_cos, tt_rope_sin = _upload_block_inputs(
        mesh_device, sp_axis, tp_axis, coherent_input, fixture.temb_input, position_ids, fixture.adaln_indices
    )
    tt_logical_n = logical_length_tensor(mesh_device, seq_len)

    def run_on_coherent(block: MiniMaxH3TransformerBlock) -> torch.Tensor:
        out = block(
            tt_spatial,
            tt_logical_n,
            temb=tt_temb,
            adaln_indices=tt_adaln,
            rope_cos=tt_rope_cos,
            rope_sin=tt_rope_sin,
        )
        # Note: static-length MiniMaxH3TransformerBlock returns a persistent CCL ping-pong buffer; do not deallocate it.
        return _compose_2d(mesh_device, out, sp_axis, tp_axis, seq_len)

    dense_block = MiniMaxH3TransformerBlock(**fixture.block_kwargs)
    dense_block.load_torch_state_dict(fixture.torch_model.state_dict())
    dense_out = run_on_coherent(dense_block)
    del dense_block

    sparse_block = MiniMaxH3TransformerBlock(
        **fixture.block_kwargs, sol_config=MiniMaxH3SolConfig(tau=1.0, report_density=True)
    )
    sparse_block.load_torch_state_dict(fixture.torch_model.state_dict())
    sparse_block.attn.set_sol_request(padded_length=seq_len, logical_n=seq_len, sink_tokens=sink_tokens)
    try:
        sparse_out_1 = run_on_coherent(sparse_block)
        density = sparse_block.attn.sol_state.last_density
        logger.info(f"Sol-Attn block (tau=1.0, coherent s2048): density={density:.4f}")
        assert density is not None and 0.0 < density <= 1.0, f"invalid density {density}"

        logger.info("Checking Sol-Attn block (tau=1.0) vs dense TT block on coherent tokens")
        assert_quality(dense_out, sparse_out_1, pcc=0.95)

        sparse_out_2 = run_on_coherent(sparse_block)
        assert torch.equal(sparse_out_1, sparse_out_2), "Sol-Attn block output is not bitwise deterministic"
    finally:
        sparse_block.attn.sol_state.release()


# ------------------------------------------------------------------ 2. dynamic_length block + flat cache


@GALAXY_RING
def test_sol_transformer_block_dynamic_length(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    """Dynamic-length Sol-Attn block serves `s4096` and `s2048` accurately vs Torch CPU ref (`PCC >= 0.9995`,
    `RMSE/std <= 0.03`), and compiles zero new programs when varying `logical_n_tensor` (`4096 -> 3500 -> 4096`) at
    fixed padded length `4096`."""
    skip_if_unsupported_num_links(mesh_device, num_links)

    big = _block_setup(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, 512, 512, 3072)
    small = _block_setup(
        mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, 512, 256, 1280, torch_model=big.torch_model
    )
    assert big.seq_len == 4096 and small.seq_len == 2048
    capacity = padded_sequence_length(big.seq_len, big.sp_factor)
    norm_row_capacity = capacity // big.sp_factor

    tt_model = MiniMaxH3TransformerBlock(
        **big.block_kwargs,
        dynamic_length=True,
        kv_gather_capacity=capacity,
        norm_row_capacity=norm_row_capacity,
        sol_config=MiniMaxH3SolConfig(tau=KEEP_ALL_TAU),
    )
    tt_model.load_torch_state_dict(big.torch_model.state_dict())

    logger.info("Checking dynamic_length Sol-Attn block on big (s4096) vs Torch CPU reference")
    tt_model.attn.set_sol_request(padded_length=big.seq_len, logical_n=big.seq_len, sink_tokens=1024)
    assert_quality(big.torch_out, big.run(tt_model), pcc=0.9995, relative_rmse=0.03)

    logger.info("Checking dynamic_length Sol-Attn block on small (s2048) vs Torch CPU reference")
    tt_model.attn.set_sol_request(padded_length=small.seq_len, logical_n=small.seq_len, sink_tokens=768)
    assert_quality(small.torch_out, small.run(tt_model), pcc=0.9995, relative_rmse=0.03)

    # Verify zero new programs compiled when varying logical_n_tensor at fixed padded length 4096.
    position_ids, _, _ = packed_layout(512, 512, 3072)
    tt_spatial, tt_temb, tt_adaln, tt_rope_cos, tt_rope_sin = _upload_block_inputs(
        mesh_device,
        sp_axis,
        tp_axis,
        torch.randn((1, big.seq_len, HIDDEN_SIZE), dtype=torch.float32),
        big.temb_input,
        position_ids,
        big.adaln_indices,
    )
    tt_logical_n = logical_length_tensor(mesh_device, 4096)
    tt_model.attn.set_sol_request(padded_length=4096, logical_n=4096, sink_tokens=1024)

    def run_logical_n(n: int) -> None:
        ttnn.copy_host_to_device_tensor(_host_logical_length_tensor(mesh_device, n), tt_logical_n)
        out = tt_model(
            tt_spatial,
            tt_logical_n,
            temb=tt_temb,
            adaln_indices=tt_adaln,
            rope_cos=tt_rope_cos,
            rope_sin=tt_rope_sin,
        )
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(out)

    entries = assert_program_cache_flat(mesh_device, run_logical_n, [4096, 3500, 4096])
    logger.info(f"dynamic_length Sol-Attn block program cache flat across logical_n=[4096, 3500, 4096]: {entries} entries")


# ------------------------------------------------------------------ 3. 2-layer transformer vs torch ref


@GALAXY_RING
@pytest.mark.parametrize(
    ("num_text", "num_audio", "num_video", "grid", "cond_spec", "keep_ref_dense"),
    [
        pytest.param(512, 256, 1280, (8, 8), (), True, id="t2va_s2048"),
        pytest.param(
            512,
            414,
            3024,
            (24, 42),
            (("video", 4096, (64, 64)), ("video", 1008, (24, 42)), ("audio", 414, None)),
            False,
            id="ref2va_interleaved_gapped_sinks",
        ),
    ],
)
def test_sol_transformer_vs_torch_ref(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    num_text: int,
    num_audio: int,
    num_video: int,
    grid: tuple[int, int],
    cond_spec: tuple[tuple[str, int, tuple[int, int] | None], ...],
    keep_ref_dense: bool,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    """2-layer `MiniMaxH3Transformer3DModel` with unified Sol-Attn matches Torch CPU reference on both video and
    audio outputs (`PCC >= 0.9995`, `RMSE/std <= 0.03`) for contiguous prefix sink (`t2va_s2048`) and gapped
    text+audio sinks (`ref2va_interleaved_gapped_sinks`), with identical replicas across the mesh. On `t2va_s2048`,
    also checks `tau=1.0` finiteness, valid density, and bitwise determinism."""
    skip_if_unsupported_num_links(mesh_device, num_links)

    num_cond = sum(rows for _, rows, _ in cond_spec)
    seq_len = num_text + num_cond + num_audio + num_video
    per_modality = _modality_metadata(num_text, num_audio, num_video, grid, cond_spec)
    cond_blocks = per_modality["cond_blocks"]

    cursor = num_text
    for block in cond_blocks:
        block["start"], block["stop"] = cursor, cursor + block["rows"]
        cursor = block["stop"]
    audio_start = cursor
    video_start = audio_start + num_audio

    text_indices = torch.arange(num_text)
    cond_ranges = {
        modality: [torch.arange(b["start"], b["stop"]) for b in cond_blocks if b["modality"] == modality]
        for modality in ("video", "audio")
    }
    video_indices = torch.cat(cond_ranges["video"] + [torch.arange(video_start, seq_len)])
    audio_indices = torch.cat(cond_ranges["audio"] + [torch.arange(audio_start, video_start)])
    num_cond_video = sum(len(r) for r in cond_ranges["video"])
    num_cond_audio = sum(len(r) for r in cond_ranges["audio"])

    sink_ranges = _row_runs(torch.cat([text_indices, audio_indices]))
    logger.info(
        f"seq_len={seq_len}, video_start={video_start}, keep_ref_dense={keep_ref_dense}, "
        f"sink_ranges={sink_ranges}, layers={NUM_LAYERS}"
    )

    torch_model = TorchMiniMaxH3Transformer(
        **TRANSFORMER_CONFIG,
        rope_freq_dim=ROPE_FREQ_DIM,
        rope_theta=ROPE_THETA,
    ).to(torch.float32)
    randomize_norm_weights(torch_model)
    torch_model.eval()

    inputs = _prepare_tt_inputs(
        mesh_device,
        sp_axis,
        tp_axis,
        num_links,
        topology,
        per_modality,
        text_dim=TEXT_DIM,
        video_patch_dim=VIDEO_PATCH_DIM,
        audio_channels=AUDIO_IN_CHANNELS,
        head_dim=ATTENTION_HEAD_DIM,
        rope_freq_dim=ROPE_FREQ_DIM,
        rope_theta=ROPE_THETA,
    )

    ref_video_input = torch.cat(
        [block["input"] for block in cond_blocks if block["modality"] == "video"] + [inputs.video_input], dim=1
    )
    ref_audio_input = torch.cat(
        [block["input"] for block in cond_blocks if block["modality"] == "audio"] + [inputs.audio_input], dim=1
    )
    with torch.no_grad():
        torch_out = torch_model(
            hidden_states=ref_video_input,
            audio_hidden_states=ref_audio_input,
            encoder_hidden_states=inputs.prompt_input,
            timestep=inputs.timestep,
            timestep_indices=inputs.ts_idx,
            token_tags=inputs.tags,
            position_ids=inputs.position_ids,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            return_dict=True,
        )
    torch_video_out = torch_out.sample[:, num_cond_video:]
    torch_audio_out = torch_out.audio_sample[:, num_cond_audio:]

    tt_model = MiniMaxH3Transformer3DModel(
        **TRANSFORMER_CONFIG,
        mesh_device=mesh_device,
        ccl_manager=inputs.ccl_manager,
        parallel_config=inputs.parallel_config,
        is_fsdp=is_fsdp,
        sol_config=MiniMaxH3SolConfig(tau=KEEP_ALL_TAU, keep_video_reference_dense=keep_ref_dense),
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())
    tt_model.prepare_static_sources(**inputs.tt_static)
    tt_model.set_sol_request(
        padded_length=inputs.padded_len,
        logical_n=inputs.seq_len,
        sink_tokens=video_start,
        sink_ranges=sink_ranges,
    )
    expected_sinks = ((0, video_start),) if keep_ref_dense else sink_ranges
    assert tt_model.sol_state.effective_sink_ranges == expected_sinks, (
        f"effective_sink_ranges={tt_model.sol_state.effective_sink_ranges} != expected {expected_sinks}"
    )

    tt_video_out, tt_audio_out = tt_model(**inputs.tt)
    tt_video_host = _compose_replicated(mesh_device, tt_video_out)[:, :num_video]
    tt_audio_host = _compose_replicated(mesh_device, tt_audio_out)[:, :num_audio]
    ttnn.deallocate(tt_video_out)
    ttnn.deallocate(tt_audio_out)

    logger.info("Checking Sol-Attn transformer video output vs Torch CPU reference")
    assert_quality(torch_video_out, tt_video_host, pcc=0.9995, relative_rmse=0.03)
    logger.info("Checking Sol-Attn transformer audio output vs Torch CPU reference")
    assert_quality(torch_audio_out, tt_audio_host, pcc=0.9995, relative_rmse=0.03)
    del tt_model

    if not cond_spec:
        # Also verify tau=1.0, report_density=True on t2va_s2048: finite, valid density, bitwise deterministic.
        tt_sparse = MiniMaxH3Transformer3DModel(
            **TRANSFORMER_CONFIG,
            mesh_device=mesh_device,
            ccl_manager=inputs.ccl_manager,
            parallel_config=inputs.parallel_config,
            is_fsdp=is_fsdp,
            sol_config=MiniMaxH3SolConfig(tau=1.0, report_density=True),
        )
        tt_sparse.load_torch_state_dict(torch_model.state_dict())
        tt_sparse.prepare_static_sources(**inputs.tt_static)
        tt_sparse.set_sol_request(
            padded_length=inputs.padded_len,
            logical_n=inputs.seq_len,
            sink_tokens=video_start,
        )
        try:
            v1_t, a1_t = tt_sparse(**inputs.tt)
            density = tt_sparse.sol_state.last_density
            v1 = _compose_replicated(mesh_device, v1_t)[:, :num_video]
            a1 = _compose_replicated(mesh_device, a1_t)[:, :num_audio]
            ttnn.deallocate(v1_t)
            ttnn.deallocate(a1_t)

            assert torch.isfinite(v1).all(), "tau=1.0 video output contains NaN/Inf"
            assert torch.isfinite(a1).all(), "tau=1.0 audio output contains NaN/Inf"
            logger.info(f"Sol-Attn 2L transformer (tau=1.0, t2va_s2048): density={density:.4f}")
            assert density is not None and 0.0 < density <= 1.0, f"invalid density {density}"

            v2_t, a2_t = tt_sparse(**inputs.tt)
            v2 = _compose_replicated(mesh_device, v2_t)[:, :num_video]
            a2 = _compose_replicated(mesh_device, a2_t)[:, :num_audio]
            ttnn.deallocate(v2_t)
            ttnn.deallocate(a2_t)

            assert torch.equal(v1, v2), "tau=1.0 transformer video output is not bitwise deterministic"
            assert torch.equal(a1, a2), "tau=1.0 transformer audio output is not bitwise deterministic"
        finally:
            tt_sparse.sol_state.release()


# ------------------------------------------------------------------ 4. traced 2-layer transformer


@GALAXY_RING_4X8_TRACED
def test_sol_transformer_traced(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    """Traced 2-layer `MiniMaxH3Transformer3DModel` with unified Sol-Attn (`tau=1.0`):
    - Captures trace at `logical_n=2048, sink_tokens=768` and replays matching eager (`PCC >= 0.9999`).
    - Updates `logical_n` in-place to `1800` via `ttnn.copy_host_to_device_tensor` and replays matching eager
      (`PCC >= 0.9999`).
    - Changes `sink_tokens=512` via `set_sol_request`, keying a fresh trace via `effective_sink_ranges` and
      matching eager (`PCC >= 0.9999`)."""
    skip_if_unsupported_num_links(mesh_device, num_links)

    num_text, num_audio, num_video = 512, 256, 1280
    per_modality = _modality_metadata(num_text, num_audio, num_video, (8, 8), ())
    torch_model = TorchMiniMaxH3Transformer(
        **TRANSFORMER_CONFIG,
        rope_freq_dim=ROPE_FREQ_DIM,
        rope_theta=ROPE_THETA,
    ).to(torch.float32)
    randomize_norm_weights(torch_model)
    torch_model.eval()

    inputs = _prepare_tt_inputs(
        mesh_device,
        sp_axis,
        tp_axis,
        num_links,
        topology,
        per_modality,
        text_dim=TEXT_DIM,
        video_patch_dim=VIDEO_PATCH_DIM,
        audio_channels=AUDIO_IN_CHANNELS,
        head_dim=ATTENTION_HEAD_DIM,
        rope_freq_dim=ROPE_FREQ_DIM,
        rope_theta=ROPE_THETA,
    )

    tt_model = MiniMaxH3Transformer3DModel(
        **TRANSFORMER_CONFIG,
        mesh_device=mesh_device,
        ccl_manager=inputs.ccl_manager,
        parallel_config=inputs.parallel_config,
        is_fsdp=is_fsdp,
        sol_config=MiniMaxH3SolConfig(tau=1.0),
        kv_gather_capacity=inputs.padded_len,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())
    tt_model.prepare_static_sources(**inputs.tt_static)

    def set_logical_n_inplace(n: int) -> None:
        ttnn.copy_host_to_device_tensor(_host_logical_length_tensor(mesh_device, n), inputs.tt["logical_n"])

    def run_and_fetch(*, traced: bool) -> tuple[torch.Tensor, torch.Tensor]:
        v_t, a_t = tt_model(**inputs.tt, traced=traced)
        v = _compose_replicated(mesh_device, v_t)[:, :num_video]
        a = _compose_replicated(mesh_device, a_t)[:, :num_audio]
        ttnn.deallocate(v_t)
        ttnn.deallocate(a_t)
        return v, a

    def check_pair(label: str, ref: tuple[torch.Tensor, torch.Tensor], got: tuple[torch.Tensor, torch.Tensor]) -> None:
        for mod, r, g in (("video", ref[0], got[0]), ("audio", ref[1], got[1])):
            max_abs = (r.float() - g.float()).abs().max().item()
            exact = torch.equal(r, g)
            logger.info(f"[{label}] {mod}: max_abs_diff={max_abs:.6g}, exact={exact}")
            assert_quality(r, g, pcc=0.9999)

    try:
        # Eager references (also populates program cache for both sink_tokens=768 and sink_tokens=512).
        set_logical_n_inplace(2048)
        tt_model.set_sol_request(padded_length=inputs.padded_len, logical_n=2048, sink_tokens=768)
        eager_2048_s768 = run_and_fetch(traced=False)

        set_logical_n_inplace(1800)
        tt_model.set_sol_request(padded_length=inputs.padded_len, logical_n=1800, sink_tokens=768)
        eager_1800_s768 = run_and_fetch(traced=False)

        tt_model.set_sol_request(padded_length=inputs.padded_len, logical_n=1800, sink_tokens=512)
        eager_1800_s512 = run_and_fetch(traced=False)

        # Traced step 1: capture at logical_n=2048, sink_tokens=768.
        set_logical_n_inplace(2048)
        tt_model.set_sol_request(padded_length=inputs.padded_len, logical_n=2048, sink_tokens=768)
        traced_capture_2048 = run_and_fetch(traced=True)
        check_pair("traced_capture_n2048_s768 vs eager", eager_2048_s768, traced_capture_2048)

        # Traced step 2: replay at logical_n=2048, sink_tokens=768.
        traced_replay_2048 = run_and_fetch(traced=True)
        check_pair("traced_replay_n2048_s768 vs eager", eager_2048_s768, traced_replay_2048)

        # Traced step 3: update logical_n in-place to 1800 and replay same trace.
        set_logical_n_inplace(1800)
        traced_replay_1800 = run_and_fetch(traced=True)
        check_pair("traced_replay_n1800_s768 vs eager", eager_1800_s768, traced_replay_1800)
        assert not torch.equal(traced_replay_2048[0], traced_replay_1800[0]), (
            "in-place logical_n update (2048 -> 1800) did not affect traced output"
        )

        # Traced step 4: change sink_tokens=512; trace key must include effective_sink_ranges and recapture.
        tt_model.set_sol_request(padded_length=inputs.padded_len, logical_n=1800, sink_tokens=512)
        assert tt_model.sol_state.effective_sink_ranges == ((0, 512),)
        traced_s512_capture = run_and_fetch(traced=True)
        check_pair("traced_capture_n1800_s512 vs eager", eager_1800_s512, traced_s512_capture)
        traced_s512_replay = run_and_fetch(traced=True)
        check_pair("traced_replay_n1800_s512 vs eager", eager_1800_s512, traced_s512_replay)
    finally:
        Tracer.release_all()


# ------------------------------------------------------------------ 5. 5s / 10s / 15s single-block prod timing


@pytest.mark.timeout(3600)
@GALAXY_RING
@pytest.mark.parametrize("clip", list(PROD_CLIPS))
def test_sol_transformer_block_prod_timing(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    clip: str,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    """Warm single-block (`MiniMaxH3TransformerBlock`) wall time on 4x8 Galaxy at 5s / 10s / 15s for:
      1. Dense (`sol_config=None`)
      2. Unified Sol-Attn lossless (`MiniMaxH3SolConfig(tau=1.0)`)
      3. Unified Sol-Attn low-precision (`MiniMaxH3SolConfig(tau=1.0, low_precision=True)`)
    Probes density once off the timed loop and logs single-block ms, 50-layer step ms, and speedup vs dense."""
    skip_if_unsupported_num_links(mesh_device, num_links)

    rows, sink_tokens = PROD_CLIPS[clip]
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[tp_axis]
    total_seq = rows * sp_factor
    logical_n = total_seq - rows // 7

    logger.info(f"[{clip}] rows/dev={rows}, total_seq={total_seq}, logical_n={logical_n}, sink_tokens={sink_tokens}")

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp_factor),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp_factor),
        cfg_parallel=None,
    )

    torch_block = TorchMiniMaxH3Block(**REAL_BLOCK_CONFIG).to(torch.float32)
    randomize_norm_weights(torch_block)
    base_state = torch_block.state_dict()
    del torch_block

    # Build coherent activations (zeroed past logical_n), 3D RoPE, and 2-slot AdaLN metadata.
    spatial = _coherent_spatial(total_seq)
    spatial[:, logical_n:] = 0.0
    position_ids = grid_position_ids(total_seq)
    num_timesteps = 2
    temb_input = torch.randn((num_timesteps, TIME_EMBED_DIM), dtype=torch.float32)
    tags = torch.full((total_seq,), TAG_VIDEO, dtype=torch.long)
    tags[: min(512, sink_tokens)] = TAG_TEXT
    if sink_tokens > 512:
        tags[512:sink_tokens] = TAG_AUDIO
    ts_idx = torch.ones((total_seq,), dtype=torch.long)
    ts_idx[: min(512, sink_tokens)] = 0
    adaln_indices = ts_idx * MINIMAX_H3_MODALITY_NUM + tags

    tt_spatial, tt_temb, tt_adaln, tt_rope_cos, tt_rope_sin = _upload_block_inputs(
        mesh_device, sp_axis, tp_axis, spatial, temb_input, position_ids, adaln_indices
    )
    del spatial
    tt_logical_n = logical_length_tensor(mesh_device, logical_n)

    rotary_dim = 2 * 3 * ROPE_FREQ_DIM
    block_kwargs = dict(
        **TT_BLOCK_CONFIG,
        rotary_dim=rotary_dim,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
    )

    modes: list[tuple[str, MiniMaxH3SolConfig | None]] = [
        ("dense", None),
        ("sol_lossless", MiniMaxH3SolConfig(tau=1.0)),
        ("sol_low_precision", MiniMaxH3SolConfig(tau=1.0, low_precision=True)),
    ]

    dense_ms: float | None = None
    summary_lines: list[str] = []

    for mode_name, sol_cfg in modes:
        tt_block = MiniMaxH3TransformerBlock(**block_kwargs, sol_config=sol_cfg)
        tt_block.load_torch_state_dict(dict(base_state))
        if sol_cfg is not None:
            tt_block.attn.set_sol_request(padded_length=total_seq, logical_n=logical_n, sink_tokens=sink_tokens)

        def forward_once() -> ttnn.Tensor:
            return tt_block(
                tt_spatial,
                tt_logical_n,
                temb=tt_temb,
                adaln_indices=tt_adaln,
                rope_cos=tt_rope_cos,
                rope_sin=tt_rope_sin,
            )

        density: float | None = None
        try:
            if sol_cfg is not None:
                # Probe density once off the timed loop.
                tt_block.attn.sol_config = MiniMaxH3SolConfig(
                    tau=sol_cfg.tau,
                    low_precision=sol_cfg.low_precision,
                    report_density=True,
                )
                probe_out = forward_once()
                ttnn.synchronize_device(mesh_device)
                density = tt_block.attn.sol_state.last_density
                assert density is not None and 0.0 < density <= 1.0, f"[{clip}] {mode_name}: invalid density {density}"
                local_probe = local_device_to_torch(probe_out).float()
                assert torch.isfinite(local_probe).all(), f"[{clip}] {mode_name}: non-finite output"
                tt_block.attn.sol_state.release()
                # Restore non-diagnostic config for the timed loop.
                tt_block.attn.sol_config = sol_cfg

            # 1 warm-up iteration (compiles / populates program cache).
            # Static-length MiniMaxH3TransformerBlock returns a persistent CCL ping-pong buffer; never deallocate it.
            warm_out = forward_once()
            ttnn.synchronize_device(mesh_device)
            if sol_cfg is None:
                local_dense = local_device_to_torch(warm_out).float()
                assert torch.isfinite(local_dense).all(), f"[{clip}] dense: non-finite output"
            ttnn.synchronize_device(mesh_device)

            # 5 timed iterations bracketed by synchronize_device.
            t0 = time.perf_counter()
            for _ in range(TIMING_REPEATS):
                forward_once()
            ttnn.synchronize_device(mesh_device)
            block_ms = (time.perf_counter() - t0) / TIMING_REPEATS * 1000.0
        finally:
            if sol_cfg is not None:
                tt_block.attn.sol_state.release()
        del tt_block

        if dense_ms is None:
            dense_ms = block_ms
        speedup = dense_ms / block_ms
        step_50l_ms = 50.0 * block_ms
        density_str = "1.000 (dense)" if density is None else f"{density:.4f}"
        line = (
            f"[{clip}] {mode_name}: density={density_str}, block_ms={block_ms:.2f}, "
            f"50L_step_ms={step_50l_ms:.1f} ({speedup:.2f}x vs dense)"
        )
        logger.info(line)
        summary_lines.append(line)

    logger.info(f"[{clip}] PROD_TIMING_SUMMARY:\n" + "\n".join(summary_lines))
