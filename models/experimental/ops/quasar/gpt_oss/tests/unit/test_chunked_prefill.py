# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Quasar chunked prefill SDPA (with sliding window & sinks) and dynamic group-sparse MoE prefill tests."""

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.config import MeshConfig, ModeConfig
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.tt.experts import ExpertConfig
from models.experimental.ops.quasar.gpt_oss.tt.experts.config import ProgramConfig as ExpertProgramConfig
from models.experimental.ops.quasar.gpt_oss.tt.experts.prefill import prefill_forward as experts_prefill_forward
from models.experimental.ops.quasar.gpt_oss.tt.experts.weights import load_expert_weights
from models.experimental.ops.quasar.gpt_oss.tt.layer import DecoderLayer
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_compute_grid_size
from models.tt_transformers.tt.common import PagedAttentionConfig
from models.tt_transformers.tt.rope import RotarySetup

from ..test_factory import parametrize_mesh_with_fabric


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    assert torch.isfinite(af).all(), "device output contains NaN/Inf"
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = am.norm() * bm.norm()
    if float(denom) == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(am, bm) / denom)


def _reference_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sliding_window: int | None,
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    """PyTorch FP32 reference for causal GQA SDPA with optional sliding window and learned sinks."""
    B, nqh, S, D = q.shape
    nkv = k.shape[1]
    scale = D**-0.5
    k_rep = k.repeat_interleave(nqh // nkv, dim=1)
    v_rep = v.repeat_interleave(nqh // nkv, dim=1)

    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
    q_idx = torch.arange(S).unsqueeze(1)
    k_idx = torch.arange(S).unsqueeze(0)
    mask = k_idx > q_idx
    if sliding_window is not None:
        mask = mask | (q_idx - k_idx >= sliding_window)
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    if sinks is not None:
        sink_col = sinks.expand(B, nqh, S, 1)
        scores_with_sink = torch.cat([scores, sink_col], dim=-1)
        probs = torch.softmax(scores_with_sink, dim=-1)[..., :-1]
    else:
        probs = torch.softmax(scores, dim=-1)

    return torch.matmul(probs, v_rep)


@pytest.mark.skipif(not is_quasar(), reason="Quasar chunked SDPA test requires Quasar")
@pytest.mark.parametrize(
    "sliding_window, total_seq_len",
    [
        pytest.param(None, 128, id="full_attn_s128"),
        pytest.param(128, 192, id="swa128_cross_boundary_s192"),
    ],
)
@pytest.mark.parametrize("use_sink", [False, True], ids=["nosink", "with_sink"])
@parametrize_mesh_with_fabric()
def test_quasar_chunked_sdpa_matches_unchunked(mesh_device, sliding_window, total_seq_len, use_sink):
    """Multi-chunk paged SDPA (64-token chunks) matches unchunked SDPA and FP32 golden on Quasar.

    Covers full-attention layers and sliding-window-128 layers crossing the 128-token boundary
    (S=192 = 3 x 64), both with and without GPT-OSS learned attention sinks.
    """
    torch.manual_seed(42)
    B, nqh, nkv, D = 1, 8, 2, 64
    chunk_size = 64
    block_size = 64
    num_chunks = total_seq_len // chunk_size
    num_blocks = total_seq_len // block_size
    scale = D**-0.5

    q_pt = torch.randn(B, nqh, total_seq_len, D) * 0.5
    k_pt = torch.randn(B, nkv, total_seq_len, D) * 0.5
    v_pt = torch.randn(B, nkv, total_seq_len, D) * 0.5
    sinks_pt = torch.randn(1, nqh, 1, 1) * 0.5 if use_sink else None

    ref = _reference_causal_sdpa(q_pt, k_pt, v_pt, sliding_window=sliding_window, sinks=sinks_pt)

    # Pre-divide sinks by scale to match attention/weights.py (TT SDPA scales sinks by `scale`).
    tt_sinks = (
        ttnn.from_torch(
            (sinks_pt / scale).to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if use_sink
        else None
    )

    sdpa_cfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=get_compute_grid_size(mesh_device),
        exp_approx_mode=False,
        q_chunk_size=32,
        k_chunk_size=32,
    )
    compute_cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    # 1. Unchunked baseline
    tt_q_full = ttnn.from_torch(
        q_pt.to(torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    tt_k_full = ttnn.from_torch(
        k_pt.to(torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    tt_v_full = ttnn.from_torch(
        v_pt.to(torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    unchunked_tt = ttnn.transformer.scaled_dot_product_attention(
        tt_q_full,
        tt_k_full,
        tt_v_full,
        is_causal=True,
        sliding_window_size=sliding_window,
        attention_sink=tt_sinks,
        program_config=sdpa_cfg,
        compute_kernel_config=compute_cfg,
    )
    unchunked_pt = ttnn.to_torch(ttnn.get_device_tensors(unchunked_tt)[0]).float()

    # 2. Chunked prefill over paged KV cache (non-trivial permuted block order)
    k_cache = ttnn.from_torch(
        torch.zeros(num_blocks, nkv, block_size, D, dtype=torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    v_cache = ttnn.from_torch(
        torch.zeros(num_blocks, nkv, block_size, D, dtype=torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    # Reverse physical block mapping so the page table indirection is exercised.
    pt_blocks = torch.arange(num_blocks - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    tt_page_table = ttnn.from_torch(pt_blocks, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)

    chunk_outputs = []
    for c in range(num_chunks):
        start = c * chunk_size
        end = start + chunk_size
        b_start = start // block_size
        b_end = end // block_size
        tt_chunk_pt = ttnn.from_torch(
            pt_blocks[:, b_start:b_end].contiguous(),
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        tt_qc = ttnn.from_torch(
            q_pt[:, :, start:end, :].contiguous().to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        tt_kc = ttnn.from_torch(
            k_pt[:, :, start:end, :].contiguous().to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        tt_vc = ttnn.from_torch(
            v_pt[:, :, start:end, :].contiguous().to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        ttnn.experimental.paged_fill_cache(k_cache, tt_kc, tt_chunk_pt, batch_idx=0)
        ttnn.experimental.paged_fill_cache(v_cache, tt_vc, tt_chunk_pt, batch_idx=0)

        out_c = ttnn.transformer.chunked_scaled_dot_product_attention(
            tt_qc,
            k_cache,
            v_cache,
            tt_page_table,
            chunk_start_idx=start,
            sliding_window_size=sliding_window,
            attention_sink=tt_sinks,
            program_config=sdpa_cfg,
            compute_kernel_config=compute_cfg,
        )
        chunk_outputs.append(ttnn.to_torch(ttnn.get_device_tensors(out_c)[0]).float())

    chunked_pt = torch.cat(chunk_outputs, dim=2)
    pcc_vs_unchunked = _pcc(chunked_pt, unchunked_pt)
    pcc_vs_ref = _pcc(chunked_pt, ref)
    logger.info(
        f"[chunked_sdpa] swa={sliding_window} S={total_seq_len} sink={use_sink}: "
        f"pcc_vs_unchunked={pcc_vs_unchunked:.6f}, pcc_vs_ref={pcc_vs_ref:.6f}"
    )
    assert pcc_vs_unchunked >= 0.999, f"chunked vs unchunked PCC {pcc_vs_unchunked:.6f} < 0.999"
    assert pcc_vs_ref >= 0.999, f"chunked vs golden PCC {pcc_vs_ref:.6f} < 0.999"


@pytest.mark.skipif(not is_quasar(), reason="Quasar routed prefill experts test requires Quasar")
@pytest.mark.parametrize("down_split", [32, 64], ids=["split32", "split64_multigroup"])
@pytest.mark.parametrize("use_prefetch", [False, True], ids=["direct", "prefetch"])
@parametrize_mesh_with_fabric()
def test_quasar_routed_prefill_experts_matches_dense(mesh_device, monkeypatch, use_prefetch, down_split):
    """Dynamic per-group sparse MoE prefill matches the dense all-expert prefill path (direct & prefetch)."""
    if use_prefetch:
        if not (
            hasattr(ttnn.experimental, "is_tensor_prefetcher_supported")
            and ttnn.experimental.is_tensor_prefetcher_supported(mesh_device)
        ):
            pytest.skip("tensor prefetcher is not available on this device")
        nodes = prefetch.num_prefetch_nodes(mesh_device)
        grid = get_compute_grid_size(mesh_device)
        if grid.x * grid.y < nodes:
            pytest.skip(f"prefetch needs {nodes} compute nodes; grid is {grid.x}x{grid.y}")

    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1" if use_prefetch else "0")
    monkeypatch.setenv("GPT_OSS_EXPERT_DOWN_SPLIT_SIZE", str(down_split))

    torch.manual_seed(7)
    S, E, H, I = 64, 32, 128, 64
    mesh_shape = tuple(mesh_device.shape)
    if mesh_shape != (1, 1):
        pytest.skip("test targets 1x1 Quasar mesh")

    mesh_config = MeshConfig(mesh_shape, decode=ModeConfig(tp=1, ep=1), prefill=ModeConfig(tp=1, ep=1, sp=1))
    expert_cfg = ExpertConfig(
        intermediate_size=I,
        num_experts=E,
        hidden_size=H,
        num_experts_per_tok=4,
        swiglu_limit=7.0,
    )
    grid = get_compute_grid_size(mesh_device)
    prog_cfg = ExpertProgramConfig(
        prefill_gate_up_cores=(grid.x, grid.y),
        prefill_down_cores=(grid.x, grid.y),
        sequence_chunk_size=64,
        base_down_split_size=down_split,
        max_grid=(grid.x, grid.y),
    )

    # Interleaved gate_up_proj [E, H, 2*I] as expected by load_expert_weights.
    state_dict = {
        "gate_up_proj": torch.randn(E, H, 2 * I) * 0.05,
        "gate_up_proj_bias": torch.randn(E, 2 * I) * 0.01,
        "down_proj": torch.randn(E, I, H) * 0.05,
        "down_proj_bias": torch.randn(E, H) * 0.01,
    }
    weights = load_expert_weights(
        mesh_device=mesh_device,
        config=expert_cfg,
        state_dict=state_dict,
        mesh_config=mesh_config,
        weight_dtype=ttnn.bfloat4_b,
        tensor_cache_path=None,
    )
    weights = prefetch.prepare_expert_weights(weights)

    # Sparse routing: group 0 (tokens 0..31) routes only to experts {0, 1, 2, 3};
    # group 1 (tokens 32..63) routes only to experts {16, 17, 18, 19}.
    # 28 of 32 experts are skipped per group in routed mode.
    rw_pt = torch.zeros(S, E, dtype=torch.float32)
    rw_pt[:32, :4] = torch.softmax(torch.randn(32, 4), dim=-1)
    rw_pt[32:, 16:20] = torch.softmax(torch.randn(32, 4), dim=-1)
    hs_pt = torch.randn(1, 1, S, H, dtype=torch.float32) * 0.5

    prefill_sparsity = ttnn.from_torch(
        torch.ones(1, 1, 1, E, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ccl_manager = SimpleNamespace(num_links=1, topology=ttnn.Topology.Ring)

    try:
        outputs = {}
        for mode_flag, label in [("0", "dense"), ("1", "routed")]:
            monkeypatch.setenv("GPT_OSS_ROUTED_PREFILL", mode_flag)
            hs_tt = ttnn.from_torch(
                hs_pt.to(torch.bfloat16),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            rw_tt = ttnn.from_torch(
                rw_pt.to(torch.bfloat16),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            out_tt = experts_prefill_forward(
                hidden_states=hs_tt,
                routing_weights=rw_tt,
                weights=weights,
                config=expert_cfg,
                mesh_config=mesh_config,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                program_config=prog_cfg,
                prefill_sparsity=prefill_sparsity,
            )
            outputs[label] = ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0]).float()
    finally:
        prefetch.stop(mesh_device)

    pcc = _pcc(outputs["routed"], outputs["dense"])
    max_abs = float((outputs["routed"] - outputs["dense"]).abs().max())
    logger.info(f"[routed_prefill_experts] prefetch={use_prefetch}: pcc={pcc:.6f}, max_abs={max_abs:.6f}")
    assert pcc >= 0.9999, f"routed vs dense prefill PCC {pcc:.6f} < 0.9999"


@pytest.mark.skipif(not is_quasar(), reason="Quasar DecoderLayer chunked prefill test requires Quasar")
@pytest.mark.parametrize("layer_idx", [0, 1], ids=["layer0_swa128", "layer1_full_attn"])
@parametrize_mesh_with_fabric()
def test_quasar_decoder_chunked_prefill_matches_unchunked(mesh_device, monkeypatch, layer_idx):
    """End-to-end DecoderLayer multi-chunk prefill (3 x 64 = 192) matches unchunked S=192 prefill.

    Exercises RoPE chunk offsets, chunk_page_table paged_fill_cache, chunked_scaled_dot_product_attention
    (with sinks and SWA-128 crossing the 128-token boundary on layer 0), and dynamic group-sparse MoE prefill.
    """
    if tuple(mesh_device.shape) != (1, 1):
        pytest.skip("test targets 1x1 Quasar mesh")

    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "0")
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "0")
    monkeypatch.setenv("GPT_OSS_ROUTED_PREFILL", "1")

    torch.manual_seed(17 + layer_idx)
    S, chunk_size, block_size = 192, 64, 64
    num_chunks = S // chunk_size
    num_blocks = S // block_size
    H, I, NH, NKV, D, E, K = 128, 64, 8, 2, 64, 32, 4

    hf_cfg = SimpleNamespace(
        hidden_size=H,
        intermediate_size=I,
        num_attention_heads=NH,
        num_key_value_heads=NKV,
        head_dim=D,
        sliding_window=128,
        layer_types=["sliding_attention", "full_attention"],
        num_local_experts=E,
        num_experts_per_tok=K,
        swiglu_limit=7.0,
        rms_norm_eps=1e-5,
    )
    state_dict = {
        "input_layernorm.weight": torch.ones(H),
        "post_attention_layernorm.weight": torch.ones(H),
        "self_attn.q_proj.weight": torch.randn(NH * D, H) * 0.05,
        "self_attn.q_proj.bias": torch.randn(NH * D) * 0.01,
        "self_attn.k_proj.weight": torch.randn(NKV * D, H) * 0.05,
        "self_attn.k_proj.bias": torch.randn(NKV * D) * 0.01,
        "self_attn.v_proj.weight": torch.randn(NKV * D, H) * 0.05,
        "self_attn.v_proj.bias": torch.randn(NKV * D) * 0.01,
        "self_attn.o_proj.weight": torch.randn(H, NH * D) * 0.05,
        "self_attn.o_proj.bias": torch.randn(H) * 0.01,
        "self_attn.sinks": torch.randn(NH) * 0.2,
        "mlp.router.weight": torch.randn(E, H) * 0.1,
        "mlp.router.bias": torch.randn(E) * 0.01,
        "mlp.experts.gate_up_proj": torch.randn(E, H, 2 * I) * 0.05,
        "mlp.experts.gate_up_proj_bias": torch.randn(E, 2 * I) * 0.01,
        "mlp.experts.down_proj": torch.randn(E, I, H) * 0.05,
        "mlp.experts.down_proj_bias": torch.randn(E, H) * 0.01,
    }

    mesh_config = MeshConfig((1, 1), decode=ModeConfig(tp=1, ep=1), prefill=ModeConfig(tp=1, ep=1, sp=1))
    ccl_manager = SimpleNamespace(num_links=1, topology=ttnn.Topology.Ring)
    paged_cfg = PagedAttentionConfig(block_size=block_size, max_num_blocks=num_blocks)
    rope_setup = RotarySetup(
        device=mesh_device,
        batch_size=1,
        head_dim=D,
        max_seq_len=S,
        rope_theta=10000.0,
        rope_scaling=None,
        datatype=ttnn.bfloat16,
    )
    transformation_mats = rope_setup.get_both_trans_mats()

    layer = DecoderLayer(
        mesh_device=mesh_device,
        hf_config=hf_cfg,
        state_dict=state_dict,
        layer_idx=layer_idx,
        ccl_manager=ccl_manager,
        paged_attention_config=paged_cfg,
        mesh_config=mesh_config,
        transformation_mats=transformation_mats,
        max_seq_len=S,
        max_local_batch_size=1,
        use_throughput_experts=False,
    )

    cos_tt = rope_setup.cos_matrix_prefill[:, :, :S, :]
    sin_tt = rope_setup.sin_matrix_prefill[:, :, :S, :]

    x_pt = torch.randn(1, 1, S, H, dtype=torch.float32) * 0.5
    pt_blocks = torch.arange(num_blocks - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    tt_page_table = ttnn.from_torch(pt_blocks, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)

    try:
        # 1. Unchunked baseline
        x_full_tt = ttnn.from_torch(
            x_pt.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        out_unchunked_tt = layer(
            x_full_tt,
            position_embeddings=[cos_tt, sin_tt],
            position_idx=None,
            page_table=tt_page_table,
            is_decode=False,
        )
        out_unchunked = ttnn.to_torch(ttnn.get_device_tensors(out_unchunked_tt)[0]).float()

        # Zero KV cache before chunked pass so stale blocks cannot leak.
        for cache_t in layer.self_attn.kv_cache:
            ttnn.mul(cache_t, 0, output_tensor=cache_t)

        # 2. Multi-chunk prefill (3 x 64)
        chunk_outs = []
        for c in range(num_chunks):
            start = c * chunk_size
            end = start + chunk_size
            b_start = start // block_size
            b_end = end // block_size
            tt_chunk_pt = ttnn.from_torch(
                pt_blocks[:, b_start:b_end].contiguous(),
                device=mesh_device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            x_c_tt = ttnn.from_torch(
                x_pt[:, :, start:end, :].contiguous().to(torch.bfloat16),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
            rope_c = [cos_tt[:, :, start:end, :], sin_tt[:, :, start:end, :]]
            out_c_tt = layer(
                x_c_tt,
                position_embeddings=rope_c,
                position_idx=None,
                page_table=tt_page_table,
                is_decode=False,
                chunk_page_table=tt_chunk_pt,
                chunk_start_idx=start,
            )
            chunk_outs.append(ttnn.to_torch(ttnn.get_device_tensors(out_c_tt)[0]).float())

        out_chunked = torch.cat(chunk_outs, dim=2)
    finally:
        prefetch.stop(mesh_device)

    pcc = _pcc(out_chunked, out_unchunked)
    logger.info(f"[decoder_chunked_prefill] layer={layer_idx} S={S} chunk={chunk_size}: pcc={pcc:.6f}")
    assert pcc >= 0.995, f"DecoderLayer chunked vs unchunked PCC {pcc:.6f} < 0.995"


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_quasar_chunked_sdpa_with_padded_tail_page_table(mesh_device):
    """Verify padded -1 tail blocks stay masked during cache fill while sanitized SDPA read tables avoid OOB reads."""
    if not is_quasar():
        pytest.skip("Quasar-only chunked SDPA padded-tail verification")

    torch.manual_seed(7)
    B, nq, nkv, D = 1, 8, 1, 64
    block_size = 32
    chunk_size = 64
    num_chunks = 2
    total_seq_len = chunk_size * num_chunks  # 128 padded tokens; 96 valid + 32 padded (-1 tail block)
    valid_tokens = 96
    num_cache_blocks = 4

    q_pt = torch.randn(B, nq, total_seq_len, D, dtype=torch.float32) * 0.5
    k_pt = torch.randn(B, nkv, total_seq_len, D, dtype=torch.float32) * 0.5
    v_pt = torch.randn(B, nkv, total_seq_len, D, dtype=torch.float32) * 0.5
    ref = _reference_causal_sdpa(
        q_pt[:, :, :valid_tokens, :],
        k_pt[:, :, :valid_tokens, :],
        v_pt[:, :, :valid_tokens, :],
        sliding_window=None,
        sinks=None,
    )

    sdpa_cfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=get_compute_grid_size(mesh_device),
        exp_approx_mode=False,
        q_chunk_size=32,
        k_chunk_size=32,
    )
    compute_cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    # Pre-fill physical block 3 with a sentinel so we verify -1 tail blocks do not touch unowned pages.
    k_init = torch.zeros(num_cache_blocks, nkv, block_size, D, dtype=torch.bfloat16)
    k_init[3].fill_(7.0)
    k_cache = ttnn.from_torch(
        k_init, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    v_cache = ttnn.from_torch(
        torch.zeros(num_cache_blocks, nkv, block_size, D, dtype=torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Write table retains -1 for the padded tail block; SDPA read table clamps <0 to 0 (matching model.py).
    write_pt = torch.tensor([[2, 1, 0, -1]], dtype=torch.int32)
    read_pt = torch.clamp(write_pt, min=0)
    tt_read_pt = ttnn.from_torch(read_pt, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)

    chunk_outputs = []
    for c in range(num_chunks):
        start = c * chunk_size
        end = start + chunk_size
        b_start = start // block_size
        b_end = end // block_size
        tt_chunk_pt = ttnn.from_torch(
            write_pt[:, b_start:b_end].contiguous(),
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        tt_q = ttnn.from_torch(
            q_pt[:, :, start:end, :].contiguous().to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        tt_k = ttnn.from_torch(
            k_pt[:, :, start:end, :].contiguous().to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        tt_v = ttnn.from_torch(
            v_pt[:, :, start:end, :].contiguous().to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        ttnn.experimental.paged_fill_cache(k_cache, tt_k, tt_chunk_pt, batch_idx=0)
        ttnn.experimental.paged_fill_cache(v_cache, tt_v, tt_chunk_pt, batch_idx=0)
        out_c = ttnn.transformer.chunked_scaled_dot_product_attention(
            tt_q,
            k_cache,
            v_cache,
            tt_read_pt,
            chunk_start_idx=start,
            program_config=sdpa_cfg,
            compute_kernel_config=compute_cfg,
        )
        chunk_outputs.append(ttnn.to_torch(ttnn.get_device_tensors(out_c)[0]).float())

    got = torch.cat(chunk_outputs, dim=2)
    assert torch.isfinite(got).all(), "Non-finite values in chunked SDPA output with padded -1 tail"
    pcc = _pcc(got[:, :, :valid_tokens, :], ref)
    logger.info(f"[chunked_sdpa_padded_tail] valid={valid_tokens}/{total_seq_len}: pcc={pcc:.6f}")
    assert pcc >= 0.999, f"Padded-tail chunked SDPA PCC {pcc:.6f} < 0.999"

    # Sentinel block 3 must remain completely untouched by the -1 tail fill.
    k_after = ttnn.to_torch(ttnn.get_device_tensors(k_cache)[0]).float()
    assert torch.all(k_after[3] == 7.0), "Unowned cache block 3 was modified during padded-tail fill"
