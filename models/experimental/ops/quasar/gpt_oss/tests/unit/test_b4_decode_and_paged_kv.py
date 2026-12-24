# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Quasar B=4 decode (single-row mesh experts + attention) and paged KV boundary recall tests."""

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
from models.experimental.ops.quasar.gpt_oss.tt.experts.decode import decode_forward as experts_decode_forward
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


def _reference_decode_sdpa(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    *,
    cur_pos: int,
    sliding_window: int | None,
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    """FP32 golden for single-step decode GQA SDPA at position ``cur_pos`` (attends 0..cur_pos)."""
    # q: [1, 1, nqh, D], k_seq/v_seq: [1, nkv, max_len, D]
    nqh, D = q.shape[2], q.shape[3]
    nkv = k_seq.shape[1]
    scale = D**-0.5
    lo = max(0, cur_pos - sliding_window + 1) if sliding_window is not None else 0
    k_win = k_seq[0, :, lo : cur_pos + 1, :].repeat_interleave(nqh // nkv, dim=0)  # [nqh, L, D]
    v_win = v_seq[0, :, lo : cur_pos + 1, :].repeat_interleave(nqh // nkv, dim=0)  # [nqh, L, D]
    q_h = q[0, 0, :, :].unsqueeze(1)  # [nqh, 1, D]
    scores = torch.matmul(q_h, k_win.transpose(-2, -1)) * scale  # [nqh, 1, L]
    if sinks is not None:
        sink_col = sinks.reshape(nqh, 1, 1)
        probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
    else:
        probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_win).squeeze(1)  # [nqh, D]


@pytest.mark.skipif(not is_quasar(), reason="Quasar B=4 decode experts test requires Quasar")
@pytest.mark.parametrize("use_prefetch", [False, True], ids=["direct", "prefetch"])
@parametrize_mesh_with_fabric([(1, 1)])
def test_quasar_b4_decode_experts_matches_b1(mesh_device, monkeypatch, use_prefetch):
    """B=4 decode experts (union sparsity, single pass) matches per-user B=1 decode (direct & prefetch)."""
    if tuple(mesh_device.shape) != (1, 1):
        pytest.skip("test targets 1x1 Quasar mesh")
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

    torch.manual_seed(31)
    B, E, H, I = 4, 32, 128, 64
    mesh_config = MeshConfig((1, 1), decode=ModeConfig(tp=1, ep=1), prefill=ModeConfig(tp=1, ep=1, sp=1))
    expert_cfg = ExpertConfig(
        intermediate_size=I,
        num_experts=E,
        hidden_size=H,
        num_experts_per_tok=4,
        swiglu_limit=7.0,
    )
    grid = get_compute_grid_size(mesh_device)
    prog_cfg = ExpertProgramConfig(
        decode_gate_up_cores=(grid.x, grid.y),
        decode_down_cores=(grid.x, grid.y),
        max_grid=(grid.x, grid.y),
    )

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

    # Distinct top-4 expert sets per user (with partial overlap across users).
    hs_pt = torch.randn(1, 1, B, H, dtype=torch.float32) * 0.5
    rw_pt = torch.zeros(B, E, dtype=torch.float32)
    user_experts = [(0, 1, 2, 3), (2, 3, 4, 5), (8, 9, 10, 11), (10, 11, 20, 21)]
    for b, exps in enumerate(user_experts):
        rw_pt[b, list(exps)] = torch.softmax(torch.randn(len(exps)), dim=-1)

    ccl_manager = SimpleNamespace(num_links=1, topology=ttnn.Topology.Ring)

    try:
        # 1. Batched B=4 decode in one sparse_matmul pass
        hs_b4 = ttnn.from_torch(
            hs_pt.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        rw_b4 = ttnn.from_torch(
            rw_pt.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out_b4_tt = experts_decode_forward(
            hidden_states=hs_b4,
            routing_weights=rw_b4,
            weights=weights,
            config=expert_cfg,
            mesh_config=mesh_config,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            program_config=prog_cfg,
        )
        out_b4 = ttnn.to_torch(ttnn.get_device_tensors(out_b4_tt)[0]).float().reshape(B, H)

        # 2. Per-user B=1 baseline
        ref_b1 = []
        for b in range(B):
            hs_1 = ttnn.from_torch(
                hs_pt[:, :, b : b + 1, :].contiguous().to(torch.bfloat16),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            rw_1 = ttnn.from_torch(
                rw_pt[b : b + 1, :].contiguous().to(torch.bfloat16),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            out_1_tt = experts_decode_forward(
                hidden_states=hs_1,
                routing_weights=rw_1,
                weights=weights,
                config=expert_cfg,
                mesh_config=mesh_config,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                program_config=prog_cfg,
            )
            ref_b1.append(ttnn.to_torch(ttnn.get_device_tensors(out_1_tt)[0]).float().reshape(1, H))
        out_b1 = torch.cat(ref_b1, dim=0)
    finally:
        prefetch.stop(mesh_device)

    for b in range(B):
        pcc = _pcc(out_b4[b], out_b1[b])
        logger.info(f"[b4_decode_experts] prefetch={use_prefetch} user={b}: pcc={pcc:.6f}")
        assert pcc >= 0.9999, f"user {b} B=4 vs B=1 experts PCC {pcc:.6f} < 0.9999"


@pytest.mark.skipif(not is_quasar(), reason="Quasar B=4 DecoderLayer decode test requires Quasar")
@pytest.mark.parametrize("layer_idx", [0, 1], ids=["layer0_swa128", "layer1_full_attn"])
@parametrize_mesh_with_fabric([(1, 1)])
def test_quasar_b4_decode_decoder_layer_matches_b1(mesh_device, monkeypatch, layer_idx):
    """End-to-end DecoderLayer B=4 decode matches independent B=1 decode across distinct positions & pages.

    Works on both >=4-core grids (single full-batch attention) and <4-core grids such as 2x1 / Saturn 1x3
    (micro-batched attention + single-pass B=4 union-sparse MoE).
    """
    if tuple(mesh_device.shape) != (1, 1):
        pytest.skip("test targets 1x1 Quasar mesh")

    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "0")
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "0")

    torch.manual_seed(43 + layer_idx)
    B, block_size, blocks_per_user = 4, 64, 3
    max_seq_len = block_size * blocks_per_user  # 192
    total_blocks = B * blocks_per_user
    # Use >=32 Q heads (32/4, GQA ratio 8 matching GPT-OSS): Quasar sdpa_decode enables 16x32
    # tiny tiles (`use_half_tile`) for num_q_heads <= 16 which hangs on ttsim (tracked for TP=8).
    H, I, NH, NKV, D, E, K = 128, 64, 32, 4, 64, 32, 4
    positions = [5, 19, 63, 130]  # spans block 0, block boundary 63, and past SWA-128 boundary 130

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
    grid = get_compute_grid_size(mesh_device)
    grid_cores = grid.x * grid.y

    # Build RotarySetup at B=4 (populates transformation shards on all min(B, grid_cores) cores on
    # >=4-core grids, or DRAM-interleaved for micro-batching on small grids) plus a B=1 setup for
    # the independent single-user baseline.
    rope_setup = RotarySetup(
        device=mesh_device,
        batch_size=B,
        head_dim=D,
        max_seq_len=max_seq_len,
        rope_theta=10000.0,
        rope_scaling=None,
        datatype=ttnn.bfloat16,
    )
    rope_setup_b1 = RotarySetup(
        device=mesh_device,
        batch_size=1,
        head_dim=D,
        max_seq_len=max_seq_len,
        rope_theta=10000.0,
        rope_scaling=None,
        datatype=ttnn.bfloat16,
    )
    transformation_mats = rope_setup.get_both_trans_mats()
    transformation_mats_b1 = rope_setup_b1.get_both_trans_mats()

    paged_cfg = PagedAttentionConfig(block_size=block_size, max_num_blocks=total_blocks)
    layer = DecoderLayer(
        mesh_device=mesh_device,
        hf_config=hf_cfg,
        state_dict=state_dict,
        layer_idx=layer_idx,
        ccl_manager=ccl_manager,
        paged_attention_config=paged_cfg,
        mesh_config=mesh_config,
        transformation_mats=transformation_mats,
        max_seq_len=max_seq_len,
        max_local_batch_size=B,
        use_throughput_experts=False,
    )

    # Seed identical non-zero KV cache blocks for both B=4 and B=1 passes (reversed physical pages).
    k_init = torch.randn(total_blocks, NKV, block_size, D) * 0.3
    v_init = torch.randn(total_blocks, NKV, block_size, D) * 0.3
    pt_b4 = torch.arange(total_blocks - 1, -1, -1, dtype=torch.int32).reshape(B, blocks_per_user)
    x_pt = torch.randn(1, 1, B, H, dtype=torch.float32) * 0.5

    # Precompute decode cos/sin for each user position from rope_setup.cos_matrix / sin_matrix.
    cos_all = ttnn.to_torch(rope_setup.cos_matrix).reshape(-1, D)
    sin_all = ttnn.to_torch(rope_setup.sin_matrix).reshape(-1, D)

    def _make_decode_rope(pos_list):
        cos_rows = torch.stack([cos_all[p] for p in pos_list], dim=0).reshape(1, len(pos_list), 1, D)
        sin_rows = torch.stack([sin_all[p] for p in pos_list], dim=0).reshape(1, len(pos_list), 1, D)
        cos_t = ttnn.from_torch(
            cos_rows.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        sin_t = ttnn.from_torch(
            sin_rows.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if len(pos_list) <= grid_cores:
            core_grid = ttnn.num_cores_to_corerangeset(len(pos_list), grid, row_wise=True)
            sharded_cfg = ttnn.create_sharded_memory_config(
                shape=(ttnn.TILE_SIZE, D),
                core_grid=core_grid,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            cos_t = ttnn.interleaved_to_sharded(cos_t, sharded_cfg)
            sin_t = ttnn.interleaved_to_sharded(sin_t, sharded_cfg)
        return [cos_t, sin_t]

    def _reset_kv():
        k_t = ttnn.from_torch(
            k_init.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        v_t = ttnn.from_torch(
            v_init.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return [k_t, v_t]

    try:
        # 1. Batched B=4 decode
        kv_b4 = _reset_kv()
        x_b4_tt = ttnn.from_torch(
            x_pt.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        pos_b4_tt = ttnn.from_torch(
            torch.tensor(positions, dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        pt_b4_tt = ttnn.from_torch(
            pt_b4,
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out_b4_tt = layer(
            x_b4_tt,
            position_embeddings=_make_decode_rope(positions),
            position_idx=pos_b4_tt,
            page_table=pt_b4_tt,
            kv_cache=kv_b4,
            is_decode=True,
        )
        out_b4 = ttnn.to_torch(ttnn.get_device_tensors(out_b4_tt)[0]).float().reshape(B, H)

        # 2. Independent B=1 baseline for each user
        kv_b1 = _reset_kv()
        b1_kv_cfg = layer.self_attn.kv_mem_cfg
        b4_trans_mats = layer.self_attn.transformation_mats
        from models.experimental.ops.quasar.gpt_oss.tt.attention.kv_cache import get_kv_memory_config

        layer.self_attn.kv_mem_cfg = get_kv_memory_config(mesh_device, 1, NKV, D)
        layer.self_attn.transformation_mats = transformation_mats_b1
        ref_b1 = []
        try:
            for b in range(B):
                x_1_tt = ttnn.from_torch(
                    x_pt[:, :, b : b + 1, :].contiguous().to(torch.bfloat16),
                    device=mesh_device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                pos_1_tt = ttnn.from_torch(
                    torch.tensor([positions[b]], dtype=torch.int32),
                    device=mesh_device,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                pt_1_tt = ttnn.from_torch(
                    pt_b4[b : b + 1, :].contiguous(),
                    device=mesh_device,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                out_1_tt = layer(
                    x_1_tt,
                    position_embeddings=_make_decode_rope([positions[b]]),
                    position_idx=pos_1_tt,
                    page_table=pt_1_tt,
                    kv_cache=kv_b1,
                    is_decode=True,
                )
                ref_b1.append(ttnn.to_torch(ttnn.get_device_tensors(out_1_tt)[0]).float().reshape(1, H))
        finally:
            layer.self_attn.kv_mem_cfg = b1_kv_cfg
            layer.self_attn.transformation_mats = b4_trans_mats
        out_b1 = torch.cat(ref_b1, dim=0)
    finally:
        prefetch.stop(mesh_device)

    for b in range(B):
        pcc = _pcc(out_b4[b], out_b1[b])
        logger.info(f"[b4_decode_decoder] layer={layer_idx} user={b} pos={positions[b]}: pcc={pcc:.6f}")
        assert pcc >= 0.995, f"layer {layer_idx} user {b} B=4 vs B=1 PCC {pcc:.6f} < 0.995"


@pytest.mark.skipif(not is_quasar(), reason="Quasar paged KV boundary recall test requires Quasar")
@pytest.mark.parametrize("sliding_window", [None, 128], ids=["full_attn", "swa128"])
@parametrize_mesh_with_fabric([(1, 1)])
def test_quasar_paged_kv_boundary_recall(mesh_device, sliding_window):
    """Verify paged_fill_cache + paged_update_cache + paged SDPA decode across page & SWA boundaries.

    Fills 2 blocks (128 tokens) into non-contiguous reversed physical pages [3, 2, 1, 0], appends
    decode tokens across the 128-token boundary (positions 128..131), and checks decode attention
    recall at positions 0, 63, 64, 127, 128, and 131 against FP32 golden (with learned sinks).
    """
    if tuple(mesh_device.shape) != (1, 1):
        pytest.skip("test targets 1x1 Quasar mesh")

    torch.manual_seed(77)
    # Use real GPT-OSS TP=1 head counts (64/8); Quasar sdpa_decode's use_half_tile path
    # (num_q_heads <= 16) hangs on ttsim and is tracked separately for TP=8.
    NH, NKV, D = 64, 8, 64
    block_size = 64
    num_blocks = 4
    prefill_len = 128
    append_steps = 4  # positions 128, 129, 130, 131
    total_len = prefill_len + append_steps
    scale = D**-0.5

    k_seq = torch.randn(1, NKV, total_len, D) * 0.5
    v_seq = torch.randn(1, NKV, total_len, D) * 0.5
    sinks_pt = torch.randn(NH) * 0.3

    k_cache = ttnn.from_torch(
        torch.zeros(num_blocks, NKV, block_size, D, dtype=torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    v_cache = ttnn.from_torch(
        torch.zeros(num_blocks, NKV, block_size, D, dtype=torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Reversed physical block table [3, 2, 1, 0] exercises non-contiguous page indirection.
    pt_full = torch.tensor([[3, 2, 1, 0]], dtype=torch.int32)
    pt_fill = pt_full[:, : prefill_len // block_size].contiguous()
    tt_pt_full = ttnn.from_torch(pt_full, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    tt_pt_fill = ttnn.from_torch(pt_fill, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)

    # Fill initial 128 tokens (blocks 3 and 2).
    tt_k_pre = ttnn.from_torch(
        k_seq[:, :, :prefill_len, :].contiguous().to(torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
    )
    tt_v_pre = ttnn.from_torch(
        v_seq[:, :, :prefill_len, :].contiguous().to(torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
    )
    ttnn.experimental.paged_fill_cache(k_cache, tt_k_pre, tt_pt_fill, batch_idx=0)
    ttnn.experimental.paged_fill_cache(v_cache, tt_v_pre, tt_pt_fill, batch_idx=0)

    # Append 4 decode tokens at positions 128..131 (into physical block 1) via paged_update_cache.
    grid = get_compute_grid_size(mesh_device)
    one_core = ttnn.num_cores_to_corerangeset(1, grid, row_wise=True)
    kv_sharded_cfg = ttnn.create_sharded_memory_config(
        shape=(ttnn.TILE_SIZE, D),
        core_grid=one_core,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    for pos in range(prefill_len, total_len):
        k_tok = k_seq[:, :, pos : pos + 1, :].transpose(1, 2).contiguous()  # [1, 1, NKV, D]
        v_tok = v_seq[:, :, pos : pos + 1, :].transpose(1, 2).contiguous()
        tt_k_tok = ttnn.from_torch(
            k_tok.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=kv_sharded_cfg,
        )
        tt_v_tok = ttnn.from_torch(
            v_tok.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=kv_sharded_cfg,
        )
        pos_tt = ttnn.from_torch(
            torch.tensor([pos], dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.experimental.paged_update_cache(k_cache, tt_k_tok, update_idxs_tensor=pos_tt, page_table=tt_pt_full)
        ttnn.experimental.paged_update_cache(v_cache, tt_v_tok, update_idxs_tensor=pos_tt, page_table=tt_pt_full)

    # Prepare decode sinks [NH, 32] pre-divided by scale (matches attention/weights.py).
    decode_sinks_pt = (
        torch.nn.functional.pad(sinks_pt.view(-1, 1), (0, ttnn.TILE_SIZE - 1), "constant", value=0.0) / scale
    )
    tt_decode_sinks = ttnn.from_torch(
        decode_sinks_pt.to(torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    sdpa_cfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid,
        q_chunk_size=0,
        k_chunk_size=128,
        exp_approx_mode=False,
    )
    compute_cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    # Query decode attention at critical block & SWA boundaries.
    for cur_pos in (0, 63, 64, 127, 128, 131):
        q_pt = torch.randn(1, 1, NH, D) * 0.5
        tt_q = ttnn.from_torch(
            q_pt.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        pos_tt = ttnn.from_torch(
            torch.tensor([cur_pos], dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        out_tt = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            tt_q,
            k_cache,
            v_cache,
            cur_pos_tensor=pos_tt,
            sliding_window_size=sliding_window,
            attention_sink=tt_decode_sinks,
            page_table_tensor=tt_pt_full,
            scale=scale,
            program_config=sdpa_cfg,
            compute_kernel_config=compute_cfg,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        got = ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0]).float().reshape(NH, D)
        ref = _reference_decode_sdpa(q_pt, k_seq, v_seq, cur_pos=cur_pos, sliding_window=sliding_window, sinks=sinks_pt)
        pcc = _pcc(got, ref)
        logger.info(f"[paged_kv_recall] swa={sliding_window} cur_pos={cur_pos}: pcc={pcc:.6f}")
        assert pcc >= 0.999, f"swa={sliding_window} cur_pos={cur_pos} PCC {pcc:.6f} < 0.999"
