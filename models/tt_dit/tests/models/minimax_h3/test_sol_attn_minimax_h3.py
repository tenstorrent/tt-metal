# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""`MiniMaxH3Attention` built with unified Sol-Attn against dense ring attention and the Torch CPU reference.

`test_sol_attn_vs_dense`: a keep-everything threshold must reproduce dense ring attention, a production threshold must
stay close, and the sparse path must be bitwise deterministic call to call.
`test_sol_attn_vs_torch_ref`: keep-everything Sol-Attn and dense attention on the exact same weights vs fp32
`TorchMiniMaxH3Attention` with randomized RMSNorm weights.
`test_sol_attn_kv_gather_capacity_and_gapped_sinks`: oversized K/V gather capacity bit-equality and gapped `ref2va`
`sink_ranges` with `keep_video_reference_dense=False`.
`test_sol_attn_low_precision_bf8_lofi`: `low_precision=True` (`bfloat8_b` K/V + `LoFi`) vs dense attention.
`test_sol_attn_traced_dynamic_length`: one captured trace replayed across in-place `tt_logical_n` updates.
`test_sol_attn_bench`: the attention call's wall time, dense against lossless (`bf16/HiFi2`) and low-precision
(`bf8/LoFi`) Sol-Attn, at the 5 / 10 / 15 s rows per device across thresholds, with the kept fraction each gives.

    pytest models/tt_dit/tests/models/minimax_h3/test_sol_attn_minimax_h3.py -k "not bench" -s --tb=short
    pytest models/tt_dit/tests/models/minimax_h3/test_sol_attn_minimax_h3.py -k "bench" -s --tb=short
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention, prepare_rope_tables
from ....models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....utils.tensor import bf16_tensor_2dshard
from ....utils.test import skip_if_unsupported_num_links
from .common import (
    _BH_ONLY,
    _ring_8k,
    GALAXY_RING,
    REAL_BLOCK_CONFIG,
    ROPE_FREQ_DIM,
    ROPE_THETA,
    grid_position_ids,
    randomize_norm_weights,
    upload_rope,
)

NUM_HEADS = REAL_BLOCK_CONFIG["num_attention_heads"]
HEAD_DIM = REAL_BLOCK_CONFIG["attention_head_dim"]
HIDDEN = REAL_BLOCK_CONFIG["hidden_size"]
QK_NORM_EPS = REAL_BLOCK_CONFIG["qk_norm_eps"]
ROTARY_DIM = 96
KEEP_EVERYTHING_TAU = -1.0e4

# 4x8 Blackhole ring mesh with trace region reserved for trace-capture unit tests.
GALAXY_RING_TRACED = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**_ring_8k, "trace_region_size": 64 * 1024 * 1024},
            ttnn.Topology.Ring,
            False,
            id="4x8sp1tp0nl2_ring_traced_is_fsdp0",
            marks=_BH_ONLY,
        ),
    ],
    indirect=["mesh_device", "device_params"],
)

# Rows per device on a 4x8 mesh (SP 8) and the prefix (text + audio) token count of a t2va request, per clip length.
CLIPS = {"5s": (4736, 453), "10s": (9184, 849), "15s": (13664, 1245)}
# (tau, k_chunk, low_precision): keep-everything bounds the sparse op's cost from above, the others sweep the kept
# fraction in lossless bf16/HiFi2 plus one low-precision bf8/LoFi point at tau=1.0.
BENCH_SWEEP = (
    (KEEP_EVERYTHING_TAU, 256, False),
    (0.5, 256, False),
    (1.0, 256, False),
    (1.0, 384, False),
    (1.5, 256, False),
    (2.0, 256, False),
    (1.0, 256, True),
)
BENCH_REPEATS = int(os.environ.get("H3_SOL_REPEATS", 5))
# "fused" marks the prefix query rows dense inside the sparse op's mask; "off" gives them the ordinary treatment.
BENCH_DENSE_PREFIX = os.environ.get("H3_SOL_BENCH_PREFIX", "off") == "fused"


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().flatten().double(), b.detach().flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def _rel_rmse(ref: torch.Tensor, test: torch.Tensor) -> float:
    ref, test = ref.detach().flatten().double(), test.detach().flatten().double()
    return torch.nn.functional.mse_loss(ref, test).sqrt().item() / ref.std(unbiased=True).item()


def _logical_length_tensor(mesh_device: ttnn.MeshDevice, value: int, *, on_device: bool = True) -> ttnn.Tensor:
    """Single-valued uint32 [1, 1, 1, 1] ROW_MAJOR tensor replicated across the mesh (`on_device=False` for host copy)."""
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        **({"device": mesh_device} if on_device else {}),
    )


def _random_state() -> dict[str, torch.Tensor]:
    std = HIDDEN**-0.5
    state = {f"{p}.weight": torch.randn(NUM_HEADS * HEAD_DIM, HIDDEN) * std for p in ("to_q", "to_k", "to_v")}
    state["to_out.0.weight"] = torch.randn(HIDDEN, NUM_HEADS * HEAD_DIM) * std
    state["norm_q.weight"] = torch.ones(HEAD_DIM)
    state["norm_k.weight"] = torch.ones(HEAD_DIM)
    return state


def _rope_tables(seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    # A frequency ladder over the position, so neighbouring tokens rotate alike as they do in the model.
    freqs = 10000.0 ** (-torch.arange(ROTARY_DIM // 2) / (ROTARY_DIM // 2))
    theta = torch.arange(seq_len)[:, None] * freqs[None, :]
    return prepare_rope_tables(theta.cos().repeat(1, 2), theta.sin().repeat(1, 2), HEAD_DIM)


def _coherent_tokens(seq_len: int) -> torch.Tensor:
    """Tokens that repeat within a 64-token block up to a small perturbation: the pooled K / V that stand in for
    dropped blocks are only a good stand-in when a block's tokens are alike."""
    blocks = torch.randn(1, 1, -(-seq_len // 64), HIDDEN)
    return blocks.repeat_interleave(64, dim=2)[:, :, :seq_len] + 0.2 * torch.randn(1, 1, seq_len, HIDDEN)


def _fixture(
    mesh_device,
    sp_axis,
    tp_axis,
    num_links,
    is_fsdp,
    topology,
    seq_len,
    logical_n,
    *,
    kv_gather_capacity: int | None = None,
    state: dict[str, torch.Tensor] | None = None,
    spatial: torch.Tensor | None = None,
    rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
    zero_pad_tail: bool = True,
) -> SimpleNamespace:
    """A dense and a unified Sol-Attn attention module on the same weights and inputs. `forward(config, ...)` runs the
    dense one for None, else updates `sol_config` + `set_sol_request(...)` on the shared Sol-Attn module."""
    skip_if_unsupported_num_links(mesh_device, num_links)
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[tp_axis]

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp_factor),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp_factor),
        cfg_parallel=None,
    )

    state = _random_state() if state is None else state
    modules = {}
    sol_default = MiniMaxH3SolConfig()
    for name, config in (("dense", None), ("sol", sol_default)):
        modules[name] = MiniMaxH3Attention(
            hidden_size=HIDDEN,
            num_heads=NUM_HEADS,
            head_dim=HEAD_DIM,
            rotary_dim=ROTARY_DIM,
            qk_norm_eps=QK_NORM_EPS,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            is_fsdp=is_fsdp,
            kv_gather_capacity=kv_gather_capacity,
            sol_config=config,
        )
        modules[name].load_torch_state_dict(dict(state))

    if spatial is None:
        spatial = _coherent_tokens(seq_len)
        if zero_pad_tail and logical_n < seq_len:
            spatial[:, :, logical_n:] = 0
    tt_spatial = bf16_tensor_2dshard(spatial, device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 3})
    del spatial
    cos_t, sin_t = _rope_tables(seq_len) if rope_tables is None else rope_tables
    tt_cos, tt_sin = upload_rope(cos_t, sin_t, mesh_device=mesh_device, sp_axis=sp_axis)
    tt_logical_n = _logical_length_tensor(mesh_device, logical_n, on_device=True)

    def forward(
        config: MiniMaxH3SolConfig | None,
        sink_tokens: int = 0,
        sink_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> ttnn.Tensor:
        """The test's stand-in for the transformer: bind the config and update the shared `MiniMaxH3SolState`."""
        if config is None:
            model = modules["dense"]
        else:
            model = modules["sol"]
            model.sol_config = config
            model.set_sol_request(
                padded_length=seq_len,
                logical_n=logical_n,
                sink_tokens=sink_tokens,
                sink_ranges=sink_ranges,
            )
        return model(tt_spatial, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin)

    def release() -> None:
        """Free the optional density diagnostics buffer on the shared Sol-Attn state."""
        modules["sol"].sol_state.release()

    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 3

    def to_host(out: ttnn.Tensor, n: int = logical_n, *, deallocate: bool = False) -> torch.Tensor:
        composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=concat_dims, mesh_shape=tuple(mesh_device.shape))
        host = ttnn.to_torch(out, mesh_composer=composer)[:, :, :n, :].float()
        if deallocate:
            ttnn.deallocate(out)
        return host

    return SimpleNamespace(
        forward=forward,
        to_host=to_host,
        sol_state=modules["sol"].sol_state,
        release=release,
        modules=modules,
        state=state,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        tt_spatial=tt_spatial,
        tt_cos=tt_cos,
        tt_sin=tt_sin,
        tt_logical_n=tt_logical_n,
    )


@GALAXY_RING
@pytest.mark.parametrize(
    ("seq_len", "trim"),
    [
        # 2048 tokens keep a full 64-token block on every shard of both meshes (64 rows at SP 32).
        pytest.param(2048, 0, id="s2048"),
        pytest.param(8192, 0, id="s8192"),
        pytest.param(8192, 192, id="s8192_padtail"),
    ],
)
def test_sol_attn_vs_dense(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    seq_len: int,
    trim: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    sink_tokens = 256
    fx = _fixture(mesh_device, sp_axis, tp_axis, num_links, is_fsdp, topology, seq_len, seq_len - trim)

    def run(config: MiniMaxH3SolConfig | None) -> torch.Tensor:
        return fx.to_host(fx.forward(config, sink_tokens), deallocate=True)

    dense = run(None)

    keep_all = run(MiniMaxH3SolConfig(tau=KEEP_EVERYTHING_TAU))
    pcc_keep = _pcc(dense, keep_all)
    rmse_keep = _rel_rmse(dense, keep_all)
    logger.info(f"keep-everything vs dense: PCC {pcc_keep:.6f}, RMSE/std {rmse_keep:.6f}")
    assert pcc_keep >= 0.999, "a keep-everything threshold must reproduce the dense ring attention"

    for dense_prefix in (True, False):
        config = MiniMaxH3SolConfig(tau=1.0, dense_prefix_queries=dense_prefix, report_density=True)
        first = run(config)
        kept = fx.sol_state.last_density
        pcc = _pcc(dense, first)
        rmse = _rel_rmse(dense, first)
        logger.info(
            f"tau 1.0, dense_prefix={dense_prefix}: kept {kept:.3f}, PCC vs dense {pcc:.6f}, RMSE/std {rmse:.6f}"
        )
        assert kept is not None and 0.0 < kept <= 1.0
        assert pcc > 0.95
        assert torch.equal(first, run(config)), "the sparse path is not deterministic call to call"
        fx.release()


@GALAXY_RING
def test_sol_attn_vs_torch_ref(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    ref = pytest.importorskip(
        "diffusers.models.transformers.transformer_minimax_h3",
        reason="pinned diffusers MiniMax-H3 reference not installed",
    )
    TorchMiniMaxH3Attention = ref.MiniMaxH3Attention
    MiniMaxH3RotaryPosEmbed = ref.MiniMaxH3RotaryPosEmbed

    seq_len = 2048
    torch_model = TorchMiniMaxH3Attention(
        hidden_size=HIDDEN,
        heads=NUM_HEADS,
        dim_head=HEAD_DIM,
        qk_norm_eps=QK_NORM_EPS,
    ).to(torch.float32)
    randomize_norm_weights(torch_model)
    torch_model.eval()

    rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    rope_cos, rope_sin = rope(grid_position_ids(seq_len))
    tt_rope_cos_t, tt_rope_sin_t = prepare_rope_tables(rope_cos, rope_sin, HEAD_DIM)

    spatial_input = torch.randn((1, seq_len, HIDDEN), dtype=torch.float32)
    with torch.no_grad():
        torch_out = torch_model(
            hidden_states=spatial_input,
            rotary_emb=(rope_cos, rope_sin),
            attention_mask=None,
        )

    fx = _fixture(
        mesh_device,
        sp_axis,
        tp_axis,
        num_links,
        is_fsdp,
        topology,
        seq_len,
        seq_len,
        state=dict(torch_model.state_dict()),
        spatial=spatial_input.unsqueeze(0),
        rope_tables=(tt_rope_cos_t, tt_rope_sin_t),
    )

    dense = fx.to_host(fx.forward(None), deallocate=True)
    keep_all = fx.to_host(fx.forward(MiniMaxH3SolConfig(tau=KEEP_EVERYTHING_TAU), sink_tokens=256), deallocate=True)

    pcc_sol_torch = _pcc(torch_out, keep_all)
    rmse_sol_torch = _rel_rmse(torch_out, keep_all)
    pcc_dense_torch = _pcc(torch_out, dense)
    rmse_dense_torch = _rel_rmse(torch_out, dense)
    pcc_sol_dense = _pcc(dense, keep_all)
    rmse_sol_dense = _rel_rmse(dense, keep_all)

    logger.info(
        f"[s{seq_len}] sol(keep_all) vs torch_fp32: PCC {pcc_sol_torch:.6f}, RMSE/std {rmse_sol_torch:.6f} | "
        f"dense vs torch_fp32: PCC {pcc_dense_torch:.6f}, RMSE/std {rmse_dense_torch:.6f} | "
        f"sol(keep_all) vs dense: PCC {pcc_sol_dense:.6f}, RMSE/std {rmse_sol_dense:.6f}"
    )
    assert pcc_sol_torch >= 0.999, f"sol keep_all vs torch_fp32 PCC {pcc_sol_torch:.6f} < 0.999"
    assert pcc_dense_torch >= 0.995, f"dense vs torch_fp32 PCC {pcc_dense_torch:.6f} < 0.995"
    assert pcc_sol_dense >= 0.999, f"sol keep_all vs dense PCC {pcc_sol_dense:.6f} < 0.999"


@GALAXY_RING
def test_sol_attn_kv_gather_capacity_and_gapped_sinks(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    seq_len = 2048
    sink_tokens = 256
    fx = _fixture(mesh_device, sp_axis, tp_axis, num_links, is_fsdp, topology, seq_len, seq_len)

    # 1. Oversized K/V gather capacity (4 * seq_len) must be bit-identical to default capacity (None) under tau=1.0.
    cfg_tau1 = MiniMaxH3SolConfig(tau=1.0)
    out_none = fx.to_host(fx.forward(cfg_tau1, sink_tokens=sink_tokens), deallocate=True)

    sol_cap = MiniMaxH3Attention(
        hidden_size=HIDDEN,
        num_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        qk_norm_eps=QK_NORM_EPS,
        mesh_device=mesh_device,
        ccl_manager=fx.ccl_manager,
        parallel_config=fx.parallel_config,
        is_fsdp=is_fsdp,
        kv_gather_capacity=4 * seq_len,
        sol_config=cfg_tau1,
    )
    sol_cap.load_torch_state_dict(dict(fx.state))
    sol_cap.set_sol_request(padded_length=seq_len, logical_n=seq_len, sink_tokens=sink_tokens)
    out_cap = fx.to_host(
        sol_cap(fx.tt_spatial, logical_n=fx.tt_logical_n, rope_cos=fx.tt_cos, rope_sin=fx.tt_sin),
        deallocate=True,
    )
    logger.info(
        f"kv_gather_capacity=4*{seq_len} vs None (tau=1.0): exact={torch.equal(out_cap, out_none)}, "
        f"PCC {_pcc(out_none, out_cap):.6f}, RMSE/std {_rel_rmse(out_none, out_cap):.6f}"
    )
    assert torch.equal(out_cap, out_none), "kv_gather_capacity changed Sol-Attn output"

    # 2. Gapped ref2va sink_ranges=((0, 128), (512, 640)) with keep_video_reference_dense=False.
    gapped_ranges = ((0, 128), (512, 640))
    dense = fx.to_host(fx.forward(None), deallocate=True)

    keep_cfg = MiniMaxH3SolConfig(tau=KEEP_EVERYTHING_TAU, keep_video_reference_dense=False)
    keep_all = fx.to_host(fx.forward(keep_cfg, sink_tokens=0, sink_ranges=gapped_ranges), deallocate=True)
    assert fx.sol_state.effective_sink_ranges == gapped_ranges
    pcc_keep = _pcc(dense, keep_all)
    rmse_keep = _rel_rmse(dense, keep_all)
    logger.info(f"gapped sinks {gapped_ranges} keep-all vs dense: PCC {pcc_keep:.6f}, RMSE/std {rmse_keep:.6f}")
    assert pcc_keep >= 0.999

    sparse_cfg = MiniMaxH3SolConfig(tau=1.0, keep_video_reference_dense=False, report_density=True)
    sparse = fx.to_host(fx.forward(sparse_cfg, sink_tokens=0, sink_ranges=gapped_ranges), deallocate=True)
    assert fx.sol_state.effective_sink_ranges == gapped_ranges
    kept = fx.sol_state.last_density
    pcc_sparse = _pcc(dense, sparse)
    rmse_sparse = _rel_rmse(dense, sparse)
    logger.info(
        f"gapped sinks {gapped_ranges} tau=1.0 vs dense: kept {kept:.3f}, "
        f"PCC {pcc_sparse:.6f}, RMSE/std {rmse_sparse:.6f}"
    )
    assert kept is not None and 0.0 < kept <= 1.0
    assert pcc_sparse > 0.95
    fx.release()


@GALAXY_RING
def test_sol_attn_low_precision_bf8_lofi(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    seq_len = 2048
    sink_tokens = 256
    fx = _fixture(mesh_device, sp_axis, tp_axis, num_links, is_fsdp, topology, seq_len, seq_len)

    dense = fx.to_host(fx.forward(None), deallocate=True)

    keep_lp = fx.to_host(
        fx.forward(MiniMaxH3SolConfig(tau=KEEP_EVERYTHING_TAU, low_precision=True), sink_tokens=sink_tokens),
        deallocate=True,
    )
    pcc_keep = _pcc(dense, keep_lp)
    rmse_keep = _rel_rmse(dense, keep_lp)
    logger.info(f"bf8/LoFi keep-all vs dense: PCC {pcc_keep:.6f}, RMSE/std {rmse_keep:.6f}")
    assert pcc_keep >= 0.998, f"low-precision keep-all PCC {pcc_keep:.6f} < 0.998"

    sparse_lp = fx.to_host(
        fx.forward(MiniMaxH3SolConfig(tau=1.0, low_precision=True, report_density=True), sink_tokens=sink_tokens),
        deallocate=True,
    )
    kept = fx.sol_state.last_density
    pcc_sparse = _pcc(dense, sparse_lp)
    rmse_sparse = _rel_rmse(dense, sparse_lp)
    logger.info(
        f"bf8/LoFi tau=1.0 vs dense: kept {kept:.3f}, PCC {pcc_sparse:.6f}, RMSE/std {rmse_sparse:.6f}"
    )
    assert kept is not None and 0.0 < kept <= 1.0
    assert pcc_sparse > 0.95
    fx.release()


@GALAXY_RING_TRACED
def test_sol_attn_traced_dynamic_length(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    skip_if_unsupported_num_links(mesh_device, num_links)
    seq_len = 2048
    short_n = 1600
    sink_tokens = 256
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[tp_axis]

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp_factor),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp_factor),
        cfg_parallel=None,
    )
    model = MiniMaxH3Attention(
        hidden_size=HIDDEN,
        num_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        qk_norm_eps=QK_NORM_EPS,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
        sol_config=MiniMaxH3SolConfig(tau=1.0),
    )
    model.load_torch_state_dict(_random_state())
    model.set_sol_request(padded_length=seq_len, logical_n=seq_len, sink_tokens=sink_tokens)

    # Keep all 2048 rows non-zero so masking to short_n=1600 genuinely changes the attention output.
    spatial = _coherent_tokens(seq_len)
    tt_spatial = bf16_tensor_2dshard(spatial, device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 3})
    del spatial
    tt_cos, tt_sin = upload_rope(*_rope_tables(seq_len), mesh_device=mesh_device, sp_axis=sp_axis)
    tt_logical_n = _logical_length_tensor(mesh_device, seq_len, on_device=True)

    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 3
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=concat_dims, mesh_shape=tuple(mesh_device.shape))

    def set_logical_n(n: int) -> None:
        ttnn.copy_host_to_device_tensor(_logical_length_tensor(mesh_device, n, on_device=False), tt_logical_n)

    def to_host(out: ttnn.Tensor, n: int, *, deallocate: bool = False) -> torch.Tensor:
        host = ttnn.to_torch(out, mesh_composer=composer)[:, :, :n, :].float()
        if deallocate:
            ttnn.deallocate(out)
        return host

    # Eager references at both lengths (also warms programs and both ping-pong semaphore/buffer slots).
    set_logical_n(seq_len)
    eager_full = to_host(
        model(tt_spatial, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin), seq_len, deallocate=True
    )
    set_logical_n(short_n)
    eager_short = to_host(
        model(tt_spatial, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin), short_n, deallocate=True
    )
    assert not torch.equal(eager_full[:, :, :short_n, :], eager_short), (
        "short_n must change the attention output so dynamic logical_n replay is non-trivial"
    )

    set_logical_n(seq_len)
    ttnn.synchronize_device(mesh_device)

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    tt_traced_out = model(tt_spatial, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.synchronize_device(mesh_device)

    try:
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        replay_full_1 = to_host(tt_traced_out, seq_len)

        set_logical_n(short_n)
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        replay_short = to_host(tt_traced_out, short_n)

        set_logical_n(seq_len)
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        replay_full_2 = to_host(tt_traced_out, seq_len)
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(tt_traced_out)

    for label, ref, got in (
        (f"replay1(logical_n={seq_len})", eager_full, replay_full_1),
        (f"replay2(logical_n={short_n})", eager_short, replay_short),
        (f"replay3(logical_n={seq_len})", eager_full, replay_full_2),
    ):
        exact = torch.equal(ref, got)
        pcc = _pcc(ref, got)
        rmse = _rel_rmse(ref, got)
        logger.info(f"traced {label} vs eager: exact={exact}, PCC {pcc:.6f}, RMSE/std {rmse:.6f}")
        assert exact or pcc >= 0.9999, f"traced {label} diverged from eager: PCC={pcc:.6f}"
    assert torch.equal(replay_full_1, replay_full_2), "traced replay at logical_n=2048 was not repeatable"


@pytest.mark.timeout(3600)
@GALAXY_RING
@pytest.mark.parametrize("clip", list(CLIPS))
def test_sol_attn_bench(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    clip: str,
    is_fsdp: bool,
    topology: ttnn.Topology,
    reset_seeds,
) -> None:
    rows, sink_tokens = CLIPS[clip]
    seq_len = rows * tuple(mesh_device.shape)[sp_axis]
    logical_n = seq_len - rows // 7
    fx = _fixture(mesh_device, sp_axis, tp_axis, num_links, is_fsdp, topology, seq_len, logical_n)

    def call_ms(config: MiniMaxH3SolConfig | None) -> float:
        ttnn.deallocate(fx.forward(config, sink_tokens))  # compiles on the first call of a program
        ttnn.synchronize_device(mesh_device)
        start = time.perf_counter()
        for _ in range(BENCH_REPEATS):
            ttnn.deallocate(fx.forward(config, sink_tokens))
        ttnn.synchronize_device(mesh_device)
        return (time.perf_counter() - start) / BENCH_REPEATS * 1000

    dense_ms = call_ms(None)
    logger.info(f"[{clip}] rows/device {rows}, logical_n {logical_n}: dense {dense_ms:.1f} ms")
    table = []
    for tau, k_chunk, low_precision in BENCH_SWEEP:
        sweep = dict(
            tau=tau,
            k_chunk=k_chunk,
            dense_prefix_queries=BENCH_DENSE_PREFIX,
            low_precision=low_precision,
        )
        probe = MiniMaxH3SolConfig(**sweep, report_density=True)
        ttnn.deallocate(fx.forward(probe, sink_tokens))  # the density readback runs once, off the timed calls
        density = fx.sol_state.last_density
        fx.release()
        config = MiniMaxH3SolConfig(**sweep)
        sparse_ms = call_ms(config)
        prec = "bf8/LoFi" if low_precision else "bf16/HiFi2"
        row = f"[{clip}] tau {tau:g} k_chunk {k_chunk} {prec}: kept {density:.3f}, sparse {sparse_ms:.1f} ms, "
        row += f"dense {dense_ms:.1f} ms, speedup {dense_ms / sparse_ms:.2f}x"
        logger.info(row)
        table.append(row)
    logger.info("\n" + "\n".join(table))
