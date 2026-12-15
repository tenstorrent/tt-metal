# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""`MiniMaxH3Attention` built with Sol-Attn against the same weights on the dense ring path.

Random weights on block-coherent tokens, so the dense module is the baseline. `test_sol_attn_vs_dense`: a
keep-everything threshold must reproduce it, a production threshold must stay close, and the sparse path must be
deterministic call to call. `test_sol_attn_bench`: the attention call's wall time, dense against sparse, at the
5 / 10 / 15 s rows per device across thresholds, with the kept fraction of the mask each gives. The kept fraction
depends on the data, so read the timings against it, not against the threshold.

    pytest models/tt_dit/tests/models/minimax_h3/test_sol_attn_minimax_h3.py -k "vs_dense" -s --tb=short
    pytest models/tt_dit/tests/models/minimax_h3/test_sol_attn_minimax_h3.py -k "bench" -s --tb=short
"""

import os
import time
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention, prepare_rope_tables
from ....models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig
from ....models.transformers.minimax_h3.sol_prepass import SolGeometry, SolPrepass
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....utils.tensor import bf16_tensor_2dshard, from_torch
from ....utils.test import skip_if_unsupported_num_links
from .common import GALAXY_RING, REAL_BLOCK_CONFIG, upload_rope

NUM_HEADS = REAL_BLOCK_CONFIG["num_attention_heads"]
HEAD_DIM = REAL_BLOCK_CONFIG["attention_head_dim"]
HIDDEN = REAL_BLOCK_CONFIG["hidden_size"]
QK_NORM_EPS = REAL_BLOCK_CONFIG["qk_norm_eps"]
ROTARY_DIM = 96
KEEP_EVERYTHING_TAU = -1.0e4

# Rows per device on a 4x8 mesh (SP 8) and the prefix (text + audio) token count of a t2va request, per clip length.
CLIPS = {"5s": (4736, 453), "10s": (9184, 849), "15s": (13664, 1245)}
# (tau, k_chunk): keep-everything bounds the sparse op's cost from above, the others sweep the kept fraction.
BENCH_SWEEP = ((KEEP_EVERYTHING_TAU, 256), (0.5, 256), (1.0, 256), (1.0, 384), (1.5, 256), (2.0, 256))
BENCH_REPEATS = int(os.environ.get("H3_SOL_REPEATS", 5))
# "fused" marks the prefix query rows dense inside the sparse op's mask; "off" gives them the ordinary treatment.
BENCH_DENSE_PREFIX = os.environ.get("H3_SOL_BENCH_PREFIX", "off") == "fused"


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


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


def _fixture(mesh_device, sp_axis, tp_axis, num_links, is_fsdp, topology, seq_len, logical_n) -> SimpleNamespace:
    """A dense and a Sol-Attn attention module on the same weights and inputs. `forward(config)` runs the dense one
    for None, else the Sol-Attn one with that config and a fresh pre-pass (the bench sweeps configs on one module, as
    a transformer would be rebuilt per config)."""
    skip_if_unsupported_num_links(mesh_device, num_links)
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[tp_axis]

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp_factor),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp_factor),
        cfg_parallel=None,
    )

    def make_prepass(config: MiniMaxH3SolConfig) -> SolPrepass:
        return config.make_prepass(mesh_device=mesh_device, ccl_manager=ccl_manager, sp_axis=sp_axis)

    state = _random_state()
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
            sol_config=config,
            sol_prepass=None if config is None else make_prepass(config),
        )
        modules[name].load_torch_state_dict(dict(state))

    spatial = _coherent_tokens(seq_len)
    spatial[:, :, logical_n:] = 0
    tt_spatial = bf16_tensor_2dshard(spatial, device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 3})
    del spatial
    tt_cos, tt_sin = upload_rope(*_rope_tables(seq_len), mesh_device=mesh_device, sp_axis=sp_axis)
    tt_logical_n = from_torch(
        torch.tensor([logical_n], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.Layout.ROW_MAJOR,
        mesh_axes=[..., None, None],
    )

    geo = SolGeometry(shards=sp_factor, rows=seq_len // sp_factor, logical_n=logical_n)
    prepasses: dict[MiniMaxH3SolConfig, SolPrepass] = {sol_default: modules["sol"].sol_prepass}

    def forward(config: MiniMaxH3SolConfig | None, sink_tokens: int = 0) -> ttnn.Tensor:
        """The test's stand-in for the transformer: bind the config's pre-pass and prepare it for the request."""
        if config is None:
            model = modules["dense"]
        else:
            model = modules["sol"]
            if config not in prepasses:
                prepasses[config] = make_prepass(config)
            model.sol_config, model.sol_prepass = config, prepasses[config]
            model.sol_prepass.prepare(geo, sink_tokens, HEAD_DIM**-0.5)
        return model(tt_spatial, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin)

    def release(config: MiniMaxH3SolConfig) -> SolPrepass:
        """The config's pre-pass, its device constants freed."""
        prepass = prepasses.pop(config)
        prepass._release_state()
        return prepass

    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 3

    def to_host(out: ttnn.Tensor) -> torch.Tensor:
        composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=concat_dims, mesh_shape=tuple(mesh_device.shape))
        return ttnn.to_torch(out, mesh_composer=composer)[:, :, :logical_n, :].float()

    return SimpleNamespace(forward=forward, to_host=to_host, prepasses=prepasses, release=release)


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
        return fx.to_host(fx.forward(config, sink_tokens))

    dense = run(None)

    keep_all = run(MiniMaxH3SolConfig(tau=KEEP_EVERYTHING_TAU))
    pcc_keep = _pcc(dense, keep_all)
    logger.info(f"keep-everything vs dense: PCC {pcc_keep:.6f}")
    assert pcc_keep > 0.999, "a keep-everything threshold must reproduce the dense ring attention"

    for dense_prefix in (True, False):
        config = MiniMaxH3SolConfig(tau=1.0, dense_prefix_queries=dense_prefix, report_density=True)
        first = run(config)
        kept = fx.prepasses[config].last_density
        pcc = _pcc(dense, first)
        logger.info(f"tau 1.0, dense_prefix={dense_prefix}: kept {kept:.3f}, PCC vs dense {pcc:.6f}")
        assert pcc > 0.95
        assert torch.equal(first, run(config)), "the sparse path is not deterministic call to call"
        fx.release(config)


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
    for tau, k_chunk in BENCH_SWEEP:
        sweep = dict(tau=tau, k_chunk=k_chunk, dense_prefix_queries=BENCH_DENSE_PREFIX)
        probe = MiniMaxH3SolConfig(**sweep, report_density=True)
        ttnn.deallocate(fx.forward(probe, sink_tokens))  # the density readback runs once, off the timed calls
        density = fx.release(probe).last_density
        config = MiniMaxH3SolConfig(**sweep)
        sparse_ms = call_ms(config)
        row = f"[{clip}] tau {tau:g} k_chunk {k_chunk}: kept {density:.3f}, sparse {sparse_ms:.1f} ms, "
        row += f"dense {dense_ms:.1f} ms, speedup {dense_ms / sparse_ms:.2f}x"
        logger.info(row)
        table.append(row)
        fx.release(config)
    logger.info("\n" + "\n".join(table))
