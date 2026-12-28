# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""This module tests non-causal SDPA with runtime_seq_len, where one program
serves every Q and K length.

Each case runs a sequence of (Sq, Sk) pairs against the same configuration in
one process and compares every output with torch. A new length adds a program
only where it changes whether a core may get more than one Q chunk, which sizes
the Q buffer. The lengths cover whole and partial tiles and chunks, Sq != Sk,
fewer Q chunks than cores and more, a GQA case whose K/V chains span several
Q heads, and windowed attention whose window count changes with the length.
"""

import os
import secrets
from pathlib import Path

import pytest
import torch

import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc
from tests.ttnn.unit_tests.operations.sdpa.windowed_sdpa_test_utils import to_cu_tensor, windowed_mask

PCC_MIN = 0.999


def _sdpa_kernel_builds() -> set[Path]:
    """The kernel binaries of the SDPA reader, writer and compute in the JIT
    cache, over all build keys.

    The JIT build writes each new binary to <cache>/<build key>/kernels/<kernel
    name>/<hash>/, so every compile of these kernels adds one directory.
    """
    if "TT_METAL_CACHE" in os.environ:
        root = Path(os.environ["TT_METAL_CACHE"]) / "tt-metal-cache"
    elif Path(os.environ.get("HOME", "")).is_dir():
        root = Path(os.environ["HOME"]) / ".cache" / "tt-metal-cache"
    else:
        root = Path("/tmp/tt-metal-cache")
    return {
        p for name in ("sdpa", "reader_interleaved", "writer_interleaved") for p in root.glob(f"*/kernels/{name}/*")
    }


def _run(
    device,
    *,
    b: int,
    nh: int,
    nkv: int,
    d: int,
    lengths: list[tuple[int, int]],
    q_chunk: int,
    k_chunk: int,
    window: int | None = None,
) -> None:
    """With `window`, tokens attend only within windows of `window` tokens. The
    last window is shorter if the length is not a multiple of `window`.
    Windowed runs need Sq == Sk."""
    torch.manual_seed(1234)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )

    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y

    def inputs(sq: int, sk: int) -> tuple[torch.Tensor, ...]:
        return torch.randn(b, nh, sq, d), torch.randn(b, nkv, sk, d), torch.randn(b, nkv, sk, d)

    def windows(sq: int) -> list[int] | None:
        return None if window is None else [*range(0, sq, window), sq]

    def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> ttnn.Tensor:
        tt_q, tt_k, tt_v = (
            ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (q, k, v)
        )
        cu = windows(q.shape[2])
        return ttnn.transformer.scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            is_causal=False,
            scale=scale,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            cu_window_seqlens=None if cu is None else to_cu_tensor(cu, device),
            runtime_seq_len=True,
        )

    def q_buffer_factor(sq: int) -> int:
        return 2 if -(-b * nh * -(-sq // q_chunk) // num_cores) > 1 else 1

    # The scale is a compile-time argument of the compute kernel. A random scale
    # therefore gives a compute binary that no earlier run has built, so the first
    # length must compile it and no later length may add another one. The scale is
    # drawn with the secrets module, not the random module, because the test suite
    # seeds the random module. A seeded random module would give the same scale in
    # every run, and the check would then pass without testing anything.
    scale = d**-0.5 * (1 + secrets.randbits(20) / 2**24)
    before = _sdpa_kernel_builds()
    sdpa(*inputs(*lengths[0]), scale)
    new = {p for p in _sdpa_kernel_builds() - before if p.parent.name == "sdpa"}
    if not new:
        pytest.skip(f"an earlier run already built the compute kernel for scale {scale}")
    build_dir = next(iter(new)).parents[2]

    def builds_here() -> set[Path]:
        return {p for p in _sdpa_kernel_builds() if p.parents[2] == build_dir}

    q_buffer_factors = {q_buffer_factor(lengths[0][0])}
    for sq, sk in lengths:
        q, k, v = inputs(sq, sk)
        entries = device.num_program_cache_entries()
        builds = builds_here()
        out = sdpa(q, k, v, scale)
        # A new length reuses the program of its Q buffer factor, and the
        # kernels the first length compiled.
        added = device.num_program_cache_entries() - entries
        assert added == (0 if q_buffer_factor(sq) in q_buffer_factors else 1), f"Sq {sq}, Sk {sk}: {added} programs"
        q_buffer_factors.add(q_buffer_factor(sq))
        added_builds = builds_here() - builds
        if added:
            added_builds = {p for p in added_builds if p.parent.name == "sdpa"}
        assert not added_builds, f"Sq {sq}, Sk {sk} compiled new SDPA kernels: {added_builds}"

        got = ttnn.to_torch(out)[:, :, :sq, :]
        rep = nh // nkv
        cu = windows(sq)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k.repeat_interleave(rep, dim=1),
            v.repeat_interleave(rep, dim=1),
            attn_mask=None if cu is None else windowed_mask(sq, cu),
            is_causal=False,
            scale=scale,
        )
        passing, pcc = comp_pcc(expected, got, PCC_MIN)
        assert passing, f"Sq {sq}, Sk {sk}: {pcc}"


# These lengths use the shape of the VAE mid-block attention, which has one head
# of 512 channels and attends from local queries to all keys.
@pytest.mark.parametrize(
    "lengths",
    [
        [(4608, 9216), (1024, 2048), (2516, 20128), (100, 1000), (8192, 8192), (33, 4128)],
    ],
    ids=["vae"],
)
def test_sdpa_runtime_seq_len_single_head(device, lengths: list[tuple[int, int]]) -> None:
    _run(device, b=1, nh=1, nkv=1, d=512, lengths=lengths, q_chunk=128, k_chunk=128)


# These lengths give more Q chunks than cores (Q double-buffered), and K/V
# chains over the Q heads of a KV head.
@pytest.mark.parametrize(
    "lengths",
    [
        [(2048, 2048), (16384, 1024), (300, 777), (4096, 4096)],
    ],
    ids=["gqa"],
)
def test_sdpa_runtime_seq_len_gqa(device, lengths: list[tuple[int, int]]) -> None:
    _run(device, b=2, nh=8, nkv=2, d=128, lengths=lengths, q_chunk=128, k_chunk=256)


# The shape of the windowed layers of the Qwen2.5-VL vision tower, with the head
# dim padded to 96. Each window holds 64 patches, so the window count changes
# with the length.
@pytest.mark.parametrize(
    "lengths",
    [
        [(4096, 4096), (6144, 6144), (2016, 2016), (5000, 5000)],
    ],
    ids=["vision"],
)
def test_sdpa_runtime_seq_len_windowed(device, lengths: list[tuple[int, int]]) -> None:
    _run(device, b=1, nh=4, nkv=4, d=96, lengths=lengths, q_chunk=64, k_chunk=960, window=64)


def test_sdpa_runtime_seq_len_rejects_causal(device, expect_error) -> None:
    t = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "runtime_seq_len"):
        ttnn.transformer.scaled_dot_product_attention(t, t, t, is_causal=True, runtime_seq_len=True)


# A sharded output's accessor takes its shape at compile time.
def test_sdpa_runtime_seq_len_rejects_sharded_output(device, expect_error) -> None:
    t = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    memory_config = ttnn.create_sharded_memory_config(
        [64, 64],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    with expect_error(RuntimeError, "sharded output"):
        ttnn.transformer.scaled_dot_product_attention(
            t, t, t, is_causal=False, memory_config=memory_config, runtime_seq_len=True
        )


# fp32_dest_acc_en=False selects the streaming compute path, which bakes the K
# length into its kernel.
def test_sdpa_runtime_seq_len_rejects_streaming(device, expect_error) -> None:
    t = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=False)
    with expect_error(RuntimeError, "fp32_dest_acc_en"):
        ttnn.transformer.scaled_dot_product_attention(
            t, t, t, is_causal=False, compute_kernel_config=compute_kernel_config, runtime_seq_len=True
        )


# An unset k_chunk_size is stored as 0. The program hash runs before validate and
# divides by the chunk sizes, so such a config must reach validate's error.
def test_sdpa_runtime_seq_len_rejects_unset_k_chunk(device, expect_error) -> None:
    t = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(), q_chunk_size=32
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=True)
    with expect_error(RuntimeError, "k_chunk_size"):
        ttnn.transformer.scaled_dot_product_attention(
            t,
            t,
            t,
            is_causal=False,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            runtime_seq_len=True,
        )


def test_sdpa_runtime_seq_len_rejects_empty_grid(device, expect_error) -> None:
    t = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(0, 0), q_chunk_size=32, k_chunk_size=32
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=True)
    with expect_error(RuntimeError, "non-empty core grid"):
        ttnn.transformer.scaled_dot_product_attention(
            t,
            t,
            t,
            is_causal=False,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            runtime_seq_len=True,
        )
