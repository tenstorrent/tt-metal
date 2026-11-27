# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of the matmul fidelities and all-gather matmul pins an H3 block and its attention pick.
Each is built with its sub-layers replaced by recorders, so only the module's own choices run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as am
from models.tt_dit.models.transformers.minimax_h3 import transformer_block_minimax_h3 as tb
from models.tt_dit.models.transformers.minimax_h3.agmm_config import AgmmMode
from models.tt_dit.models.transformers.minimax_h3.mmrs_config import pinned_mmrs_config

SDPA_FLAG = "MINIMAX_H3_SDPA_MM_FIDELITY"
FF_UP_FLAG = "MINIMAX_H3_FF_UP_MM_FIDELITY"
QKV_FLAG = "MINIMAX_H3_QKV_MM_FIDELITY"
TO_OUT_FLAG = "MINIMAX_H3_TO_OUT_MM_FIDELITY"
FF_DOWN_FLAG = "MINIMAX_H3_FF_DOWN_MM_FIDELITY"
TO_OUT_RP_FLAG = "MINIMAX_H3_TO_OUT_ROW_PARALLEL"
EDGE_FLAG = "MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS"
AGMM_MODE_FLAG = "MINIMAX_H3_AGMM_MODE"

LOFI, HIFI2 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2
TINY = dict(hidden_size=8, num_heads=4, head_dim=2)
# The DiT's sizes, whose TP=4 layers are the pinned ones, and Blackhole's compute grid.
DIT = dict(hidden_size=5376, num_heads=56, head_dim=128)
DIT_FFN_DIM = 14336
BLACKHOLE = (12, 10)


def _stub(monkeypatch, module, *names, grid=(11, 10)):
    for name in names:
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        ttnn, "init_device_compute_kernel_config", lambda arch, **kwargs: ttnn.WormholeComputeKernelConfig(**kwargs)
    )
    axis = SimpleNamespace(mesh_axis=1, factor=4)
    return dict(
        mesh_device=SimpleNamespace(arch=lambda: None, compute_with_storage_grid_size=lambda: ttnn.CoreCoord(*grid)),
        ccl_manager=SimpleNamespace(topology=ttnn.Topology.Ring, num_links=2),
        parallel_config=SimpleNamespace(tensor_parallel=axis, sequence_parallel=axis),
    )


def _block(monkeypatch, *, adaln_curve: bool = False, grid=(11, 10), sizes=TINY, ffn_dim: int = 16, **kwargs):
    """A block for a pruned (`adaln_curve`) or a full checkpoint, and the kwargs it gave its attention and its
    feed-forward."""
    attn, ff = {}, {}
    mesh = _stub(monkeypatch, tb, "DistributedRMSNorm", "ColParallelLinear", grid=grid)
    monkeypatch.setattr(tb, "MiniMaxH3Attention", lambda **kwargs: attn.update(kwargs))
    monkeypatch.setattr(tb, "ParallelFeedForward", lambda *args, **kwargs: ff.update(kwargs))
    block = tb.MiniMaxH3TransformerBlock(
        **sizes, ffn_dim=ffn_dim, time_embed_dim=8, adaln_curve=adaln_curve, **mesh, **kwargs
    )
    return block, attn, ff


def _attention(monkeypatch, *, grid=(11, 10), sizes=TINY, **kwargs):
    mesh = _stub(monkeypatch, am, "ColParallelLinear", "DistributedRMSNorm", "bf16_tensor", grid=grid)
    monkeypatch.setattr(am, "is_blackhole", lambda: False)
    return am.MiniMaxH3Attention(**sizes, **mesh, **kwargs)


@pytest.mark.parametrize(("adaln_curve", "expected"), [(True, LOFI), (False, None)])
def test_ring_sdpa_default(monkeypatch, adaln_curve, expected):
    """Pruned (10Eros) checkpoints default the ring SDPA matmuls to LoFi; the others leave the op's HiFi2."""
    assert _block(monkeypatch, adaln_curve=adaln_curve)[1]["sdpa_matmul_fidelity"] == expected


def test_ring_sdpa_flag_beats_default(monkeypatch):
    """hifi2 in the flag is the way back from the block's LoFi default."""
    monkeypatch.delenv(SDPA_FLAG, raising=False)
    assert _attention(monkeypatch, sdpa_matmul_fidelity=LOFI).sdpa_matmul_fidelity == LOFI
    monkeypatch.setenv(SDPA_FLAG, "hifi2")
    assert _attention(monkeypatch, sdpa_matmul_fidelity=LOFI).sdpa_matmul_fidelity == HIFI2


@pytest.mark.parametrize(
    ("adaln_curve", "flag", "expected"),
    [
        (True, None, AgmmMode.BALANCED),
        (False, None, AgmmMode.ACCURATE),
        (True, "accurate", AgmmMode.ACCURATE),
        (False, "balanced", AgmmMode.BALANCED),
    ],
)
def test_block_agmm_mode_on_blackhole(monkeypatch, adaln_curve, flag, expected):
    """On Blackhole a pruned (10Eros) checkpoint defaults to the BALANCED pins, which the bucketed path runs too:
    ff1 without fp32 Dst accumulation, and the same mode handed to the attention. MINIMAX_H3_AGMM_MODE beats the
    default; ACCURATE leaves the bucketed path on its table."""
    monkeypatch.delenv(AGMM_MODE_FLAG, raising=False)
    if flag:
        monkeypatch.setenv(AGMM_MODE_FLAG, flag)
    block, attn, ff = _block(monkeypatch, adaln_curve=adaln_curve, grid=BLACKHOLE, sizes=DIT, ffn_dim=DIT_FFN_DIM)
    balanced = expected == AgmmMode.BALANCED
    assert attn["agmm_mode"] == expected
    assert (block._ff1_pins is not None) == balanced
    assert ff["ff1_compute_kernel_config"].fp32_dest_acc_en != balanced
    assert ff["ff2_compute_kernel_config"].fp32_dest_acc_en


def test_bucketed_attention_pins(monkeypatch):
    """On the bucketed path the DiT attention runs the mode's to_qkv pin and keeps to_out on the table; the token
    refiner's attention (replicated sequence, no mode from its caller) keeps the table for both."""
    dit = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, agmm_mode=AgmmMode.BALANCED)
    assert not dit._qkv_pins["long"].compute_kernel_config.fp32_dest_acc_en
    assert dit._out_pins is None
    accurate = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, agmm_mode=AgmmMode.ACCURATE)
    assert accurate._qkv_pins is None and accurate._out_pins is None
    monkeypatch.setenv(AGMM_MODE_FLAG, "balanced")
    refiner = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, is_sequence_parallel=False)
    assert refiner._qkv_pins is None and refiner._out_pins is None


@pytest.mark.parametrize("mode", [AgmmMode.ACCURATE, AgmmMode.BALANCED])
@pytest.mark.parametrize(("value", "expected"), [(None, HIFI2), ("lofi", LOFI)])
def test_ff_up_and_qkv_flags(monkeypatch, value, expected, mode):
    """Each flag moves only its own matmul's fidelity, on the table (ACCURATE) and on a pin (BALANCED); unset
    keeps HiFi2."""
    for flag in (FF_UP_FLAG, QKV_FLAG):
        monkeypatch.delenv(flag, raising=False) if value is None else monkeypatch.setenv(flag, value)
    monkeypatch.setenv(AGMM_MODE_FLAG, mode.value)
    block, _, ff = _block(monkeypatch, grid=BLACKHOLE, sizes=DIT, ffn_dim=DIT_FFN_DIM)
    assert ff["ff1_compute_kernel_config"].math_fidelity == expected
    assert ff["ff2_compute_kernel_config"].math_fidelity == block.mm_compute_kernel_config.math_fidelity == HIFI2
    attention = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT)
    kwargs = attention._agmm_kwargs(
        attention._qkv_pins,
        5376,
        5376,
        SimpleNamespace(padded_shape=[1, 1, 9600, 5376]),
        attention.qkv_compute_kernel_config,
    )
    assert kwargs["compute_kernel_config"].math_fidelity == expected
    assert attention.mm_compute_kernel_config.math_fidelity == HIFI2


@pytest.mark.parametrize("flag", [TO_OUT_FLAG, FF_DOWN_FLAG])
@pytest.mark.parametrize("keep_hifi2", [False, True])
def test_to_out_and_ff_down_flags(monkeypatch, flag, keep_hifi2):
    """Each flag moves only its own matmul's fidelity, and not in a block that keeps HiFi2; unset keeps HiFi2."""
    for name in (FF_UP_FLAG, QKV_FLAG, TO_OUT_FLAG, FF_DOWN_FLAG):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(flag, "lofi")
    lowered = HIFI2 if keep_hifi2 else LOFI
    block, _, ff = _block(monkeypatch, grid=BLACKHOLE, sizes=DIT, ffn_dim=DIT_FFN_DIM, keep_hifi2=keep_hifi2)
    assert ff["ff2_compute_kernel_config"].math_fidelity == (lowered if flag == FF_DOWN_FLAG else HIFI2)
    assert ff["ff1_compute_kernel_config"].math_fidelity == block.mm_compute_kernel_config.math_fidelity == HIFI2
    attention = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, keep_hifi2=keep_hifi2)
    kwargs = attention._agmm_kwargs(
        attention._out_pins,
        7168,
        1344,
        SimpleNamespace(padded_shape=[1, 1, 9216, 1792]),
        attention.out_compute_kernel_config,
    )
    assert kwargs["compute_kernel_config"].math_fidelity == (lowered if flag == TO_OUT_FLAG else HIFI2)
    pinned = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, keep_hifi2=keep_hifi2, dynamic_length=True)
    assert pinned._out_pins["long"].compute_kernel_config.math_fidelity == (lowered if flag == TO_OUT_FLAG else HIFI2)
    assert (
        attention.qkv_compute_kernel_config.math_fidelity == attention.mm_compute_kernel_config.math_fidelity == HIFI2
    )


@pytest.mark.parametrize(
    ("value", "grid", "kwargs", "row_parallel"),
    [
        ("1", BLACKHOLE, {}, True),
        (None, BLACKHOLE, {}, False),
        ("0", BLACKHOLE, {}, False),
        ("1", (11, 10), {}, False),
        ("1", BLACKHOLE, {"is_sequence_parallel": False}, False),
    ],
)
def test_to_out_row_parallel_flag(monkeypatch, value, grid, kwargs, row_parallel):
    """MINIMAX_H3_TO_OUT_ROW_PARALLEL=1 builds the DiT blocks' to_out row-parallel on ff2's pinned blocking and gives
    its weights their own cache; unset, off the Blackhole grid or in the token refiner (not sequence-parallel, no
    gated residual) to_out stays the gathered matmul."""
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    monkeypatch.delenv(TO_OUT_RP_FLAG, raising=False)
    if value is not None:
        monkeypatch.setenv(TO_OUT_RP_FLAG, value)
    monkeypatch.setattr(am, "RowParallelLinear", lambda *args, **kwargs: args)
    attention = _attention(monkeypatch, grid=grid, sizes=DIT, **kwargs)
    assert attention.to_out == ((7168, 5376) if row_parallel else None)
    ff2_pin = pinned_mmrs_config(3584, 5376, ttnn.CoreCoord(*BLACKHOLE))
    assert attention._out_mmrs_pin is (ff2_pin if row_parallel else None)
    cache = MiniMaxH3Pipeline._dit_weight_mode(SimpleNamespace(dit_fsdp=False))
    assert cache == ("resident_adaln_to_out_rp" if value == "1" else "resident_adaln")


def test_hifi2_edge_blocks(monkeypatch, expect_error):
    """MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS names the blocks at each end of the stack that keep HiFi2, and such a block
    and its attention ignore the LoFi flags."""
    monkeypatch.delenv(EDGE_FLAG, raising=False)
    assert tb.hifi2_edge_blocks(50) == set()
    monkeypatch.setenv(EDGE_FLAG, "2,3")
    assert tb.hifi2_edge_blocks(50) == {0, 1, 47, 48, 49}
    monkeypatch.setenv(EDGE_FLAG, "2")
    with expect_error(ValueError, EDGE_FLAG):
        tb.hifi2_edge_blocks(50)
    for flag in (FF_UP_FLAG, QKV_FLAG):
        monkeypatch.setenv(flag, "lofi")
    for keep_hifi2, expected in ((True, HIFI2), (False, LOFI)):
        _, attn, ff = _block(monkeypatch, keep_hifi2=keep_hifi2)
        assert attn["keep_hifi2"] == keep_hifi2
        assert ff["ff1_compute_kernel_config"].math_fidelity == expected
        attention = _attention(monkeypatch, keep_hifi2=keep_hifi2)
        assert attention.qkv_compute_kernel_config.math_fidelity == expected
