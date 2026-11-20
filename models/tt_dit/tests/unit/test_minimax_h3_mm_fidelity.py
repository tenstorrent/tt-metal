# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of the matmul fidelities an H3 block and its attention pick. Each is built with its
sub-layers replaced by recorders, and every kernel config by the fidelity it was built with, so only the
module's own choices run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import ttnn
from models.tt_dit.layers.feedforward import ParallelFeedForward
from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as am
from models.tt_dit.models.transformers.minimax_h3 import transformer_block_minimax_h3 as tb
from models.tt_dit.utils.tensor import math_fidelity_from_env

SDPA_FLAG = "MINIMAX_H3_SDPA_MM_FIDELITY"
FF_UP_FLAG = "MINIMAX_H3_FF_UP_MM_FIDELITY"
QKV_FLAG = "MINIMAX_H3_QKV_MM_FIDELITY"

LOFI, HIFI2 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2


def _stub(monkeypatch, module, *names):
    for name in names:
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(ttnn, "init_device_compute_kernel_config", lambda *args, math_fidelity, **kwargs: math_fidelity)
    axis = SimpleNamespace(mesh_axis=1, factor=4)
    return dict(
        mesh_device=SimpleNamespace(arch=lambda: None, compute_with_storage_grid_size=lambda: ttnn.CoreCoord(11, 10)),
        ccl_manager=SimpleNamespace(topology=ttnn.Topology.Ring),
        parallel_config=SimpleNamespace(tensor_parallel=axis, sequence_parallel=axis),
    )


def _block(monkeypatch, *, adaln_curve: bool = False):
    """A block for a pruned (`adaln_curve`) or a full checkpoint, and the kwargs it gave its attention."""
    seen = {}
    mesh = _stub(monkeypatch, tb, "DistributedRMSNorm", "ParallelFeedForward", "ColParallelLinear")
    monkeypatch.setattr(tb, "MiniMaxH3Attention", lambda **kwargs: seen.update(kwargs))
    block = tb.MiniMaxH3TransformerBlock(
        hidden_size=8, num_heads=4, head_dim=2, ffn_dim=16, time_embed_dim=8, adaln_curve=adaln_curve, **mesh
    )
    return block, seen


def _attention(monkeypatch, **kwargs):
    mesh = _stub(monkeypatch, am, "ColParallelLinear", "DistributedRMSNorm", "bf16_tensor")
    monkeypatch.setattr(am, "is_blackhole", lambda: False)
    return am.MiniMaxH3Attention(hidden_size=8, num_heads=4, head_dim=2, **mesh, **kwargs)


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
    assert math_fidelity_from_env(SDPA_FLAG, LOFI) == HIFI2


@pytest.mark.parametrize(("value", "expected"), [(None, HIFI2), ("lofi", LOFI)])
def test_ff_up_and_qkv_flags(monkeypatch, value, expected):
    """Each flag moves only its own matmul's config; unset keeps HiFi2."""
    for flag in (FF_UP_FLAG, QKV_FLAG):
        monkeypatch.delenv(flag, raising=False) if value is None else monkeypatch.setenv(flag, value)
    block, _ = _block(monkeypatch)
    assert (block.ff1_compute_kernel_config, block.mm_compute_kernel_config) == (expected, HIFI2)
    attention = _attention(monkeypatch)
    assert (attention.qkv_compute_kernel_config, attention.mm_compute_kernel_config) == (expected, HIFI2)


def test_feedforward_routes_ff1_config():
    """`ff1_compute_kernel_config` reaches ff1 only; without it both halves share one config."""
    seen = {}
    ff = SimpleNamespace(
        ff1=lambda x, **kwargs: seen.update(ff1=kwargs["compute_kernel_config"]),
        ff2=lambda x, **kwargs: seen.update(ff2=kwargs["compute_kernel_config"]),
    )
    ParallelFeedForward.forward(ff, None, compute_kernel_config="shared", ff1_compute_kernel_config="up")
    assert seen == {"ff1": "up", "ff2": "shared"}
    ParallelFeedForward.forward(ff, None, compute_kernel_config="shared")
    assert seen == {"ff1": "shared", "ff2": "shared"}
