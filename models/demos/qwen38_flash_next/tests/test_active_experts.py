# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MoEConfig.active_experts without a device: the expert mask's reference and operand check
(tt/fused/expert_mask.py), which matmuls take the mask, and the switch. The device checks are in
test_galaxy_active_experts.py."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.qwen38_flash_next.tt import matmul_configs as mc
from models.demos.qwen38_flash_next.tt import run_config as rc
from models.demos.qwen38_flash_next.tt.fused import expert_mask
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE, verify_gate_config

GALAXY_GRID = ttnn.CoreCoord(12, 10)


def test_the_mask_marks_the_local_experts_some_token_selected():
    """Chip 3 of 16 local experts holds experts 48 .. 63: ids outside that range and repeated ids change nothing."""
    ids = [[48, 5, 63, 200], [50, 50, 47, 64], [511, 0, 63, 48]]
    flags = expert_mask.mask_reference(ids, base=48, experts=16)
    assert len(flags) == expert_mask.MASK_WIDTH
    assert [e for e, f in enumerate(flags) if f] == [0, 2, 15]
    assert expert_mask.mask_reference([[1, 2, 3]], base=48, experts=16) == [0] * expert_mask.MASK_WIDTH


def _tensor(shape, dtype, layout, sharded=False):
    return SimpleNamespace(shape=shape, dtype=dtype, layout=layout, is_sharded=lambda: sharded)


@pytest.mark.parametrize(
    "metadata, base, experts, ok",
    [
        ((1, 1, 32, 10), (1, 1, 1, 8), 16, True),
        ((1, 1, 128, 10), (1, 1, 1, 8), 16, True),
        ((1, 1, 32, 10), (1, 1, 1, 8), 32, True),
        ((1, 1, 32, 10), (1, 1, 1, 8), 33, False),  # more experts than flags
        ((1, 1, 32, 33), (1, 1, 1, 8), 16, False),  # a token's ids do not fit its scratch slot
        ((1, 1, 32, 10), (1, 1, 1, 4), 16, False),  # not the expert-base row
        ((2, 1, 32, 10), (1, 1, 1, 8), 16, False),
    ],
)
def test_the_mask_program_takes_only_its_operands(metadata, base, experts, ok):
    meta = _tensor(metadata, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
    first = _tensor(base, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    assert expert_mask.supports(meta, first, experts) is ok


def test_the_mask_program_refuses_other_dtypes_and_layouts():
    first = _tensor((1, 1, 1, 8), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    assert not expert_mask.supports(_tensor((1, 1, 32, 10), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), first, 16)
    assert not expert_mask.supports(_tensor((1, 1, 32, 10), ttnn.uint16, ttnn.TILE_LAYOUT), first, 16)
    assert not expert_mask.supports(_tensor((1, 1, 32, 10), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, True), first, 16)


def test_the_kernel_source_exists():
    assert (expert_mask.fp.REPO_ROOT / expert_mask.KERNEL).is_file()


class _Calls:
    """ttnn.matmul / ttnn.matmul_active_groups stand-ins that record which one ran."""

    def __init__(self, monkeypatch):
        self.ran = []
        monkeypatch.setattr(ttnn, "matmul", lambda *a, **kw: self.ran.append(("matmul", kw)), raising=False)
        monkeypatch.setattr(
            ttnn, "matmul_active_groups", lambda *a, **kw: self.ran.append(("active", kw)), raising=False
        )


def _moe():
    moe = Qwen38MoE.__new__(Qwen38MoE)
    moe.expert_compute = "compute"
    return moe


def test_a_matmul_takes_the_mask_only_on_a_1d_in0_multicast_program(monkeypatch):
    """The tuned decode programs are 1D in0-multicast: with a mask they run as matmul_active_groups on the caller's
    group size. Without a mask, on the default program or on another program the matmul is the dense one."""
    calls = _Calls(monkeypatch)
    moe = _moe()
    gate = mc.DECODE_MATMULS["routed_gate_bfp4"]
    one_d = mc.mcast_1d_config(gate, *mc.DECODE_CONFIGS["routed_gate_bfp4"])
    two_d = mc.mcast_2d_config(mc.DECODE_MATMULS["routed_down_bfp4"], (10, 1), 20)

    moe._expert_matmul("x", "w", one_d, "mem", "mask", 20)
    name, kw = calls.ran.pop()
    assert name == "active" and kw["active_group_tiles"] == 20 and kw["program_config"] is one_d
    assert kw["compute_kernel_config"] == "compute" and kw["memory_config"] == "mem"

    for config, mask in ((one_d, None), (None, "mask"), (two_d, "mask")):
        moe._expert_matmul("x", "w", config, "mem", mask, 20)
        name, kw = calls.ran.pop()
        assert name == "matmul" and kw["program_config"] is config


def test_the_switch_is_on_by_default_and_reaches_the_moe_config():
    assert rc.RunConfig.from_env({}).moe_active_experts is True
    assert rc.RunConfig.from_env({rc.MOE_ACTIVE_EXPERTS_ENV: "0"}).moe_active_experts is False
    args = SimpleNamespace(
        dim=2560,
        moe_num_experts=512,
        moe_top_k=10,
        moe_intermediate_size=640,
        moe_shared_intermediate_size=640,
        moe_norm_topk_prob=True,
    )
    assert MoEConfig.from_args(args).active_experts is False
    args.moe_active_experts = True
    assert MoEConfig.from_args(args).active_experts is True


def test_no_mask_outside_decode_and_verify_steps_or_with_the_switch_off():
    """A prefill's rows (more than a verify step's four tile rows, or not whole tile rows) and the switch off keep the
    dense path: no mask program is launched."""
    moe = _moe()
    moe.experts_per_device = 16
    moe._expert_base = None
    moe.cfg = SimpleNamespace(active_experts=True)
    for m in (48, 160, 1024):
        assert moe._active_expert_mask(m, metadata=None) is None
    moe.cfg = SimpleNamespace(active_experts=False)
    for m in (32, 64, 128):
        assert moe._active_expert_mask(m, metadata=None) is None


@pytest.mark.parametrize("m", [64, 96, 128])
def test_verify_rows_take_the_tuned_gate_program_over_all_their_rows(m):
    """A verify step's gate / up matmuls get the tuned bfp4 1D program widened to their tile rows, so they can take
    the mask; other weights, a decode step's row and a prefill's rows get none (their own program stays)."""
    gate = mc.DECODE_MATMULS["routed_gate_bfp4"]
    config = verify_gate_config(m, gate.k, gate.n, ttnn.bfloat4_b, GALAXY_GRID)
    tuned = mc.mcast_1d_config(gate, *mc.DECODE_CONFIGS["routed_gate_bfp4"])
    assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig) and config.mcast_in0
    assert config.per_core_M == m // 32 and config.per_core_N == tuned.per_core_N
    assert config.compute_with_storage_grid_size == tuned.compute_with_storage_grid_size
    assert config.in0_block_w == tuned.in0_block_w
    assert verify_gate_config(m, gate.k, gate.n, ttnn.bfloat8_b, GALAXY_GRID) is None
    assert verify_gate_config(m, gate.k, gate.n, ttnn.bfloat4_b, ttnn.CoreCoord(8, 8)) is None
    for other in (32, 48, 160):
        assert verify_gate_config(other, gate.k, gate.n, ttnn.bfloat4_b, GALAXY_GRID) is None
