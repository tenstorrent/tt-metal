# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the MTP draft head's own precision (Task 143): tt/mtp.py fuse_compute_config and
perf/mtp_acceptance.py's drafter rounding schemes. No device."""

from types import SimpleNamespace

import torch

import ttnn
from models.demos.qwen38_flash_next.perf import mtp_acceptance as acc
from models.demos.qwen38_flash_next.tt.moe import COMPUTE_HIFI4
from models.demos.qwen38_flash_next.tt.mtp import fuse_compute_config
from models.demos.qwen38_flash_next.tt.run_config import RunConfig

DIMS = dict(
    dim=2560,
    moe_num_experts=512,
    moe_top_k=10,
    moe_intermediate_size=640,
    moe_shared_intermediate_size=2560,
    moe_norm_topk_prob=True,
)


def _args(**switches):
    args = SimpleNamespace(**DIMS)
    RunConfig(**switches).apply_to_args(args)
    return args


def test_fuse_arithmetic_switch():
    """QWEN38_MTP_FUSE_HIFI4 on (the default, also for args built without the run config): HiFi4 with fp32
    accumulation; off: None, ttnn's default arithmetic."""
    config = fuse_compute_config(_args())
    assert config is COMPUTE_HIFI4
    assert config.math_fidelity == ttnn.MathFidelity.HiFi4 and config.fp32_dest_acc_en
    assert fuse_compute_config(SimpleNamespace()) is COMPUTE_HIFI4
    assert fuse_compute_config(_args(mtp_fuse_hifi4=False)) is None


def test_rounding_schemes_round_the_drafter_weights_they_name():
    """ROUNDINGS: device = attention / shared expert and lm_head at bfp8 (7 bits), routed experts at bfp4 (3 bits);
    bfp8 = all at 7 bits; bfp4_gate_up = gate / up at 3, down at 7. Checked by the round trip each tensor equals."""
    torch.manual_seed(0)
    H, I, E = 64, 32, 3

    def state():
        s = {k: torch.randn(H, H, dtype=torch.bfloat16) for k in acc.BFP8_ON_DEVICE}
        s[acc.EXPERTS[0]] = torch.randn(E, 2 * I, H, dtype=torch.bfloat16)
        s[acc.EXPERTS[1]] = torch.randn(E, H, I, dtype=torch.bfloat16)
        s["mtp.fc_hidden.weight"] = torch.randn(H, H, dtype=torch.bfloat16)
        return s

    original, lm_head = state(), torch.randn(128, H, dtype=torch.bfloat16)

    def expect(t, bits):
        if bits is None:
            return t
        if t.dim() == 3:
            return torch.stack([acc.bfp_round_trip(w, bits) for w in t])
        return acc.bfp_round_trip(t, bits)

    for scheme, (layer, gate_up, down, head) in acc.ROUNDINGS.items():
        s = {k: v.clone() for k, v in original.items()}
        out = acc.emulated_rounding(s, lm_head.clone(), scheme)
        for k in acc.BFP8_ON_DEVICE:
            assert torch.equal(s[k], expect(original[k], layer)), (scheme, k)
        assert torch.equal(s[acc.EXPERTS[0]], expect(original[acc.EXPERTS[0]], gate_up)), scheme
        assert torch.equal(s[acc.EXPERTS[1]], expect(original[acc.EXPERTS[1]], down)), scheme
        assert torch.equal(s["mtp.fc_hidden.weight"], original["mtp.fc_hidden.weight"])  # bf16 on device: untouched
        assert torch.equal(out, expect(lm_head, head)), scheme
    assert acc.ROUNDINGS["device"] == (7, 3, 3, 7)  # QWEN38_MOE_EXPERT_WEIGHTS' default bfp4, the rest bfp8_b


def test_fewer_mantissa_bits_round_further():
    """bfp4 (3 bits) is a coarser round trip than bfp8 (7 bits): its error is larger and its values fewer."""
    torch.manual_seed(1)
    w = torch.randn(256, 512, dtype=torch.bfloat16)
    err4 = (acc.bfp_round_trip(w, 3).float() - w.float()).abs().mean()
    err8 = (acc.bfp_round_trip(w, 7).float() - w.float()).abs().mean()
    assert err8 * 8 < err4


def test_depth_acceptance_counts_follow_the_greedy_accept():
    """Per depth j: reached = draft j offered and drafts 1..j-1 accepted; hit = draft j accepted. Users: offered 3
    accepted 3, offered 3 accepted 1, offered 2 accepted 0, offered 0 (inactive or no room)."""
    from models.demos.qwen38_flash_next.tt.generator import depth_acceptance_counts

    reached, hit = depth_acceptance_counts([3, 3, 2, 0], [3, 1, 0, 0], 3)
    assert reached.tolist() == [3, 2, 1]  # depth 1: three users offered; depth 2: users 0, 1; depth 3: user 0
    assert hit.tolist() == [2, 1, 1]
    reached, hit = depth_acceptance_counts([1, 1], [1, 0], 3)  # a width-1 step under a k = 3 run
    assert reached.tolist() == [2, 0, 0] and hit.tolist() == [1, 0, 0]


def test_the_spec_loop_reports_acceptance_by_depth():
    """generate_speculative's last_spec_stats carries acceptance_by_depth and depth_reached (k entries), and
    bench_spec stores them per k."""
    import inspect

    from models.demos.qwen38_flash_next.perf import bench_spec
    from models.demos.qwen38_flash_next.tt import generator

    source = inspect.getsource(generator.Qwen38FlashNextGenerator.generate_speculative)
    assert '"acceptance_by_depth"' in source and '"depth_reached"' in source
    assert '"acceptance_by_depth": gen.last_spec_stats["acceptance_by_depth"]' in inspect.getsource(bench_spec.run)
