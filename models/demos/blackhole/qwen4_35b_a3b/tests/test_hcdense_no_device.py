# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""S0 (no device): the device weight layout of ttnn/hc_stock.py reproduces the tt/gr.py oracle on real checkpoint weights, and the
per-chip dense shapes derived from Qwen4Config are the ones the plan states."""
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import (
    load_hc_weights,
    make_residual,
    oracle_read_write,
    pcc,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import host_chain, prepare_from
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import DENSE_SHAPES, FLAT, PARTIAL_WIDTH


def test_dense_shapes_match_plan():
    assert {k: v for k, v in DENSE_SHAPES.items() if k not in ("moe_in_merged", "gdn_in_pad104")} == {
        "gdn_in": (2048, 3136),
        "gdn_out": (1024, 2048),
        "shared_gate_up": (2048, 256),
        "shared_gate_up_sc": (2048, 288),
        "shared_down": (128, 2048),
        "qsa_qkvgi": (2048, 5248),
        "qsa_out": (2048, 2048),
        "lm_head": (2048, 62080),
        "router": (2048, 256),
    }
    assert DENSE_SHAPES["moe_in_merged"] == (2048, 512)
    assert (FLAT, PARTIAL_WIDTH) == (8192, 288)


def test_host_layout_matches_oracle():
    for layer, block in [(0, "attn"), (20, "mlp"), (39, "mlp")]:
        ws = load_hc_weights(layer, block)
        hw = prepare_from(ws)
        assert hw["down_inject"].shape == (1, 1, 8192, 288) and hw["up"].shape == (1, 1, 288, 8192)
        for seed in range(3):
            R = make_residual(seed + 10 * layer)
            y = torch.randn(32, 2048).bfloat16()
            ref_block, ref_inj, ref_out = oracle_read_write(ws, R, y)
            block, inj = host_chain(hw, R)
            assert pcc(block, ref_block) > 0.99999, (layer, pcc(block, ref_block))
            assert pcc(inj, ref_inj) > 0.99999
            out = R.float() + inj.t().reshape(4, 32, 1) * y.float().reshape(1, 32, 2048)
            assert pcc(out, ref_out) > 0.99999
    mx = load_hc_weights(0, "mixer")
    hw = prepare_from(mx)
    assert hw["down_inject"].shape == (1, 1, 8192, 256) and hw["up"].shape == (1, 1, 256, 8192)
    R = make_residual(7)
    assert pcc(host_chain(hw, R)[0], oracle_read_write(mx, R, None)[0]) > 0.99999


if __name__ == "__main__":
    test_dense_shapes_match_plan()
    test_host_layout_matches_oracle()
    print("S0 OK")
