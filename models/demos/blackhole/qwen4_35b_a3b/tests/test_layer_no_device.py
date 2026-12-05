# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B4-LAYER0 CPU-only tests (run: ``env -u TT_VISIBLE_DEVICES python -m pytest --noconftest <this file>``): the host oracles of the
layer assembly are self-consistent on the real layer-0 weights.  Skipped when the checkpoint or the converter output is absent.
"""

import os
from pathlib import Path

import pytest
import torch

ROOT = (
    "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"  # chain-order QSA store (the older stores are legacy order)
)
pytestmark = pytest.mark.skipif(
    not (Path(os.environ.get("QWEN4_LAYER0_WEIGHTS", ROOT)) / "layer00").is_dir(),
    reason="converter output for layer 0 absent",
)


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


@pytest.fixture(scope="module")
def world():
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
    from models.demos.blackhole.qwen4_35b_a3b.convert import store  # noqa: F401  (mock cluster env: host-only ttnn)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import Unit  # noqa: E402

    return Qwen4Checkpoint(SNAPSHOT), Unit(0, Path(os.environ.get("QWEN4_LAYER0_WEIGHTS", ROOT)))


def test_device_view_shards_sum_to_the_original_layer(world):
    from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo

    ck, unit = world
    orc = lo.GdnShardsOracle(ck, unit, 0)
    hc = lo.hc_oracle(ck, 0, "attn")
    for r4 in lo.embedding_inputs(ck, 3, seed=5):
        block, _ = hc.read(lo.flat_residual(r4))
        partials, full = orc.step(block)
        assert _pcc(sum(partials), full) > 0.998  # bfp8 weights vs bf16: the format floor, not an oracle error
    for c in range(4):
        assert _pcc(orc.state_slice(c), orc.full_state_slice(c)) > 0.998


def test_qsa_device_view_shards_sum_to_the_full_oracle(world):
    """Layer 3 (QSA): the 4 chip slices (pair, kv head) rebuilt from the converter files (column order [q|gate|k|v|iq|ik], head-major
    q/gate) sum to the full 32-user, 16-head oracle on the same dequantized weights; the files are the checkpoint up to the bfp8 floor.
    """
    from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import Unit

    ck, unit0 = world
    unit = Unit(3, unit0.dir.parent)
    if not unit.dir.is_dir():
        pytest.skip("converter output for layer 3 absent")
    w_orig = lo.qsa_original_weights(ck, 3)
    w_full = lo.qsa_full_weights_from_files(w_orig, unit)
    for f in ("qg", "k", "v", "out", "index_qk"):
        assert _pcc(getattr(w_full, f).float(), getattr(w_orig, f).float()) > 0.9999
    shard_w = [lo.qsa_shard_weights_from_files(w_orig, unit, c) for c in range(4)]
    hc = lo.hc_oracle(ck, 3, "attn")
    inputs = lo.correlated_inputs(ck, 2, seed=1)
    x0, _ = hc.read(lo.flat_residual(inputs[0]))
    cases = [
        lo.qsa_layer_case(w_full, x0[16 * p : 16 * p + 16].bfloat16(), hist=256, steps=2, seed=1 + p) for p in range(2)
    ]
    orc = lo.QsaShardsOracle(w_full, shard_w, cases, 256, 2)
    for r4 in inputs:
        block, _ = hc.read(lo.flat_residual(r4))
        parts, y, _ = orc.step(block)
        assert _pcc(sum(parts), y) > 0.9999
        for c, p in enumerate(parts):  # zero outside the pair's 16 rows
            q = c // 2
            assert torch.cat([p[: 16 * q], p[16 * q + 16 :]]).abs().sum() == 0
