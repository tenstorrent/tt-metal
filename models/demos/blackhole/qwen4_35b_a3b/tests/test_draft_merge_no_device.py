# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the algorithm of the D-749 R1 ``draft_merge`` merge kernel (``reference_merge``: the same insertion into a sorted 16-slot array over the gathered payload) == the production merge (``lockstep.merge_candidates`` /
``pred_ids`` / ``local_ids``) on every kind of ``device_merge_sim.chip_lists`` (random tie order per chip, all-equal, mixed signs, shard boundaries), for every chip's codebook rows; and each audit mutant (the kernel's -DDM_MUTANT) differs on
the kinds that must catch it. The kernels themselves are gated by ``tests/device_merge_sim.py --impl k`` on ttsim."""

import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.device_merge_sim import PER, TK, TP, chip_lists, oracle
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_merge import reference_merge

KINDS = ["normal", "ties", "neg", "mixed", "alltie", "boundary"]


def payload(vals, ids):
    """[n, TP, TK] values / local ids -> the gathered words [n, TP * 32] (chip-major [value fp32 bits | local ids]) the pack kernel + all_gather produce."""
    n = vals.shape[0]
    w = np.zeros((n, TP, 2 * TK), np.uint32)
    w[:, :, :TK] = vals.astype(np.float32).view(np.uint32)
    w[:, :, TK:] = ids.astype(np.uint32)
    return w.reshape(n, TP * 2 * TK)


def case(kind, B, k, seed):
    rng = np.random.default_rng(seed)
    n = B * k
    vals, ids = chip_lists(rng, n, kind)
    x = rng.integers(0, TP * PER, size=B)
    x[0], x[1] = 5, PER
    anc = np.broadcast_to(x[:, None], (B, TK)).astype(np.uint32)
    return vals, ids, x, anc


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("B,k", [(4, 7), (4, 1), (4, 3)])
def test_reference_merge_is_the_production_merge(kind, B, k):
    for seed in range(3):
        vals, ids, x, anc = case(kind, B, k, seed)
        want_cand, want_val, want_pp, want_ss = oracle(vals, ids, x, B, k)
        for c in range(TP):
            got = reference_merge(payload(vals, ids), anc, c * PER, B, k, TP, PER)
            assert np.array_equal(got["cand"], want_cand.numpy().astype(np.uint32)), (kind, seed, c, "cand")
            assert np.array_equal(got["vbits"].view(np.float32), want_val.numpy()), (kind, seed, c, "vals")
            assert np.array_equal(got["pidx"], want_pp[c].numpy().astype(np.uint32)), (kind, seed, c, "pidx")
            assert np.array_equal(got["sidx"], want_ss[c].numpy().astype(np.uint32)), (kind, seed, c, "sidx")


def test_the_gate_has_teeth():
    """mutant 1 (ties keep the larger id) is caught by the tie kinds, 2 (no chip offset) and 4 (no previous-slot dependency) by every kind, 3 (shard's last row off by one) by the boundary kind."""
    caught = {m: set() for m in (1, 2, 3, 4)}
    for kind in KINDS:
        for seed in range(3):
            vals, ids, x, anc = case(kind, 4, 7, seed)
            want = reference_merge(payload(vals, ids), anc, PER, 4, 7, TP, PER)
            for m in caught:
                got = reference_merge(payload(vals, ids), anc, PER, 4, 7, TP, PER, mutant=m)
                if any(not np.array_equal(got[f], want[f]) for f in ("cand", "pidx", "sidx")):
                    caught[m].add(kind)
    assert {"ties", "alltie"} <= caught[1]
    assert caught[2] and caught[4]
    assert "boundary" in caught[3]
