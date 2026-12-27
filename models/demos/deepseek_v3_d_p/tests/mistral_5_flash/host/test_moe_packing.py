# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check Flash routing, placement and packed load accounting."""

import json

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.measure.gate import median_ceiling
from models.demos.deepseek_v3_d_p.tests.moe_block.checkpoint import (
    FLASH_MOE_US,
    _expected_placement,
    block_accuracy,
    checkpoint_ids,
    checkpoint_limits,
    expert_counts,
    moe_fixture_starts,
    moe_replay_groups,
    owner_loads,
    packed_route_rows,
)
from tt_py_test_utils_common.ci_failure import PerfGateFailure
from tt_py_test_utils_common.moe_block_op_checks import assert_no_perf_failures


@pytest.mark.parametrize("blocks", [1, 2, 4])
def test_packed_route_rows_restore_owner_and_lane_order(blocks):
    words = torch.arange(4 * 2560 * 20).reshape(4, 2560, 20)
    owners = []
    for sp in range(4):
        local = words[:, sp * 640 : (sp + 1) * 640].reshape(-1, 20)
        pieces = local.chunk(4 * blocks)
        owners.extend(torch.cat(pieces[tp::4]) for tp in range(4))
    actual = packed_route_rows(torch.stack(owners).to(torch.uint32), blocks)
    assert torch.equal(actual, words & 0xFFFF)


def test_packed_loads_round_expert_rows_after_merging_lanes(expect_error):
    # One common expert substitution per lane. Charge one physical tile for
    # the four assignments to expert 511, not a tile on each lane.
    ids = torch.arange(10).expand(4, 2560, 10).clone()
    ids[:, 0, 9] = 511
    loads = owner_loads(expert_counts(ids))
    assert loads["active_per_chip"] == [10] + [0] * 14 + [1]
    assert loads["assignments_per_chip"] == [102396] + [0] * 14 + [4]
    assert loads["tiles_per_chip"] == [3200] + [0] * 14 + [1]
    assert loads["tiles"] == 3201 and loads["max_load"] == 102396
    assert sum(owner_loads(expert_counts(lane))["tiles"] for lane in ids) == 3204
    with expect_error(ValueError, "full chunks"):
        expert_counts(ids[:3])
    for bad in (-1, 0, 512):
        ids[3, -1, 9] = bad
        with expect_error(ValueError, "distinct physical experts"):
            expert_counts(ids)


def test_bias_selects_experts_without_changing_combine_weights():
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference, clamped_relu2

    spec = SimpleNamespace(top_k=10, bias_space="logit", routed_scale=3.16)
    logits = torch.linspace(-2, 2, 512)
    bias = torch.zeros(512, dtype=torch.float32)
    # Move the first expert just above the tenth. Substituting sigmoid scores
    # before bias, or folding the bias into the mixture, changes this result.
    bias[0] = logits[-10] - logits[0] + 1e-5
    bias[1] = 1.0
    weights = NemoChonkReference._router(
        spec, {"gate.weight": logits[:, None], "router_biases": bias}, torch.ones((1, 1), dtype=torch.bfloat16)
    )[0]
    ids = torch.tensor([0, *range(503, 512)])
    assert weights.dtype == torch.float32 and torch.equal(weights.nonzero().flatten(), ids)
    probabilities = logits[ids].sigmoid()
    torch.testing.assert_close(weights[ids], probabilities / probabilities.sum() * 3.16)
    values = torch.tensor([-1e4, 0, 16, 1e4])
    torch.testing.assert_close(clamped_relu2(values, 16), torch.tensor([0.0, 0.0, 148.48657, 256.0]))


def _router_fixture():
    from types import SimpleNamespace

    original = torch.arange(512)
    return {
        "gate.weight": original[:, None].bfloat16(),
        "router_biases": original.float() * 0.125,
        "experts": SimpleNamespace(n=512, weight=lambda e, key: (e, key)),
        "shared_experts.w1.weight": None,
        "shared_experts.w2.weight": None,
        "routed_expert_down_proj.weight": None,
        "routed_expert_norm.weight": None,
        "routed_expert_up_proj.weight": None,
    }


def test_program_cache_separates_models_but_shares_layers(monkeypatch):
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import build_moe
    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as ffn

    mesh = SimpleNamespace(shape=(4, 4))
    weights = _router_fixture()
    released = []

    def fake_block(mesh, resources, **options):
        spec = SimpleNamespace(memory_config=SimpleNamespace(shard_spec=SimpleNamespace(shape=(1,))))
        return SimpleNamespace(arena_spec=spec, expert_kw=options, accumulators=16)

    monkeypatch.setattr(ffn, "MoEBlock", fake_block)
    monkeypatch.setattr(
        ffn.moe_block_utils,
        "MoEBlockResources",
        lambda *args: SimpleNamespace(release=lambda: released.append(True)),
    )
    monkeypatch.setattr(ffn.moe_block_utils, "plan_moe_head", lambda *args: SimpleNamespace(ok=False))

    first, other = (build_moe(mesh, i, weights) for i in (0, 2))
    second = build_moe(mesh, 1, {**weights, "gate.weight": weights["gate.weight"].flip(0)})
    assert not torch.equal(checkpoint_ids(first), checkpoint_ids(second))
    assert torch.equal(*(checkpoint_ids(op)[op.host_sd["router_to_expert"]] for op in (first, second)))
    # A different adapter can share mesh and options but need another layout.
    other.model_config = type("OtherConfig", (first.model_config,), {})
    try:
        for width in (1, 4):
            args = (width * 2560, width)
            block = first._block(*args)
            assert second._block(*args) is block
            assert other._block(*args) is not block
            assert block.expert_kw["layout"].split_down_k
    finally:
        ffn.release_blocks(mesh)
    assert len(released) == 4


def test_checkpoint_router_and_flat_sources_share_the_blaze_chip_order():
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import build_moe

    mesh = SimpleNamespace(shape=(4, 4))
    original = torch.arange(512)
    w = _router_fixture()
    op = build_moe(mesh, 5, w)
    # Checkpoint groups run down SP before moving to the next TP column.
    checkpoint = original.view(4, 4, 32).transpose(0, 1).flatten()
    assert op.options.align_head_to_chunks
    assert not type(op.options)().align_head_to_chunks
    assert op.dims.router.remap_experts
    assert torch.equal(checkpoint_ids(op).sort().values, original)
    assert not torch.equal(checkpoint_ids(op), checkpoint)
    slots = op.host_sd["router_to_expert"]
    assert torch.equal(checkpoint_ids(op)[slots], checkpoint)
    gate = op.host_sd["gate_weights"]
    assert torch.equal(gate["weight"], w["gate.weight"][checkpoint])
    assert torch.equal(gate["e_score_correction_bias"], w["router_biases"][checkpoint])
    assert all(e.source.source is w["experts"] for e in op.host_sd["routed_expert_weights"])


@pytest.mark.parametrize("live", [1, 32, 160, 161, 640, 641, 2559, 2560])
def test_moe_live_table_round_trip(live):
    """Decode the placement oracle at each boundary in the trace-to-eager test."""
    tokens = torch.arange(live)
    # Use only half of the chips to include completely empty owners.
    ids = (tokens[:, None] * 5 + torch.arange(10)) % 256
    gates = 0x3C00 + (tokens[:, None] + torch.arange(10)) % 256
    rows = torch.cat([ids, gates], dim=-1)
    entries = []
    for chip in range(16):
        counts, starts, indices, table = _expected_placement(rows, chip)
        assert int(counts.sum()) == int((ids // 32 == chip).sum())
        assert not (starts % 32).any()
        assert len(table) == len(indices) == int(((counts + 31) // 32).sum()) * 32
        live_rows = table[:, 0] != 0
        assert not table[~live_rows].any() and not indices[~live_rows].any()
        score, address = table[live_rows].unbind(1)
        token = (address & 255) * 160 + ((address >> 8) & 0xFFFF)
        expert = chip * 32 + (address >> 24)
        assert torch.equal(token, indices[live_rows])
        entries.append(torch.stack((token, expert, score >> 16), dim=1))
    recovered = torch.cat(entries)
    original = torch.stack((tokens.repeat_interleave(10), ids.flatten(), gates.flatten()), dim=1)

    def ordered(values):
        return values[(values[:, 0] * 512 + values[:, 1]).argsort()]

    assert torch.equal(ordered(recovered), ordered(original))


def test_block_accuracy_distinguishes_packing_from_device_arithmetic():
    original = torch.tensor([1.0, -1.0, 4.0, 3.0], dtype=torch.float32)
    packed = torch.tensor([1.0, -1.0, 3.75, 3.0], dtype=torch.bfloat16)
    actual = torch.tensor([1.0, -1.0, 3.75, 3.0625], dtype=torch.float32)
    scores = block_accuracy(actual, original, packed)
    assert scores["accuracy_precision"] == "fp64"
    for key, reference in [("", original), ("packed_", packed)]:
        reference = reference.double()
        corr = torch.corrcoef(torch.stack((reference, actual.double())))[0, 1]
        assert scores[key + "pcc"] == pytest.approx(float(corr), abs=1e-12)
        assert scores[key + "nrmse"] == pytest.approx(float((actual - reference).norm() / reference.norm()), abs=1e-12)
    assert scores["conversion_nrmse"] == pytest.approx(float(0.25 / original.double().norm()), abs=1e-12)
    design = torch.stack((actual.double(), torch.ones_like(actual.double())), dim=1)
    target = original.double()
    fit = torch.linalg.lstsq(design, target).solution
    best = (design @ fit - target).norm() / target.norm()
    assert scores["best_affine_nrmse"] == pytest.approx(float(best), abs=1e-12)
    assert scores["best_affine_nrmse"] < scores["nrmse"]
    scaled = block_accuracy(1.25 * original, original)
    assert scaled["pcc"] == pytest.approx(1.0)
    assert scaled["nrmse"] == pytest.approx(0.25)
    assert "packed_nrmse" not in scaled


def test_moe_fixture_offsets():
    assert list(moe_fixture_starts(0, 3)) == [0, 2560, 5120]
    assert list(moe_fixture_starts(53760)) == [53760]
    assert list(moe_fixture_starts(1041920, 2)) == [1041920, 1044480]


@pytest.mark.parametrize(
    "start,chunks",
    [(-2560, 1), (False, 1), (2561, 1), (0, 0), (0, -1), (0, True), (1044480, 2), (1047040, 1)],
)
def test_reject_invalid_moe_offsets(start, chunks, expect_error):
    with expect_error(ValueError, "aligned MoE"):
        moe_fixture_starts(start, chunks)


def test_moe_replay_groups_keep_sources_separate(tmp_path, expect_error):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import ORIGINAL_PROFILE

    a, b = tmp_path / "one", tmp_path / "two"
    for i, folder in enumerate((a, b)):
        folder.mkdir()
        data = dict(tokens=[i] * (2560 * (i + 1)), chunk_size=2560, profile=ORIGINAL_PROFILE)
        (folder / "manifest.json").write_text(json.dumps(data))

    def groups(**params):
        other = dict(inputs=str(b / "blocks"), golden=str(b), **params)
        return moe_replay_groups(a / "blocks", moe_fixture_starts(), a, [other])

    first, second = groups(start=2560)
    assert first[0] == a / "blocks" and list(first[1]) == [0] and first[2]["tokens"][0] == 0
    assert second[0] == b / "blocks" and list(second[1]) == [2560] and second[2]["tokens"][0] == 1
    with expect_error(ValueError, "Duplicate MoE offset"):
        groups(start=0, chunks=2)
    with expect_error(ValueError, "outside the recorded prompt"):
        groups(start=2560, chunks=2)
    with expect_error(ValueError, "aligned MoE"):
        groups(start=2561)
    (b / "manifest.json").write_text(json.dumps(dict(data, profile="stored")))
    with expect_error(ValueError, "original full-chunk"):
        groups(start=2560)


@pytest.mark.parametrize("start", [0, 2560, 5120, 53760, 1044480])
def test_checkpoint_budgets(monkeypatch, start, expect_error):
    monkeypatch.setattr("tt_py_test_utils_common.moe_block_op_checks.machine", lambda: "host")

    def gate(samples, **overrides):
        assert_no_perf_failures(checkpoint_limits(29, start, samples, {**FLASH_MOE_US, **overrides}))

    gate([2.65] * 15)
    with expect_error(PerfGateFailure, "trace"):
        gate([2.651] * 8 + [1.0] * 7)
    with expect_error(PerfGateFailure, "(?s)2 perf number.*moe_head.*moe_tail"):
        gate([1.0] * 15, moe_head=500, moe_tail=400)


@pytest.mark.parametrize("count,limit", [(7, 800)] + [(15, x) for x in (1320, 1360, 1300, 1950, 4950, 7200)])
def test_device_and_trace_medians(count, limit, monkeypatch, expect_error):
    monkeypatch.setattr("tt_py_test_utils_common.moe_block_op_checks.machine", lambda: "host")
    label = "device" if count == 7 else "trace"
    samples = [limit] * (count // 2 + 1) + [limit + 200] * (count // 2)
    assert_no_perf_failures([median_ceiling(label, samples, limit, count=count)])
    samples[0] += 1
    with expect_error(PerfGateFailure, label):
        assert_no_perf_failures([median_ceiling(label, samples, limit, count=count)])


@pytest.mark.parametrize("values", [[1] * 14, [1] * 14 + [float("nan")], [0] * 15])
def test_bad_clock_fails_closed(values, expect_error):
    with expect_error(ValueError, "positive finite samples"):
        median_ceiling("trace", values, 1320, count=15)
