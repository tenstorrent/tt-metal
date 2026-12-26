# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the Flash flat plan's eight-way K split independently of physical core placement."""

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.moe_block.test_flat_gather import emulate_gather
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import (
    _pages,
    flat_face_map,
    flat_weights_module,
    gather_batches,
)
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import (
    _expected_placement,
    check_routed_traffic,
    expert_counts,
    owner_loads,
    packed_route_rows,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.packing_fixture import flash_plan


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


def test_split_is_part_of_layout_key():
    fw = flat_weights_module()
    legacy = fw.flat_layout()
    original = fw.flat_layout(relu2_softcap=True)
    split = fw.flat_layout(original, split_down_k=True)
    assert len({tuple(lay.key()) for lay in (legacy, original, split)}) == 3
    assert fw.flat_layout(split, arena_bytes=1300000).split_down_k
    assert not original.split_down_k
    paired = fw.flat_layout(split, pin_two_experts=True)
    assert paired.key() != split.key() and paired.split_down_k
    assert not split.pin_two_experts and fw.flat_layout(paired).pin_two_experts
    assert "pin_two_experts" not in fw.FLAT_PACKING_FIELDS


def test_routed_read_traffic():
    layout = dict(
        flash_plan(32),
        pin_chunk_sub_blocks=1,
        down_weights_per_load=True,
        down_weight_ring_experts=2,
        gate_up_weight_ring_blocks=12,
        gate_up_cores=list(range(56)),
        # Stagger the starting bank as the device planner does. Each worker
        # reads 14 blocks per expert, so a fixed start would favor six banks.
        down_bank_patterns=[[(d + k) % 8 for k in range(8)] for d in range(48)],
        down_ksplit=8,
    )
    assert check_routed_traffic(layout) == 32 * 2 * 1536 * 7168 * 576 // 1024


def test_nongated_layout(expect_error):
    fw = flat_weights_module()
    plan = flash_plan(1)
    n = 48 * 224
    w1 = torch.arange(1, n + 1).view(48, 224).repeat_interleave(32, 0).repeat_interleave(32, 1)
    w2 = torch.arange(n + 1, 2 * n + 1).view(224, 48).repeat_interleave(32, 0).repeat_interleave(32, 1)
    up, down = fw.flat_weight_regions([(w1, w2)], plan)
    for group, start in ((up, 1), (down, n + 1)):
        tags = torch.cat([r[:, 0, 0] for r in group])
        assert torch.equal(torch.sort(tags[tags != 0]).values, torch.arange(start, start + n))
    for worker in range(48):
        s, t = divmod(worker, 6)
        want = w2[32 * 28 * s : 32 * 28 * (s + 1) : 32, 32 * 8 * t : 32 * 8 * (t + 1) : 32].reshape(14, 16)
        for bank in range(8):
            got = down[worker * 8 + bank][:, 0, 0]
            assert torch.equal(got[got != 0], want[bank::8].flatten())
    for change in ({"nongated": False}, {"down_k_first": plan["down_k_first"][6:] + [0] * 6}, {"down_k_tiles": 14}):
        other = {**plan, **change}
        assert not fw.same_packing(plan, other)
        assert TtMoEBlockFfn._routed_key(plan) != TtMoEBlockFfn._routed_key(other)
    with expect_error(ValueError, "Expert matrix count"):
        fw.flat_weight_regions([(w1, w1, w2)], plan)


@pytest.mark.parametrize("nongated,units", [(False, 0), (False, 2), (True, 0)])
def test_batch_sources(nongated, units):
    # Two down workers per matrix, one bank each. No K split on the legacy plan.
    layout = dict(
        nongated=nongated,
        units_per_core=units,
        gate_up_pairs_per_core=0 if units else 1,
        column_groups_per_weight_slot=1,
        gate_up_weight_slots=2,
        gate_up_k_blocks=1,
        down_core_count=2,
        down_columns_per_core=[4, 4],
        down_first_columns=[0, 4],
        dram_banks=2,
        down_weight_region_tiles=17,
        down_weight_regions_per_bank=2,
        down_bank_patterns=[[0, 0], [1, 1]],
        down_weight_region_bases=[0, 0],
    )
    stride = 2 if nongated else 3
    faces = flat_face_map(256, 64, 4, layout)
    # Check every value, including the order inside each face and the bank padding.
    values = torch.arange(1, 4 * stride * 256 * 64 + 1, dtype=torch.float32).view(4, stride, -1)
    weights = [tuple(v.view(256, 64) for v in row[:-1]) + (row[-1].view(64, 256),) for row in values]
    srcs = [w for expert in weights for w in expert]
    regions = flat_weights_module().flat_weight_regions(weights, layout)
    for name, regs in zip(("w_gu", "w_d"), regions, strict=True):
        assert torch.equal(emulate_gather(srcs, faces[name]), _pages(regs, layout["dram_banks"]))
    if nongated:
        ids = faces["w_gu"][:, 0].view(4, 8, 2).permute(2, 0, 1) // 64
        assert ids[:, :, 0].tolist() == [[0, 2, 4, 6]] * 2
        assert ids.eq(ids[:, :, :1]).all()
        assert set((faces["w_d"][faces["w_d"] >= 0] // 64).tolist()) == {1, 3, 5, 7}
    for first, end, sub in gather_batches(faces, 16, 4, 3, nongated=nongated):
        for name, (rows, local) in sub.items():
            full = faces[name][rows.long()]
            valid = full >= 0
            base = first * stride
            stop = end * stride
            assert torch.equal(local[valid] + base * 64, full[valid])
            assert (local[valid] >= 0).all() and (local[valid] < (stop - base) * 64).all()


def test_bias_selects_experts_without_changing_combine_weights():
    from types import SimpleNamespace

    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference, clamped_relu2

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

    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as ffn
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE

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

    first, second, other = (FlashMoE(mesh, i, weights) for i in range(3))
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

    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE

    mesh = SimpleNamespace(shape=(4, 4))
    original = torch.arange(512)
    w = _router_fixture()
    op = FlashMoE(mesh, 5, w)
    # Checkpoint groups run down SP before moving to the next TP column.
    checkpoint = original.view(4, 4, 32).transpose(0, 1).flatten()
    assert op.options.align_head_to_chunks
    assert not type(op.options)().align_head_to_chunks
    assert op.dims.router.remap_experts
    assert torch.equal(op.checkpoint_ids.sort().values, original)
    assert not torch.equal(op.checkpoint_ids, checkpoint)
    slots = op.host_sd["router_to_expert"]
    assert torch.equal(op.checkpoint_ids[slots], checkpoint)
    gate = op.host_sd["gate_weights"]
    assert torch.equal(gate["weight"], w["gate.weight"][checkpoint])
    assert torch.equal(gate["e_score_correction_bias"], w["router_biases"][checkpoint])
    for expert, expected in zip(op.host_sd["routed_expert_weights"], op.checkpoint_ids.tolist(), strict=True):
        assert expert.source is op.source and expert.expert == expected


def test_placement_separates_correlated_experts_and_handles_ties(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import expert_placement

    gate = torch.eye(32, dtype=torch.bfloat16).repeat_interleave(16, dim=0)
    order = expert_placement(gate, 16)
    assert torch.equal(order, expert_placement(gate, 16))
    assert torch.equal(order.sort().values, torch.arange(512))
    # Each group of 16 identical gate rows is split across all 16 owners.
    assert torch.equal(order.view(16, 32) // 16, torch.arange(32).expand(16, 32))
    with expect_error(ValueError, "per chip"):
        expert_placement(gate, 15)
    with expect_error(ValueError, "Nonfinite"):
        expert_placement(gate.fill_(torch.nan), 16)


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
