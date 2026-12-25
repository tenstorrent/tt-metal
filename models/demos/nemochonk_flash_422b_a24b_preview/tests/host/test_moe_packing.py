# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the Flash flat plan's eight-way K split independently of physical core placement."""

import pytest
import torch

from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import flat_face_map, flat_weights_module, gather_batches
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import (
    _expected_placement,
    check_routed_traffic,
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
    corrected = fw.flat_layout(paired, up_residual_experts=7)
    assert corrected.key() != paired.key() and fw.flat_layout(corrected).up_residual_experts == 7
    assert "up_residual_experts" in fw.FLAT_PACKING_FIELDS
    plan = flash_plan(32)
    larger = dict(plan, up_residual_experts=7)
    assert not fw.same_packing(plan, larger)
    assert TtMoEBlockFfn._routed_key(plan) != TtMoEBlockFfn._routed_key(larger)
    before = fw.flat_weight_shapes(1536, 7168, 32, plan)
    after = fw.flat_weight_shapes(1536, 7168, 32, larger)
    assert after["w_d"] == before["w_d"]
    assert after["w_gu"] == (8, 39 * 48 * 224 // 8)


@pytest.mark.parametrize("count,blocks", [(0, 0), (7, 6), (32, 3)])
def test_routed_read_traffic_includes_extra_k_blocks(count, blocks):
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
        up_residual_experts=count,
        up_residual_k_blocks=blocks,
    )
    assert check_routed_traffic(layout) == (64 * 6 + count * blocks) * 256 * 7168 * 576 // 1024


@pytest.mark.parametrize("blocks", [1, 7, 12, 14])
def test_down_correction_size_and_key(blocks, expect_error):
    fw = flat_weights_module()
    original = fw.flat_layout(relu2_softcap=True, split_down_k=True)
    corrected = fw.flat_layout(original, down_residual_k_blocks=blocks)
    assert corrected.key() != original.key() and fw.flat_layout(corrected).down_residual_k_blocks == blocks
    plan = dict(flash_plan(32), down_ksplit=8)
    # 32 experts per chip, each block is 16 tiles and the blocks are striped across 8 banks.
    tiles = (14 + blocks) * 32 * 16 // 8
    paired = dict(plan, down_residual_k_blocks=blocks, down_weight_region_tiles=tiles)
    assert not fw.same_packing(paired, dict(paired, down_residual_k_blocks=0))
    assert TtMoEBlockFfn._routed_key(paired) != TtMoEBlockFfn._routed_key(dict(paired, down_residual_k_blocks=0))
    assert fw.down_residual_rows(paired) == 8 * 64 * blocks
    shapes = fw.flat_weight_shapes(1536, 7168, 32, paired)
    assert shapes["w_d"] == (8 * 48, tiles)
    assert shapes["w_gu"] == fw.flat_weight_shapes(1536, 7168, 32, plan)["w_gu"]
    for invalid in (dict(down_ksplit=1), dict(down_residual_k_blocks=-1), dict(down_residual_k_blocks=15)):
        with expect_error(ValueError, "correction"):
            fw.down_residual_rows({**paired, **invalid})


@pytest.mark.parametrize("extra", [0, 3, 4])
def test_down_correction_faces_and_batches(extra, expect_error):
    # Two K slices. Each has two primary blocks followed by one compact correction.
    lay = dict(
        nongated=True,
        up_residual_experts=extra,
        gate_up_pairs_per_core=4,
        column_groups_per_weight_slot=4,
        gate_up_weight_slots=2,
        gate_up_k_blocks=1,
        down_core_count=8,
        down_ksplit=2,
        down_k_tiles=16,
        down_k_first=[0] * 4 + [16] * 4,
        down_columns_per_core=[2] * 8,
        down_first_columns=[0, 2, 4, 6] * 2,
        down_residual_k_blocks=1,
        dram_banks=2,
        down_weight_region_tiles=96,
        down_weight_regions_per_bank=8,
        down_bank_patterns=[[0, 1]] * 8,
        down_weight_region_bases=list(range(8)),
    )
    fw = flat_weights_module()
    h, width, experts = 256, 1024, 4
    face = flat_face_map(h, width, experts, lay)
    # Every face resolves to the correct source matrix and its independent source tile offset.
    nt = h * width // 1024
    base = lambda e: 3 * e + min(e, extra)  # noqa: E731
    for start, end, sub in gather_batches(
        face, nt, experts, 2, nongated=True, up_residual_experts=extra, down_residual=True
    ):
        assert not (sub["w_d"][1] < 0).any()
        got = sub["w_d"][1].flatten()
        want = []
        for e in range(start, end):
            down = base(e + 1) - base(start) - 2
            want.extend((down * nt * 4 + torch.arange(nt * 4), (down + 1) * nt * 4 + torch.arange(nt * 2)))
        assert torch.equal(got.sort().values, torch.cat(want).sort().values)
        for name, (pages, ids) in sub.items():
            assert torch.equal(ids + base(start) * nt * 4, face[name][pages.long()])
    up = torch.zeros(h, width)
    weights = [(up,) * (1 + (e < extra)) + (up.T, up.T) for e in range(experts)]
    with expect_error(ValueError, "Down correction shape"):
        fw.flat_weight_regions(weights, lay)


def test_compact_up_layout_and_faces(expect_error):
    fw = flat_weights_module()
    full = fw.flat_layout(relu2_softcap=True, split_down_k=True, up_residual_experts=32)
    compact = fw.flat_layout(full, up_residual_k_blocks=3)
    assert compact.key() != full.key() and fw.flat_layout(compact).up_residual_k_blocks == 3
    plan = dict(flash_plan(32), up_residual_experts=32)
    shorter = dict(plan, up_residual_k_blocks=3)
    assert not fw.same_packing(plan, shorter)
    assert TtMoEBlockFfn._routed_key(plan) != TtMoEBlockFfn._routed_key(shorter)
    shapes = fw.flat_weight_shapes(1536, 7168, 32, shorter)
    assert shapes["w_gu"] == (8, 32 * (48 + 24) * 224 // 8)
    assert shapes["w_d"] == fw.flat_weight_shapes(1536, 7168, 32, plan)["w_d"]
    for n, blocks in ((0, 1), (1, 7), (1, -1)):
        with expect_error(ValueError, "correction K blocks"):
            fw.flat_weight_shapes(1536, 7168, 32, dict(plan, up_residual_experts=n, up_residual_k_blocks=blocks))

    # Full up and down sources have 32 tiles each. Corrections occupy
    # only the leading 16 tile IDs within their own 32-tile source stride.
    lay = dict(
        nongated=True,
        up_residual_experts=3,
        up_residual_k_blocks=1,
        gate_up_pairs_per_core=1,
        column_groups_per_weight_slot=1,
        gate_up_weight_slots=2,
        gate_up_k_blocks=2,
        down_core_count=4,
        down_columns_per_core=[4] * 4,
        down_first_columns=[0, 4, 8, 12],
        dram_banks=2,
        down_weight_region_tiles=16,
        down_weight_regions_per_bank=4,
        down_bank_patterns=[[0, 0], [1, 1]] * 2,
        down_weight_region_bases=[0, 0, 2, 2],
    )
    face = flat_face_map(512, 64, 4, lay)
    for name, sn in (("w_gu", [0, 3, 6, 9, 1, 4, 7]), ("w_d", [2, 5, 8, 10])):
        got = face[name].flatten()
        want = torch.cat([s * 128 + torch.arange(64 if s in (1, 4, 7) else 128) for s in sn])
        assert torch.equal(got[got >= 0].sort().values, want.sort().values)
    for low, high, sub in gather_batches(face, 32, 4, 2, nongated=True, up_residual_experts=3):
        start, end = (2 * i + min(i, 3) for i in (low, high))
        for n, (rows, ids) in sub.items():
            assert torch.equal(torch.where(ids < 0, -1, ids + start * 128), face[n][rows.long()])
            assert ids.max() < (end - start) * 128
    a = torch.zeros(512, 64)
    with expect_error(ValueError, "correction shape"):
        fw.flat_weight_regions([(a, a, a.T)] * 3 + [(a, a.T)], lay)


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


@pytest.mark.parametrize("nongated,extra", [(False, 0), (True, 0), (True, 1), (True, 3), (True, 4)])
def test_batch_sources(nongated, extra):
    # Two down workers per matrix, one bank each. No K split on the legacy plan.
    layout = dict(
        nongated=nongated,
        up_residual_experts=extra,
        gate_up_pairs_per_core=1,
        column_groups_per_weight_slot=1,
        gate_up_weight_slots=2,
        gate_up_k_blocks=1,
        down_core_count=2,
        down_columns_per_core=[4, 4],
        down_first_columns=[0, 4],
        dram_banks=2,
        down_weight_region_tiles=16,
        down_weight_regions_per_bank=2,
        down_bank_patterns=[[0, 0], [1, 1]],
        down_weight_region_bases=[0, 0],
    )
    stride = 2 if nongated else 3
    faces = flat_face_map(256, 64, 4, layout)
    if nongated:
        up = [e * 2 + min(e, extra) for e in range(4)]
        down = [s + 1 + (e < extra) for e, s in enumerate(up)]
        # Each W1 bank has all four primary projections in order, then only the selected extras.
        ids = faces["w_gu"][:, 0].view(4 + extra, 8, 2).permute(2, 0, 1) // 64
        assert ids[:, :, 0].tolist() == [up + [s + 1 for s in up[:extra]]] * 2
        assert ids.eq(ids[:, :, :1]).all()
        assert set((faces["w_d"][faces["w_d"] >= 0] // 64).tolist()) == set(down)
    for first, end, sub in gather_batches(faces, 16, 4, 3, nongated=nongated, up_residual_experts=extra):
        for name, (rows, local) in sub.items():
            full = faces[name][rows.long()]
            valid = full >= 0
            base = first * stride + min(first, extra)
            stop = end * stride + min(end, extra)
            assert torch.equal(local[valid] + base * 64, full[valid])
            assert (local[valid] >= 0).all() and (local[valid] < (stop - base) * 64).all()


def test_up_residuals_keep_owner_and_reference_sum(expect_error):
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_correction import UpResiduals
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import _Expert

    original = torch.arange(32 * 32).view(32, 32).bfloat16()
    primary = _bfp4_round_trip(original)
    routes = torch.tensor([[1.0, 2, 4, 3, 1, 1]]).expand(2560, -1)
    raw = SimpleNamespace(n=6, weight=lambda e, k: original)
    fitted = SimpleNamespace(source=raw, routes=routes, weight=lambda e, k: primary)
    owners = torch.tensor([[1, 4, 3], [5, 2, 0]])
    correction = UpResiduals(fitted, 1)
    slots = correction.prepare(owners)
    assert slots.tolist() == [[3, 1, 4], [2, 5, 0]]
    assert set(correction.delta) == {2, 3}
    for e in slots.flatten().tolist():
        expert = _Expert(fitted, e, correction.delta)
        assert torch.equal(expert["up_proj"], primary)
        assert torch.equal(correction.weight(e, "w2"), primary)
        if e in correction.delta:
            delta = expert["up_residual"]
            assert torch.equal(delta, _bfp4_round_trip(delta))
            assert torch.equal(correction.weight(e, "w1"), primary.float() + delta.float())
        else:
            assert torch.equal(correction.weight(e, "w1"), primary)
    with expect_error(ValueError, "Invalid number"):
        UpResiduals(fitted, 4).prepare(owners)
    with expect_error(ValueError, "exactly one chip"):
        correction.prepare(owners % 5)
    with expect_error(ValueError, "Invalid number"):
        gather_batches({}, 16, 4, 3, nongated=False, up_residual_experts=1)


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
        "experts": SimpleNamespace(weight=lambda e, key: (e, key)),
        "shared_experts.w1.weight": None,
        "shared_experts.w2.weight": None,
        "routed_expert_down_proj.weight": None,
        "routed_expert_norm.weight": None,
        "routed_expert_up_proj.weight": None,
    }


@pytest.mark.parametrize("counts", [(8, 12), (12, 8)])
def test_up_residual_counts_share_scratch_but_keep_distinct_weight_layouts(counts, monkeypatch, expect_error):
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

    def create(i, count):
        corrections = SimpleNamespace(
            fitted=weights["experts"], per_chip=count, delta={}, prepare=lambda owners: owners
        )
        return FlashMoE(mesh, i, weights, up_residuals=corrections)

    first, second = (create(i, count) for i, count in enumerate(counts))
    plain = FlashMoE(mesh, 3, weights)
    try:
        for width in (1, 4):
            args = (width * 2560, width)
            block = first._block(*args)
            assert second._block(*args) is block and plain._block(*args) is not block
            assert block.expert_kw["layout"].up_residual_experts == counts[0]
            for layer, count in zip((first, second), counts, strict=True):
                layout = layer._weight_layout(block)
                assert layout.up_residual_experts == count
                assert layout.split_down_k and layout.relu2_softcap
            assert first._weight_layout(block) is block.expert_kw["layout"]
        second.host_sd = None
        with expect_error(ValueError, "Extra up matrices require host weights"):
            second._block(2560, 1)
    finally:
        ffn.release_blocks(mesh)
    assert len(released) == 4


@pytest.mark.parametrize("balance", (False, True))
def test_checkpoint_router_and_flat_sources_share_the_blaze_chip_order(balance):
    from types import SimpleNamespace

    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE

    mesh = SimpleNamespace(shape=(4, 4))
    original = torch.arange(512)
    w = _router_fixture()
    op = FlashMoE(mesh, 5, w, balance_experts=balance)
    # Checkpoint groups run down SP before moving to the next TP column.
    checkpoint = original.view(4, 4, 32).transpose(0, 1).flatten()
    assert op.options.align_head_to_chunks
    assert not type(op.options)().align_head_to_chunks
    assert op.dims.router.remap_experts is balance
    assert torch.equal(op.checkpoint_ids.sort().values, original)
    if balance:
        assert not torch.equal(op.checkpoint_ids, checkpoint)
        slots = op.host_sd["router_to_expert"]
        assert torch.equal(op.checkpoint_ids[slots], checkpoint)
    else:
        assert "router_to_expert" not in op.host_sd
        assert torch.equal(op.checkpoint_ids, checkpoint)
    gate = op.host_sd["gate_weights"]
    assert torch.equal(gate["weight"], w["gate.weight"][checkpoint])
    assert torch.equal(gate["e_score_correction_bias"], w["router_biases"][checkpoint])
    for expert, expected in zip(op.host_sd["routed_expert_weights"], op.checkpoint_ids.tolist(), strict=True):
        assert expert["up_proj"] == (expected, "w1")
        assert expert["down_proj"] == (expected, "w2")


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


def test_reorder_cached_experts_preserves_chip_and_projection(tmp_path, expect_error, monkeypatch):
    import ttnn
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import _cached_batch

    shape = (2, 2)
    slots = torch.tensor([[5, 7], [0, 6], [2, 3], [1, 4]])

    def batch():
        return _cached_batch(tmp_path, 8, slots, [1, 0], shape, 32, 64)

    def shard(value, rows, cols):
        return ttnn.from_torch(torch.full((1, 1, rows, cols), value), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)

    assert batch() is None
    for local in [0, 1]:
        for name, sign, rows, cols in (("up_proj", 1, 32, 64), ("down_proj", -1, 64, 32)):
            path = tmp_path / f"layer_8.local_{local}_{name}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
            parts = [shard(sign * 2.0 ** (chip * 2 + local), rows, cols) for chip in range(4)]
            ttnn.dump_tensor(path, ttnn.from_host_shards(parts, ttnn.MeshShape(*shape)), mode=ttnn.DumpTensorMode.LOCAL)
            if local == 0:
                assert batch() is None

    reads = []
    load = ttnn.load_tensor

    def record(file):
        reads.append(file)
        return load(file)

    monkeypatch.setattr(ttnn, "load_tensor", record)
    result = batch()
    assert len(result) == len(set(reads)) == len(reads) == 4
    for i, tensor in enumerate(result):
        local = [1, 0][i // 2]
        sign = (-1) ** (i % 2)
        parts = ttnn.get_device_tensors(tensor)
        assert len(parts) == 4
        for chip, part in enumerate(parts):
            assert torch.all(ttnn.to_torch(part) == sign * 2.0 ** int(slots[chip, local]))

    # A wrong shard count cannot be treated as a cache miss.
    path.unlink()
    ttnn.dump_tensor(path, shard(1.0, 64, 32))
    with expect_error(ValueError, "Unexpected Flash expert shards"):
        batch()
