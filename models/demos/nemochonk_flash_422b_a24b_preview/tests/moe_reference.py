# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the CPU MoE with routed matrices packed as in the Blaze tests."""

import hashlib
import inspect
import os
from pathlib import Path

import torch

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import flat_weights_module
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.cache import cached_reference
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.mesh_traffic import moe_traffic
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.roofline import routed_owner_cost
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE, moe_forward_kwargs
from models.demos.nemochonk_flash_422b_a24b_preview.tt.routed_weights import ROUTED_CONVERSION, CheckpointExperts
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


def check_routed_traffic(layout):
    """Check the one-read, uniform-bank assumption of the Flash BFP4_B roofline.

    Count payload requested by the readers, excluding padding in the stored
    weight regions. A pinned expert can have multiple compute entries. Both
    projections must read per *load* to count that expert just once.
    """
    weights = flat_weights_module()
    banks = layout["dram_banks"]
    assert layout["nongated"] and banks == layout["gate_up_weight_slots"] == 8
    assert layout["pin_chunk_sub_blocks"] == 1 and layout["down_weights_per_load"]
    assert layout["down_weight_ring_experts"] == 2
    assert layout["gate_up_weight_ring_blocks"] == 2 * layout["gate_up_k_blocks"]
    # One gate/up weight slot per bank. Flash has an up matrix only.
    groups = layout["column_groups_per_weight_slot"]
    assert len(layout["gate_up_cores"]) == banks * groups == 56
    up = groups * layout["gate_up_pairs_per_core"] * layout["gate_up_k_blocks"] * weights.KBLK
    assert up == (1536 // 32) * (7168 // 32) // banks
    # down_weight_reader::block_source uses the block index in the packed
    # expert table, not the order in which the router selected the experts.
    columns = layout["down_columns_per_core"]
    patterns = layout["down_bank_patterns"]
    kt = layout["down_k_tiles"]
    assert layout["down_ksplit"] == 8 and len(columns) == 48
    for expert in range(32):
        down = [0] * banks
        for width, pattern in zip(columns, patterns, strict=True):
            assert len(pattern) == banks and all(0 <= bank < banks for bank in pattern)
            k = weights.down_k_block_tiles(width, kt)
            blocks = kt // k
            for block in range(expert * blocks, (expert + 1) * blocks):
                down[pattern[block % banks]] += k * width
        assert down == [up] * banks, (expert, up, down)
    per_bank = 2 * up * 576
    cost = routed_owner_cost(32, 1600, 64)
    assert 32 * banks * per_bank == cost["weight_bytes"]
    return cost["weight_bytes"]


class StoredExperts:
    """The donor's TT BFP4_B storage reference, dequantized only for selected experts."""

    def __init__(self, source):
        self.source = source

    def weight(self, expert, projection):
        weight = self.source.weight(expert, projection)
        if isinstance(self.source, CheckpointExperts):
            # Reference calls visit each selected matrix once in expert order.
            self.source.pairs.pop(expert)
        return _bfp4_round_trip(weight)


def verify_packing(experts):
    """Check every matrix, including experts the current chunk does not select."""
    for expert in range(experts.source.n):
        for name in ("w1", "w2"):
            if not torch.equal(_bfp4_round_trip(experts.weight(expert, name)), experts.weight(expert, name)):
                raise ValueError(f"BFP4_B pack changed projected expert {expert} {name}")


def stored_routed(ref, layer, shortcut, routes, *, cache=None):
    def project():
        weights = ref.w[layer]
        stored = {**weights, "experts": StoredExperts(CheckpointExperts(weights))}
        gated = ref.component(layer, "latent_down")(None, shortcut)
        result = ref.component(layer, "latent_up")(None, ref._experts(stored, gated, routes))
        return (result.contiguous(),)

    if cache is None:
        return project()[0]
    # Use the same validated checkpoint identity as the stage's persistent tensorbins.
    base = hashlib.sha256(f"{ROUTED_CONVERSION} {layer} {ref.dtype}".encode())
    base.update((cache / "identity.json").read_bytes())
    root = Path(__file__).resolve().parents[1]
    for file in ("tt/routed_weights.py", "reference/model.py", "reference/weights.py"):
        base.update((root / file).read_bytes())
    # Changes to routing probes and replay tests do not invalidate the CPU weight projection.
    for fn in (stored_routed, StoredExperts, _bfp4_round_trip):
        base.update(inspect.getsource(fn).encode())
    return cached_reference(cache / "reference", base, (shortcut, routes), ("routed",), project)[0]


def _expected_placement(rows, chip):
    """Flash F1. Reconstruct active rows in the shared head's (expert, token, source, k) order."""
    assert rows.shape[1] == 20 and 0 < rows.shape[0] <= 2560
    ids, weights = (rows.long() & 0xFFFF).chunk(2, dim=1)
    owner, k = torch.where(ids // 32 == chip)
    local = ids[owner, k] % 32
    # Owners are contiguous groups of 160 tokens in the SP x TP mesh.
    token, source = owner % 160, owner // 160
    counts = torch.bincount(local, minlength=32)
    span = ((counts + 31) // 32) * 32
    starts = span.cumsum(0) - span
    order = torch.argsort((local * 160 + token) * 16 + source, stable=True)
    offsets = starts - (counts.cumsum(0) - counts)
    pos = offsets[local[order]] + torch.arange(order.numel())
    total = int(span.sum())
    indices = torch.zeros(total, dtype=torch.long)
    indices[pos] = owner[order]
    table = torch.zeros((total, 2), dtype=torch.long)
    table[pos, 0] = (weights[owner, k][order] & 0x7FFF) << 16
    table[pos, 1] = ((local << 24) | (token << 8) | source)[order]
    return counts, starts, indices, table


def check_dispatch_traffic(head, picks):
    """Read one word per token after profiling. The head retains these until the next call."""
    words = torch.stack([ttnn.to_torch(t).long().reshape(-1) for t in ttnn.get_device_tensors(head.route_words)])
    return moe_traffic(words.numpy(), picks=picks.numpy())


def expert_counts(ids):
    """Group physical picks across all live lanes before rounding each expert to tiles."""
    if ids.shape not in ((2560, 10), (4, 2560, 10)) or ids.dtype != torch.long:
        raise ValueError("Expected top-ten expert IDs for one or four full chunks")
    if ids.min() < 0 or ids.max() >= 512 or (ids.sort(dim=-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Expected ten distinct physical experts per token")
    return torch.bincount(ids.flatten(), minlength=512).reshape(16, 32)


def owner_loads(counts):
    """Read each active expert once and round its assigned rows to 32-token tiles."""
    active = (counts > 0).sum(1)
    assignments = counts.sum(1)
    tiles = ((counts + 31) // 32).sum(1)
    return dict(
        active=int(active.sum()),
        max_active=int(active.max()),
        max_load=int(assignments.max()),
        tiles=int(tiles.sum()),
        active_per_chip=active.tolist(),
        assignments_per_chip=assignments.tolist(),
        tiles_per_chip=tiles.tolist(),
    )


def packed_route_rows(rows, row_blocks):
    """Return [lane, token, word] for four complete chunks on the SP4 x TP4 head."""
    if rows.shape != (16, 640, 20) or row_blocks <= 0 or 640 % row_blocks:
        raise ValueError("Expected 16 owner tables with complete F4 row blocks")
    # Same order as the donor's padding test. The head visits row blocks
    # within each TP owner. Interleave the owners before separating lanes.
    by_owner = rows.reshape(4, 4, row_blocks, -1, 20)
    by_sp = by_owner.transpose(1, 2).reshape(4, 4, 640, 20)
    return by_sp.transpose(0, 1).reshape(4, 2560, 20).long() & 0xFFFF


def check_placement(head, *, live=2560, return_weights=False):
    """Validate the entire active table and the zero padding, outside timing."""
    rows = torch.cat([ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(head.routing_rows)])
    # At a chunk boundary the routed rows are the first live tokens across the 16 owners.
    assert tuple(rows.shape) == (2560, 20) and 0 < live <= 2560
    rows = rows[:live]
    outputs = [ttnn.get_device_tensors(t) for t in (head.counts, head.regions, head.token_index, head.table)]
    assert all(len(shards) == 16 for shards in outputs)
    for chip, parts in enumerate(zip(*outputs, strict=True)):
        counts, starts, indices, table = _expected_placement(rows, chip)
        own = slice(32 * chip, 32 * (chip + 1))
        count_words, start_words, index_words, table_words = [ttnn.to_torch(t).reshape(-1).long() for t in parts]
        assert torch.equal(count_words[own], counts), f"Counts on chip {chip}"
        assert torch.equal(start_words[own], starts), f"Regions on chip {chip}"
        assert torch.equal(index_words[: indices.numel()], indices), f"Token order on chip {chip}"
        actual = table_words[: table.numel()].view(-1, 2)
        # The low byte selects a physical port or accumulator. Routing
        # identity and exact BF16 scores are independent of placement.
        actual[:, 0] &= 0xFFFFFF00
        assert torch.equal(actual, table), f"Routing table on chip {chip}"
    picks = rows[:, :10].long() & 0xFFFF
    if return_weights:
        return picks, rows[:, 10:].long() & 0xFFFF
    return picks


def routing_ids(layer, width=1):
    """Read each owner once per forward and recover the logical lane and token order."""
    block = layer.feed_forward._block(CHUNK * width, width)
    shards = [ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(block.last_head.routing_rows)]
    if width == 4:
        return packed_route_rows(torch.stack(shards), block.row_blocks)[:, :, :10]
    rows = torch.cat(shards)
    assert width == 1 and tuple(rows.shape) == (CHUNK, 20), rows.shape
    return (rows[:, :10].long() & 65535).unsqueeze(0)


def _checkpoint_inputs(layer, live):
    from safetensors.torch import load_file

    root = Path(os.environ["M5_CHECKPOINT"])
    file = f"0-L{layer}.safetensors"
    if (folder := os.getenv("M5_BLOCK_INPUTS")) and (Path(folder) / file).is_file():
        values, _ = load_inputs(Path(folder), root, layer)
    elif (folder := os.getenv("M5_GOLDEN")) and (Path(folder) / file).is_file():
        values = load_file(Path(folder) / file)
    else:
        values = {}
    keys = ("shortcut", "ffn_norm")
    if not values.keys() >= set(keys):
        ref = NemoChonkReference(root, layers=list(range(layer + 1)))

        def collect(name, tensor):
            if name in (f"L{layer}.shortcut", f"L{layer}.ffn_norm"):
                values[name.split(".")[-1]] = tensor

        try:
            ref.forward_chunk([1, 1723, 123, 451, 897, 612, 1111, 7], 0, ref.new_state(CHUNK), rec=collect)
        finally:
            ref.ckpt.close()
    return (values[k][:live].bfloat16().clone() for k in keys)


def checkpoint_case(mesh, case, request):
    """Use one resident layer for reference, routing, lane order and mask transitions."""
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import check_block, routed_cache

    layer, live = case.layer, case.pad[1]
    shortcut, shared = _checkpoint_inputs(layer, live)
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    request.addfinalizer(lambda: release_blocks(mesh))
    op = FlashMoE(mesh, layer, ref.w[layer], cache_path=routed_cache(mesh, ref.ckpt))

    def upload(t):
        return chunk_to_device(mesh, t[None, None], (2, 3))

    def run(key, *args):
        return ref.component(layer, key)(None, *args)

    sc = shortcut.float()
    routes = run("router", sc)
    routed = run("latent_up", run("experts", run("latent_down", sc), routes))
    sh = run("shared_mlp", shared.float())
    x, y = (upload(t.repeat(CHUNK // live, 1)) for t in (shortcut, shared))

    def check(joint, read):
        block = op._block(CHUNK)
        ids, bits = check_placement(block.last_head, live=live, return_weights=True)
        selected = routes.gather(1, op.checkpoint_ids[ids])
        assert (selected > 0).all()
        torch.testing.assert_close(bits.to(torch.int16).view(torch.bfloat16).float(), selected, atol=0.003, rtol=0.005)
        # A dominant shared expert can hide a broken dispatch.
        zero = upload(torch.zeros_like(shortcut).repeat(CHUNK // live, 1))
        only_shared = read(op(zero, shared_input=y, actual_isl=live))[:live]
        only_routed = read(op(x, shared_input=zero, actual_isl=live))[:live]
        check_block("shared", only_shared, sh)
        packed = stored_routed(ref, layer, sc, routes, cache=op.cache)
        check_block("routed vs stored weights", only_routed, packed)

        # Rotate partial chunks onto different SP rows, including the last tile.
        starts = [0, 672, 1536, 2528]
        chunks = [PrefillChunk(i, s, s + live) for i, s in enumerate(starts)]
        order = torch.tensor(
            pack_forward_tokens([list(range(i * CHUNK, (i + 1) * CHUNK)) for i in range(4)], starts, 4)
        )

        def pack(t):
            return upload(torch.cat([t.roll(i, 0).repeat(CHUNK // live, 1) for i in range(4)])[order])

        rows = read(op(pack(shortcut), shared_input=pack(shared), chunks=chunks))
        live_rows = order.argsort().reshape(4, -1)[:, :live].flatten()
        check_block("packed versus single", rows[live_rows], torch.cat([joint.roll(i, 0) for i in range(4)]))
        # Opposite TP ring directions must give the same result for identical lanes.
        a, b, z = (ttnn.concat([t] * 4, dim=2) for t in (x, y, zero))
        for left, right, want in ((a, b, joint), (z, b, only_shared), (a, z, only_routed)):
            chunks = [PrefillChunk(i, 0, live) for i in range(4)]
            rows = read(op(left, shared_input=right, chunks=chunks)).reshape(4, 4, CHUNK // 4, -1)
            torch.testing.assert_close(rows[0, :, :live], want.expand(4, -1, -1), rtol=0, atol=0)

        def hot(**kwargs):
            return op(hot_x, shared_input=hot_y, **kwargs)

        hot_x, hot_y = (upload(t[:1].repeat(CHUNK, 1)) for t in (shortcut, shared))
        _check_handoff(mesh, block, hot, read, ids[:1], joint[:1])

    return op, x, y, (routed + sh).repeat(CHUNK // live, 1), check


def _check_handoff(mesh, block, hot, read, ids, want):
    """Alternate a full trace and socket masks, including the hot-expert split threshold."""
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import STAGE_LENGTHS

    record = block._meta_tensor([0, 0, CHUNK])

    def stage(slot, start, count):
        chunk = PrefillChunk(slot, start, start + count)
        words = forward_metadata_words([chunk], 1)
        host = ttnn.from_torch(
            torch.tensor([[[words]]], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        ttnn.copy_host_to_device_tensor(host, record)
        return chunk

    with TracedStep(mesh, hot) as trace:
        trace.capture()
        captured = block.last_head
        for lengths in (STAGE_LENGTHS, (CHUNK,) * 16):
            for slot, n in enumerate(lengths):
                chunk = stage(slot, 0, min(n, CHUNK))
                if n < CHUNK:
                    hot(**moe_forward_kwargs([chunk], record))
                else:
                    trace.replay(sync=False)
            # Queue the continuation before any readback. All owners see the same token.
            probes = [(12, 1), (4, 32), (7, 160), (1, 161), (10, 640), (0, 641)]
            for slot, n in probes + [(2, 1023), (3, 1024), (5, 1025), (15, 2559), (12, 1)]:
                chunk = stage(slot, CHUNK, n)
                actual = read(hot(**moe_forward_kwargs([chunk], record)))[:n]
                assert torch.equal(check_placement(block.last_head, live=n), ids.expand(n, -1))
                expected = read(hot(chunks=[chunk]))[:n]
                assert torch.equal(check_placement(block.last_head, live=n), ids.expand(n, -1))
                assert torch.equal(actual, expected) and torch.equal(actual, want.expand(n, -1))
            stage(0, 0, CHUNK)
            trace.replay()
            assert torch.equal(read(trace.output), want.expand(CHUNK, -1))
            assert torch.equal(check_placement(captured), ids.expand(CHUNK, -1))


def gather_weights(mesh, tmp_path, monkeypatch):
    """Check cold, warm and uncached owner shards, then return both end experts for the device gather."""
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache

    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[5])
    try:
        w = ref.w[5]
        root = claim_routed_cache(tmp_path, ref.ckpt, mesh.arch())
        op = FlashMoE(mesh, 5, w, cache_path=root)

        def sources():
            return [
                ttnn.to_torch(t).clone()
                for s in op._host_sources([0], nongated=True)
                for t in ttnn.get_device_tensors(s)
            ]

        cold = sources()

        def reject(*args):
            raise AssertionError("warm routed cache dequantized a checkpoint matrix")

        with monkeypatch.context() as patch:
            patch.setattr(w["experts"], "weight", reject)
            assert all(torch.equal(a, b) for a, b in zip(cold, sources(), strict=True))
        op.cache = None
        assert all(torch.equal(a, b) for a, b in zip(cold, sources(), strict=True))
        return [tuple(w["experts"].weight(i, k).T.contiguous() for k in ("w1", "w2")) for i in (0, 511)]
    finally:
        ref.ckpt.close()
