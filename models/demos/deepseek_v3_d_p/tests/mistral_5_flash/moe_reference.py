# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash MoE checkpoint cases for block accuracy, performance and layer replay."""

import hashlib
import inspect
import json
import os
from itertools import product
from pathlib import Path

import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words
from models.demos.common.prefill.tests.producer_inputs import STAGE_LENGTHS
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.cache import cached_reference
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import moe_layers
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import (
    ORIGINAL_PROFILE,
    check_checkpoint,
    input_metadata,
    load_inputs,
)
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.deepseek_v3_d_p.tests.moe_block.checkpoint import block_accuracy, owner_loads, routing_counts
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import build_moe, moe_forward_kwargs
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache import claim_routed_cache
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import flat_weights_module
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.tt.moe_block.routed_weights import ROUTED_CONVERSION, CheckpointExperts
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_5_flash import FlashAdapter
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.measure.accuracy import assert_accurate
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler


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


def checkpoint_ids(moe):
    """Map the shared block's physical expert IDs back to checkpoint order."""
    return torch.tensor([expert.expert for expert in moe.host_sd["routed_expert_weights"]])


class StoredExperts(CheckpointExperts):
    def weight(self, expert, projection):
        return _bfp4_round_trip(super().weight(expert, projection))


def stored_routed(ref, layer, shortcut, routes, *, cache=None):
    def project():
        weights = ref.w[layer]
        stored = {**weights, "experts": StoredExperts(weights["experts"], weights["routed_expert_down_proj.weight"])}
        gated = ref.component(layer, "latent_down")(None, shortcut)
        result = ref.component(layer, "latent_up")(None, ref._experts(stored, gated, routes))
        return (result.contiguous(),)

    if cache is None:
        return project()[0]
    # Use the same validated checkpoint identity as the stage's persistent tensorbins.
    base = hashlib.sha256(f"{ROUTED_CONVERSION} {layer} {ref.dtype}".encode())
    base.update((cache / "identity.json").read_bytes())
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash import model, weights

    for module in (inspect.getmodule(CheckpointExperts), model, weights):
        base.update(Path(module.__file__).read_bytes())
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


def expert_counts(ids):
    """Group physical picks across all live lanes before rounding each expert to tiles."""
    if ids.shape not in ((2560, 10), (4, 2560, 10)) or ids.dtype != torch.long:
        raise ValueError("Expected top-ten expert IDs for one or four full chunks")
    if ids.min() < 0 or ids.max() >= 512 or (ids.sort(dim=-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Expected ten distinct physical experts per token")
    return torch.bincount(ids.flatten(), minlength=512).reshape(16, 32)


def packed_route_rows(head):
    """Read [lane, token, word] using the executed head, which can group the planned row blocks."""
    row_blocks = head.row_blocks
    rows = torch.stack([ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(head.routing_rows)])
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
    head = layer.feed_forward._block(CHUNK * width, width).last_head
    if width == 4:
        return packed_route_rows(head)[:, :, :10]
    rows = torch.cat([ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(head.routing_rows)])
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

    def check_block(name, actual, expected):
        assert_accurate(expected.float(), actual.float(), name=name, pcc_threshold=0.99, nrmse_threshold=0.10)

    layer, live = case.layer, case.pad[1]
    shortcut, shared = _checkpoint_inputs(layer, live)
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    request.addfinalizer(lambda: release_blocks(mesh))
    cache = routed_cache(mesh, ref.ckpt)
    op = build_moe(mesh, layer, ref.w[layer], cache_path=cache)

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
        selected = routes.gather(1, checkpoint_ids(op)[ids])
        assert (selected > 0).all()
        torch.testing.assert_close(bits.to(torch.int16).view(torch.bfloat16).float(), selected, atol=0.003, rtol=0.005)
        # A dominant shared expert can hide a broken dispatch.
        zero = upload(torch.zeros_like(shortcut).repeat(CHUNK // live, 1))
        only_shared = read(op(zero, shared_input=y, actual_isl=live))[:live]
        only_routed = read(op(x, shared_input=zero, actual_isl=live))[:live]
        check_block("shared", only_shared, sh)
        packed = stored_routed(ref, layer, sc, routes, cache=cache)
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
        # Each lane can reduce over the TP ring in a different order from F1.
        a, b, z = (ttnn.concat([t] * 4, dim=2) for t in (x, y, zero))
        for left, right, want in ((a, b, joint), (z, b, only_shared), (a, z, only_routed)):
            chunks = [PrefillChunk(i, 0, live) for i in range(4)]
            rows = read(op(left, shared_input=right, chunks=chunks)).reshape(4, 4, CHUNK // 4, -1)
            for lane, values in enumerate(rows[0, :, :live]):
                assert_accurate(
                    want.float(),
                    values.float(),
                    name=f"F1 vs packed lane {lane}",
                    pcc_threshold=0.9999,
                    nrmse_threshold=torch.finfo(torch.bfloat16).eps / 2,
                )

        def hot(**kwargs):
            return op(hot_x, shared_input=hot_y, **kwargs)

        hot_x, hot_y = (upload(t[:1].repeat(CHUNK, 1)) for t in (shortcut, shared))
        _check_handoff(mesh, block, hot, read, ids[:1], joint[:1])

    return op, x, y, (routed + sh).repeat(CHUNK // live, 1), check


def _check_handoff(mesh, block, hot, read, ids, want):
    """Alternate a full trace and socket masks, including the hot-expert split threshold."""

    record = block._meta_tensor([0, 0, CHUNK])

    def stage(slot, start, count):
        chunk = PrefillChunk(slot, start, start + count)
        words = forward_metadata_words([chunk], 1)
        host = ttnn.from_torch(
            torch.tensor([[[words]]], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        ttnn.copy_host_to_device_tensor(host, record)
        return chunk

    # A TP ring may reduce identical rows in opposite directions. Compare
    # each physical row to its own eager value across masks and trace replays.
    full = read(hot())
    assert_accurate(
        want.expand_as(full).float(),
        full.float(),
        name="hot expert across TP owners",
        pcc_threshold=0.9999,
        nrmse_threshold=torch.finfo(torch.bfloat16).eps / 2,
    )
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
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual, full[:n], rtol=0, atol=0)
            stage(0, 0, CHUNK)
            trace.replay()
            torch.testing.assert_close(read(trace.output), full, atol=0, rtol=0)
            assert torch.equal(check_placement(captured), ids.expand(CHUNK, -1))


def within_tolerance(pcc, nrmse):
    return pcc >= 0.99 and nrmse <= 0.10


def routed_cache(mesh, checkpoint):
    folder = FlashAdapter().weight_cache_path(tuple(mesh.shape))
    return None if folder is None else claim_routed_cache(folder, checkpoint, mesh.arch())


def moe_fixture_starts(start=0, chunks=1):
    """Each fixture is a separate, complete B1 call at a real prompt offset."""
    if (
        type(start) is not int
        or type(chunks) is not int
        or chunks < 1
        or start < 0
        or start % CHUNK
        or start + chunks * CHUNK > DEPTH
    ):
        raise ValueError("Expected complete aligned MoE chunks within the logical context")
    return range(start, start + chunks * CHUNK, CHUNK)


def moe_replay_groups(inputs, starts, golden, extra):
    """Reuse a single packed layer for separate prompts, each with its own source records."""
    if not isinstance(extra, list):
        raise ValueError("Expected a list of additional MoE replays")
    groups = []
    used = set()

    def add(folder, offsets, replay):
        if used.intersection(offsets):
            raise ValueError("Duplicate MoE offset in one collection of block results")
        manifest = json.loads((Path(replay) / "manifest.json").read_text())
        if manifest["profile"] != ORIGINAL_PROFILE or manifest["chunk_size"] != CHUNK:
            raise ValueError("Expected an original full-chunk MoE replay")
        if offsets[-1] + CHUNK > len(manifest["tokens"]):
            raise ValueError("MoE fixture outside the recorded prompt")
        groups.append((Path(folder), offsets, manifest))
        used.update(offsets)

    add(inputs, starts, golden)
    for row in extra:
        offsets = moe_fixture_starts(row["start"], row.get("chunks", 1))
        add(row["inputs"], offsets, row["golden"])
    return groups


def serving_moe_layers(cfg, pair=None):
    """Keep both ranks in lockstep for the complete sweep or a single selected pair."""
    top, bottom = (moe_layers(cfg, rank) for rank in (0, 1))
    if len(top) != 18 or len(bottom) != 18:
        raise ValueError("Expected 18 MoE layers on each stage")
    if pair is None:
        return top, bottom
    parts = pair.split(",")
    if len(parts) != 2 or not all(i.isdecimal() for i in parts):
        raise ValueError("M5_MOE_PAIR requires two layer numbers, e.g. 5,41")
    first, second = map(int, parts)
    if first not in top or second not in bottom:
        raise ValueError("M5_MOE_PAIR requires one top and one bottom MoE layer in that order")
    return [first], [second]


def _check_moe_inputs(cfg, checkpoint, inputs, manifest, starts, layers):
    """Check small headers against the CPU replay before occupying either tray half."""
    if (
        manifest["profile"] != ORIGINAL_PROFILE
        or manifest["chunk_size"] != CHUNK
        or len(manifest["tokens"]) < starts[-1] + CHUNK
    ):
        raise ValueError("Expected complete FP32 reference chunks at the requested offsets")
    check_checkpoint(checkpoint, manifest["inputs"])
    for layer, start in product(layers, starts):
        keys = {"shortcut", "ffn_norm", "router", "shared_out", "routed_out"}
        key = f"{start}-L{layer}"
        with safe_open(inputs / f"{key}.safetensors", framework="numpy") as f:
            source, checkpoint_inputs = input_metadata(f, layer, start)
            if source != manifest["records"][key] or checkpoint_inputs != manifest["inputs"]:
                raise ValueError(f"Activation source mismatch for {key}")
            if "routed_projected_v1" in f.keys():
                keys.add("routed_projected_v1")
            for tensor in keys:
                width = FlashConfig.NUM_ROUTED_EXPERTS if tensor == "router" else cfg["hidden_size"]
                if (
                    tensor not in f.keys()
                    or f.get_slice(tensor).get_shape() != [CHUNK, width]
                    or f.get_slice(tensor).get_dtype() != "F32"
                ):
                    raise ValueError(f"Missing or invalid {tensor} in {key}")


def serving_moe_inputs(cfg, checkpoint, env):
    """Check both ranks' four independent B1 calls before opening the Galaxy."""
    groups = moe_replay_groups(
        env["M5_BLOCK_INPUTS"],
        moe_fixture_starts(chunks=3),
        env["M5_GOLDEN"],
        json.loads(env.get("M5_MOE_EXTRA_REPLAYS", "[]")),
    )
    if len(groups) != 2 or list(groups[1][1]) != [53760]:
        raise ValueError("Expected three initial MoE chunks and one independent chunk at 53760")
    primary, other = (manifest for _, _, manifest in groups)
    if primary["tokens"][: 3 * CHUNK] == other["tokens"][: 3 * CHUNK]:
        raise ValueError("The two MoE prompts must be distinct")
    if not primary["inputs"] or primary["inputs"] != other["inputs"]:
        raise ValueError("MoE prompts must use the same checkpoint")
    top, bottom = serving_moe_layers(cfg, env.get("M5_MOE_PAIR"))
    for folder, starts, manifest in groups:
        _check_moe_inputs(cfg, checkpoint, folder, manifest, starts, top + bottom)
    return (top, bottom), groups


def moe_inputs(root, layer, groups):
    for folder, starts, manifest in groups:
        for start in starts:
            values, source = load_inputs(folder, root, layer, start)
            if manifest is not None and manifest["records"][f"{start}-L{layer}"] != source:
                raise ValueError("MoE fixture does not match the original replay inputs")
            yield start, values, source


# The 32-expert BFP4_B chip reads 396.36 MB. Its 2.05 ms combine budget requires 193 GB/s.
# No KV-dependent term. Check every full call, including the skewed replay, at any prompt offset.
FLASH_TRACE_US = 2650
FLASH_MOE_US = {
    "moe_head": 350,
    "sparse_dispatch_2d": 110,
    "routed_experts_combine": 2050,
    "moe_tail": 120,
}


def checkpoint_limits(layer, start, replay_ms, op_us):
    from models.demos.deepseek_v3_d_p.tests.measure.gate import median_ceiling

    moe_fixture_starts(start)
    label = f"Flash F1 L{layer} MoE prior={start}"
    return [
        median_ceiling(label + " trace", [t * 1000 for t in replay_ms], FLASH_TRACE_US, count=15),
        *(median_ceiling(f"{label} {name}", [op_us[name]], limit, count=1) for name, limit in FLASH_MOE_US.items()),
    ]


def _checkpoint_forward(mesh, moe, layer, inputs, *, measure, serving):
    """F1 and packed AAAB use the same inputs, clock and output checks. Keep uploads outside timing."""

    width, chunk = len(inputs), CHUNK
    block = moe._block(width * chunk, width)
    layout = moe._routed_layout(block)
    assert block.dtypes.routed_weights == ttnn.bfloat4_b
    check_routed_traffic(layout)
    meta, kwargs, order = None, {}, slice(None)
    if width == 4:
        from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg

        starts = [start for start, *_ in inputs]
        assert starts == [0, chunk, 2 * chunk, 53760]
        chunks = [PrefillChunk(int(i == 3), start, start + chunk) for i, start in enumerate(starts)]
        order = torch.tensor(
            pack_forward_tokens([list(range(i * chunk, (i + 1) * chunk)) for i in range(4)], starts, 4)
        )
        meta = _metadata_msg(mesh, forward_metadata_words(chunks, 4))
        kwargs = moe_forward_kwargs(chunks, meta)

    def upload(key):
        x = torch.cat([v[key] for _, v, _, _ in inputs])[order].bfloat16()
        return chunk_to_device(mesh, x[None, None], (2, 3))

    a, b = upload("shortcut"), upload("ffn_norm")

    def run():
        return moe(a, shared_input=b, **kwargs)

    try:
        if serving:
            ttnn.synchronize_device(mesh)
            ttnn.distributed_context_barrier()
        actual, row = measure(mesh, run)
    finally:
        for t in (a, b, meta):
            if t is not None:
                ttnn.deallocate(t)

    if width == 1:
        picks, weights = check_placement(block.last_head, return_weights=True)
        routes = torch.cat([picks, weights], dim=-1).unsqueeze(0)
    else:
        routes = packed_route_rows(block.last_head)
        actual = actual[order.argsort()]
    ids = routes[..., :10]
    counts = expert_counts(ids[0] if width == 1 else ids)
    torch.testing.assert_close(counts, routing_counts(block.last_head, counts.numel(), len(counts)), atol=0, rtol=0)
    row.update(
        layer=layer,
        width=width,
        routed_conversion=ROUTED_CONVERSION,
        routed_weight_format="bfloat4_b",
        down_ksplit=layout["down_ksplit"],
        down_workers=layout["down_core_count"],
        combine_landing=moe.options.combine_landing or "default",
        **owner_loads(counts),
    )

    def digest(t):
        return hashlib.sha256(t.contiguous().numpy()).hexdigest()

    lanes, misses = [], []
    for (start, v, source, packed), out, picks, words in zip(inputs, actual.chunk(width), ids, routes, strict=True):
        logical = checkpoint_ids(moe)[picks]
        score = block_accuracy(out, v["shared_out"] + v["routed_out"], packed)
        for prefix in ["", "packed_"] if packed is not None else [""]:
            pair = score[prefix + "pcc"], score[prefix + "nrmse"]
            if not within_tolerance(*pair):
                misses.append((layer, start, prefix or "checkpoint", *pair))
        lanes.append(
            dict(
                start=start,
                source=source,
                output_sha256=digest(out),
                logical_topk_sha256=digest(logical),
                topk_sha256=digest(picks),
                router_weights_sha256=digest(words[:, 10:]),
                picks=picks.numel(),
                matched=int((v["router"].gather(1, logical) > 0).sum()),
                **score,
            )
        )
    print("MoE checkpoint " + json.dumps(dict(row, lanes=lanes), allow_nan=False), flush=True)
    limits = checkpoint_limits(layer, inputs[0][0], row["replay_ms"], row["op_us"]) if width == 1 else []
    return limits, misses


def checkpoint_replays(mesh, root, layers, groups, width, *, measure, serving=False):
    """Run each recorded Flash input through the shared MoE timing harness."""
    require_high_power("MoE checkpoint")
    require_realtime_profiler("MoE checkpoint")
    failures, misses = [], []
    total = 0
    for layer in layers:
        ref = NemoChonkReference(root, layers=[layer])
        try:
            cache = routed_cache(mesh, ref.ckpt)
            moe = build_moe(mesh, layer, ref.w[layer], cache_path=cache)
            moe._weights(moe._block(CHUNK * width, width))
            inputs = []
            for start, v, source in moe_inputs(root, layer, groups):
                packed = None
                if not serving:
                    projected = v.get("routed_projected_v1")
                    if projected is None:
                        projected = stored_routed(ref, layer, v["shortcut"], v["router"], cache=cache)
                    packed = v["shared_out"] + projected
                inputs.append((start, v, source, packed))
                if len(inputs) == width:
                    gates, accuracy = _checkpoint_forward(mesh, moe, layer, inputs, measure=measure, serving=serving)
                    failures.extend(gates)
                    misses.extend(accuracy)
                    total += width
                    inputs.clear()
            assert not inputs
        finally:
            ref.ckpt.close()
            del ref
    assert total == len(layers) * sum(len(starts) for _, starts, _ in groups)
    return failures, misses


def gather_weights(mesh, tmp_path, monkeypatch):
    """Check cold, warm and uncached owner shards, then return both end experts for the device gather."""

    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[5])
    try:
        w = ref.w[5]
        root = claim_routed_cache(tmp_path, ref.ckpt, mesh.arch())
        op = build_moe(mesh, 5, w, cache_path=root)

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
        op.host_source_cache = None
        assert all(torch.equal(a, b) for a, b in zip(cold, sources(), strict=True))
        return [tuple(w["experts"].weight(i, k).T.contiguous() for k in ("w1", "w2")) for i in (0, 511)]
    finally:
        ref.ckpt.close()


def serving_groups():
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config

    root = Path(os.environ["M5_CHECKPOINT"])
    return root, *serving_moe_inputs(load_config(root), root, os.environ)


def checkpoint_groups():
    root = Path(os.environ["M5_CHECKPOINT"])
    inputs = Path(os.environ["M5_BLOCK_INPUTS"])
    starts = moe_fixture_starts(int(os.getenv("M5_MOE_START", "0")), int(os.getenv("M5_MOE_CHUNKS", "1")))
    extra = os.getenv("M5_MOE_EXTRA_REPLAYS")
    groups = (
        moe_replay_groups(inputs, starts, os.environ["M5_GOLDEN"], json.loads(extra))
        if extra
        else [(inputs, starts, None)]
    )
    return root, groups
