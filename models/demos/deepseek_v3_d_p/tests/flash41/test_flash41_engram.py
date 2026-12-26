# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production Galaxy lookup with small, fully populated tables."""

import os
import statistics
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram import PAGE_WORDS, DeviceTable, EngramLookup
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler

LAYERS = (1, 14)
VOCAB = 2048


def _hasher(serving_size=False):
    # Input parameters are supplied by the N-gram stage in serving.
    if serving_size:
        # Flash-1214 has 48 consecutive prime buckets starting at 16 million.
        from sympy import primerange

        counts = torch.tensor(list(primerange(16_000_000, 16_000_890))).reshape(2, 24)
        assert counts.sum(1).tolist() == [384_006_168, 384_016_682]
    else:
        # 13 pages per chip exercise the stride after a turn around all eight DRAM banks.
        counts = torch.tensor([[1061, 1063, 1069] * 8, [1091, 1087, 1069] * 8])
    rng = torch.Generator().manual_seed(70775)
    return SimpleNamespace(
        layer_ids=LAYERS,
        n_heads=8,
        max_ngram_size=4,
        tail_len=3,
        pad_id=2,
        token_map=torch.arange(129_280) % 99_092 if serving_size else torch.arange(VOCAB) % 1009,
        multipliers=torch.randint(1 << 51, 1 << 58, (2, 4), generator=rng) * 2 + 1,
        primes=counts.view(2, 3, 8),
        offsets=counts.cumsum(1) - counts,
    )


def _reference_rows(hasher, tokens: torch.Tensor, layer: int) -> torch.Tensor:
    """Compute all n-grams from the full prompt, independently of device chunk boundaries."""
    i = hasher.layer_ids.index(layer)
    ids = torch.nn.functional.pad(hasher.token_map[tokens], (hasher.tail_len, 0), value=hasher.pad_id)
    windows = ids.unfold(0, hasher.max_ngram_size, 1).flip(1)
    products = windows * hasher.multipliers[i]
    rolling = products[:, 0]
    rows = []
    for j in range(1, hasher.max_ngram_size):
        rolling = rolling ^ products[:, j]
        rows.append(rolling[:, None] % hasher.primes[i, j - 1])
    return torch.cat(rows, dim=1) + hasher.offsets[i]


def _tables(mesh, hasher, seed=0):
    tables, reference = {}, {}
    for index, layer in enumerate(LAYERS):
        count = int(hasher.primes[index].sum())
        generator = torch.Generator().manual_seed(layer + seed)
        # Exact BFP8 values: exponent 127 and magnitudes in [64, 127].
        # Vary sign, row and column so permutation and padding bugs are visible.
        data = torch.randint(64, 128, (count, 256), generator=generator, dtype=torch.uint8)
        data[:, 1::2] |= 128

        def fill(lo, hi, out):
            out[:, :16] = 127
            out[:, 16:] = data[lo:hi].numpy()

        table = DeviceTable(mesh, count, layer)
        table.load(fill)
        tables[layer] = table
        values = (data & 127).float() / 64
        values[:, 1::2] *= -1
        reference[layer] = values
    return tables, reference


def _shards(tensor):
    return [ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(tensor)]


pytestmark = pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(l1_small_size=24576),
            id="torus-xy-8x4",
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
        )
    ],
    indirect=True,
)


def _lookup(mesh, seed=0, *, serving_size=False):
    hasher = _hasher(serving_size)
    if serving_size:
        # Lookup never branches on table values. Allocate the serving address range;
        # correctness is checked separately using initialized, row-distinct tables.
        tables = {
            layer: DeviceTable(mesh, int(count), layer) for layer, count in zip(LAYERS, hasher.primes.sum((1, 2)))
        }
        reference = None
    else:
        tables, reference = _tables(mesh, hasher, seed)

    def allocate(width):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, width]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    stage = SimpleNamespace(mesh=mesh, tokens=allocate(160), preceding=allocate(16))
    lookup = EngramLookup(stage, hasher, tables)
    return lookup, hasher, reference


def _update(mesh, lookup, seed, count, *, prompt_starts=False):
    generator = torch.Generator().manual_seed(seed)
    # Distinct IDs per chip exercise all-to-all routing. The three preceding IDs
    # are in chronological order and precede the 160 local positions.
    prompts = torch.randint(lookup.vocab, (32, 163), generator=generator)
    if prompt_starts:
        for chip, prompt in enumerate(prompts):
            prompt[: chip % 4] = 0xFFFFFFFF
    context = torch.zeros(32, 16, dtype=torch.int32)
    context[:, :3] = prompts[:, :3]
    context[:, 3] = count
    for rows, dst in ((prompts[:, 3:], lookup.tokens), (context, lookup.preceding)):
        shards = [ttnn.from_torch(row[None].contiguous(), dtype=ttnn.uint32) for row in rows]
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, mesh.shape), dst)
    return prompts


def test_engram_galaxy(mesh_device, expect_error):
    """Validate mesh-wide routing, changing live counts, cache-hit rebinding, and replay."""
    mesh = mesh_device
    lookup, hasher, reference = _lookup(mesh)

    def check(prompts, count):
        for layer, output in lookup.out.items():
            actual = torch.stack(_shards(output)).reshape(32, 160, 24, 256)
            for chip, prompt in enumerate(prompts):
                live = int(count[chip]) if isinstance(count, torch.Tensor) else count
                if not 0 <= live <= 160:
                    live = 0
                expected = torch.zeros((160, 24, 256), dtype=reference[layer].dtype)
                # Derive the host n-grams from the actual prefix, independently of the
                # device sentinel. _reference_rows pads missing history with the compressed pad ID.
                present = prompt[prompt != 0xFFFFFFFF]
                indices = _reference_rows(hasher, present, layer)[-160:][:live]
                if live == 160:
                    pages = (indices % lookup.tables[layer].nc) // 64
                    assert (pages < 8).any() and (pages >= 8).any()
                expected[:live] = reference[layer][indices]
                assert_equal(expected, actual[chip], name=f"layer {layer}, chip {chip}", bitwise=True)

    prompts = _update(mesh, lookup, seed=0, count=160)
    lookup()
    check(prompts, 160)
    # Retain the first lookup so every caller buffer is new on a program-cache hit.
    previous = lookup
    entries = mesh.num_program_cache_entries()
    lookup, hasher, reference = _lookup(mesh, seed=1)
    prompts = _update(mesh, lookup, 7, 160)
    lookup()
    check(prompts, 160)
    assert previous.out[14].buffer_address() != lookup.out[14].buffer_address()
    assert mesh.num_program_cache_entries() == entries
    # Plan construction needs the full Galaxy. Keep the same table lengths when changing a bucket.
    for case, message in (
        ("zero-bucket", "Invalid Engram slot"),
        ("large-bucket", "Invalid Engram slot"),
        ("three-slots", "overlaps more than two slots"),
        ("empty-table", "Invalid Engram table length"),
    ):
        primes = list(lookup.primes)
        if case == "empty-table":
            primes[:24] = [0] * 24
        elif case == "zero-bucket":
            primes[1] += primes[0]
            primes[0] = 0
        elif case == "large-bucket":
            primes[0], primes[1], primes[2] = sum(primes[:3]) - 2, 1, 1
        else:
            # The first three slots all intersect owner zero, but no slot spans more than three owners.
            primes[6] += primes[0] - 1
            primes[7] += primes[1] - 1
            primes[0] = primes[1] = 1
        with expect_error(RuntimeError, message):
            ttnn.experimental.deepseek_prefill.engram_lookup(
                lookup.tokens,
                lookup.preceding,
                lookup.tmap,
                lookup.tables[1].tensor,
                lookup.tables[14].tensor,
                lookup.out[1],
                lookup.out[14],
                VOCAB,
                hasher.pad_id,
                primes,
                lookup.multipliers,
            )
    with ExitStack() as cleanup:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        cleanup.callback(ttnn.release_trace, mesh, trace)
        try:
            lookup()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        counts = torch.tensor(([0, 95, 96, 97, 160, 161] * 6)[:32])
        for seed, live in ((1, counts), (2, counts.flip(0))):
            prompts = _update(mesh, lookup, seed, live, prompt_starts=True)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            check(prompts, live)


def _upload(mesh, pages):
    def tensor(value, count):
        return ttnn.from_torch(
            torch.full((1, 1, count, PAGE_WORDS), value, dtype=torch.int32),
            device=mesh,
            dtype=ttnn.int32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    src, dest = tensor(13, pages), tensor(0, pages + 1)

    def run():
        return ttnn.experimental.deepseek_prefill.upload_engram_table(src, dest, 1)

    return run, dest


def test_engram_upload_offset(mesh_device):
    run, dest = _upload(mesh_device, 2)
    expected = torch.full((3, PAGE_WORDS), 13, dtype=torch.int32)
    first = ttnn.from_torch(
        torch.full((1, 1, 1, PAGE_WORDS), -7, dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.int32,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    ttnn.experimental.deepseek_prefill.upload_engram_table(first, dest, 0)
    expected[0].fill_(-7)
    run()
    for chip, shard in enumerate(_shards(dest)):
        assert_equal(expected, shard.reshape_as(expected), name=f"offset upload, chip {chip}", bitwise=True)


def test_engram_upload_is_deterministic(mesh_device):
    run, dest = _upload(mesh_device, 2)

    def snapshot():
        run()
        # The helper owns its returned snapshot; the caller keeps the upload destination.
        return ttnn.to_layout(ttnn.typecast(dest, ttnn.bfloat16), ttnn.TILE_LAYOUT)

    error = check_determinism(mesh_device, snapshot, lambda: TracedStep(mesh_device, snapshot))
    assert error is None, error


def test_engram_lookup_is_deterministic(mesh_device):
    lookup, _, _ = _lookup(mesh_device)
    _update(mesh_device, lookup, 1, 160)

    def snapshot():
        return [ttnn.typecast(out, ttnn.bfloat16) for out in lookup().values()]

    error = check_determinism(mesh_device, snapshot, lambda: TracedStep(mesh_device, snapshot))
    assert error is None, error


# 2026-12-24, 8x4 Blackhole Galaxy. Max-chip latency per dispatch, then median.
# Upload measures five isolated dispatches; lookup measures 15 back-to-back tile lookups.
# Five max-chip samples on each host, same upload, 8x4 Galaxy, 1.35 GHz.
# Local b06u08: 1,687,280 ns. Blaze SC1 job 159496734717: 1,589,336–1,608,521 ns.
UPLOAD_MEDIAN_NS = {"local": 1_687_280, "blaze_sc1": 1_598_899}
LOOKUP_MEDIAN_NS = 255_843
TIMING_MARGIN_FRACTION = 0.05
# Blackhole: ttnn/core/operation.cpp (512 decimal GB/s), tech_reports/CCLs/CCL_bandwidth.md
# (Blackhole Galaxy links run at 25 GB/s per direction). This XY torus uses two links per neighbor.
DRAM_BYTES_PER_NS = 512
LINK_BYTES_PER_NS = 25


def _dispatch_median(mesh, run, kernel, *, batch_size=1, batches=1):
    # Profile warmup in the same callback as the first measured dispatch. A device
    # synchronize alone does not drain the asynchronous realtime record receiver.
    warmup_count = 1

    def run_batch():
        for _ in range(warmup_count + batch_size):
            run()

    samples = []
    for _ in range(batches):
        _, records = profile_realtime_program(mesh, run_batch, collect_all=True)
        per_dispatch = {}
        for record in records:
            if any(kernel in name for name in record["kernel_sources"]):
                chips = per_dispatch.setdefault(record["runtime_id"], {})
                assert record["chip_id"] not in chips
                chips[record["chip_id"]] = record["duration_ns"]
        assert len(per_dispatch) == warmup_count + batch_size, (kernel, list(per_dispatch))
        for runtime_id in sorted(per_dispatch)[warmup_count:]:
            chips = per_dispatch[runtime_id]
            assert len(chips) == mesh.get_num_devices(), (kernel, chips)
            samples.append(max(chips.values()))
        warmup_count = 0
    logger.info("{} max-chip dispatch times (ns): {}", kernel, samples)
    return statistics.median(samples)


def _check_time(actual, expected):
    low, high = expected * (1 - TIMING_MARGIN_FRACTION), expected * (1 + TIMING_MARGIN_FRACTION)
    logger.info("Measured {:.0f} ns; expected band [{:.0f}, {:.0f}] ns", actual, low, high)
    assert low <= actual <= high, f"measured {actual:.0f} ns outside [{low:.0f}, {high:.0f}] ns"


@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes device timing.")
@skip_with_llk_assert("LLK instrumentation changes device timing.")
def test_engram_upload_performance(mesh_device):
    require_realtime_profiler("Engram upload")
    # One full upload block per chip (524,288 rows); setup is outside device timing.
    pages = (1 << 19) // 64
    spec = ttnn.TensorSpec([1, 1, pages, PAGE_WORDS], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    source = ttnn.allocate_tensor_on_device(spec, mesh_device)
    dest = ttnn.allocate_tensor_on_device(spec, mesh_device)

    def run():
        return ttnn.experimental.deepseek_prefill.upload_engram_table(source, dest, 0)

    actual = _dispatch_median(mesh_device, run, "engram_lookup/device/kernels/dataflow/upload.cpp", batches=5)
    dram_bytes = 2 * pages * PAGE_WORDS * 4  # one DRAM read and write per chip, zero Ethernet traffic
    floor_ns = dram_bytes / DRAM_BYTES_PER_NS
    logger.info("Upload {} B/chip, DRAM floor {:.0f} ns, {:.1%} of peak", dram_bytes, floor_ns, floor_ns / actual)
    lane = os.environ.get("DSV41_ENGRAM_PERF_LANE", "local")
    _check_time(actual, UPLOAD_MEDIAN_NS[lane])


def _lookup_traffic(prompts, hasher):
    # histogram[requester, owner] counts requests across both layers, including local hits.
    chips = len(prompts)
    histogram = torch.zeros(chips, chips, dtype=torch.int64)
    for index, layer in enumerate(hasher.layer_ids):
        rows_per_owner = (int(hasher.primes[index].sum()) + chips - 1) // chips
        for chip, prompt in enumerate(prompts):
            rows = _reference_rows(hasher, prompt, layer)[3:]
            histogram[chip] += torch.bincount(rows.flatten() // rows_per_owner, minlength=chips)
    requested, served = histogram.sum(1), histogram.sum(0)
    # Scheduled payload: the reader stages each table row in a 320-byte window. Each requester
    # writes/reads those windows in its inbox, then writes 272 packed B per output row.
    # Each owner receives four 704-byte lists per requester, reads them once and returns two 64-byte signals.
    req, done = 4 * 704, 2 * 64
    dram = 320 * served + (2 * 320 + 272) * requested + chips * (2 * req + done)
    # Directed payload includes requests to owners and replies from owners. A local hit uses no Ethernet.
    wire = histogram.T * 320 + req + done
    wire.fill_diagonal_(0)
    coords = torch.arange(chips)
    dy = (coords[:, None] // 4 - coords[None, :] // 4).abs()
    dx = (coords[:, None] % 4 - coords[None, :] % 4).abs()
    hops = torch.minimum(dy, 8 - dy) + torch.minimum(dx, 4 - dx)
    # Any distribution needs at least the hottest chip's injection/ejection time and the sum of
    # shortest-route byte-hops divided by all directed links. Header bytes and link contention are excluded.
    port_bw = 4 * 2 * LINK_BYTES_PER_NS
    fabric_ns = max(int(wire.sum(1).max()), int(wire.sum(0).max()), int((wire * hops).sum()) / chips) / port_bw
    return int(dram.max()), int(histogram.diag().sum()), int(wire.sum()), int((wire * hops).sum()), fabric_ns


@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes device timing.")
@skip_with_llk_assert("LLK instrumentation changes device timing.")
def test_engram_lookup_performance(mesh_device):
    require_realtime_profiler("Engram lookup")
    lookup, hasher, _ = _lookup(mesh_device, serving_size=True)
    logger.info(
        "Serving table geometry (rows, pages per chip): {}", [(t.num_rows, t.pages) for t in lookup.tables.values()]
    )
    prompts = _update(mesh_device, lookup, 1, 160)
    actual = _dispatch_median(mesh_device, lookup, "engram_lookup/device/kernels/dataflow/plan.cpp", batch_size=15)
    dram, local, wire, byte_hops, fabric_ns = _lookup_traffic(prompts, hasher)
    dram_ns = dram / DRAM_BYTES_PER_NS
    # Ledger covers the staged payload and exchange. Perfect overlap excludes hash/pack core time,
    # token-map reads, headers, synchronization, and packets competing for a link.
    logger.info(
        "Lookup max-chip DRAM {} B ({:.0f} ns, {:.1%}); {} mesh-local rows, {} remote payload B, "
        "{} byte-hops ({:.0f} ns, {:.1%}); overlapped floor {:.0f} ns ({:.1%})",
        dram,
        dram_ns,
        dram_ns / actual,
        local,
        wire,
        byte_hops,
        fabric_ns,
        fabric_ns / actual,
        max(dram_ns, fabric_ns),
        max(dram_ns, fabric_ns) / actual,
    )
    _check_time(actual, LOOKUP_MEDIAN_NS)
