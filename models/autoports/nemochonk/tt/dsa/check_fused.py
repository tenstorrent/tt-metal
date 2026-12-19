# SPDX-License-Identifier: Apache-2.0
"""Compare index-key schedules on the complete decode layers at sparse positions."""

import argparse
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from .. import key_bursts, kv_order
from ..attention import Attention, upload
from ..check_dense import check
from ..dense import Exchange, flat, ring
from ..dispatch import DEFAULT_RING_KIB, worker_l1_size
from ..mixer import Mixer
from ..page_order import LAYOUTS, index_pages
from ..probe import traced_us
from . import cache as kv_format
from .check import cache_rows, extend, pack_cache, projections, unpack_rows
from .projection import channel


def checked_rows(host, expected, touched, packed):
    """Verify all inactive and untouched bytes and retain the active writes for comparison."""
    if packed:
        assert host.dtype == torch.int32 and host.shape[1] == 272
        host = cache_rows(host)
    assert host.shape == expected.shape and host.dtype == expected.dtype
    writes = host[touched].clone()
    values = unpack_rows(writes) if packed else writes
    assert torch.isfinite(values).all() and values.abs().amax(dim=1).gt(0).all()
    host[touched] = 0
    assert torch.equal(host.view(torch.int16), expected.view(torch.int16))
    return writes.view(torch.int16)


def run(mesh, args, order=None):
    results = {}
    torch.manual_seed(27)
    i = args.layer
    ckpt = Checkpoint(snapshot_path())
    layer = Mixer(mesh, ckpt, i, Attention, readers=3)
    if args.profile:
        assert args.batch in (1, 16)
        layer.stage.index_timing = ttnn.empty(
            [88, 16],
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    layer.stage.chronological = any(mode.startswith("tp") for mode in args.modes)
    if args.batch == 1:
        boundary = Exchange(mesh)
    else:
        from ..batch.mixer import bind_mixer
        from ..batch.wide import Boundary

        boundary = Boundary(mesh)
    gold = torch.load(args.goldens / f"layer_{i:02d}.pt", map_location="cpu", weights_only=True, mmap=True)

    def w(key):
        return ckpt(f"layers.{i}.attention." + key)

    def staged(data):
        host = ttnn.from_torch(
            data,
            dtype=ttnn.int32 if data.dtype == torch.int32 else ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        return ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    q, kv, _, ik, _ = projections(gold["attention_input"], w)
    active = args.batch - args.inactive
    assert active > 0 and 0 <= args.inactive < args.batch
    pages = max(args.positions) // 32 + 1
    slots = 32 * pages
    perm = torch.randperm(pages)
    if order is not None:
        assert pages == 32768 and args.batch == 1
        print("page layout", order, flush=True)
        if order != "shuffled":
            perm = index_pages(order, pages).roll(-1)
    elif args.linear_pages:
        # Keep identical RNG consumption and start at physical page one.
        perm = torch.arange(pages).roll(-1)
    all_pages = perm[None] + pages * torch.arange(args.batch)[:, None]
    table = upload(mesh, F.pad(all_pages, (0, -pages % 16)).int())
    inv = perm.argsort()

    def shuffled(data):
        rows = extend(data, slots)[:slots].bfloat16().view(pages, 32, -1)
        return rows[inv].flatten(0, 1).repeat(args.batch, 1)

    physical = shuffled(kv)
    cache = staged(pack_cache(physical) if args.compressed else physical)
    del physical
    keys = shuffled(ik)
    indices = {False: staged(keys)}
    if kv_format.TILED_INDEX:
        indices[True] = staged(kv_format.pack_index(keys))
    del keys
    # Descending positions keep cache writes out of the next iteration's past.
    for p in sorted(args.positions, reverse=True):
        assert 0 <= p < slots
        positions = (p - torch.arange(args.batch, dtype=torch.int32)).clamp_min(0)
        row = positions.long() % len(q)
        touched = (all_pages[torch.arange(args.batch), positions // 32] * 32 + positions % 32).long()
        positions[active:] = -1
        pos = upload(mesh, F.pad(positions[None], (0, 16 - args.batch), value=-1))
        if args.batch == 1:
            res = flat(mesh, 9, gold["input"][row[0]])
            out = flat(mesh, 9)
        else:
            res = boundary.alloc(9, gold["input"][row])
            out = boundary.residuals[1]

        def bind(site):
            if args.batch == 1:
                return layer.bind(boundary, site, res, out)
            return bind_mixer(layer, boundary, site, res, out, args.batch)

        reference = None
        cache_reference = None
        id_reference = None
        if args.check_cache or args.check_packed_cache:
            # Use the same synthetic extension across every schedule.
            poisoned = [shuffled(data).index_fill_(0, touched, 0) for data in (kv, ik)]
            if args.check_packed_cache:
                poisoned[0] = pack_cache(poisoned[0])
                expected_rows = [cache_rows(poisoned[0]), poisoned[1]]
            else:
                expected_rows = poisoned
        for (
            mode,
            tiled,
            schedule,
            projection,
            queue,
            histogram,
            probability,
            network,
            prefetch,
            burst,
            pv,
            wave,
            pipeline,
            batch_digits,
            scan_trial,
            index_lead,
            tall_projection,
            batch_return,
            batch_index,
            phase,
        ) in product(
            args.modes,
            indices,
            args.schedules,
            args.dsa_projection,
            args.weight_queues,
            args.histogram,
            args.probability,
            args.key_networks,
            args.ahead_pages if args.batch == 1 else args.prefetch_keys,
            args.key_bursts,
            args.projection_vc,
            args.key_waves,
            args.kv_pipeline,
            args.batch_digits,
            args.scan_trial,
            (None, (0, 16384), (0, 4096), (32, 4096), (64, 4096)) if args.index_lead else (None,),
            args.tall_projection,
            args.batch_return,
            args.batch_index,
            args.kv_phase,
        ):
            if any(args.kv_phase):
                print("KV page phase", phase, flush=True)
            layer.stage.batch_return = batch_return
            if any(args.batch_return):
                print("batch return", batch_return, flush=True)
            layer.stage.tall_projection = tall_projection
            if any(args.tall_projection):
                print("tall projection depth", tall_projection, flush=True)
            if any(args.batch_index):
                # All variants including mask zero use the release settings.
                layer.stage.overlap_bins = layer.stage.compact_bins = True
                layer.stage.batch_return = 15
                layer.stage.tall_projection = 4
                layer.stage.batch_index = batch_index
                print("batch index", batch_index, "tall 4 return 15 prefetch", 12 if batch_index & 4 else 8, flush=True)
                if args.batch_ids:
                    layer.stage.batch_selected = upload(mesh, torch.full((16, 2048), -1, dtype=torch.int32))
            layer.stage.index_lead = index_lead
            if args.index_lead:
                print("Index overlap (early W2 tiles, late packet bytes)", index_lead, flush=True)
                layer.stage.index_selected = upload(mesh, torch.full((1, 2048), -1, dtype=torch.int32))
            layer.stage.scan_trial = scan_trial
            if any(args.scan_trial):
                print("scan trial", scan_trial, flush=True)
            layer.stage.batch_digits = batch_digits
            if any(args.batch_digits):
                print("batch digits", batch_digits, flush=True)
            layer.stage.kv_pipeline = pipeline
            if any(args.kv_pipeline):
                print("KV pipeline", pipeline, flush=True)
            layer.stage.key_wave = wave
            if len(args.key_waves) > 1:
                print("key wave", wave, flush=True)
            layer.stage.projection_vc = pv
            if any(args.projection_vc):
                print(
                    "projection VC",
                    pv,
                    [(c.x, c.y, channel(pv, b, r, vc)) for c, b, r, vc in layer.assignments],
                    flush=True,
                )
            layer.stage.key_burst = burst
            print("key burst KiB", burst, flush=True)
            layer.stage.prefetch_keys = prefetch
            if not any(args.batch_index):
                print("prefetch keys", prefetch, flush=True)
            layer.stage.key_network = network
            print("key network", network, "linear pages", args.linear_pages, flush=True)
            layer.stage.probability = probability
            print("probability", probability, flush=True)
            layer.stage.histogram = histogram
            if not any(args.batch_index):
                print("histogram", histogram, flush=True)
            depth, credits = map(int, queue.split(","))
            layer.stage.single_depth, layer.stage.single_credits = depth, credits
            print("weight queue", queue, flush=True)
            layer.stage.single_projection = projection
            layer.stage.batch_mode = schedule
            layer.stage.index_mode = mode
            if burst != 1:
                assert not tiled and (args.check_cache or args.check_packed_cache)
                kv_pages, index_buffer = staged(poisoned[0]), staged(key_bursts.pack(poisoned[1], burst))
            elif args.check_packed_cache:
                assert args.compressed and not tiled
                kv_pages, index_buffer = (staged(a) for a in poisoned)
            elif args.check_cache:
                # A fresh allocation for each schedule prevents a previous
                # program's writes from hiding a missing remote publication.
                assert not (tiled or args.compressed)
                kv_pages = staged(kv_order.permute(poisoned[0]) if phase else poisoned[0])
                index_buffer = staged(poisoned[1])
            else:
                kv_pages, index_buffer = cache, indices[tiled]
            layer.stage.cache = (pos, table, kv_pages, index_buffer, 32)
            with patch.object(kv_format, "TILED_INDEX", tiled), patch.object(kv_format, "KV_PHASE", bool(phase)):
                op, x, update = bind(0)
                other, _, _ = bind(1)
            us = traced_us(mesh, lambda: (op(), other()), group=2 if p > 131072 else 8) / 2
            print(
                f"DSA layer={i} B{args.batch} pos={p} mode={mode} schedule={schedule} projection={projection} compressed={args.compressed} tiled={tiled} us={us:.3f}"
            )
            if args.profile:
                marks = torch.stack(
                    [ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(layer.stage.index_timing)]
                )

                def show(title, data):
                    us = data.flatten(0, 1).float() / 1350
                    assert (us >= 0).all()
                    print(title, "p50", us.median(0).values.tolist(), "max", us.amax(0).tolist())

                if args.batch == 1:
                    show(
                        "us per core: projections + table, scores, local select, TP wait, global select, attention, total",
                        marks[:, :64, :7],
                    )
                    if mode.endswith(("_digits", "_stream", "_bitmap")) or mode in (
                        "tp_bitmap_pad",
                        "tp_ordinal",
                        "dual_prefix",
                        "dual_query",
                        "dual_group",
                        "dual_tags",
                        "group_tags",
                    ):
                        show(
                            "us per core: histogram, filter, distribute, QK, logits and softmax, PV, reduce, score wait",
                            marks[:, :64, 7:15],
                        )
                else:
                    details = (
                        "select(hist, refine, distribute), AV(logits, softmax, probabilities, PV, transpose, reduce)"
                        if mode.startswith("heads")
                        else "3x(wait, receive to QK, AV)"
                    )
                    show(
                        f"attention us: inputs, scan, select, QK, AV, subtotal, {details}, total",
                        marks[:, :64],
                    )
                if any(args.batch_index):
                    # Keep worker spans correlated across phases and report
                    # each user group separately to detect rank or norm skew.
                    times = marks[:, :64, :5].cumsum(dim=2).reshape(4, 4, 16, 5)
                    for group in range(4):
                        show(f"group {group} cumulative inputs, scores, IDs, QK, output", times[:, group])
                for label, region in (
                    ("raw", slice(64, 80)),
                    ("normalized", slice(80, 86)),
                    ("key", slice(86, 88)),
                ):
                    intervals = marks[:, region, :11].diff(dim=2) % (1 << 32)
                    show(f"{label} projection us: 2x(wait, norm, gather, matmul, output)", intervals)
                    show(f"{label} time to W1 and W2 completion", intervals.cumsum(dim=2)[:, :, [4, 9]])
                if any(args.projection_vc):
                    intervals = marks[:, 64:88, :11].diff(dim=2) % (1 << 32)
                    totals = intervals.cumsum(dim=2)[:, :, [4, 9]].float() / 1350
                    print("projection W1 us rank and reader", totals[:, :, 0].round().int().tolist())
                    print("projection W2 us rank and reader", totals[:, :, 1].round().int().tolist())
            assert check("normalized", x, gold["attention_input"][row])
            if args.index_lead:
                ids = torch.stack(
                    [ttnn.to_torch(t).flatten() for t in ttnn.get_device_tensors(layer.stage.index_selected)]
                )
                assert ids.shape == (4, 2048) and torch.equal(ids, ids[:1].expand_as(ids))
                if p >= 2048:
                    assert ids[0].unique().numel() == 2048 and 0 <= ids.min() and ids.max() <= p
                else:
                    assert (ids == -1).all()
                if id_reference is None:
                    id_reference = ids
                else:
                    assert torch.equal(ids, id_reference)
                print("verified ordered B1 index IDs", p, index_lead, flush=True)
            if args.batch_ids:
                ids = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(layer.stage.batch_selected)])
                assert ids.shape == (4, 16, 2048)
                for rank in range(4):
                    for user, absolute in enumerate(positions.tolist()):
                        selected = ids[rank, user]
                        if user // 4 == rank and absolute >= 2048:
                            assert (
                                selected.unique().numel() == 2048 and 0 <= selected.min() and selected.max() <= absolute
                            )
                        else:
                            assert (selected == -1).all()
                if id_reference is None:
                    id_reference = ids
                else:
                    assert torch.equal(ids, id_reference)
                print("verified ordered B16 index IDs", p, batch_index, flush=True)
            if p < len(q):
                assert check("update", update, gold["attention_output"][row[:active]])
            if args.check_cache or args.check_packed_cache:
                published = []
                for index, tensor in enumerate((kv_pages, index_buffer)):
                    for chip in ttnn.get_device_tensors(tensor):
                        host = ttnn.to_torch(chip)
                        if phase and index == 0:
                            host = kv_order.permute(host)
                        published.append(
                            checked_rows(
                                key_bursts.unpack(host, burst) if index == 1 else host,
                                expected_rows[index],
                                touched[:active],
                                args.check_packed_cache and index == 0,
                            )
                        )
                if cache_reference is None:
                    cache_reference = published
                else:
                    torch.testing.assert_close(published, cache_reference, atol=0, rtol=0)
                print("verified KV and index writes", active, "active lanes")
            values = torch.stack(
                [
                    ring.tile_rows_to_flat(ttnn.to_torch(t), args.batch * 3 * 3072).float()
                    for t in ttnn.get_device_tensors(out)
                ]
            )
            assert values.isfinite().all() and torch.equal(values, values[:1].expand_as(values))
            current = ring.tile_rows_to_flat(
                ttnn.to_torch(ttnn.get_device_tensors(update)[0]), args.batch * 3072
            ).float()
            if args.index_lead or any(args.batch_index):
                update_bits = current.contiguous().view(torch.int32)
                assert current.isfinite().all()
                for t in ttnn.get_device_tensors(update)[1:]:
                    other_update = ring.tile_rows_to_flat(ttnn.to_torch(t), args.batch * 3072).float()
                    assert torch.equal(other_update.contiguous().view(torch.int32), update_bits)
            if reference is None:
                reference = values, current
                results[p] = reference
            else:
                torch.testing.assert_close((values, current), reference, atol=0, rtol=0)
                if args.index_lead or any(args.batch_index):
                    for actual, expected in zip((values, current), reference):
                        assert torch.equal(
                            actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)
                        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--positions", nargs="+", type=int, default=[511, 4096, 32768])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=(
            "base",
            "packed",
            "window",
            "dual",
            "dual_filter",
            "dual_prefix",
            "dual_query",
            "dual_group",
            "dual_tags",
            "group_tags",
            "dual_digits",
            "group_digits",
            "tag_digits",
            "all_digits",
            "all_stream",
            "tp",
            "shared",
            "tp_shared",
            "owners",
            "heads",
            "heads_filter",
            "heads_tag",
            "heads_bins",
            "heads_pair",
            "owners_filter",
            "tp_filter",
            "tp_filter_dual",
            "tp_digits",
            "tp_stream",
            "tp_bitmap",
            "tp_bitmap_pad",
            "tp_ordinal",
            "tp_stream_bitmap",
            "tp_dual",
            "tp_pair",
            "tp_both",
        ),
        default=["window", "dual"],
    )
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--schedules", nargs="+", type=int, choices=(0, 1, 2), default=[Attention.batch_mode])
    parser.add_argument(
        "--tall-projection",
        type=int,
        nargs="+",
        choices=(0, 4, 6, 8),
        default=[0],
        help="B16 projection weight depth with one 16-row group. Start with zero for the two-group control.",
    )
    parser.add_argument("--projection-vc", nargs="+", type=int, choices=range(13), default=[0])
    parser.add_argument("--dsa-projection", nargs="+", type=int, choices=(0, 1, 2, 3))
    parser.add_argument(
        "--weight-queues",
        nargs="+",
        default=[f"{Attention.single_depth},{Attention.single_credits}"],
        help="Projection depth,credits pairs. Credits 0 uses the original double buffer.",
    )
    parser.add_argument("--histogram", nargs="+", type=int, choices=range(5), default=[Attention.histogram])
    parser.add_argument("--probability", type=int, nargs="+", choices=range(4), default=[Attention.probability])
    parser.add_argument("--batch-digits", type=int, nargs="+", choices=range(3), default=[0])
    parser.add_argument("--index-lead", action="store_true", help="Compare concurrent B1 index key and query reads")
    parser.add_argument(
        "--scan-trial",
        type=int,
        nargs="+",
        choices=range(8),
        default=[0],
        help="Bit mask for page table relays (1), W2 after scan (2, B1 only), and stripe unpack (4).",
    )
    parser.add_argument(
        "--batch-return",
        type=int,
        nargs="+",
        choices=range(16),
        default=[0],
        help="B16 duplex probability/PV (1), paired TP reads (2), W2 row relays (4), projection packet state (8).",
    )
    parser.add_argument(
        "--batch-index",
        type=int,
        nargs="+",
        choices=range(8),
        default=[0],
        help="B16 tall 4, return 15. Delay W2 (1), prefetch before key norm (2), twelve lookahead pages (4).",
    )
    parser.add_argument("--batch-ids", action="store_true", help="Verify ordered IDs during --batch-index")
    parser.add_argument("--kv-pipeline", type=int, nargs="+", choices=range(8), default=[0])
    parser.add_argument("--key-waves", type=int, nargs="+", choices=(1, 2, 4), default=[1])
    parser.add_argument("--key-bursts", type=int, nargs="+", choices=key_bursts.WIDTHS, default=[1])
    parser.add_argument("--ahead-pages", type=int, nargs="+", choices=range(17), default=[0])
    parser.add_argument("--prefetch-keys", type=int, nargs="+", choices=range(17), default=[0])
    parser.add_argument("--key-networks", type=int, nargs="+", choices=range(8), default=[0])
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--linear-pages", action="store_true")
    layouts.add_argument("--page-orders", nargs="+", choices=(*LAYOUTS, "shuffled"))
    parser.add_argument("--inactive", type=int, default=0)
    cache_checks = parser.add_mutually_exclusive_group()
    cache_checks.add_argument("--check-cache", action="store_true")
    cache_checks.add_argument("--check-packed-cache", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument("--kv-phase", type=int, choices=(0, 1), nargs="+", default=[0])
    args = parser.parse_args()
    if any(args.kv_phase) and (args.kv_phase[0] or not args.check_cache or args.compressed or args.key_bursts != [1]):
        parser.error("--kv-phase requires a leading 0, BF16 --check-cache and default key bursts")
    if args.batch_ids and not any(args.batch_index):
        parser.error("--batch-ids requires --batch-index")
    if any(args.batch_index) and (
        args.batch_index[0]
        or args.batch != 16
        or args.modes != ["heads_bins"]
        or args.schedules != [2]
        or not args.check_cache
        or not args.profile
        or max(args.positions) >= 245760
        or any(
            args.batch_return
            + args.tall_projection
            + args.kv_pipeline
            + args.prefetch_keys
            + args.histogram
            + args.batch_digits
            + args.scan_trial
            + args.kv_phase
        )
    ):
        parser.error(
            "Use --batch-index 0 N with --batch 16 --modes heads_bins --schedules 2 --check-cache --profile "
            "below 245760 and no other schedule overrides"
        )
    if any(args.batch_return) and (
        args.batch_return[0]
        or args.batch != 16
        or args.modes != ["heads_bins"]
        or args.schedules != [2]
        or not args.check_cache
        or not args.profile
    ):
        parser.error("Use --batch-return 0 N with --batch 16 --modes heads_bins --schedules 2 --check-cache --profile")
    if any(args.tall_projection) and (
        args.tall_projection[0]
        or args.batch != 16
        or args.modes != ["heads_bins"]
        or args.schedules != [2]
        or not args.check_cache
        or not args.profile
    ):
        parser.error(
            "Use --tall-projection 0 N with --batch 16 --modes heads_bins --schedules 2 --check-cache --profile"
        )
    if args.index_lead and (
        args.batch != 1
        or args.modes != ["all_digits"]
        or args.dsa_projection != [2]
        or args.weight_queues != ["6,4"]
        or any(args.scan_trial + args.ahead_pages + args.key_networks)
        or args.key_bursts != [1]
        or not args.profile
        or not args.check_cache
        or max(args.positions) >= 131072
    ):
        parser.error(
            "Use --index-lead with B1 --modes all_digits --dsa-projection 2 "
            "--weight-queues 6,4 --profile --check-cache at positions below 131072"
        )
    if any(args.scan_trial):
        if args.scan_trial[0] or not args.check_cache or not args.profile or max(args.positions) >= 131072:
            parser.error("Use --scan-trial 0 N with --check-cache --profile at positions below 131072")
        if args.batch == 1:
            if args.modes != ["all_digits"] or args.dsa_projection != [2]:
                parser.error("B1 scan trials require --modes all_digits --dsa-projection 2")
        elif args.batch != 16 or args.modes != ["heads_bins"] or set(args.scan_trial) - {0, 1, 4, 5}:
            parser.error("Use --scan-trial 0 1 4 5 for --batch 16 --modes heads_bins")
    if any(args.kv_pipeline) and (
        args.kv_pipeline[0] or args.modes != ["heads_bins"] or args.batch != 16 or not args.check_cache
    ):
        parser.error("Use --kv-pipeline 0 N with --modes heads_bins --batch 16 --check-cache")
    if any(w != 1 for w in args.key_waves) and (
        args.batch != 1
        or args.key_waves[0] != 1
        or set(args.modes) - {"tp_bitmap_pad", "tp_ordinal"}
        or not (args.check_cache or args.check_packed_cache)
    ):
        parser.error("Use --key-waves 1 2 4 with B1 padded bitmap, normal or ordinal, and KV checks")
    if any(args.projection_vc) and (
        args.batch != 1
        or args.dsa_projection != [2]
        or args.projection_vc[0]
        or not args.profile
        or not (args.check_cache or args.check_packed_cache)
    ):
        parser.error("Use --projection-vc 0 N with --dsa-projection 2 --profile and KV checks for B1")
    if args.key_bursts != [1] and (
        args.key_bursts[0] != 1 or args.batch != 1 or not (args.check_cache or args.check_packed_cache)
    ):
        parser.error("Key bursts require B1, KV publication checks, and a leading 1 KiB control")
    if (
        any(args.histogram)
        and args.batch != 1
        and (args.histogram[0] or args.modes != ["heads_bins"] or args.batch != 16 or not args.check_cache)
    ):
        parser.error("Use --histogram 0 N with --check-cache --modes heads_bins --batch 16")
    if any(args.batch_digits) and (
        args.batch_digits[0] or args.modes != ["heads_bins"] or args.batch != 16 or not args.check_cache
    ):
        parser.error("Use --batch-digits 0 N with --check-cache --modes heads_bins --batch 16")
    if args.batch == 1 and 4 in args.histogram:
        parser.error("Histogram schedule 4 requires batch 16")
    if any(args.ahead_pages) and (
        args.ahead_pages[0] or args.modes != ["all_digits"] or args.batch != 1 or not args.check_cache
    ):
        parser.error("Use --ahead-pages 0 N with --check-cache --modes all_digits --batch 1")
    if any(args.prefetch_keys) and (args.prefetch_keys[0] or args.modes != ["heads_bins"] or args.batch != 16):
        parser.error("Use --prefetch-keys 0 N with --modes heads_bins --batch 16")
    if args.check_cache and args.compressed:
        parser.error("--check-cache requires BF16 KV, use --check-packed-cache with --compressed")
    if args.check_packed_cache and not args.compressed:
        parser.error("--check-packed-cache requires --compressed")
    if args.batch != 1 and any(args.probability):
        parser.error("Alternate probability distribution is B1 only")
    if args.batch != 1 and args.weight_queues != [f"{Attention.single_depth},{Attention.single_credits}"]:
        parser.error("Explicit projection queues apply to B1")
    if args.dsa_projection is None:
        args.dsa_projection = [Attention.single_projection if args.batch == 1 else 0]
    assert args.batch == 1 or not any(args.dsa_projection)
    assert (
        not {"owners", "owners_filter", "heads_pair", "heads_tag", "heads_bins"}.intersection(args.modes)
        or args.batch == 16
    )
    assert not {"heads", "heads_filter"}.intersection(args.modes) or args.batch in (4, 8, 16)
    assert args.batch == 1 or not set(args.modes) & {
        "dual_filter",
        "dual_prefix",
        "dual_query",
        "dual_group",
        "dual_tags",
        "group_tags",
        "dual_digits",
        "group_digits",
        "tag_digits",
        "all_digits",
        "all_stream",
        "tp",
        "tp_shared",
        "shared",
        "tp_dual",
        "tp_pair",
        "tp_both",
        "tp_filter",
        "tp_filter_dual",
        "tp_digits",
        "tp_stream",
        "tp_bitmap",
        "tp_bitmap_pad",
        "tp_ordinal",
        "tp_stream_bitmap",
    }
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        baseline = None
        for order in args.page_orders or [None]:
            outputs = run(mesh, args, order)
            if baseline is None:
                baseline = outputs
            else:
                torch.testing.assert_close(outputs, baseline, atol=0, rtol=0)
                print("identical layer outputs across page orders", order, flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
