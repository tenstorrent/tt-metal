# SPDX-License-Identifier: Apache-2.0
"""Compare a large GDP trace and equivalent separate window replays bit for bit."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, gdp, snapshot_path, write
from ...reference.value_columns import shadow_source_columns
from ..dispatch import DEFAULT_RING_KIB, worker_l1_size
from ..mixer import GDP, Mixer
from ..probe import traced_us
from ..runtime import Runtime
from .check import verify
from .check_connection import upload
from .connection import Exchange
from .mixer import WINDOW, ProjectionPair, allocate
from .prefill_op import CADENCE_ROWS, PROFILE_ROWS, STALL_ROWS


def report_cadence(us, rank, stamps, tp_profile, wave_w1=False):
    """Compare last completions, retaining the individual 64-row wave times for dependency analysis."""
    workers = len(stamps)
    events = us[STALL_ROWS : STALL_ROWS + 68 * 28].reshape(68, 7, 64)
    extra = us[STALL_ROWS + 68 * 28 : STALL_ROWS + 68 * 28 + workers * 8].reshape(workers, 4, 32)

    def timeline(name, names, samples):
        assert samples.shape[1] == len(names.split())
        assert (samples.diff(dim=1) >= 0).all(), (rank, name)
        assert samples.min() > -100 and samples.max() < 100000, (rank, name)
        last = samples.amax(0).T
        steady = last[len(last) // 8 : -len(last) // 8]
        gaps = steady.diff(dim=1).mean(0)
        period = steady[:, -1].diff().mean()
        print(
            f"rank {rank} {name} mean period {period:.3f} us between events {names}",
            (gaps * 100).round().div(100).tolist(),
        )
        print(f"rank {rank} {name} latest us", (last * 10).round().div(10).tolist())

    timeline("entry64", "start mixed released", events[:32, :3])
    if wave_w1:
        # Same capacity as 10 × 32. The next start follows the barrier,
        # with the loop exit in summary field 5 for the final wave.
        stamps = torch.cat([stamps, extra], dim=1).reshape(workers, 5, 64)
        release = torch.cat([stamps[:, :1, 1:], us[:workers, 5, None, None]], dim=2)
        stamps = torch.cat([stamps, release], dim=1)
        timeline("W1_64", "start ready fetched computed written released", stamps)
    else:
        timeline(
            "W1_128",
            "start ready local paired second_pair last_read prefetched computed written released",
            torch.cat([stamps[:, :2], extra, stamps[:, 2:]], dim=1),
        )
    timeline("W2_64", "start scan_ready fetched packed0 packed1 written released", events[32:64])
    if tp_profile:
        timeline("pull64", "start ready first last", events[64:66, :4])
        timeline("send64", "start credit heartbeat first last", events[66:68, :5])
    timeline("exit64", "start first second written", events[:32, 3:])
    return stamps


def report(tape, workers, detail, rows, tp_profile=False, wave_w1=False):
    """Time the last worker at each quarter and the critical path of each 128-row panel."""
    panels = rows // 128
    panel_ids = torch.arange(panels)
    pages = panels // 16
    for rank, t in enumerate(ttnn.get_device_tensors(tape)):
        raw = ttnn.to_torch(t).long()
        us = ((raw - raw[0, 0] + 2**31) % 2**32 - 2**31).double() / 1350
        us -= us[48:80, 0].min()
        if tp_profile:
            # Pages 80–83 contain both timestamps and accumulated cycles.
            # Pull and publication run concurrently on each sender.
            for link in range(2):
                writer, reader = us[80 + link], us[82 + link]
                w = raw[80 + link, 4:7].double() / 1350
                r = raw[82 + link, 2:4].double() / 1350
                issue = writer[2] - writer[1] - w.sum()
                read = reader[1] - reader[0] - r.sum()
                quarters = torch.cat((writer[8:12], writer[2:3])).diff() / (panels / 4)
                print(
                    f"rank {rank} link {link} us per 128 rows pull [W2 wait,CB15 wait,read+other]",
                    (torch.cat((r, read[None])) * (100 / panels)).round().div(100).tolist(),
                    "publish [heartbeat+credit,CB15 wait,barrier,send+other]",
                    (torch.cat((w, issue[None])) * (100 / panels)).round().div(100).tolist(),
                    "publish by quarter",
                    quarters.mul(100).round().div(100).tolist(),
                    "open+register/close us",
                    (writer.diff()[[0, 2]] * 100).round().div(100).tolist(),
                )
        phases = [
            us[48:80, 4:8],  # normalized
            us[:workers, 7:11],  # projection into the recurrence
            us[88:94, 0:4],  # scanner
            us[96:128, 1:5],  # projection out of the recurrence
            us[48:80, 8:12],  # TP receive plus residual
        ]
        if len(us) == STALL_ROWS:
            # Microseconds per physical 128-row panel. UNPACK and BRISC
            # operate concurrently. Their counter totals are independent.
            load = raw[PROFILE_ROWS : PROFILE_ROWS + workers, :10].double() / (panels * 1350)
            for label, sample in (("mean", load.mean(0)), ("max", load.amax(0))):
                print(
                    f"rank {rank} W1 stalls {label} first weight/later weight/helper/partner, IO reserve/helper/ready/partner/notify, first X us",
                    (sample * 100).round().div(100).tolist(),
                )
            print(
                f"rank {rank} W1 per-worker later weight/helper/partner us",
                (load[:, 1:4] * 10).round().div(10).tolist(),
            )
        if len(us) >= PROFILE_ROWS:
            stamps = us[128 : 128 + 6 * workers * pages].reshape(workers, 6, panels)
            if len(us) == CADENCE_ROWS:
                stamps = report_cadence(us, rank, stamps, tp_profile, wave_w1)
            # Report the worker whose last output write landed latest
            # on each panel. The barrier re-synchronizes them afterwards.
            final = stamps[:, 4].argmax(0)
            elapsed = stamps.diff(dim=1)[final, :, torch.arange(len(final))]
            print(
                f"rank {rank} W1 per {64 if wave_w1 else 128} rows entry/fetch/compute wait/write/sync us",
                (elapsed * 10).round().div(10).tolist(),
                "workers",
                final.tolist(),
            )
            if detail:
                # The two helper data movement processors overlap. Counts
                # are averages over all panels and 32 workers, in microseconds.
                waits = torch.cat((raw[48:80, 12:16], raw[96:128, 13:16]), 1).double() / (panels * 1350)
                print(
                    f"rank {rank} mean helper waits per 128 rows entry/sync/TP/combine and scan/down/sync us",
                    (waits.mean(0) * 100).round().div(100).tolist(),
                )
            if detail and workers in (32, 38):
                preparers = 36 if workers == 32 else 30
                prep = us[608 : 608 + preparers].reshape(preparers, 2, 8)
                durations = prep.diff(dim=2)
                total = prep[:, :, -1] - prep[:, :, 0]
                samples = torch.cat((durations, total[..., None]), 2).mean(dim=0)
                print(
                    f"rank {rank} prepare first and second blocks reserve/read/control/first/next/rest/solve/total us",
                    (samples * 100).round().div(100).tolist(),
                )
            if detail:
                reader = us[648 : 648 + 30 * pages].reshape(6, 5, panels)
                writer = us[708 : 708 + 18 * pages].reshape(6, 3, panels)
                counts = raw[648 : 648 + 30 * pages].reshape(6, 5, panels)[:, 2:].double() / 1350
                slow = writer[:, 2].argmax(0)

                def select(times):
                    return times[slow, :, panel_ids]

                r, w, c = map(select, [reader, writer, counts])
                first_write = stamps[:, 4, ::2] if wave_w1 else stamps[:, 4]
                intervals = torch.stack(
                    [
                        r[:, 0] - first_write.amax(0),
                        w[:, 0] - r[:, 0],
                        w[:, 1] - w[:, 0],
                        w[:, 2] - w[:, 1],
                        r[:, 1] - r[:, 0],
                        *c.T,
                    ],
                    1,
                )
                print(
                    f"rank {rank} scan per 128 rows prepare/first/remaining/flush us, reader span/free wait/payload wait/max payload wait us",
                    (intervals * 10).round().div(10).tolist(),
                    "heads",
                    slow.tolist(),
                )
        milestones = torch.stack([phase.amax(0) for phase in phases])
        for i, current in enumerate(milestones.T):
            print(
                f"rank {rank} through {rows // 4 * (i+1)} entry/up/scan/down/output us",
                (current * 10).round().div(10).tolist(),
            )


def verify_shadows(layer, index):
    """Compare every appended BF16 column with the unpacked native BFP8_B stream."""
    assert layer.shadow_v
    total = 0
    for rank, (low, high) in enumerate(
        zip(ttnn.get_device_tensors(layer.weights), ttnn.get_device_tensors(layer.projection_weights[2]))
    ):
        original = ttnn.to_torch(low).reshape(15, 3072, 8, 32)
        copies = ttnn.to_torch(high).reshape(8, 3072, 8, 32)[5:]
        for bank in range(8):
            expected = original[list(shadow_source_columns(bank)), :, bank, :]
            actual = copies[:, :, bank, :]
            assert torch.equal(expected, actual), (index, rank, bank, (expected != actual).sum().item())
            total += expected.numel()
    assert total == 4 * 8 * 3 * 32 * 3072
    print("native shadows exact", index, total, flush=True)


@torch.inference_mode()
def check(
    mesh, ckpt, layer_id, rows, mode, piece, piece_mode=None, profile=False, stalls=False, tp=None, cadence=False
):
    folder = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    gold = torch.load(folder / f"layer_{layer_id:02d}.pt", weights_only=True, mmap=True)
    assert rows >= WINDOW
    index = torch.arange(rows)
    index = (index + 17 * (index // WINDOW)) % len(gold["input"])
    residual = gold["input"][index]
    normalized = gold["attention_input"][index]

    def weight(name):
        return ckpt(f"layers.{layer_id}." + name)

    expected = gdp(normalized, weight, {})
    final = write(residual, expected, weight, "attention")
    layer = Mixer(mesh, ckpt, layer_id)
    if layer.shadow_v:
        verify_shadows(layer, layer_id)
    layer.stage.reset(torch.zeros(2, 24, 3, 704), torch.zeros(2, 24, 128, 64))
    cache = layer.stage.history, layer.stage.state
    exchange = Exchange(mesh, links=2).reserve(rows)
    tape = None
    wave_w1 = bool((mode >> 64) & 3)
    if wave_w1:
        assert rows == 4096 and layer.shadow_v and layer.bfp8
        assert not stalls and (not profile or cadence)
    if cadence:
        # Four columns per W1 worker, paired K slices and the streamed
        # helper geometry. Joint reads can skip a measured K step.
        assert rows == 4096 and not stalls and (not layer.bfp8 or layer.shadow_v)
        assert mode & 8184 == 8184 and not mode & 4 and mode & 1048576 and mode & 2097152
        assert (mode >> 27) & 3 == 2 and mode & (1 << 39) and not mode & (3 << 54)
        profile = True
    if stalls:
        assert (mode >> 27) & 3 == 2 and mode & 1048576 and not mode & (1 << 42) and (not layer.bfp8 or layer.shadow_v)
        profile = True
    if profile:
        assert mode & 65536 and rows in (2048, 4096)
        records = (
            STALL_ROWS if stalls else PROFILE_ROWS if mode & 262144 and (not layer.bfp8 or layer.shadow_v) else 128
        )
        tape = ttnn.empty(
            [CADENCE_ROWS if cadence else records, 16],
            device=mesh,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    pair = ProjectionPair(layer, mode=mode, profile=tape)
    if tp is not None:
        assert rows in (2048, 4096, 8192) and mode & 65536 and mode & 8184 == 8184 and not mode & 4
        pair.tp_plan = tp
        pair.tp_profile = profile
        print("GDP TP plan", tp, flush=True)
    rt = Runtime(mesh, sampler=False)
    meta = rt.zeros(1, 32)

    def set_meta(start, lane, count):
        value = torch.zeros(1, 32, dtype=torch.int32)
        value[0, :3] = torch.tensor([start, lane, count])
        rt.put(meta, value)

    src = upload(mesh, residual.flatten(0, 1))
    dst = allocate(mesh, 3 * rows, 3072)
    run, x, update = pair.bind_wide(exchange, src, dst, rows, metadata=meta, cache=cache)
    control = ProjectionPair(layer, mode=mode if piece_mode is None else piece_mode)
    pieces = []
    for offset in range(0, rows, piece):
        n = min(rows - offset, piece)
        part = upload(mesh, residual[offset : offset + n].flatten(0, 1))
        out = allocate(mesh, 3 * n, 3072)
        op, _, _ = control.bind_wide(exchange, part, out, n, metadata=meta, cache=cache)
        pieces.append((offset, n, op, out))
    print("warm", layer_id, rows, mode, piece, "piece_mode", control.mode, flush=True)
    run()
    for _, _, op, _ in pieces:
        op()
    rt.sync()
    trace = rt.capture(run)
    try:
        for start, valid in [(0, rows), (rows, rows - 7), (0, min(rows, 513)), (0, 511), (511, 0)]:
            set_meta(start, 0, valid)
            rt.replay(trace)
            rt.sync()
            if start == 0 and valid == rows:
                if x is not None:
                    assert verify("normalized", x, [normalized] * 4, 0.01)
                    assert verify("update", update, [expected] * 4, 0.04)
                else:
                    assert mode & (1 << 51) and rows > WINDOW and update is None
                assert verify("residual", dst, [final] * 4, 0.025)
            full = [ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(dst)]
            for offset, n, op, out in pieces:
                if offset >= valid:
                    break
                count = min(valid - offset, n)
                set_meta(start + offset, 1, count)
                op()
                rt.sync()
                for big, small in zip(full, ttnn.get_device_tensors(out)):
                    part = big[3 * offset : 3 * (offset + count)]
                    assert torch.equal(ttnn.to_torch(small)[: 3 * count], part), (offset, count)
            for buf in cache:
                for t in ttnn.get_device_tensors(buf):
                    a, b = ttnn.to_torch(t).chunk(2)
                    assert torch.equal(a, b), "state or history differs across chunking"
            print("identical", rows, start, valid, flush=True)
    finally:
        rt.release(trace)
    set_meta(0, 0, rows)
    us = traced_us(mesh, run, group=2)
    print(f"GDP {rows} rows {us:.3f} us, {us/rows:.3f} us/token", flush=True)
    if profile:
        report(tape, len((pair.up_layout or pair.layout).assignments), bool(mode & 32), rows, pair.tp_profile, wave_w1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--verify-shadows", action="store_true", help="Only check native storage on every mixed layer")
    parser.add_argument("--piece", type=int, choices=(128, 256, 512), default=WINDOW)
    parser.add_argument("--mode", type=int, nargs="+", default=[251])
    parser.add_argument("--piece-mode", type=int, help="Control mode used for separate smaller replays")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--cadence",
        action="store_true",
        help="Measure streamed T4096 helpers and W1. Add --tp control to include TP senders.",
    )
    parser.add_argument(
        "--tp",
        nargs="+",
        choices=ProjectionPair.tp_plans,
        help="sweep streamed TP plans and time senders with --profile",
    )
    parser.add_argument(
        "--stalls", action="store_true", help="Profile additional paired W1 operand waits on T2048 or T4096"
    )
    parser.add_argument(
        "--precise", action="store_true", help="Enable decode precision for prompt normalization and TP sums"
    )
    args = parser.parse_args()
    if args.precise:
        Exchange.precise = True
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        if args.verify_shadows:
            assert GDP.shadow_v and GDP.bfp8_from is not None
            for i, kind in enumerate(ckpt.config["hybrid_layer_pattern"]):
                if kind == "M" and i >= GDP.bfp8_from:
                    verify_shadows(Mixer(mesh, ckpt, i), i)
            return
        for mode in args.mode:
            for tp in args.tp or [None]:
                check(
                    mesh,
                    ckpt,
                    args.layer,
                    args.rows,
                    mode,
                    args.piece,
                    args.piece_mode,
                    args.profile,
                    args.stalls,
                    tp,
                    args.cadence,
                )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
