# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build report tables from physical context measurements and saved adapter logits."""

import argparse
import json
import math
import statistics
from pathlib import Path

from .roofline import DRAM, SPEC, decode, prefill, split_work
from .stages import read, stages


def table(header, rows):
    print("\n| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")
    for row in rows:
        assert len(row) == len(header)
        print("| " + " | ".join(map(str, row)) + " |")


def measurements(log, *, complete):
    events = list(read(log))
    (config,) = [e for e in events if "storage" in e]
    mhz = config["mhz"]
    physical = [e for e in events if e.get("real_prefix")]
    keys = [(e["context"], e["batch"]) for e in physical]
    expected = [(c, b) for c in SPEC["decode_contexts"] for b in SPEC["batch_sizes"]]
    assert keys and keys == expected[: len(keys)]
    if complete:
        assert keys == expected
    rows = []
    for e in physical:
        (unions,) = e["unions"]
        traffic = decode(e["batch"], e["context"], unions, **config["storage"])
        assert traffic == e["bytes"]
        size = sum(traffic.values())
        floor = size * 1e3 / DRAM
        ms = statistics.median(e["samples"])
        assert ms == e["ms"] and math.isclose(floor, e["floor_ms"]) and math.isclose(e["util"], floor / ms)
        rows.append(
            (
                e["context"],
                e["batch"],
                sum(unions),
                size,
                f"{floor:.4f}",
                f"{ms:.4f}",
                f"{ms-floor:.4f}",
                f"{floor/ms:.2%}",
            )
        )
    table(
        [
            "Prefix",
            "Batch",
            "Routed experts summed over layers",
            "Bytes per chip",
            "DRAM ms",
            "Step ms",
            "Gap ms",
            "DRAM utilization",
        ],
        rows,
    )
    regular = {e["length"]: e for e in events if "length" in e and "seconds" in e}
    whole = {e["whole_length"]: e for e in events if "whole_length" in e}
    assert regular[128]["seconds"] == statistics.median(regular[128]["samples"][1:])
    # The initial T128 fixture may be followed by five distinct client
    # replay prompts at the same position. Keep its own first marker.
    traced, restored = {}, {}
    for i, event in enumerate(events):
        if "timeline_us" not in event:
            continue
        key = event["length"], event["context"], event["batch"]
        # A suffix replay ends with its own timing record after the
        # route counters. At the maximum position its T1024 also occurs
        # as the final cold chunk. Keep both measurements independent.
        if i + 2 < len(events) and "restored_width" in events[i + 2]:
            route, sample = events[i + 1], events[i + 2]
            assert key == (route["length"], route["context"], 1)
            assert key == (sample["restored_width"], sample["context"], 1)
            assert key not in restored and "experts" in route
            if config.get("counted_suffix") and key[0] == 128:
                assert route["continuation"] is True
            restored[key] = event
            continue
        if key in traced and key != (128, 0, 1):
            raise ValueError(f"Unexpected duplicate timing at {key}")
        traced.setdefault(key, event)
    rows = []
    expanded = []
    for length in SPEC["prefill_lengths"]:
        if not complete and length not in regular:
            continue
        prompt = regular[length]
        work = prefill(length)
        floor = sum(work.values()) * 64 / (110 * mhz * 1e6)
        if length > 128:
            assert work == prompt["tiles"]
            assert math.isclose(prompt["fpu_seconds"], floor)
            if complete or length in whole:
                prompt = whole[length]
                assert math.isclose(prompt["fpu_seconds"], floor)
                assert traced[length, 0, 1]["measured_chunks"] * 1024 == length
        seconds = prompt["seconds"]
        if "precision" in config["storage"]:
            count = sum(split_work(length, config["storage"]["precision"]).values())
            split_seconds = count * 64 / (110 * mhz * 1e6)
            expanded.append(
                (length, count, f"{split_seconds:.6f}", f"{split_seconds-floor:.6f}", f"{split_seconds/seconds:.2%}")
            )
        method = "single head" if length == 128 or length in whole else "head per chunk"
        rows.append(
            (
                length,
                method,
                f"{floor:.6f}",
                f"{seconds:.6f}",
                f"{seconds-floor:.6f}",
                f"{length/seconds:.2f}",
                f"{floor/seconds:.2%}",
            )
        )
    table(["Tokens", "Projection", "FPU s", "Elapsed s", "Gap s", "Tokens/s", "FPU utilization"], rows)
    if expanded:
        print(
            "\nThe useful FPU figures above exclude correction products. Including those products gives the following costs before packing and scheduling losses.\n"
        )
        table(["Tokens", "Tile products", "FPU s with splits", "Extra s", "FPU incl. splits"], expanded)
    readouts = [e for e in events if "readout_length" in e]
    if readouts:
        rows = []
        for e in readouts:
            n = e["readout_length"]
            samples = e["paired"]
            assert len(samples) == (6 if n == 128 else 1)
            assert all(a > 0 and b > 0 and math.isclose(a + b, c) for a, b, c in samples)
            if n != 128:
                assert samples[0][2] == whole[n]["seconds"]
            device, copy, total = map(statistics.median, zip(*(samples[1:] if n == 128 else samples)))
            floor = sum(prefill(n).values()) * 64 / (110 * mhz * 1e6)
            rows.append((n, f"{device:.6f}", f"{copy*1000:.3f}", f"{total:.6f}", f"{floor/device:.2%}"))
        if complete:
            assert [r[0] for r in rows] == SPEC["prefill_lengths"]
        table(
            ["Tokens", "Through device logits s", "Readback ms", "Inclusive s", "Through logits FPU utilization"], rows
        )
    rows = []
    for e in events:
        if "restored_width" not in e:
            continue
        assert (e["restored_width"], e["context"], 1) in restored
        seconds = statistics.median(e["samples"])
        assert seconds == e["seconds"]
        limit = max(e["fpu_seconds"], e["dram_seconds"])
        assert math.isclose(limit / seconds, e["util"])
        rows.append(
            (
                e["context"],
                e["restored_width"],
                *(f"{e[k]*1000:.3f}" for k in ("fpu_seconds", "dram_seconds", "packed_seconds", "seconds")),
                f"{limit/seconds:.2%}",
            )
        )
    if complete:
        widths = (128, 256, 512, 1024) if config.get("counted_suffix") else (256, 512, 1024)
        assert [(r[0], r[1]) for r in rows] == [
            (min(c, 1048576 - 1024), w) for c in SPEC["decode_contexts"] for w in widths
        ]
    if rows:
        table(["Restored", "Suffix", "FPU ms", "DRAM ms", "With repeat reads ms", "Elapsed ms", "Utilization"], rows)
    # Profiled intervals exclude timer overhead. Keep the uninstrumented
    # total above as authoritative, even when it differs from their sum.
    for family in ("decode", "prompt", "restored suffix"):
        rows = []
        if family == "decode":
            selected = [(traced[0, e["context"], e["batch"]], e) for e in physical]
        elif family == "restored suffix":
            if not restored:
                continue
            selected = [(mark, None) for mark in restored.values()]
        else:
            selected = [(traced[n, 0, 1], None) for n in regular if (n, 0, 1) in traced]
        for mark, point in selected:
            label = mark["length"] if point is None else f'B{mark["batch"]} at {mark["context"]}'
            if family == "restored suffix":
                label = f'{mark["length"]} at {mark["context"]}'
            for part, measured, floor in stages(mark, point, mhz):
                rows.append((label, part, f"{measured:.2f}", f"{floor:.2f}", f"{measured-floor:.2f}"))
        table([family.title(), "Stage", "Measured µs", "Floor µs", "Gap µs"], rows)


def layers(log, bulk=False):
    """Check the 52 isolated layer tests in both directions of execution."""
    with log.open() as stream:
        records = [json.loads(s) for s in stream if s.startswith('{"mode":')]
    assert len(records) == 104
    modes = ["prompt", "decode"]
    if bulk:
        with log.open() as stream:
            more = [json.loads(s) for s in stream if s.startswith('{"bulk":')]
        assert len(more) == 156 and all(x["mode"] == f'page{x["bulk"]}' for x in more)
        records.extend(more)
        modes.extend(["page256", "page512", "page1024"])
    rows = []
    for mode in modes:
        group = [r for r in records if r["mode"] == mode]
        assert sorted(r["layer"] for r in group) == list(range(52))
        for kind, count in (("MAMBA", 23), ("MOE", 23), ("ATTENTION", 6)):
            subset = [r for r in group if r["kind"] == kind]
            assert len(subset) == count
            row = [mode, kind, count]
            for signal in ("residual", "branch"):
                pcc = min(r[signal]["pcc"] for r in subset)
                worst = max(subset, key=lambda r: r[signal]["rel"])
                err = worst[signal]["rel"]
                assert all(r[signal]["pcc"] > 0.999 and r[signal]["rel"] < 0.03 for r in subset)
                row.extend([f"{pcc:.7f}", f"{err:.7f}"])
            rows.append([*row, worst["layer"], f'{worst["branch"]["gain"]:.7f}'])
    table(
        [
            "Pass",
            "Family",
            "Layers",
            "Residual PCC min",
            "Residual rel. L2 max",
            "Branch PCC min",
            "Branch rel. L2 max",
            "Worst branch layer",
            "Branch gain there",
        ],
        rows,
    )


def accuracy(root, saved, fixtures):
    import torch

    from .reference.bounds import BOUNDS, check
    from .reference.compare import compare

    torch.set_num_threads(4)
    summary, buckets = [], []
    passed = True
    for name in fixtures:

        def load(path):
            return torch.load(path, mmap=True, weights_only=True)

        golden = load(root / f"{name}.pt")
        logits = load(saved / f"{name}-cold.pt")
        if name != "short":
            torch.testing.assert_close(logits, load(saved / f"{name}-cached.pt"), atol=0, rtol=0)
        result = compare(logits, golden, aggregate=True)
        verdict = "Diagnostic"
        if name in BOUNDS:
            ok = check(name, result)
            verdict = "Met" if ok else "Missed"
            passed &= ok
        overall = result["overall"]

        def metrics(d):
            return f'{d["top1"]:.3%}', f'{d["kl_mean"]:.7f}', f'{d["kl_p95"]:.7f}'

        summary.append((name, f'{overall["matches"]}/{overall["count"]}', *metrics(overall), verdict))
        for b in result["buckets"]:
            buckets.append((name, f'{b["first"]}–{b["last"]}', b["count"], *metrics(b)))
    stats = ["Top-1", "KL mean", "KL p95"]
    table(["Input", "Matches", *stats, "Bounds"], summary)
    table(["Input", "Positions", "Scored", *stats], buckets)
    if not passed:
        raise SystemExit("Adapter accuracy outside bounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    layer_check = sub.add_parser("layers")
    layer_check.add_argument("log", type=Path)
    layer_check.add_argument("--bulk", action="store_true")
    speed = sub.add_parser("speed")
    speed.add_argument("log", type=Path)
    speed.add_argument("--trial", action="store_true", help="Label incomplete development sweeps")
    scores = sub.add_parser("accuracy")
    scores.add_argument("reference", type=Path)
    scores.add_argument("saved", type=Path)
    scores.add_argument("--fixtures", nargs="+", default=["short", "agent", "long", "max", "swe-turn", "swe-full"])
    args = parser.parse_args()
    if args.action == "layers":
        layers(args.log, bulk=args.bulk)
    elif args.action == "speed":
        if args.trial:
            print("Development sweep")
        measurements(args.log, complete=not args.trial)
    else:
        accuracy(args.reference, args.saved, args.fixtures)
