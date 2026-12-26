# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Read context_sweep output and attribute measured µs to program families."""

import argparse
import json
from pathlib import Path

from .roofline import ATTN, DRAM, HIDDEN, MAMBA, MOE, D, decode, prefill


def decode_parts(data):
    values = data["bytes"]
    norm = D * 2
    result = {
        "MAMBA.decode": values["embedding"]
        + MAMBA * norm
        + sum(values[k] for k in ("M in", "M out", "M state", "M parameters")),
        "ATTENTION.decode": ATTN * norm + sum(values[k] for k in ("QKV", "KV", "O")),
        "MOE.decode": MOE * norm + sum(values[k] for k in ("shared", "routed", "router")),
        "vocabulary": values["head"] + norm,
    }
    assert sum(result.values()) == sum(values.values())
    return result


def prompt_parts(length, context):
    values = prefill(length, context)
    result = {
        "MAMBA.input": MAMBA * (length // 32) * 84 * 81,
        "MAMBA.mixer": values["SSD"],
        "MAMBA.output": MAMBA * (length // 32) * 84 * 32,
        "ATTENTION.input": ATTN * (length // 32) * 84 * 40,
        "ATTENTION.mixer": values["QK+PV"],
        "ATTENTION.output": ATTN * (length // 32) * 84 * 32,
        "MOE.expert": values["experts"] + values["router"],
        "MOE.reduce": 0,
        "vocabulary": values["head"],
    }
    assert sum(result.values()) == sum(values.values())
    return result


def prompt_bytes(data, storage):
    # Weight and previous-state floor for one chunk. Distinguish one
    # read per touched expert from one read per executed slice.
    units = D * HIDDEN // 1024 * (storage["up_tile"] + storage["down_tile"])
    assert len(data["experts"]) == len(data["slices"]) == MOE
    assert all(6 <= u <= 128 and n >= 2 + u for u, n in zip(data["experts"], data["slices"]))
    # One recurrent state and one copy of the prefix KV. The expert
    # population is the observed union across all rows of this chunk.
    values = decode(1, data["context"], [6] * MOE, **storage)
    values["routed"] = sum(data["experts"]) * units
    compulsory = sum(values.values()) - values["embedding"]
    if not data["context"]:
        compulsory -= values["M state"]
    packed = compulsory + units * (sum(data["slices"]) - sum(data["experts"]) - 2 * MOE)
    return compulsory, packed


def stages(mark, decode_data, mhz):
    length = mark["length"]
    if length:
        work = prompt_parts(length, mark["context"])
        factor = 64 / (110 * mhz)
    else:
        work = decode_parts(decode_data)
        factor = 1e6 / DRAM
    assert set(work) == set(mark["timeline_us"])
    return [(part, mark["timeline_us"][part], count * factor) for part, count in work.items()]


def read(log):
    with log.open() as f:
        for line in f:
            if line.startswith("{"):
                yield json.loads(line)


def report(log, mhz):
    events = list(read(log))
    storage = dict(up_tile=2048, down_tile=2048, head_tile=2048)
    points = {}
    for row in events:
        if "storage" in row:
            storage = row["storage"]
            mhz = row["mhz"]
        if "bytes" in row:
            points[row["batch"], row["context"]] = row
    for row in events:
        if "timeline_us" in row:
            length, ctx, batch = row["length"], row["context"], row["batch"]
            name = f"Prefill {length} starting at {ctx}" if length else f"Decode B{batch} after {ctx}"
            floor = "FPU" if length else "DRAM"
            print(f"\n#### {name}\n")
            print(f"| Program family | Measured µs | {floor} floor µs | Gap µs |")
            print("|---|---:|---:|---:|")
            parts = stages(row, points.get((batch, ctx)), mhz)
            parts.append(("Total", sum(s for _, s, _ in parts), sum(t for _, _, t in parts)))
            for label, us, minimum in parts:
                print(f"| {label} | {us:.2f} | {minimum:.2f} | {us-minimum:.2f} |")
            print(f"\nMean marker interval {sum(row['dispatch_us'])/4:.3f} µs.")
        if "experts" in row:
            a, b = prompt_bytes(row, storage)
            print(f"Weight and prior-state floor {a*1e3/DRAM:.3f} ms, {b*1e3/DRAM:.3f} ms with repeated slice reads.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--mhz", type=float, required=True)
    args = parser.parse_args()
    report(args.log, args.mhz)
