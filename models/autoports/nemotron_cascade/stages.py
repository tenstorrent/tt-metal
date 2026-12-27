# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Read context_sweep output and attribute measured µs to program families."""

import argparse
import json
from pathlib import Path

from .roofline import ATTN, DRAM, MAMBA, MOE, D, decode, expert_bytes, prefill, prompt_precision


def decode_parts(data):
    values = data["bytes"]
    norm = D * 2
    result = {
        "MAMBA.decode": values["embedding"]
        + values["rms"]
        - (ATTN + MOE + 1) * norm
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
    assert len(data["experts"]) == len(data["slices"]) == MOE
    assert all(6 <= u <= 128 and n >= 2 + u for u, n in zip(data["experts"], data["slices"]))
    # One recurrent state and one copy of the prefix KV. The expert
    # population is the observed union across all rows of this chunk.
    values = decode(1, data["context"], [6] * MOE, **storage)
    up = storage["up_tile"]
    down = storage["down_tile"]
    p = prompt_precision(data["length"], storage.get("precision", {}), continuation=data.get("continuation", False))
    mask = p.get("expert_planes", 0) if data["length"] >= 128 else 0
    if mask:
        paired = 2 * p.get("expert_plane_tile", 2048)
        up = [paired if mask & (1 << i) else (up if isinstance(up, int) else up[i]) for i in range(MOE)]
        if mask_down := p.get("expert_down_planes", 0):
            down = [
                paired if mask_down & (1 << i) else (down if isinstance(down, int) else down[i]) for i in range(MOE)
            ]
        values["shared"] = expert_bytes([2] * MOE, up, down)
    values["routed"] = expert_bytes(data["experts"], up, down)
    compulsory = sum(values.values()) + (data["length"] - 1) * values["embedding"]
    # The shared traffic template includes decode-only projection
    # weight copies. Charge the prompt's own paired columns below.
    compulsory -= (
        D
        * 2
        * (
            1280 * p.get("decode_qkv", 0)
            + 2592 * p.get("decode_m_up", 0)
            + 1024 * (p.get("decode_m_down", 0) + p.get("decode_o", 0))
        )
    )
    if data["length"] >= 128:
        compulsory += (
            D * 2 * (2592 * p.get("prompt_m_up", 0) + 1024 * p.get("prompt_m", 0) + 2304 * p.get("prompt_a", 0))
        )
    if not data["context"]:
        compulsory -= values["M state"]

    # When weights stay resident the down column is issued once for
    # adjacent 32-row blocks of the same expert. Older traces read both.
    def excess(key):
        extra = []
        for count, used, maximum in zip(data.get(key, data["slices"]), data["experts"], data["slices"], strict=True):
            assert used + 2 <= count <= maximum
            extra.append(count - used - 2)
        return extra

    packed = compulsory + expert_bytes(excess("up_slices"), up, down, down_unions=excess("down_slices"))
    return compulsory, packed


def writer_parts(event, point):
    # Charge each byte once, to the operation consuming it. A negative gap
    # is possible inside the program because the reader runs concurrently.
    traffic = point["bytes"]
    norm = D * 2
    parts = []
    for kind in ("MAMBA", "ATTENTION", "MOE", "head"):
        times = event["writer_us"][kind]
        is_expert = kind == "MOE"
        count = {"MAMBA": MAMBA, "ATTENTION": ATTN, "MOE": MOE, "head": 1}[kind]
        reads = count * norm
        if kind == "MAMBA":
            reads = traffic["rms"] - (ATTN + MOE + 1) * norm + traffic["embedding"]
        parts.append((kind + " norm and gather", sum(times[:2]), reads))
        if kind == "head":
            assert len(times) == 3
            parts.append(("Vocabulary projection", times[2], traffic["head"]))
            continue
        if is_expert:
            assert len(times) == 11
            parts.append(("MOE selection", sum(times[2:4]), traffic["router"]))
            parts.append(("MOE expert projections", sum(times[4:7]), traffic["routed"] + traffic["shared"]))
        else:
            assert len(times) == 9
            first, mixer, last = (
                ("M in", ("M parameters", "M state"), "M out") if kind == "MAMBA" else ("QKV", ("KV",), "O")
            )
            parts.append((kind + " input", times[2], traffic[first]))
            parts.append((kind + " mixer", times[3], sum(traffic[name] for name in mixer)))
            parts.append((kind + " output", times[4], traffic[last]))
        parts.append((kind + " TP and residual", sum(times[-4:]), 0))
    assert sum(n for _, _, n in parts) == sum(traffic.values())
    return [(k, t, b * 1e6 / DRAM) for k, t, b in parts]


def report_writer(row, point):
    print(f"\n#### Writer stages at B{row['batch']} after {row['context']}\n")
    print("| Stage | Time µs | DRAM charged µs | Difference µs |")
    print("|---|---:|---:|---:|")
    parts = writer_parts(row, point)
    parts.append(("Total", sum(v for _, v, _ in parts), sum(t for _, _, t in parts)))
    for label, us, minimum in parts:
        print(f"| {label} | {us:.2f} | {minimum:.2f} | {us-minimum:.2f} |")
    components = [row["writer_us"][mode][-4:] for mode in ("MAMBA", "ATTENTION", "MOE")]
    values = [sum(items) for items in zip(*components, strict=True)]
    print(
        f"\nTP and residual include {values[0]:.2f} µs to publish, {values[1]:.2f} µs waiting, "
        f"{values[2]:.2f} µs to read contributions and {values[3]:.2f} µs to add and store."
    )


def stages(mark, decode_data, mhz):
    length = mark["length"]
    if length:
        work = prompt_parts(length, mark["context"])
        if "MOE.expert_tp" in mark["timeline_us"]:
            work["MOE.expert_tp"] = work.pop("MOE.expert") + work.pop("MOE.reduce")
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
        if "writer_us" in row:
            report_writer(row, points[row["batch"], row["context"]])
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
            gate, plan, first, rest, save = row["stages_us"]
            print(
                f"Expert workers spent {gate:.1f} µs on normalization and routing, {plan:.1f} µs on scheduling, "
                f"{first:.1f} µs on the first wave, {rest:.1f} µs on remaining waves and {save:.1f} µs on output."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--mhz", type=float, required=True)
    args = parser.parse_args()
    report(args.log, args.mhz)
