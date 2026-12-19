# SPDX-License-Identifier: Apache-2.0
"""Check saved tt.bench and tt.bench_prompt measurements and tabulate per-stage gaps on the CPU.

Pass job folders from .work, one per benchmark invocation. Decode jobs must
include --profile and prompt jobs --parts. The printed residual is signed:
stage timings come from separate probes and need not sum to the step time.
"""

import argparse
import ast
import json
import math
import re
import statistics
from pathlib import Path

import torch

from .floors import BANDWIDTH, DSA, EXPERT, MOE, prefill

STAGES = {"I": "Embedding", "M": "GDP", "*": "DSA", "-": "Dense", "E": "MoE", "O": "Head"}
DRAM = {
    "I": ("embedding",),
    "M": ("GDP input", "GDP output", "GDP state", "GDP conv and norm"),
    "*": ("DSA query/output", "DSA key/value", "DSA KV", "indexer", "indexer keys", "indexer norm"),
    "-": ("dense FFN",),
    "E": ("router", "latent input", "latent output", "shared FFN", "routed FFN", "router bias and latent norm"),
    "O": ("LM head",),
}
# The second reader on each MoE has its own normalization weights.
READERS = dict(zip(STAGES, (0, 32, 8, 4, 56, 1), strict=True))
TIMING = re.compile(
    r"(forward|feedback) B(\d+) (\d+) floor=([.\d]+)ms step=([.\d]+)ms utilization=([.\d]+)% .* samples=(\[.*\])"
)
PROFILE = re.compile(r"(\w+_b\d+_c\d+) ([M*E-]) (\d+) mean program .* total_ms (\S+)")


def close(x, y, tolerance):
    if not math.isclose(x, y, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"Expected agreement within {tolerance}, got {x} and {y}")


def verify_routes(path, batch, routed_us, tile_bytes=1088):
    assert tile_bytes in (1088, 896)
    ids = torch.load(path, map_location="cpu", weights_only=True)
    if not len(ids) or ids.shape[1:] != (MOE, batch, 10) or ids.min() < 0 or ids.max() >= 512:
        raise ValueError(f"Invalid expert assignments in {path}")
    if (ids.sort(-1).values.diff() == 0).any():
        raise ValueError("Repeated selection within a token")
    # Histogram gives an independent union count, one per layer and step.
    hist = torch.zeros(*ids.shape[:2], 512, dtype=torch.int32)
    hist.scatter_(-1, ids.flatten(2).long(), 1)
    distinct = hist.sum((1, 2)).double().mean().item()
    close(distinct * EXPERT * (tile_bytes / 1024) / BANDWIDTH * 1e6, routed_us, 0.00051)
    return distinct / MOE


def tail_bytes(depth, *, stagger=False):
    """Return useful and physical bytes moved per mixed GDP input."""
    from .reference.value_columns import VALUE_SLOTS
    from .tt.next_input import SPARE_COLUMNS, first_column, interior_start

    if depth not in (0, 4, 6) or (stagger and depth != 6):
        raise ValueError("Unknown input stage depth")
    useful = physical = 0
    for stripe in range(32):
        high = VALUE_SLOTS[stripe // 4] == stripe % 4
        width = 2048 if high else 1088
        # Eight 12-tile K blocks per 32 output columns. As in the
        # primary floor, charge zero padding only to physical traffic.
        chunks = depth * (1 if high else 2)
        offset = 40 - chunks
        if stagger:
            slot = stripe % 4 - int(stripe % 4 > VALUE_SLOTS[stripe // 4])
            active = 32 if 5 * stripe + 4 in SPARE_COLUMNS else 40
            offset = interior_start(high, slot, active - chunks)
        for k in range(offset, offset + chunks):
            col = 5 * stripe + (first_column(stripe) + k // 8) % 5
            if stagger and col >= 147:
                col = SPARE_COLUMNS[col - 147]
            start = 32 * col
            live = sum(i < 6 * 784 and i % 784 < 772 for i in range(start, start + 32))
            useful += 12 * width * live // 32
            physical += 12 * width
    return useful, physical


def transfers(job):
    """Program ownership of useful B1 bytes on the release launcher."""
    from .serving.shadow import retained

    path = job / "offline.json"
    if not path.is_file():
        return 0, 0, 0, 0
    data = json.loads(path.read_text())
    args, env = data["command"], data["worker"]
    if "--batch" not in args or args[args.index("--batch") + 1] != "1" or env.get("NEMO_EARLY_EXPERTS") != "1":
        return 0, 0, 0, 0
    pattern = json.loads((Path(env["NEMO_MODEL_PATH"]) / "params.json").read_text())["hybrid_layer_pattern"]
    if (pattern.count("ME"), pattern.count("EM")) != (20, 28):
        raise ValueError("Unexpected GDP and expert adjacency")
    pages = 80 if env.get("NEMO_ROW_DECODE") == "1" else 64
    gate_and_latent = pattern.count("ME") * 40 * pages * 2048
    depth = int(env.get("NEMO_STAGE_INPUT", 0))
    useful, physical = tail_bytes(depth, stagger=env.get("NEMO_STAGGER_INPUT") == "1")
    keep = retained(env.get("NEMO_PROTECT_GDP"))
    mixed = sum(pattern[i - 1 : i + 1] == "EM" and i not in keep for i in range(1, len(pattern)))
    sparse = 0
    if int(env.get("NEMO_SPARSE_EXPERTS", "0")):
        if pages != 80 or depth != 6 or pattern.count("*E") != 8:
            raise ValueError("Unexpected sparse read schedule")
        sparse = pattern.count("*E") * 40 * pages * 2048
    return gate_and_latent, mixed * useful, mixed * physical, sparse


def decode_floor(parts, moved=(0, 0, 0), sparse=0):
    remaining = dict(parts)
    wide = remaining.pop("wide norm") / sum(READERS.values())
    times = {k: (sum(remaining.pop(name) for name in names) + READERS[k] * wide) / 1000 for k, names in DRAM.items()}
    if remaining:
        raise ValueError(f"Unassigned floor {remaining}")
    gate, gdp, _ = moved
    net_ms = (gate - gdp) * 1000 / BANDWIDTH
    times["M"] += net_ms
    times["*"] += sparse * 1000 / BANDWIDTH
    times["E"] -= net_ms + sparse * 1000 / BANDWIDTH
    return times


def decode_rows(job):
    if not (job / "unmarked").is_dir():
        yield from decode_pass(job, profile=True)
        return
    plain, marked = job / "unmarked", job / "profiled"
    for control, details in zip(decode_pass(plain, profile=False), decode_pass(marked, profile=True), strict=True):
        title, step, floor, _ = control
        label = title.split(",")[0].lower().replace(" ", "_")
        if title != details[0] or floor != details[2]:
            raise ValueError(f"Inconsistent profiling data for {title}")
        ids = [
            torch.load(path / f"{label}_routes.pt", map_location="cpu", weights_only=True) for path in (plain, marked)
        ]
        if ids[0].dtype != ids[1].dtype or not torch.equal(*ids):
            raise ValueError(f"Route mismatch for {title}")
        delta = details[1] - step
        yield f"{title}, marker effect {delta:+.4f} ms", step, floor, details[3]


def decode_pass(job, *, profile):
    tile_bytes = 1088
    programs = {}
    ends = {}
    results = []
    sampler = None
    pending = None
    for line in (job / "output.log").read_text(errors="replace").splitlines():
        if line.startswith("expert tile bytes "):
            tile_bytes = int(line.split()[-1])
        if m := PROFILE.fullmatch(line):
            label, kind, count, elapsed = m.groups()
            if int(count) != {"M": 32, "*": 8, "-": 4, "E": 28}[kind]:
                raise ValueError(f"Unexpected layer count {line}")
            programs.setdefault(label, {})[kind] = float(elapsed)
        elif m := TIMING.fullmatch(line):
            if pending:
                raise ValueError("Missing floor_us")
            mode, b, c, floor, step, pct, samples = m.groups()
            label = f"{mode}_b{b}_c{c}"
            elapsed = float(step)
            close(statistics.median(json.loads(samples)), elapsed, 0.00011)
            pending = (label, int(b), int(c), mode, float(floor), elapsed, float(pct))
        elif line.startswith("floor_us ") and pending:
            label, b, c, mode, total, elapsed, pct = pending
            raw = ast.literal_eval(line.removeprefix("floor_us "))
            root = job.parent if job.name in ("unmarked", "profiled") else job
            *moved, sparse = transfers(root)
            parts = decode_floor(raw, moved, sparse)
            close(sum(parts.values()), total, 0.000061)
            close(sum(parts.values()) / elapsed * 100, pct, 0.0016)
            union = verify_routes(job / f"{label}_routes.pt", b, raw["routed FFN"], tile_bytes)
            title = f"{mode} B{b} C{c}, {union:.2f} experts per layer"
            results.append((label, title, elapsed, parts))
            pending = None
        elif m := re.fullmatch(r"sample ms (\(.*\))", line):
            sampler = ast.literal_eval(m[1])[0]
        elif m := re.fullmatch(r"(embed|head) ms (\(.*\))", line):
            ends["I" if m[1] == "embed" else "O"] = ast.literal_eval(m[2])[0]
    if pending or not results:
        raise ValueError(f"Incomplete decode job {job}")
    for label, title, elapsed, parts in results:
        if not profile:
            if programs or ends or sampler is not None:
                raise ValueError("Expected an uninstrumented decode trace")
            yield title, elapsed, parts, {}
            continue
        if label not in programs or set(ends) != {"I", "O"}:
            raise ValueError("Need --profile with embedding and head timing")
        measured = {**ends, **programs[label]}
        if sampler is not None and label.startswith("feedback_"):
            measured["S"] = sampler
        yield title, elapsed, parts, measured


def includes_recurrence(row, length):
    # Earlier bench_prompt and suffix records count only the GDP
    # projections. Require new records to carry the exact extra work.
    if "recurrence_s" not in row:
        return False
    close(row["recurrence_s"], prefill(length)["GDP recurrence"], 1e-13)
    return True


def prompt_rows(job):
    prompts = [json.loads(path.read_text()) for path in job.glob("prompt_*.json")]
    for row in sorted(prompts, key=lambda r: r["length"]):
        length = row["length"]
        elapsed = row["seconds"]
        floor = row["floors_s"]
        close(statistics.median(row["trials"]), elapsed, 1e-10)
        close(sum(floor.values()) / elapsed, row["fpu"], 1e-10)
        recurrent = includes_recurrence(row, length)
        possible = [sum(prefill(length, index_shards=n, recurrence=recurrent).values()) for n in (1, 4)]
        close(min(abs(sum(floor.values()) - t) for t in possible), 0, 1e-9)
        yield f"Cold prompt {length}", elapsed, floor, row["synchronized_s"]


def suffix_rows(job):
    """Validate each timing and count actual expert unions on cold extensions."""
    for path in job.glob("suffix_*.json"):
        row = json.loads(path.read_text())
        start, n = row["prefix"], row["rows"]
        assert path.name == f"suffix_{start}_{n}.json" and start >= 2048 and n > 0
        routes = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
        if routes.shape != (n, MOE, 10) or routes.min() < 0 or routes.max() >= 512:
            raise ValueError(f"Invalid suffix routes for {path}")
        if (routes.sort(-1).values.diff() == 0).any():
            raise ValueError(f"Duplicate expert ID for {path}")
        union = sum(layer.unique().numel() for layer in routes.unbind(1))
        parts = row["bytes_per_chip"]
        tile_bytes = row.get("expert_tile_bytes", 1088)
        assert tile_bytes in (896, 1088)
        close(parts["routed FFN"], union * EXPERT * tile_bytes / 1024, 0)
        close(parts["indexer keys"], DSA * start * 256, 0)
        per_token = DSA * (544 if row["compressed"] else 1024)
        close(parts["DSA KV"], 2047 * per_token, 0)
        close(row["read_s"], sum(parts.values()) / BANDWIDTH, 1e-11)
        extra = (min(start, n * 2048) - 2047) * per_token / BANDWIDTH
        close(row["disjoint_read_s"], row["read_s"] + extra, 1e-11)
        measured = statistics.median(row["prompt_trials_s"])
        close(row["seconds"], measured, 1e-10)
        estimates = []
        recurrent = includes_recurrence(row, n)
        for shards in (1, 4):
            prior = prefill(start, index_shards=shards, recurrence=recurrent)
            extended = prefill(start + n, index_shards=shards, recurrence=recurrent)
            estimates.append(sum(extended.values()) - sum(prior.values()) + prior["LM head"])
        fpu = row["fpu_s"]
        close(min(abs(v - fpu) for v in estimates), 0, 1e-10)
        yield start, n, union, fpu, row["read_s"], row["disjoint_read_s"], measured


def suffix_table(job):
    rows = sorted(suffix_rows(job))
    if not rows:
        return
    print("\n### Extension from a cached prefix\n")
    print(
        "The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.\n"
    )
    print("| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for start, n, union, fpu, low, high, elapsed in rows:
        print(
            f"| {start} | {n} | {union} | {fpu*1000:.3f} | {low*1000:.3f} | {high*1000:.3f} | "
            f"{elapsed*1000:.3f} | {100*max(fpu,low)/elapsed:.2f}% |"
        )


def table(title, unit, total, floor, measured):
    if set(floor) != set(STAGES) or set(measured) - {"S"} != set(STAGES):
        raise ValueError("Incomplete stage data")
    print(f"\n### {title}\n")
    print(f"| Stage | Floor ({unit}) | Measured ({unit}) | Gap ({unit}) | Utilization |")
    print("|---|---:|---:|---:|---:|")

    def entry(stage, x, y):
        util = f"{100*x/y:.2f}%" if x > 0 and y > 0 else "—"
        print(f"| {stage} | {x:.6f} | {y:.6f} | {y-x:+.6f} | {util} |")

    for k, stage in STAGES.items():
        entry(stage, floor[k], measured[k])
    if "S" in measured:
        entry("Isolated sampling", 0, measured["S"])
    entry("Unassigned difference", 0, total - sum(measured.values()))
    entry("Uninterrupted", sum(floor.values()), total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for job in args.jobs:
        if any(job.glob("prompt_*.json")):
            rows, unit = prompt_rows(job), "s"
        else:
            rows, unit = decode_rows(job), "ms"
        print(f"\n## {job.name}\n")
        if unit == "ms":
            gate, gdp, physical, sparse = transfers(job)
            if sparse:
                print(f"Sparse attention reads {sparse:,} B/chip of the following expert weights.")
            if gate:
                print(
                    f"Per chip, GDP reads {gate:,} B of the next expert weights. "
                    f"Expert programs read {gdp:,} useful B of the next GDP input ({physical:,} B including padding). "
                    "The stage floors charge useful bytes to the program that reads them. The total is unchanged."
                )
            if (job / "unmarked").is_dir():
                print(
                    "Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes."
                )
            print(
                "DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded."
            )
        else:
            print(
                "FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements."
            )
        for title, *values in rows:
            table(title, unit, *values)
            if unit == "s":
                length = int(title.split()[-1])
                print(f"\nPrompt throughput {length / values[0]:,.2f} tokens/s.")
        if unit == "s":
            suffix_table(job)


if __name__ == "__main__":
    main()
