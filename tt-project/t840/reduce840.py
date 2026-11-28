# FastH3 t840: reduce the device-profiler CSVs of a t840 profile arm (exa840.sh, t767_prof.hpp marks) to per-case,
# per-chip tables.   usage: python reduce840.py <out dir of the arm> [--dump <case substring> <chip>]
# CPU only; imports nothing of tt-metal. Writes <out dir>/reduced.json.
#
# Input: <out dir>/prof_order.jsonl ({"session"} lines, then per case {"case", "runs"} or {"case", "error"}) and one
# filtered CSV per session, profile_log_device.<session>.csv.gz (or one profile_log_device*.csv[.gz] for the whole
# folder, as t767's blx04 runs wrote). CSV rows used: the firmware *-KERNEL zone of each kernel run of a RISC, and the
# "T767" data rows, slot << 56 | count << 32 | cycles. Slots 0-7 and 34-41: iteration start marks, 8-15 and 42-49:
# iteration end marks (cycles since kernel start); slot 33: the kernel's id.
#
# Launches: on one chip every kernel of a program starts on the same go signal, so kernel runs whose starts lie within
# 1 ms are one launch. A case is `runs` launches in a row (compile, trace capture, replays); the last 3 are reported
# (their mean per core).
import csv
import glob
import gzip
import json
import os
import statistics as st
import sys
from collections import defaultdict

IDS = {1: "reader", 2: "compute", 5: "writer", 9: "balance", 6: "dreader", 7: "dcompute", 8: "dwriter",
       3: "g_reader0", 19: "g_reader1", 4: "g_writer0", 20: "g_writer1"}  # fmt: skip
READER = {29: "balance pre-pass", 16: "ring sync wait", 17: "Q read", 18: "plan reserve", 19: "mask reads",
          20: "plan build (incl mask)", 21: "stream total", 22: "KV cb reserve", 23: "DRAM fetch", 24: "credit wait",
          25: "multicast+flush", 26: "consumer wait", 27: "chain stream_piece", 28: "pooled", 30: "key bias",
          31: "grant ahead"}  # fmt: skip
COMPUTE = {16: "plan wait", 17: "pop_kv", 18: "step_pieces total", 19: "run_step", 20: "K/Q wait", 21: "S1 QK^T",
           22: "S2 row max", 23: "S2b rescale test", 24: "S3+S4", 25: "S5+S6", 26: "S6b+end", 27: "V wait",
           28: "normalize", 29: "pooled", 31: "piece loops total", 32: "member tables"}  # fmt: skip
G_READER = {17: "start to own slice handed over", 16: "wait for a slice", 18: "signal the SDPA reader",
            19: "wait for the slice's second part", 20: "read a received slice back to relay"}  # fmt: skip
G_WRITER = {17: "start to own slice sent", 18: "relay one slice (incl wait for packets)", 19: "close"}
NAMES = {"reader": READER, "compute": COMPUTE, "g_reader0": G_READER, "g_reader1": G_READER, "g_writer0": G_WRITER,
         "g_writer1": G_WRITER}  # fmt: skip
GAP = 1.0  # ms: kernel starts of one launch on one chip lie closer than this


def opener(path):
    return gzip.open(path, "rt", newline="") if path.endswith(".gz") else open(path, newline="")


def load(path):
    """-> freq MHz, {chip: [launch]}, launch = {"t0": cycles, "cores": {(x, y, risc): {"t0", "kern", "slots"}}}."""
    ev = defaultdict(list)
    with opener(path) as f:
        freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rd = csv.reader(f)
        ix = {c.strip(): i for i, c in enumerate(next(rd))}
        iD, iX, iY, iR = ix["PCIe slot"], ix["core_x"], ix["core_y"], ix["RISC processor type"]
        iT, iV, iZ, iK = ix["time[cycles since reset]"], ix["data"], ix["zone name"], ix["type"]
        for r in rd:
            if len(r) <= iK or not r[iD].strip().isdigit():
                continue  # a repeated header of a concatenated part
            z, k = r[iZ].strip(), r[iK].strip()
            if z == "T767":
                kind = "d"
            elif z.endswith("-KERNEL") and k in ("ZONE_START", "ZONE_END"):
                kind = "s" if k == "ZONE_START" else "e"
            else:
                continue
            ev[(int(r[iD]), int(r[iX]), int(r[iY]), r[iR].strip())].append((int(r[iT]), kind, int(r[iV] or 0)))
    per_chip = defaultdict(list)
    for (dev, x, y, risc), lst in ev.items():
        lst.sort()
        cur = None
        for t, kind, val in lst:
            if kind == "s":
                cur = {"t0": t, "slots": {}}
            elif cur is None:
                continue
            elif kind == "e":
                cur["kern"] = t - cur["t0"]
                per_chip[dev].append(((x, y, risc), cur))
                cur = None
            else:
                cur["slots"][val >> 56] = ((val >> 32) & 0xFFFFFF, val & 0xFFFFFFFF)
    gap = GAP * freq * 1e3
    typed_file = any(r["slots"].get(33, (0, 0))[1] for runs in per_chip.values() for _, r in runs)
    out = {}
    for dev, runs in per_chip.items():
        runs.sort(key=lambda kr: kr[1]["t0"])
        launches = []
        for key, r in runs:
            if not r["slots"] and not typed_file:
                continue  # t767's blx04 runs: only the marked kernels are kept
            if not launches or r["t0"] - launches[-1]["t0"] > gap or key in launches[-1]["cores"]:
                launches.append({"t0": r["t0"], "cores": {}})
            launches[-1]["cores"][key] = r
        out[dev] = launches
    return freq, out


def kind_of(key, run):
    """Kernel kind of one run: by its id mark; t767's blx04 runs have none (TRISC = compute, else reader)."""
    if run["slots"].get(33, (0, 0))[1]:
        return IDS.get(run["slots"][33][1], "id%d" % run["slots"][33][1])
    if not run["slots"]:
        return "unmarked"
    return "compute" if key[2].startswith("TRISC") else "reader"


def launch_type(launch):
    kinds = {kind_of(k, r) for k, r in launch["cores"].items()}
    if kinds & {"reader", "compute"}:
        return "sparse"
    if kinds & {"dreader", "dcompute", "dwriter"}:
        return "dense"
    return "gather" if kinds & {"g_reader0", "g_reader1", "g_writer0", "g_writer1"} else "other"


def case_type(case):
    c = case.split("/", 1)[-1]
    return c if c in ("gather", "dense") else "sparse"


def sessions(out_dir):
    """-> [(csv path, [order lines])]"""
    lines = [json.loads(l) for l in open(f"{out_dir}/prof_order.jsonl") if l.strip()]
    if not any("session" in l for l in lines):
        (path,) = glob.glob(f"{out_dir}/profile_log_device*.csv*")
        return [(path, lines)]
    out = []
    for l in lines:
        if "session" in l:
            out.append((f"{out_dir}/profile_log_device.{l['session']}.csv.gz", []))
        else:
            out[-1][1].append(l)
    return [(p, o) for p, o in out if o and os.path.exists(p)]


def assign(order, launches, typed):
    """Order lines of one session -> {case: [launch]} for one chip. Cases are matched forward up to the first case
    that raised, and backward from the end after the last one; a case between two that raised is not matched."""
    seq = [l for l in launches if not typed or launch_type(l) in ("sparse", "dense", "gather")]
    err = [i for i, o in enumerate(order) if o.get("error")]
    if not typed and not err and len(seq) != sum(o["runs"] for o in order) and len(seq) % len(order) == 0:
        # t767's blx04 CSV holds 4 launches a case where the order file says 5: trust the CSV when it divides evenly
        order = [dict(o, runs=len(seq) // len(order)) for o in order]
    if typed and not err and len(seq) != sum(o["runs"] for o in order):
        # launches of a kind the arm does not mark (dense, gather on the arm without their marks) are missing from the
        # CSV: match each kind's launches to that kind's cases, evenly, in order
        got = {}
        for t in ("sparse", "dense", "gather"):
            cs = [o for o in order if case_type(o["case"]) == t]
            ls = [l for l in seq if launch_type(l) == t]
            n = len(ls) // len(cs) if cs and ls and len(ls) % len(cs) == 0 else 0
            for i, o in enumerate(cs):
                got[o["case"]] = ls[i * n : (i + 1) * n] if n else None
        return got
    got, pos = {}, 0
    for o in order[: err[0] if err else len(order)]:
        got[o["case"]] = seq[pos : pos + o["runs"]]
        pos += o["runs"]
    if err:
        end = len(seq)
        for o in reversed(order[err[-1] + 1 :]):
            got[o["case"]] = seq[end - o["runs"] : end]
            end -= o["runs"]
    if typed:
        for c, ls in list(got.items()):
            if any(launch_type(l) != case_type(c) for l in ls):
                got[c] = None
    return got


def reduce_case(launches, ms):
    """The last 3 launches of a case on one chip -> {kind: {"cores": n, "life": [mean, max], "slot": {s: [mean ms,
    max ms, mean count]}, "start": [...], "end": [...]}} (mean over the replays per core, then over cores)."""
    rep = launches[-3:]
    by_kind = defaultdict(lambda: defaultdict(list))
    for l in rep:
        for key, r in l["cores"].items():
            by_kind[kind_of(key, r)][key].append(r)
    out = {}
    for kind, cores in by_kind.items():
        life, slots, marks = [], defaultdict(list), [defaultdict(list), defaultdict(list)]
        for key, rs in cores.items():
            life.append(st.mean(ms(r["kern"]) for r in rs))
            for s in set().union(*(r["slots"] for r in rs)):
                c = st.mean(r["slots"].get(s, (0, 0))[0] for r in rs)
                v = st.mean(ms(r["slots"].get(s, (0, 0))[1]) for r in rs)
                ev = (s if s < 8 else s - 26, 0) if s < 8 or 34 <= s < 42 else (s - 8 if s < 16 else s - 34, 1)
                if s < 16 or 34 <= s < 50:
                    if c:
                        marks[ev[1]][ev[0]].append(v)
                elif s != 33:
                    slots[s].append((v, c))
        n = len(life)
        out[kind] = {
            "cores": n,
            "life": [st.mean(life), max(life), min(life)],
            "slot": {s: [sum(v for v, _ in vs) / n, max(v for v, _ in vs), sum(c for _, c in vs) / n]
                     for s, vs in sorted(slots.items())},  # fmt: skip
            "start": [[i, st.mean(v), min(v), max(v), len(v)] for i, v in sorted(marks[0].items())],
            "end": [[i, st.mean(v), min(v), max(v), len(v)] for i, v in sorted(marks[1].items())],
        }
    return out


def main(out_dir, dump=None):
    red, freq = {}, None
    for path, order in sessions(out_dir):
        freq, chips = load(path)
        ms = lambda cyc: cyc / (freq * 1e3)
        typed = any(r["slots"].get(33, (0, 0))[1] for ls in chips.values() for l in ls for r in l["cores"].values())
        want = sum(o.get("runs", 0) for o in order)
        for dev, launches in sorted(chips.items()):
            seq = [l for l in launches if not typed or launch_type(l) != "other"]
            if len(seq) != want:
                print(f"note: {os.path.basename(path)} chip {dev}: {len(seq)} launches, order lists {want}")
            for case, ls in assign(order, launches, typed).items():
                if not ls or len(ls) < 3:
                    print(f"note: {case} chip {dev}: launches not matched")
                    continue
                red.setdefault(case, {})[str(dev)] = reduce_case(ls, ms)
    json.dump({"freq": freq, "cases": red}, open(f"{out_dir}/reduced.json", "w"))
    for case, chips in red.items():
        print(f"\n=== {case}: {len(chips)} chips")
        kinds = sorted({k for c in chips.values() for k in c})
        for kind in kinds:
            v = [c[kind] for c in chips.values() if kind in c]
            print(f"  {kind:<10} cores/chip {v[0]['cores']:>3}  kernel ms mean {st.mean(x['life'][0] for x in v):7.3f}  "
                  f"max over chips of the chip's last core {max(x['life'][1] for x in v):7.3f}  "
                  f"mean of it {st.mean(x['life'][1] for x in v):7.3f}")  # fmt: skip
            for s, name in NAMES.get(kind, {}).items():
                sv = [x["slot"].get(str(s), x["slot"].get(s, [0, 0, 0])) for x in v]
                if any(a[2] for a in sv):
                    print(f"      {name:<40}{st.mean(a[0] for a in sv):8.3f} mean  {max(a[1] for a in sv):8.3f} max"
                          f"  count {st.mean(a[2] for a in sv):8.1f}")  # fmt: skip
    if dump:
        sub, dev = dump
        for case, chips in red.items():
            if sub in case and dev in chips:
                print(f"\n--- {case} chip {dev}")
                for kind, x in sorted(chips[dev].items()):
                    print(f"  {kind}: cores {x['cores']} life mean/max/min {x['life'][0]:.3f}/{x['life'][1]:.3f}/"
                          f"{x['life'][2]:.3f}")  # fmt: skip
                    for s, a in x["slot"].items():
                        print(f"     slot {s:>2} {NAMES.get(kind, {}).get(int(s), ''):<40}{a[0]:8.3f} mean {a[1]:8.3f}"
                              f" max  count {a[2]:8.1f}")  # fmt: skip
                    for nm in ("start", "end"):
                        print(f"     {nm}: " + "  ".join(f"{i}:{m:.2f}({lo:.2f}..{hi:.2f})" for i, m, lo, hi, _ in x[nm]))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], (a[2], a[3]) if len(a) > 3 and a[1] == "--dump" else None)
