"""Per-core rstd -> first own packet timeline (own_handoff experiment).

Usage: python handoff_timeline.py <profile_log_device.csv> [run_index]
Times in us relative to the chip's earliest kernel start of the picked run (last op run by default).
Per worker: per-TRISC c_rstd_done / c_norm_done marker start, writer zones, reader rd_direct_bwd.
Per port core: pr_direct_wait end, pr_push0 end, ps_own_pkt0 start.
"""

import collections
import csv
import statistics
import sys

OP_ZONES = {"ps_bulk", "rd_x", "wr_own"}


def main():
    path = sys.argv[1]
    pick = int(sys.argv[2]) if len(sys.argv) > 2 else -1
    with open(path) as f:
        first = f.readline()
        freq = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rows = list(csv.DictReader((line.replace(", ", ",") for line in f)))
    by_dev = collections.defaultdict(list)
    for r in rows:
        by_dev[r["PCIe slot"]].append(r)
    summary = collections.defaultdict(list)
    for dev, rs in sorted(by_dev.items()):
        runs = sorted({r["run host ID"] for r in rs if r["zone name"] in OP_ZONES}, key=int)
        if not runs:
            continue
        run = runs[pick]
        rr = [r for r in rs if r["run host ID"] == run]
        # some cores' timers carry a large offset (profiler sync artifact): base on the majority's kernel start
        ks = {}
        for r in rr:
            if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START":
                c = (r["core_x"], r["core_y"])
                ks[c] = min(ks.get(c, 1 << 62), int(r["time[cycles since reset]"]))
        med = statistics.median(ks.values())
        t0 = min(v for v in ks.values() if abs(v - med) < 200 * freq)
        us = lambda c: (c - t0) / freq
        starts = {}
        z = collections.defaultdict(dict)  # core -> (risc, zone) -> (start, end)
        for r in rr:
            core = (int(r["core_x"]), int(r["core_y"]))
            key = (core, r["RISC processor type"], r["zone name"])
            t = int(r["time[cycles since reset]"])
            if r["type"] == "ZONE_START":
                starts[key] = t
            elif r["type"] == "ZONE_END" and key in starts:
                z[core][(key[1], key[2])] = (us(starts.pop(key)), us(t))

        def g(core, risc, name, which=0):
            v = z[core].get((risc, name))
            return v[which] if v else float("nan")

        print(f"=== chip {dev} run {run}")
        hdr = "core     rstdT0 rstdT2 normT0 normT1 normT2 wwait_e stage_s bar_s  bar_e  inc_e  own_e  rdb_s  rdb_e"
        print(hdr)
        workers = sorted(c for c in z if ("TRISC_2", "c_norm_done") in z[c])
        for c in sorted(workers, key=lambda c: g(c, "BRISC", "wr_stage_inc", 1)):
            vals = [
                g(c, "TRISC_0", "c_rstd_done"),
                g(c, "TRISC_2", "c_rstd_done"),
                g(c, "TRISC_0", "c_norm_done"),
                g(c, "TRISC_1", "c_norm_done"),
                g(c, "TRISC_2", "c_norm_done"),
                g(c, "BRISC", "wr_wait_out", 1),
                g(c, "BRISC", "wr_stage", 0),
                g(c, "BRISC", "wr_stage_bar", 0),
                g(c, "BRISC", "wr_stage_bar", 1),
                g(c, "BRISC", "wr_stage_inc", 1),
                g(c, "BRISC", "wr_own", 1),
                g(c, "NCRISC", "rd_direct_bwd", 0),
                g(c, "NCRISC", "rd_direct_bwd", 1),
            ]
            print(f"{str(c):8s} " + " ".join(f"{v:6.2f}" for v in vals))
            summary["norm_T2 - rstd_T2"].append(vals[4] - vals[1])
            summary["wr_wait_out_end - norm_T2"].append(vals[5] - vals[4])
            summary["bar_dur"].append(vals[8] - vals[7])
            summary["inc_end - bar_end"].append(vals[9] - vals[8])
            summary["inc_end - norm_T2"].append(vals[9] - vals[4])
            summary["rdb_end - norm_T2"].append(vals[12] - vals[4])
        last_inc = max(g(c, "BRISC", "wr_stage_inc", 1) for c in workers)
        last_rdb = max(g(c, "NCRISC", "rd_direct_bwd", 1) for c in workers)
        first_rstd = min(g(c, "TRISC_2", "c_rstd_done") for c in workers)
        last_rstd = max(g(c, "TRISC_2", "c_rstd_done") for c in workers)
        print(
            f"rstd(T2) first {first_rstd:.2f} last {last_rstd:.2f}; last wr inc end {last_inc:.2f}; last rd_bwd end {last_rdb:.2f}"
        )
        for c in sorted(z):
            ks = z[c]
            if ("NCRISC", "pr_direct_wait") in ks or ("BRISC", "ps_own_pkt0") in ks or ("NCRISC", "ps_own_pkt0") in ks:
                pw = ks.get(("NCRISC", "pr_direct_wait"), (float("nan"),) * 2)
                p0 = ks.get(("NCRISC", "pr_push0"), (float("nan"),) * 2)
                pk = ks.get(("BRISC", "ps_own_pkt0"), ks.get(("NCRISC", "ps_own_pkt0"), (float("nan"),) * 2))
                print(
                    f"port {str(c):8s} direct_wait {pw[0]:6.2f}-{pw[1]:6.2f} push0_end {p0[1]:6.2f} own_pkt0 {pk[0]:6.2f}"
                    f"  (pkt0 - last_rstd {pk[0] - last_rstd:5.2f}, pkt0 - last_inc {pk[0] - max(last_inc, last_rdb):5.2f})"
                )
    print("=== summary over all chips/workers (us): median / max")
    for k, v in summary.items():
        v = [x for x in v if x == x]
        if v:
            print(f"  {k:28s} {statistics.median(v):6.2f} / {max(v):6.2f}")


if __name__ == "__main__":
    main()
