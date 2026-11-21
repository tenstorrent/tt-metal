# FastH3 t748: reduce one arm's device profiler CSV (profile_log_device.csv, DRAM profiler) to small tables.
# usage: python reduce748.py <csv> <out dir> <arm>     (CPU only; imports nothing of tt-metal)
# Per kernel run of each RISC: the firmware *-KERNEL zone gives its duration; "T748" data rows (api/debug/t748_prof.hpp
# in the profiling tree) give time sums: data = slot << 56 | count << 32 | cycles. Slots 0..31: time blocked in CB
# wait_front / reserve_back by CB id; 32: kernel_main; 33..46: compute zones; 47..54: reader scopes; >= 100: CB id map.
import csv
import json
import statistics as st
import sys
from collections import defaultdict

ZONES = ["SUB_EXP_BLOCK_INIT", "SUB", "EXP", "PACK SUB_EXP", "NORM_MATMUL_RECIP", "NORM_MUL_BCAST", "Softmax(Q@KT)",
         "Q@KT MM+Pack", "Reduce max", "Softmax(Q@KT)@V", "QKT@V MM+Pack", "ROW_NORM", "S_CORR_FUSED", "ZONE_OTHER"]  # fmt: skip
SCOPES = ["RING_SYNC", "K_RECV", "K_DRAM", "K_FWD", "V_RECV", "V_DRAM", "V_FWD", "Q_READ", "SPARE"]
CB_ARGS = {0: "q_in", 1: "k_in", 2: "v_in", 3: "mask_in", 4: "scale_in", 5: "identity_scale_in", 6: "max_in",
           7: "prev_out", 8: "col_identity", 10: "sum_out", 11: "sum_in", 12: "signal", 13: "out", 14: "max_out",
           15: "qk_im", 16: "out_im_A", 17: "out_im_B", 18: "max_A", 19: "max_B", 20: "sum_A", 21: "sum_B",
           22: "exp_max_diff", 23: "kv_pad_derived", 24: "attention_sink"}  # fmt: skip


def main(path, out_dir, arm):
    with open(path, newline="") as f:
        head = f.readline()
        freq = float(head.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rd = csv.reader(f)
        cols = [c.strip() for c in next(rd)]
        ix = {c: i for i, c in enumerate(cols)}
        iD, iX, iY, iR = ix["PCIe slot"], ix["core_x"], ix["core_y"], ix["RISC processor type"]
        iT, iV, iH, iZ, iK = ix["time[cycles since reset]"], ix["data"], ix["run host ID"], ix["zone name"], ix["type"]
        ev = defaultdict(list)  # (dev, x, y, risc) -> [(time, kind, value, run id)]
        rows = 0
        types = defaultdict(int)
        for r in rd:
            rows += 1
            z = r[iZ].strip()
            k = r[iK].strip()
            if z == "T748":
                kind = "d"
            elif z.endswith("-KERNEL") and k in ("ZONE_START", "ZONE_END"):
                kind = "s" if k == "ZONE_START" else "e"
            else:
                types[z] += 1
                continue
            ev[(int(r[iD]), int(r[iX]), int(r[iY]), r[iR].strip())].append((int(r[iT]), kind, int(r[iV] or 0), r[iH].strip()))
    ms = lambda cyc: cyc / (freq * 1e3)

    # kernel runs: runs[run key][(dev, x, y)][risc] = {"kern": cycles, "slots": {slot: (count, cycles)}}
    runs = defaultdict(lambda: defaultdict(dict))
    first_t = {}
    cbmap = {}
    orphans = 0
    for (dev, x, y, risc), lst in ev.items():
        lst.sort()
        cur = None
        seen = defaultdict(int)
        for t, kind, val, rid in lst:
            if kind == "s":
                cur = {"t0": t, "rid": rid, "slots": {}}
            elif kind == "e":
                if cur is None:
                    orphans += 1
                    continue
                key = (cur["rid"], seen[cur["rid"]])
                seen[cur["rid"]] += 1
                runs[key][(dev, x, y)][risc] = {"kern": t - cur["t0"], "slots": cur["slots"]}
                first_t[key] = min(first_t.get(key, cur["t0"]), cur["t0"])
                cur = None
            elif cur is None:
                orphans += 1
            else:
                slot, cnt, cyc = val >> 56, (val >> 32) & 0xFFFFFF, val & 0xFFFFFFFF
                if slot >= 100:
                    cbmap[slot - 100] = cyc
                else:
                    cur["slots"][slot] = (cnt, cyc)
    cbname = {cb: CB_ARGS.get(n, f"arg{n}") for n, cb in cbmap.items()}

    def slot_name(s):
        if s < 32:
            return f"wait cb{s}" + (f" {cbname[s]}" if s in cbname else "") + (" (and ids above)" if s == 31 else "")
        if s == 32:
            return "kernel_main"
        if s < 47:
            return "zone " + ZONES[s - 33]
        return SCOPES[s - 47] if s - 47 < len(SCOPES) else f"slot{s}"

    out = []
    p = lambda s="": out.append(s)
    summary = {"arm": arm, "freq_mhz": freq, "rows": rows, "orphan_rows": orphans, "cb_map": cbname, "runs": []}
    p(f"arm {arm}: {rows} rows, chip clock {freq:g} MHz, {len(runs)} kernel-run groups, {orphans} rows outside a kernel zone")
    p(f"CB ids (compute kernel): {', '.join(f'{cb}={n}' for cb, n in sorted(cbname.items()))}")
    p("other zone names seen: " + ", ".join(f"{z} x{n}" for z, n in sorted(types.items(), key=lambda a: -a[1])[:12]))
    p()
    p("kernel-run groups in time order (run host id, occurrence): cores, then per RISC n / median / max kernel ms")
    order = sorted(runs, key=lambda k: first_t[k])
    sdpa = []
    for key in order:
        cores = runs[key]
        per = defaultdict(list)
        has = False
        for c in cores.values():
            for risc, d in c.items():
                per[risc].append(ms(d["kern"]))
                has = has or bool(d["slots"])
        trisc_max = max([max(v) for r, v in per.items() if r.startswith("TRISC")] or [0])
        is_sdpa = has or trisc_max > 5.0
        if is_sdpa:
            sdpa.append(key)
        p(f"  run {key[0]}#{key[1]}{' SDPA' if is_sdpa else ''}: {len(cores)} cores on {len({c[0] for c in cores})} devices; "
          + "; ".join(f"{r} {len(v)}/{st.median(v):.3f}/{max(v):.3f}" for r, v in sorted(per.items())))  # fmt: skip

    def table(title, recs):  # recs: list of {"kern", "slots"} of one RISC type
        if not recs:
            return {}
        kern = [ms(r["kern"]) for r in recs]
        p(f"  {title}: {len(recs)} cores, kernel ms mean {st.mean(kern):.3f} median {st.median(kern):.3f} max {max(kern):.3f}")
        res = {"n": len(recs), "kernel_ms_mean": st.mean(kern), "kernel_ms_max": max(kern), "slots": {}}
        for s in sorted({s for r in recs for s in r["slots"]}):
            tm = [ms(r["slots"].get(s, (0, 0))[1]) for r in recs]
            cn = [r["slots"].get(s, (0, 0))[0] for r in recs]
            if max(cn) == 0:
                continue
            sh = sorted(100.0 * ms(r["slots"].get(s, (0, 0))[1]) / max(ms(r["kern"]), 1e-9) for r in recs)
            p95 = sh[min(len(sh) - 1, int(0.95 * len(sh)))]
            p(f"    {slot_name(s):34s} mean {st.mean(tm):8.3f} ms  share mean {st.mean(sh):5.1f}% p95 {p95:5.1f}% max {sh[-1]:5.1f}%  calls {st.mean(cn):8.1f}")
            res["slots"][slot_name(s)] = {"ms_mean": st.mean(tm), "share_mean": st.mean(sh), "share_p95": p95, "share_max": sh[-1], "calls_mean": st.mean(cn)}
        return res

    for key in sdpa:
        cores = runs[key]
        p()
        p(f"== SDPA run {key[0]}#{key[1]} ==")
        dev_ms = defaultdict(float)
        for (dev, x, y), c in cores.items():
            dev_ms[dev] = max(dev_ms[dev], max(ms(d["kern"]) for d in c.values()))
        dm = sorted(dev_ms.values())
        p(f"  op time per device (longest kernel on any core): mean {st.mean(dm):.3f} min {dm[0]:.3f} max {dm[-1]:.3f} ms over {len(dm)} devices")
        rs = {"run": f"{key[0]}#{key[1]}", "op_ms_mean": st.mean(dm), "op_ms_min": dm[0], "op_ms_max": dm[-1], "devices": len(dm), "tables": {}}
        # the reader is the dataflow RISC with Q_READ calls; injector cores read K from DRAM
        inj, q5 = set(), set()
        reader = None
        for cid, c in cores.items():
            for risc, d in c.items():
                if d["slots"].get(54, (0, 0))[0] > 0:
                    reader = risc
                    if d["slots"].get(49, (0, 0))[0] > 0:
                        inj.add(cid)
                    if d["slots"][54][0] >= 5:
                        q5.add(cid)
        qn = defaultdict(int)
        for cid, c in cores.items():
            if reader in c:
                qn[c[reader]["slots"].get(54, (0, 0))[0]] += 1
        p(f"  reader RISC: {reader}; injector cores {len(inj)} of {len(cores)}; cores by Q chunk count: {dict(sorted(qn.items()))}")
        for risc in sorted({r for c in cores.values() for r in c}):
            role = " (reader)" if risc == reader else ""
            rs["tables"][risc] = table(f"{risc}{role} all cores", [c[risc] for c in cores.values() if risc in c])
            if inj:
                rs["tables"][risc + "/injector"] = table(f"{risc}{role} injector cores", [c[risc] for cid, c in cores.items() if risc in c and cid in inj])
            if q5 and len(q5) < len(cores):
                rs["tables"][risc + "/5q"] = table(f"{risc}{role} cores with 5+ Q chunks", [c[risc] for cid, c in cores.items() if risc in c and cid in q5])
        summary["runs"].append(rs)
        p(f"SUMMARY arm={arm} run={key[0]}#{key[1]} op_ms mean={st.mean(dm):.3f} min={dm[0]:.3f} max={dm[-1]:.3f} devices={len(dm)} cores={len(cores)} reader={reader} injectors={len(inj)}")
    try:
        drv = json.load(open(f"{out_dir}/driver.json"))
        summary["driver"] = drv
        p("SUMMARY arm=%s host call ms: %s (fidelity seen %s)" % (arm, ", ".join(f"{t * 1e3:.2f}" for t in drv["host_call_s"]), drv["config_fidelity_seen"]))
    except Exception as e:  # the driver file is extra
        p(f"no driver.json: {e}")
    open(f"{out_dir}/table.txt", "w").write("\n".join(out) + "\n")
    json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=1)
    print("\n".join(out[:6]))
    print(f"[reduce748] wrote table.txt ({len(out)} lines) and summary.json")


if __name__ == "__main__":
    main(*sys.argv[1:4])
