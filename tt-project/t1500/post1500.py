"""Task 1500: table of the telemetry job. Usage: post1500.py <telem.jsonl> <results.jsonl>

Per chip: the clock and the max arbiter that holds it during the dense forwards, with power, current, voltage and
temperature beside their limits. Tag numbers and bit fields: tt-umd api/tt-umd/types/telemetry.hpp and
src/firmware/firmware_info_provider_implementation.cpp (lines in NOTES.md).
"""
import collections
import json
import statistics as st
import sys

ARB = ["FMAX", "TDP", "FAST_TDC", "TDC", "THERMAL", "BOARD_POWER", "VOLTAGE", "GDDR_THERMAL", "DOPPLER_SLOW",
       "DOPPLER_CRITICAL", "HOST_FMAX"]
MINARB = ["FMIN", "BUSY"]
REASON = ["MIN_ARBITER", "MAX_ARBITER", "FMIN", "SWEEP", "FORCED"]
# Task 1497: forward clock by device id, MHz, from the profiler's cycle column (data/t1497/clock-10s.txt).
T1497 = [1181.0, 1163.1, 1163.4, 1195.9, 1197.9, 1175.3, 1178.5, 1200.4, 1174.2, 1160.7, 1203.4, 1197.5, 1209.9,
         1169.9, 1188.5, 1120.8, 1167.7, 1181.9, 1187.6, 1167.8, 1124.4, 1173.5, 1149.4, 1180.7, 1205.0, 1208.7,
         1168.9, 1159.0, 1187.3, 1181.9, 1198.5, 1163.5]
T1491_FORWARD = 2.225


def name(table, i):
    return table[i] if i < len(table) else f"?{i}"


def s16(raw):  # signed 16.16 fixed point
    return (raw - (1 << 32) if raw & 0x80000000 else raw) / 65536.0


def mode(xs):
    c = collections.Counter(xs).most_common()
    return "/".join(f"{k}" + (f"({n})" if len(c) > 1 else "") for k, n in c)


def main(telem, results):
    rows = [json.loads(l) for l in open(telem)]
    res = {}
    for l in open(results):
        r = json.loads(l)
        res[r["clip"]] = r
    att = next((r for r in rows if r["ev"] == "attach"), None)
    if att is None:
        print("NO ATTACH ROW:", [r for r in rows if r["ev"] in ("off", "died")][:2])
        return 1
    chips = att["chips"]
    dyn = {int(k): v for k, v in att["dynamic"].items()}
    sta = {int(k): v for k, v in att["static"].items()}
    print("events:", dict(collections.Counter(r["ev"] for r in rows)), "died/off:",
          [r.get("why") for r in rows if r["ev"] in ("died", "off")])
    print("chips", len(chips), "| dynamic tags (chip 0):", dyn[chips[0]], "| static:", sta[chips[0]])
    print("same tag set on all chips:", len({tuple(dyn[c]) + tuple(sta[c]) for c in chips}) == 1)
    bad = {k: v for k, v in att["aiclk_api_vs_tag14"].items() if v[0] != v[1]}
    print("get_device_aiclk == tag 14 at attach on all chips:", not bad, bad or "")

    # Forward windows on the sampler's perf_counter clock, from each measured clip's step ends.
    win, fwd_s = [], []
    for r in rows:
        if r["ev"] == "render_start" and r.get("clip") in res:
            q = res[r["clip"]]
            stt = q["step_t"]
            d = [b - a for a, b in zip(stt, stt[1:])]
            if q.get("warm_up_clip"):
                continue
            fwd_s += d
            win.append((r["pc0"] + stt[0] - st.median(d), r["pc0"] + stt[-1], r["clip"]))
    sweeps = [r for r in rows if r["ev"] == "sweep"]

    def vals(r, chip):
        tags = dyn[chip] + (sta[chip] if r.get("static") else [])
        return dict(zip(tags, r["v"][str(chip)]))

    def infwd(r):  # the whole sweep inside a forward window, 0.3 s clear of its ends
        return any(a + 0.3 <= r["pc"] and r["pc"] + r["ms"] / 1e3 <= b - 0.3 for a, b, _ in win)

    fw = [r for r in sweeps if infwd(r)]
    first, last = sweeps[0], sweeps[-1]
    print(f"sweeps {len(sweeps)}, inside measured forwards {len(fw)}; sweep ms median {st.median(r['ms'] for r in sweeps):.1f}"
          f" max {max(r['ms'] for r in sweeps):.1f}; in forwards median {st.median(r['ms'] for r in fw):.1f}")
    print(f"forward s (step-end gaps of measured clips): mean {st.mean(fwd_s):.3f} min {min(fwd_s):.3f} max {max(fwd_s):.3f}"
          f" | task 1491: {T1491_FORWARD} | ratio {st.mean(fwd_s) / T1491_FORWARD:.3f}")
    for c, q in res.items():
        print(f"  {c}: call_s {q['call_s']} step_t {q['step_t']}")

    s0 = vals(first, chips[0])
    print("\nstatic (first sweep), value: chips")
    for tag, label in ((63, "AICLK_LIMIT_MAX"), (64, "TDP_LIMIT_MAX"), (55, "TDC_LIMIT_MAX"), (53, "BOARD_POWER_LIMIT"),
                       (56, "THM_LIMIT_THROTTLE"), (10, "THM_LIMIT_SHUTDOWN"), (9, "VDD_LIMITS max.min"),
                       (68, "ENABLED_MAX_ARB"), (67, "ENABLED_MIN_ARB"), (78, "FW_CAPABILITIES_0"),
                       (79, "FW_ACTIVE_CONFIG_0"), (28, "FLASH_BUNDLE_VERSION"), (29, "CM_FW_VERSION"),
                       (26, "DM_APP_FW_VERSION")):
        if tag not in s0:
            print(f"  {tag} {label}: not published")
            continue
        g = collections.defaultdict(list)
        for c in chips:
            v = vals(first, c).get(tag)
            if tag == 9:
                v = f"{v >> 16}.{v & 0xFFFF}"
            elif tag in (68, 67, 78, 79, 28, 29, 26):
                v = hex(v)
            g[v].append(c)
        print(f"  {tag} {label}: " + "; ".join(f"{v}: {'all' if len(cs) == len(chips) else cs}" for v, cs in g.items()))
    changed = [(c, t) for c in chips for t in sta[c] if vals(first, c).get(t) != vals(last, c).get(t)]
    print("  static tags that differ between first and last sweep:", changed or "none")

    print("\nper chip, during measured forwards (mean [min-max] over sweeps); idle = first sweep before the clips")
    hdr = ("chip", "idle", "AICLK fwd", "min", "max", "t1497", "d%", "ARB_MAX MHz", "arbiter", "PPM arb", "reason",
           "min arb", "TDP W", "max", "TDC A", "max", "VCORE", "INP_W", "INP_A", "asicC", "max", "vreg", "gddr")
    print(" ".join(f"{h:>8}" for h in hdr))
    out = []
    for c in chips:
        v = [vals(r, c) for r in fw]

        def col(tag, f=lambda x: x):
            return [f(x[tag]) for x in v if tag in x]

        ck = col(14)
        a66 = col(66)
        a69 = col(69)
        a65 = col(65)
        tdp, tdc = col(7), col(8)
        row = dict(
            chip=c, idle=vals(first, c)[14], aiclk=st.mean(ck), lo=min(ck), hi=max(ck), t1497=T1497[c],
            d=100 * (st.mean(ck) / T1497[c] - 1),
            arbf=mode(x & 0xFFFF for x in a66) if a66 else "-",
            arb=mode(name(ARB, x >> 16) for x in a66) if a66 else "-",
            ppm=mode(name(ARB, x & 0xFFFF) for x in a69) if a69 else "-",
            reason=mode(name(REASON, x >> 16) for x in a69) if a69 else "-",
            minarb=mode(name(MINARB, x >> 16) for x in a65) if a65 else "-",
            tdp=st.mean(tdp), tdpmax=max(tdp), tdc=st.mean(tdc), tdcmax=max(tdc),
            vcore=st.mean(col(6)) if col(6) else 0, inw=st.mean(col(54)) if col(54) else 0,
            ina=st.mean(col(39)) if col(39) else 0,
            temp=st.mean(col(11, s16)) if col(11) else 0, tempmax=max(col(11, s16)) if col(11) else 0,
            vreg=st.mean(col(12)) if col(12) else 0, gddr=max(col(51)) if col(51) else 0)
        out.append(row)
        print(f"{c:>8} {row['idle']:>8} {row['aiclk']:>8.1f} {row['lo']:>8} {row['hi']:>8} {row['t1497']:>8.1f} {row['d']:>8.1f}"
              f" {row['arbf']:>8} {row['arb']:>8} {row['ppm']:>8} {row['reason']:>8} {row['minarb']:>8} {row['tdp']:>8.1f}"
              f" {row['tdpmax']:>8} {row['tdc']:>8.1f} {row['tdcmax']:>8} {row['vcore']:>8.1f} {row['inw']:>8.1f}"
              f" {row['ina']:>8.1f} {row['temp']:>8.1f} {row['tempmax']:>8.1f} {row['vreg']:>8.1f} {row['gddr']:>8}")
    m = st.mean(r["aiclk"] for r in out)
    print(f"\nbox mean AICLK in forwards {m:.1f} MHz (task 1497: {st.mean(T1497):.1f}); slowest chips "
          f"{sorted((round(r['aiclk'], 1), r['chip']) for r in out)[:3]}; fastest {sorted((round(r['aiclk'], 1), r['chip']) for r in out)[-2:]}")
    print(f"largest per-chip gap to task 1497: {max(abs(r['d']) for r in out):.1f} %")
    print("arbiters named in forwards (tag 66 [31:16]):", dict(collections.Counter(
        name(ARB, vals(r, c)[66] >> 16) for r in fw for c in chips if 66 in vals(r, c))))
    print("deciding arbiter (tag 69 [15:0]) x reason:", dict(collections.Counter(
        (name(ARB, vals(r, c)[69] & 0xFFFF), name(REASON, vals(r, c)[69] >> 16)) for r in fw for c in chips if 69 in vals(r, c))))
    print(f"TDP in forwards: mean {st.mean(r['tdp'] for r in out):.1f} W, chips' max {max(r['tdpmax'] for r in out)};"
          f" TDC mean {st.mean(r['tdc'] for r in out):.1f} A, max {max(r['tdcmax'] for r in out)}")
    # Counters that should not move: thermal trips, kernel throttler, NOP insert.
    for tag, label in ((60, "THERM_TRIP_COUNT"), (75, "KERNEL_THROTTLER"), (76, "NOP_START_COUNT"), (77, "NOP_ON_DURATION"),
                       (70, "HOST_AICLK_LIMIT")):
        a = {c: (vals(first, c).get(tag), vals(last, c).get(tag)) for c in chips}
        print(f"  {tag} {label} first -> last sweep: {mode(f'{x}->{y}' for x, y in a.values())}")
    print("idle AICLK first sweep:", mode(vals(first, c)[14] for c in chips), "| last sweep:", mode(vals(last, c)[14] for c in chips))
    json.dump(out, open(telem + ".table.json", "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
