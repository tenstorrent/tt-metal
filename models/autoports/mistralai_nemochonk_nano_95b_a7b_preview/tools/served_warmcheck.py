"""Host only: compiles and trace re-captures after the served warm-up, from the adapter's NEMOCHONK_STEP_LOG.

  python3 tools/served_warmcheck.py STEP_LOG.jsonl [PHASES.txt]

PHASES.txt: lines "name perf_counter_seconds" written by the job script at the start of each phase.
Prints the warm-up calls (seconds, program cache entries after), then every record after warm-up whose program cache
entries or trace re-captures grew, with its phase and the prefill rows (start, end) that ran it or, for a decode
re-capture, the last gen.prefill before it. Target: 0 new programs and 0 re-captures after warm-up.
With NEMOCHONK_STEP_LOG_OPS=1 records ("compile", "unsafe"): the ops that compiled after warm-up, grouped by op, adapter
call and model frame, and the allocating ops of the live post-capture buffers behind each re-capture.
"""
import json
import sys


def main():
    recs = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
    phases = []
    if len(sys.argv) > 2:
        for line in open(sys.argv[2]):
            name, t = line.split()
            phases.append((float(t), name))
    phases.sort()

    def phase(t):
        name = "before"
        for t0, n in phases:
            if t >= t0:
                name = n
        return name

    warm = [r for r in recs if r["f"].startswith("warmup")]
    for r in warm:
        print(f"WARMUP {r['f']}: {(r['t1'] - r['t0']) / 1e9:.1f} s, program cache entries after {r.get('programs')}")
    t_ready = max((r["t1"] for r in warm), default=0)
    after = sorted((r for r in recs if r["t0"] >= t_ready), key=lambda r: r["t0"])
    # prefill_forward contains gen.prefill: keep only what it added outside (prefill sampling, prefix restore)
    inner = [r for r in after if r["f"] == "gen.prefill"]
    for r in after:
        if r["f"] == "prefill_forward" and r.get("d"):
            for k in ("programs", "trace_recaptures", "trace_recapture_ms"):
                sub = sum(g.get("d", {}).get(k, 0) for g in inner if r["t0"] <= g["t0"] and g["t1"] <= r["t1"])
                if k in r["d"]:
                    r["d"][k] -= sub
            r["f"] = "prefill_forward(rest)"
    last_prefill = None
    n_prog = n_rc = 0
    by_phase = {}
    for r in after:
        if r["f"] == "gen.prefill":
            last_prefill = r
        d = r.get("d", {})
        p, rc = d.get("programs", 0), d.get("trace_recaptures", 0)
        if not (p or rc):
            continue
        n_prog += p
        n_rc += rc
        ph = phase(r["t0"] / 1e9)
        b = by_phase.setdefault(ph, [0, 0])
        b[0] += p
        b[1] += rc
        rows = r if r["f"] == "gen.prefill" else last_prefill
        shapes = list(zip(rows["starts"], rows["ends"])) if rows else None
        print(f"AFTER-WARMUP {ph:>8} {r['f']:<22} new programs {p:3d} re-captures {rc} "
              f"({d.get('trace_recapture_ms', 0)} ms) {'rows' if r['f'] == 'gen.prefill' else 'after prefill'} "
              f"(start, end) {shapes}")
    comp = {}
    for r in after:
        if r["f"] == "compile":
            k = (phase(r["t0"] / 1e9), r["op"], r.get("call"), " < ".join(reversed(r.get("at") or []))[:220])
            e = comp.setdefault(k, [0, set()])
            e[0] += r["n"]
            e[1].add(str(r.get("in"))[:90])
    for (ph, op, call, at), (n, ins) in sorted(comp.items(), key=lambda kv: -kv[1][0]):
        print(f"COMPILE {ph:>8} {n:3d} x {op} in {call} at {at} inputs {sorted(ins)[:3]}{' ...' if len(ins) > 3 else ''}")
    uns = {}
    for r in after:
        if r["f"] == "unsafe":
            for c, n in r.get("ctx", {}).items():
                k = (phase(r["t0"] / 1e9), r.get("call"), c)
                e = uns.setdefault(k, [0, 0, None])
                e[0] += 1
                e[1] += n
                e[2] = e[2] or next(iter(r.get("tb", {}).values()), None)
    for (ph, call, c), (k, n, tb) in sorted(uns.items(), key=lambda kv: -kv[1][0]):
        print(f"UNSAFE {ph:>8} in {call}: {k} re-capture checks, {n} live buffers allocated by [{c}]"
              f"{' stack ' + ' | '.join(x.strip() for x in tb) if tb else ''}")
    pre = [r for r in after if r["f"] == "gen.prefill"]
    print(f"SUMMARY after warm-up: {len(pre)} prefill calls, {sum(len(r['starts']) for r in pre)} rows; new programs "
          f"{n_prog}, re-captures {n_rc}; by phase {by_phase}")


if __name__ == "__main__":
    main()
