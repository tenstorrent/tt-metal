"""tt-project/t1901/read1901.py <results.jsonl> [quiet rows.log]: per clip of a task 1901 job, the stage rows before
forward 1, each forward, the decodes, the new programs, the loads, frees and trace releases, the device memory, the
host load and chip clock; then fl after text against fl after fl, and text after fl against text after text."""
import json
import statistics as st
import sys

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box")
import fresh_rows as fr  # noqa: E402

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
clips = [r for r in rows if "step_end_s" in r]
LIMIT = 8.0


def clk(r):
    a = r.get("aiclk")
    if isinstance(a, dict):
        a = a.get("mhz") or a.get("values") or list(a.values())
    if isinstance(a, (list, tuple)) and a and all(isinstance(v, (int, float)) for v in a):
        return f"{min(a):.0f}-{max(a):.0f}" if min(a) != max(a) else f"{a[0]:.0f}"
    return str(a)[:40]


def mem(m):
    if not m:
        return "-"
    out = []
    for k in ("dram", "trace"):
        d = m.get(k) or {}
        if d:
            out.append(f'{k} free {d.get("free_mib")} largest {d.get("largest_free_mib")}')
    return "; ".join(out) or json.dumps(m)[:80]


def ev(lst):
    return [f'{e["what"]} {e["s"]:.2f}s +{e.get("programs", 0)}p @{e["at_s"]:.2f}' for e in lst]


out = []
for r in clips:
    pre1, stages = fr.split(r)
    n = len(r["step_end_s"])
    per = [round(r["step_end_s"][i] - r["fwd_start_s"][i], 3) for i in range(n)]
    sec = r.get("sections_s", {})
    fwd = r["step_end_s"][-1] - pre1
    rest = r["wall_s"] - pre1 - fwd - sec.get("audio", 0) - sec.get("vae", 0)
    w = r.get("watch", {})
    p = w.get("programs", {})
    clean = r["load1"] < LIMIT and r["load1_end"] < LIMIT
    d = dict(
        n=r["n"], kind=r["kind"], tag=r["tag"], seed=r["seed"], wall=r["wall_s"], pre1=round(pre1, 3),
        stages={k: round(v, 3) for k, v in stages.items()}, per=per, fwd=round(fwd, 3), audio=sec.get("audio", 0),
        vae=sec.get("vae", 0), rest=round(rest, 3), prog=p.get("new"), prog_pre=p.get("new_before_fwd1"),
        prog_fwd=p.get("new_per_forward"), prog_after=p.get("new_after_forwards"), clean=clean, sync=r.get("sync"),
    )
    out.append(d)
    print(
        f'{r["n"]:>2} {r["kind"]:<4} {r["tag"]:<20} seed {r["seed"]} clip {r["wall_s"]:.2f} | pre1 {pre1:.2f} '
        f'{d["stages"]} | fwd {per} = {fwd:.2f} | audio {d["audio"]:.2f} vae {d["vae"]:.2f} rest {rest:.2f}'
    )
    by = {k: v for k, v in (p.get("by_mark") or {}).items() if v}
    print(
        f'     programs new {p.get("new")} (before fwd1 {p.get("new_before_fwd1")}, per forward {p.get("new_per_forward")}, '
        f'after {p.get("new_after_forwards")}) by mark {by}'
    )
    print(f'     loads {ev(w.get("loads", []))} frees {ev(w.get("frees", []))} trace releases {ev(w.get("trace_releases", []))} traces live {w.get("traces_live")}')
    lb, la = w.get("loaded_before", {}), w.get("loaded_after", {})
    ch = {k: (lb.get(k), la.get(k)) for k in sorted(set(lb) | set(la)) if lb.get(k) != la.get(k)}
    print(f'     loaded changed {ch} | mem before {mem(w.get("device_mem_before"))} | after {mem(w.get("device_mem_after"))}')
    print(
        f'     load {r["load1"]}/{r["load1_end"]} clock {clk(r)} clean {"yes" if clean else "no"} sync {r.get("sync")} '
        f'frames {str(r.get("sha"))[:12]} sound {str(r.get("sound_sha"))[:12]} tokens {r.get("tokens")} seq {r.get("seq")}'
    )


def grp(name, pick):
    g = [d for d in out if pick(d)]
    if not g:
        print(f"{name}: none")
        return None
    keys = sorted({k for d in g for k in d["stages"]})
    m = lambda f: round(st.mean(f(d) for d in g), 2)  # noqa: E731
    print(
        f'{name}: n {len(g)} (clips {[d["n"] for d in g]}) clip {m(lambda d: d["wall"])} [{min(d["wall"] for d in g):.2f}-{max(d["wall"] for d in g):.2f}] '
        f'pre1 {m(lambda d: d["pre1"])} fwd1 {m(lambda d: d["per"][0])} fwd2-4 {m(lambda d: sum(d["per"][1:]) / 3)} '
        f'vae {m(lambda d: d["vae"])} programs {[d["prog"] for d in g]} clean {[("y" if d["clean"] else "n") for d in g]} '
        f'stages { {k: m(lambda d: d["stages"].get(k, 0)) for k in keys} }'
    )
    return g


print()
grp("fl first of process", lambda d: d["tag"] == "first_of_process")
grp("fl after text, no sync", lambda d: d["kind"] == "fl" and d["tag"].startswith("fl_after_text") and not d["sync"])
grp("fl after fl, no sync", lambda d: d["tag"] == "fl_after_fl")
grp("fl after text, sync", lambda d: d["tag"] == "fl_after_text_sync")
grp("fl after fl, sync", lambda d: d["tag"] == "fl_after_fl_sync")
grp("text first", lambda d: d["tag"] == "text_1_first_text")
grp("text after fl, no sync", lambda d: d["kind"] == "text" and d["tag"].startswith("text_after_fl") and not d["sync"])
grp("text after text", lambda d: d["tag"] == "text_after_text")
grp("text after fl, sync", lambda d: d["tag"] == "text_after_fl_sync")
if len(sys.argv) > 2:
    print()
    for line in open(sys.argv[2]):
        if "1901" in line:
            print(line.rstrip()[:260])
