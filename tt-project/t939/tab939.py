import json, sys, statistics as st
def load(p):
    return [json.loads(l) for l in open(p)]
def rng(v, nd=3):
    v = sorted(v)
    return "-" if not v else (f"{v[0]:.{nd}f}" if len(v) == 1 else f"{v[0]:.{nd}f}-{v[-1]:.{nd}f} (med {st.median(v):.{nd}f}, n={len(v)})")
for sec in sys.argv[1:]:
    recs = load(f"/home/smarton/fasth3/data/t903/out/{sec}/results.jsonl")
    print(f"=== {sec} s: {len(recs)} lines; jobs {sorted({r['job'] for r in recs})}")
    shas = {r["sha"] for r in recs if r["kind"] == "clip_sha"}
    dec = [r for r in recs if r["kind"] == "decode"]
    print("clip sha", shas, "all same:", all(r["same"] for r in dec), "errors:", [r for r in recs if r["kind"] in ("error", "failed")])
    print("load1", rng([r["load1"] for r in recs], 1), "mem_avail", rng([r["mem_available_gb"] for r in recs], 0))
    for r in recs:
        if r["kind"] in ("clip_first", "clip"):
            p = r["profile"]
            print(f"{r['kind']:10s} proc={r['first']} wall={r['wall_s']} vae={r['sections_s'].get('vae')} total={p.get('total')} dev={p.get('device')} rb={p.get('readback')} join={p.get('readback_join')} blend={p.get('blend')} faults={p.get('page_faults')} sys={p.get('system_s')} kept_mb={r.get('kept_mb')} read_start={r.get('read_start_s')}/{r.get('read_start_calls')} proc_minflt={r.get('process_minflt')} proc_sys={r.get('process_system_s')}")
            for key in ("threads", "threads_in_read_start"):
                t = r.get(key)
                if isinstance(t, dict):
                    print("   ", key, {k: v[:5] for k, v in sorted(t.items(), key=lambda kv: -kv[1][0])[:5]})
            print("    steps", r.get("step_end_s"), "sections", r.get("sections_s"))
    for mode in ("time", "trace", "sync"):
        for arm in ("old", "new"):
            d = [r for r in dec if r["mode"] == mode and r["arm"] == arm and not r["dropped"]]
            if not d:
                continue
            g = lambda k: [r["profile"].get(k, float("nan")) for r in d]
            line = f"{mode:5s} {arm}: wall {rng([r['wall_s'] for r in d])} | device {rng(g('device'))} | readback {rng(g('readback'))} | join {rng(g('readback_join'))} | blend {rng(g('blend'))} | faults {rng(g('page_faults'), 0)} | sys {rng(g('system_s'))}"
            if mode == "trace":
                line += f" | read_start_s {rng([r['read_start_s'] for r in d])} calls {d[0]['read_start_calls']} proc_minflt {rng([r['process_minflt'] for r in d], 0)}"
            print(line)
            if mode == "trace":
                for key in ("threads", "threads_in_read_start"):
                    t = d[-1].get(key)
                    if isinstance(t, dict):
                        print("    last", key, {k: v[:5] for k, v in sorted(t.items(), key=lambda kv: -kv[1][0])[:4]})
    dr = [(r["arm"], r["mode"], r["wall_s"], r["profile"].get("page_faults")) for r in dec if r["dropped"]]
    print("dropped firsts:", dr)
