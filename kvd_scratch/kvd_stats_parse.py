import sys, re, subprocess, statistics as st

txt = subprocess.run(["strings", sys.argv[1]], capture_output=True, text=True).stdout
recs = []
for l in txt.splitlines():
    m = re.search(r"(\d+:\d+)-\d+:(BR|NC): (KVT|KVW) (.*)", l)
    if m:
        v = list(map(int, m.group(4).split()))
        recs.append((m.group(3), m.group(1), m.group(2), v))
recs = list({(r[0], r[1], r[2], tuple(r[3])): r for r in recs}.values())
recs.sort(key=lambda r: r[3][3])
calls, cur, last = [], [], None
for r in recs:
    t0 = r[3][3]
    if last is not None and t0 - last > 50_000:
        calls.append(cur)
        cur = []
    cur.append(r)
    last = t0
calls.append(cur)
f = float(sys.argv[2]) if len(sys.argv) > 2 else 1.35e3  # cycles per us
for ci, c in enumerate(calls):
    base = min(r[3][3] for r in c)
    end = max(max(x for x in r[3][3:] if x) for r in c)

    def us(x):
        return (x - base) / f if x else float("nan")

    tx = [r for r in c if r[0] == "KVT"]
    wk = [r for r in c if r[0] == "KVW"]
    print(f"call {ci}: {len(tx)} TX {len(wk)} worker RISCs, span {us(end):.1f} us")
    # TX: d l n t0 go open fence xchg first exit close
    names = ["start", "go(barrier)", "open", "fence", "xchg", "first send", "loop exit", "closed"]
    for i, nm in enumerate(names):
        vals = [us(r[3][3 + i]) for r in tx if r[3][3 + i]]
        if vals:
            print(f"   TX {nm:12s} min {min(vals):6.1f} med {st.median(vals):6.1f} max {max(vals):6.1f}")
    print(f"   TX sends: {[r[3][2] for r in tx]}")
    wn = ["start", "go(barrier)", "prologue", "first land", "own done", "all END", "exit loop", "done sent", "last END"]
    for wp in (0, 1):
        for i, nm in enumerate(wn):
            vals = [us(r[3][3 + i]) for r in wk if r[3][0] == wp and r[3][3 + i]]
            if vals:
                print(f"   W{wp} {nm:12s} min {min(vals):6.1f} med {st.median(vals):6.1f} max {max(vals):6.1f}")
