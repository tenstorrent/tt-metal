import pickle, sys, statistics as st
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t767")
out, ci = sys.argv[1], int(sys.argv[2])
freq, runs = pickle.load(open(f"{out}/runs.pkl", "rb"))
ms = lambda c: c / (freq * 1e3)
per = max(len(l) for l in runs.values()) // int(sys.argv[3])
devs = sorted({k[0] for k in runs})
print("dev  cores kern mean/max | run_step mean/max | work(run-KQ) mean/max | KQwait mean | pop_kv mean | steps | rd: prepass consumer-wait syncwait")
for d in devs:
    c = [l[ci * per + per - 1] for (dd, x, y, r), l in runs.items() if dd == d and "TRISC" in r and len(l) > ci * per + per - 1]
    rd = [l[ci * per + per - 1] for (dd, x, y, r), l in runs.items() if dd == d and "TRISC" not in r and len(l) > ci * per + per - 1]
    g = lambda r, s: ms(r["slots"].get(s, (0, 0))[1])
    k = [ms(r["kern"]) for r in c]
    rs = [g(r, 19) for r in c]; w = [g(r, 19) - g(r, 20) for r in c]
    print(f"{d:>3} {len(c):>5} {st.mean(k):6.2f}/{max(k):6.2f} | {st.mean(rs):5.2f}/{max(rs):5.2f} | {st.mean(w):5.2f}/{max(w):5.2f} | "
          f"{st.mean(g(r, 20) for r in c):5.2f} | {st.mean(g(r, 17) for r in c):5.2f} | {st.mean(r['slots'].get(19, (0, 0))[0] for r in c):5.0f} | "
          f"{st.mean(g(r, 29) for r in rd):5.2f} {st.mean(g(r, 26) for r in rd):5.2f} {st.mean(g(r, 16) for r in rd):5.2f}")
