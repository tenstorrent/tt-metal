import pickle, sys
out, ci, dev = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
want = [tuple(map(int, a.split(","))) for a in sys.argv[4:]]
freq, runs = pickle.load(open(f"{out}/runs.pkl", "rb"))
ms = lambda c: c / (freq * 1e3)
per = max(len(l) for l in runs.values()) // 4
for (d, x, y, r), l in sorted(runs.items()):
    if d == dev and (y, x) in want and len(l) > ci * per + per - 1:
        R = l[ci * per + per - 1]
        e = [ms(R["slots"].get(8 + i, (0, 0))[1]) for i in range(8)]
        s0 = ms(R["slots"].get(0, (0, 0))[1])
        print(f"y{y} x{x} {r[:12]:<12} kern {ms(R['kern']):6.2f} it0 start {s0:5.2f}; iteration ends:", " ".join(f"{v:5.2f}" for v in e))
