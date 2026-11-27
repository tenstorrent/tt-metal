import pickle, sys
out, ci, dev = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
freq, runs = pickle.load(open(f"{out}/runs.pkl", "rb"))
ms = lambda c: c / (freq * 1e3)
per = max(len(l) for l in runs.values()) // 4
rows = []
for (d, x, y, r), l in runs.items():
    if d == dev and "TRISC" in r and len(l) > ci * per + per - 1:
        R = l[ci * per + per - 1]; g = lambda s: ms(R["slots"].get(s, (0, 0))[1]); n = lambda s: R["slots"].get(s, (0, 0))[0]
        rows.append((y, x, ms(R["kern"]), g(19) - g(20), g(20), g(17), n(19), n(16), g(16), g(32), ms(R["slots"].get(8, (0, 0))[1])))
rows.sort()
print("y x kern work KQwait pop_kv steps passes planwait tables pass1end")
for r in rows[: int(sys.argv[4])]:
    print(f"{r[0]:>2} {r[1]:>2} {r[2]:6.2f} {r[3]:5.2f} {r[4]:5.2f} {r[5]:5.2f} {r[6]:4d} {r[7]:2d} {r[8]:5.2f} {r[9]:5.2f} {r[10]:5.2f}")
