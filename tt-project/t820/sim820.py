# t820: #767's stream model (tt-project/t767/sim767.py) with three more keys: passes=N (1 = every unit of a core
# resident in one pass), gate=MS (the ring gather hands shard i of the ring order over at MS*ceil(i/2)/4, counted from
# t0=MS the pass starts at; pass 1 only), live=1 (prints how many units of a core are between their first and last
# kept piece at once: the slots a pass with slot reuse would need), capg=G (a step holds at most G members: the
# kernel steps this adds to today's packing by tiles, kQkCap = G x 16 x pieces, each at one sync and one table).
# t767: pipeline model of one head group's K/V stream (one pass): producer (p us per pushed piece, B pages of credit)
# against its consumer cores' step times from the cost model. CPU only. usage: sim.py <mask npz|rand:d|band:d> [shard] [key=value ...]
import sys, numpy as np
A = dict(a.split("=") for a in sys.argv[3:])
P_US, B = float(A.get("p", 7.7)), int(A.get("B", 4))
SYNC, TAB, MEM, PAIR, POP = 2.4, 2.3, 1.26, 0.53, 0.5
ORDER, WIDE, CAPG = A.get("order", "asc"), int(A.get("wide", 2)), int(A.get("capg", 0))
added = [0, 0]  # kernel steps capg adds, steps with a kept block
src, shard = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
if src.startswith("rand:"):
    m = np.random.default_rng(0).random((8, 14, 150, 1200)) < float(src[5:])
elif src.startswith("band:"):  # every Q block keeps one contiguous run of K blocks around its own place (ring wrap)
    w = int(float(src[5:]) * 1200); q = np.arange(8 * 150)[:, None]; k = np.arange(1200)[None, :]
    m = np.broadcast_to((((k - q + w // 2) % 1200) < w).reshape(8, 1, 150, 1200), (8, 14, 150, 1200))
else:
    m = np.load(src)["mask"]
S, H, nb, K = m.shape
ring = [0] + [d * i for i in range(1, S // 2 + 1) for d in (1, -1)][:S - 1]  # own, +1, -1, +2, ... (ring_id_sequencer.hpp)
kept = np.concatenate([m[shard][:, :, ((shard + o) % S) * nb:((shard + o) % S + 1) * nb] for o in ring], axis=2)
units, cores, passes, cap = H * nb, 110, int(A.get('passes', 2)), 26
GATE, T0 = float(A.get('gate', 0)) * 1e3, float(A.get('t0', 1.19)) * 1e3
base, extra = units // cores, units % cores
count = lambda i: base + (i < extra); start = lambda i: i * base + min(i, extra)
core_of = lambda f: f // (base + 1) if f < extra * (base + 1) else extra + (f - extra * (base + 1)) // base
cost = kept.reshape(units, K).sum(1) + 24
load = np.zeros(cores); table = [[] for _ in range(cores)]
smax = max(cost[start(i):start(i) + count(i)].sum() for i in range(cores))
planned = 5 * smax > 6 * max(cost.sum() / cores, cost.max())
for h in range(H):
    f0 = h * nb; first, last = core_of(f0), core_of(f0 + nb - 1)
    if not planned:
        for u in range(nb): table[core_of(f0 + u)].append((h, u))
        continue
    hi = {}
    for i in range(first, last + 1):
        one = start(i) // nb == (start(i) + count(i) - 1) // nb
        hi[i] = cap if one else min(start(i) + count(i), f0 + nb) - max(start(i), f0)
    got = {i: [] for i in hi}
    for u in np.argsort(-cost[f0:f0 + nb], kind="stable"):
        i = min((i for i in hi if len(got[i]) < hi[i]), key=lambda i: load[i])
        got[i].append(int(u)); load[i] += cost[f0 + u]
    for i in got: table[i] += [(h, u) for u in sorted(got[i])]
def pass_units(c, p):
    t = table[c]
    if ORDER == "alt": t = t[0::2] + t[1::2]  # each pass takes every other unit
    n = len(t); return t[p * n // passes:(p + 1) * n // passes]
pieces = K // 4
def profile(c, p, h):  # kept pairs and members with a kept block, per piece, of core c's pass-p units of head h
    us = [u for hh, u in pass_units(c, p) if hh == h]
    k = kept[h][us].reshape(len(us), pieces, 4).sum(2) if us else np.zeros((0, pieces))
    return k
res = []
for h in range(H):
    f0 = h * nb; members = [c for c in range(core_of(f0), core_of(f0 + nb - 1) + 1) if A.get('two', '1') == '1' or len({hh for hh, _ in table[c]}) == 1]
    for p in range(passes):
        prof = {c: profile(c, p, h) for c in members}
        union = sum(k.sum(0) for k in prof.values()) > 0
        idx = np.nonzero(union)[0]; n = len(idx)
        # step lists per core: (last pushed piece index needed, time)
        steps = {}
        for c in members:
            two = len({hh for hh, _ in table[c]}) > 1
            k = prof[c][:, idx]; w = 1 if two else WIDE
            if two:
                oh = [hh for hh in {hh for hh, _ in table[c]} if hh != h][0]
                ok = profile(c, p, oh)[:, idx]
            st = []
            for s in range(0, n, w):
                kk = k[:, s:s + w]; pairs = kk.sum(); mem = (kk.sum(1) > 0).sum()
                t = SYNC + TAB + MEM * mem + PAIR * pairs if pairs else POP * kk.shape[1]
                if CAPG and pairs:
                    more = -(-mem // CAPG) - -(-pairs // (4 * CAPG * w))  # never negative: pairs <= 4 * w * mem
                    t += more * (SYNC + TAB); added[0] += more; added[1] += 1
                if two:
                    kk2 = ok[:, s:s + w]; p2 = kk2.sum()
                    t += SYNC + TAB + MEM * (kk2.sum(1) > 0).sum() + PAIR * p2 if p2 else POP
                st.append((min(s + w, n) - 1, t))
            steps[c] = st
        Pt = np.zeros(n); done = {c: np.zeros(n) for c in members}  # pop time of each pushed piece per core
        ptr = {c: 0 for c in members}; clock = {c: 0.0 for c in members}; tp = 0.0
        for j in range(n):
            credit = max(done[c][j - B] for c in members) if j >= B else 0.0
            arrive = max(0.0, GATE * -(-((idx[j] * 4 + 3) // nb) // 2) / 4 - T0) if GATE and p == 0 else 0.0
            tp = max(tp, credit, arrive) + P_US; Pt[j] = tp
            for c in members:
                while ptr[c] < len(steps[c]) and steps[c][ptr[c]][0] <= j:
                    last, t = steps[c][ptr[c]]
                    clock[c] = max(clock[c], Pt[last]) + t
                    lo = steps[c][ptr[c] - 1][0] + 1 if ptr[c] else 0
                    done[c][lo:last + 1] = clock[c]; ptr[c] += 1
        work = {c: sum(t for _, t in steps[c]) for c in members}
        res.append((h, p, n, max(clock.values()) / 1e3, max(work.values()) / 1e3, np.mean(list(work.values())) / 1e3, n * P_US / 1e3))
r = np.array(res)
print(f"{src.split('/')[-1]} shard {shard} planned={planned} p={P_US} B={B} order={ORDER} wide={WIDE}: pushed pieces/pass {r[:,2].mean():.0f}; "
      f"pass time mean {r[:,3].mean():.2f} max {r[:,3].max():.2f} ms; busiest member work mean {r[:,4].mean():.2f} max {r[:,4].max():.2f}; member work mean {r[:,5].mean():.2f}")
for p in range(passes):
    q = r[r[:, 1] == p]; print(f"  pass {p + 1}: time mean {q[:,3].mean():.2f} max {q[:,3].max():.2f}; busiest work mean {q[:,4].mean():.2f}; mean work {q[:,5].mean():.2f}")

if A.get('live') == '1':
    need = []
    for c in range(cores):
        k = np.array([kept[h][u].reshape(pieces, 4).sum(1) > 0 for h, u in table[c]])
        k = k[k.any(1)]  # a unit with no kept piece needs no slot
        first, last = k.argmax(1), pieces - 1 - k[:, ::-1].argmax(1)
        need.append(max(((first <= j) & (last >= j)).sum() for j in range(pieces)))
    print(f"  units live at once per core: min {min(need)} mean {np.mean(need):.1f} max {max(need)} (units per core {base}-{base + 1})")
if CAPG:
    print(f"  capg={CAPG}: {added[0] / max(1, added[1]):.2f} kernel steps added per step with a kept block")
