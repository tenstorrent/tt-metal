"""jw: static EPLB placement with S spare slots per chip: {layer: {device: [original experts]}} from the summed routing of every
dump under the given dirs (per column: its 8*S most frequent hot experts, each onto the least-loaded non-home chip with a free slot)."""
import glob, os, sys, torch
E, COLS, ROWS = 384, 4, 8
PERCOL, PER = E // COLS, E // (COLS * ROWS)
out, S, dirs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
tot = {}
for d in dirs:
    for f in glob.glob(os.path.join(d, "**", "routing_layer*_slot0_start0.pt"), recursive=True):
        L = int(os.path.basename(f).split("_")[1][5:])
        x = torch.load(f, weights_only=False)["expert_ids"].long().flatten()
        c = torch.bincount(x[x < E], minlength=E).float()
        tot[L] = tot.get(L, torch.zeros(E)) + c / c.sum()  # each text weighs the same
place = {}
for L, c in sorted(tot.items()):
    load = c.view(-1, PER).sum(1).clone()
    pl = {}
    for g in range(COLS):
        slots = {k: S for k in range(g * ROWS, (g + 1) * ROWS)}
        for i in torch.argsort(c[g * PERCOL:(g + 1) * PERCOL], descending=True)[: ROWS * S].tolist():
            e = g * PERCOL + i
            cands = [k for k, s in slots.items() if s > 0 and k != e // PER]
            if not cands:
                continue
            t = min(cands, key=lambda k: float(load[k]))
            pl.setdefault(t, []).append(e)
            slots[t] -= 1
            load[e // PER] -= c[e] / 2
            load[t] += c[e] / 2
    place[L] = pl
torch.save(place, out)
n = sum(len(v) for p in place.values() for v in p.values())
print(f"placement S={S}: {len(place)} layers, {n} replicas -> {out}")
