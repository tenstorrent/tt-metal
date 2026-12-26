"""How often does a path-reserving multicast get lost when another multicast holds its virtual channel (Blackhole NoC, tt-isa-documentation
BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE)? Multicasts only, on all four chips, no model.

  python -m models.autoports.tencent_hy4_1_flash.tools.probes.m_mcast seconds case ..          (tools/djob.sh; exit 125 = one got stuck, reset)
Cases, all with random gaps and random sizes:
  row_turns  11 senders in every row to their row, in turns, each after the acknowledgements of the one before (the remedy)
  box_turns  8 senders to a box of 8 x 8, in turns in the same way
  own        one sender per row, its next multicast without waiting for the acknowledgements of the last three
  row        11 senders per row, each waits only for its own acknowledgements
  lanes      2 senders to all cores, data and flag linked, up to 4 unacknowledged each (dec_lane.cpp)
  lanes_vc   the same, the second sender on the other multicast channel, own acknowledgements awaited
  box        8 senders to a box of 8 x 8, each waits only for its own acknowledgements
  hubs       decode's senders on NoC 1 (use hubs.1): root to all cores; HUB, the three further hubs, WCORE, HOME in turn to the boxes K1 and K2,
             the second without waiting for the first (to_k)
  lines_free  straight lines that cross, blocks of 64 KB and a flag, not linked, no acknowledgements awaited, WITHOUT path reservation:
             stops the boards within seconds (deadlock), so give it last
Add .1 to a case for NoC 1. Overlaps are counted for a sender's own multicasts; for other senders' the expected number is printed: at the
start of a multicast every other sender of its group has one under way for the measured part of its time."""
import os, sys, threading
import numpy as np

SIZE, B = 0x40000, 0
WORDS = ("sent", "own", "busy_lo", "busy_hi", "time_lo", "time_hi", "stuck", "unacked", "longest", "done")


def cases(name):
    """-> [(senders, box (x0, y0, x1, y1), sender -> channel)], turns, unacknowledged at most, linked, bytes at most, mask of the gap"""
    rows = [[(x, y) for x in range(11)] for y in range(10)]
    right = [(8 + i % 3, i // 3) for i in range(8)]
    four = lambda c: 4
    k1, k2, hubs = (2, 6, 5, 9), (7, 7, 10, 8), [(5, 5), (10, 8), (9, 8), (8, 8), (9, 7), (10, 7), (7, 8)]
    return {
        "row_turns": ([(r, (0, r[0][1], 10, r[0][1]), four) for r in rows], True, 1, 0, 2048, 63),
        "box_turns": ([(right, (0, 0, 7, 7), four)], True, 1, 0, 2048, 63),
        "own": ([([r[0]], (0, r[0][1], 10, r[0][1]), four) for r in rows], False, 4, 0, 2048, 255),
        "row": ([(r, (0, r[0][1], 10, r[0][1]), four) for r in rows], False, 1, 0, 2048, 4095),
        "lanes": ([([(4, 0), (5, 0)], (0, 0, 10, 9), four)], False, 4, 1, 1536, 1023),
        "lanes_vc": ([([(4, 0), (5, 0)], (0, 0, 10, 9), lambda c: c[0])], False, 1, 1, 1536, 1023),
        "box": ([(right, (0, 0, 7, 7), four)], False, 1, 0, 2048, 4095),
        "hubs": ([(hubs, lambda c: [(0, 0, 10, 9)] if c == (5, 5) else [k1, k2], four)], False, 2, 0, 2048, 4095),
    }[name]


def lines_free(m, say, stalled, name, seconds, no):
    """rows from (0, j) to columns 1-5 and from (6, j) to 7-10, j = 0..7; from (0, 8), (0, 9) to columns 1-7; columns from (g, 0) to rows 1-7"""
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import noc
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D

    lines = [((0, j), (1, j, 5, j), 0) for j in range(8)] + [((6, j), (7, j, 10, j), 0) for j in range(8)] + [((0, j), (1, j, 7, j), 0) for j in (8, 9)] + [((g, 0), (g, 1, g, 7), 1) for g in range(11)]
    hit = lambda b, c: b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3]
    cross = lambda a, b: a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]
    out = {}
    for c, b, s in lines:
        out.setdefault(c, []).append((b, s))
    xy = {c: noc(m, c) for c in D.GRID}
    st = D.Stage(m, SIZE)
    st.write(np.zeros((4, 110, SIZE // 4), np.uint32))
    rs = {c: [0, len(v), *(a for b, s in v for a in (*xy[b[0], b[1]], *xy[b[2], b[3]], (b[2] - b[0] + 1) * (b[3] - b[1] + 1), s))] for c, v in out.items()}
    rc = {c: [1, sum(1 << s for _, b, s in lines if hit(b, c))] for c in D.GRID}
    assert max(sum(hit(b, c) and s == w for _, b, s in lines) for c in D.GRID for w in (0, 1)) == 1
    common = [st.l1.buffer_address() + B, int(seconds * 1.35e9) >> 20]
    ks = [D.kernel("../../tools/probes/kernels/mcast_lines.cpp", D.crs(list(r)), D.dm(1 - n, n), r, common) for r, n in ((rs, no), (rc, 1 - no))]
    guard = threading.Timer(seconds + 25, stalled, [f"{name}:"])
    guard.daemon = True
    guard.start()
    ttnn.generic_op([st.l1, st.l1], D.per_chip(lambda c: ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[])))
    ttnn.synchronize_device(m)
    got = st.read()
    guard.cancel()
    at = [D.GRID.index(c) for c in rs]
    r, k = got[:, at, 0x80 // 4 : 0xA0 // 4].astype(np.int64), got[:, :, 0xC0 // 4 : 0xDC // 4].astype(np.int64)
    assert (r[..., 7] == 0xD0E).all() and (k[..., 6] == 0xD0E).all(), f"{name}: cores without a result"
    n = r[..., 0].astype(float)
    duty = r[..., 1] / np.maximum(n, 1)
    over = sum((n[:, i] / len(out[c]) * duty[:, j] / len(out[d])).sum() for i, c in enumerate(rs) for b, _ in out[c] for j, d in enumerate(rs) for e, _ in out[d] if c != d and cross(b, e))
    say(f"{name}: {n.sum():.3e} blocks of 64 KB with a flag ({n.sum() * 5:.3e} multicasts) by {len(rs)} senders on each of 4 chips, {(r[..., 2] + r[..., 3] * 2.0**32).max() / 1.35e9:.1f} s; own one before still under way at "
        f"{r[..., 1].sum():.3e}, crossing lines under way (expected) {over:.3e}; longest wait {r[..., 6].max()} cycles; {k[..., 0].sum():.3e} flags checked, {k[..., 1].sum()} packets later than their flag, {k[..., 2].sum()} flags out of order")
    stuck, behind = np.argwhere(r[..., 4] > 0), np.argwhere(k[..., 3] > 0)
    if len(stuck) or len(behind):
        say(f"{name}: STUCK: senders (chip, core, 1 no room / 2 no acknowledgement, missing)", [(int(a), list(rs)[b], int(r[a, b, 4]), int(r[a, b, 5])) for a, b in stuck[:12]],
            "; receivers that miss the end (chip, core, lines)", [(int(a), D.GRID[b], int(k[a, b, 3])) for a, b in behind[:12]])
        os._exit(125)
    say(f"{name}: {'none lost' if not (k[..., 1].any() or k[..., 2].any()) else 'FAIL: order broken'}")
    st.free()


def main(seconds, names):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh, noc
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D

    say = lambda *a: print("RES", *a, flush=True)

    def stalled(what):
        say(what, "- the host waited too long, no counts; exit for a reset")
        os._exit(125)

    with mesh() as m:
        xy = {c: noc(m, c) for c in D.GRID}
        for name in names:
            base, no = name.split(".")[0], int(name.endswith(".1"))
            if base == "lines_free":
                lines_free(m, say, stalled, name, seconds, no)
                continue
            groups, turns, most, linked, size, gap = cases(base)
            st = D.Stage(m, SIZE)
            st.write(np.zeros((4, 110, SIZE // 4), np.uint32))
            mega, rt, group = int(seconds * 1.35e9) >> 20, {}, {}
            for g, (who, boxes, vc) in enumerate(groups):
                for i, c in enumerate(who):
                    box = lambda b: [*xy[b[0], b[1]], *xy[b[2], b[3]], (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - (b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3])]
                    bs = [box(b) for b in (boxes(c) if callable(boxes) else [boxes])]
                    nxt = xy[who[(i + 1) % len(who)]]
                    # the token of round k at sender i is worth k + 1: the first one starts with one
                    rt[c] = [*bs[0], i, vc(c), nxt[0] | nxt[1] << 8 if turns else 0, int(i > 0), *(bs[1] if len(bs) > 1 else [0] * 5)]
                    group[c] = g
            common = [st.l1.buffer_address() + B, size, gap, most, linked, mega, 1]
            k = D.kernel("../../tools/probes/kernels/mcast_overlap.cpp", D.crs(list(rt)), D.dm(1 - no, no), rt, common)
            guard = threading.Timer(seconds + 25, stalled, [f"{name}:"])
            guard.daemon = True
            guard.start()
            ttnn.generic_op([st.l1, st.l1], D.per_chip(lambda c: ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])))
            ttnn.synchronize_device(m)
            got = st.read()
            guard.cancel()
            at = [D.GRID.index(c) for c in rt]
            w = {n: got[:, at, 0x80 // 4 + i].astype(np.float64) for i, n in enumerate(WORDS)}
            assert (w["done"] == 0xD0E).all(), f"{name}: {int((w['done'] != 0xD0E).sum())} senders left no result"
            busy, time = w["busy_lo"] + w["busy_hi"] * 2**32, w["time_lo"] + w["time_hi"] * 2**32
            duty = busy / np.maximum(time, 1)
            gi = np.array([group[c] for c in rt])
            others = np.stack([sum(duty[:, j] for j in range(len(gi)) if gi[j] == gi[i] and j != i) if (gi == gi[i]).sum() > 1 else np.zeros(4) for i in range(len(gi))], 1)
            crossing = 0.0 if turns else float((w["sent"] * others).sum())
            bad = int((w["stuck"] > 0).sum())
            say(f"{name}: {w['sent'].sum():.3e} multicasts{' with a linked flag' if linked else ''} by {len(gi)} senders on each of 4 chips, {time.max() / 1.35e9:.1f} s; own one before still under way at {w['own'].sum():.3e}, "
                f"other senders' under way (expected) {crossing:.3e}; one is under way {busy.sum() / max(w['sent'].sum(), 1):.0f} cycles, longest wait {w['longest'].max():.0f}")
            if bad:
                for ch in range(4):
                    v = [(c, {1: 'no room in the command buffer', 2: 'no acknowledgement'}[int(w['stuck'][ch, i])], int(w["unacked"][ch, i])) for i, c in enumerate(rt) if w["stuck"][ch, i]]
                    if v:
                        say(f"{name}: STUCK on chip {ch}: {len(v)} senders, after {w['sent'][ch].sum():.3e} multicasts of the chip:", v[:12])
                os._exit(125)
            say(f"{name}: none lost")
            st.free()


if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2:])
