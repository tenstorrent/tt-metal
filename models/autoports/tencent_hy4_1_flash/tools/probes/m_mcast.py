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
    return {
        "row_turns": ([(r, (0, r[0][1], 10, r[0][1]), four) for r in rows], True, 1, 0, 2048, 63),
        "box_turns": ([(right, (0, 0, 7, 7), four)], True, 1, 0, 2048, 63),
        "own": ([([r[0]], (0, r[0][1], 10, r[0][1]), four) for r in rows], False, 4, 0, 2048, 255),
        "row": ([(r, (0, r[0][1], 10, r[0][1]), four) for r in rows], False, 1, 0, 2048, 4095),
        "lanes": ([([(4, 0), (5, 0)], (0, 0, 10, 9), four)], False, 4, 1, 1536, 1023),
        "lanes_vc": ([([(4, 0), (5, 0)], (0, 0, 10, 9), lambda c: c[0])], False, 1, 1, 1536, 1023),
        "box": ([(right, (0, 0, 7, 7), four)], False, 1, 0, 2048, 4095),
    }[name]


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
            groups, turns, most, linked, size, gap = cases(base)
            st = D.Stage(m, SIZE)
            st.write(np.zeros((4, 110, SIZE // 4), np.uint32))
            mega, rt, group = int(seconds * 1.35e9) >> 20, {}, {}
            for g, (who, (x0, y0, x1, y1), vc) in enumerate(groups):
                for i, c in enumerate(who):
                    inside = x0 <= c[0] <= x1 and y0 <= c[1] <= y1
                    nxt = xy[who[(i + 1) % len(who)]]
                    # the token of round k at sender i is worth k + 1: the first one starts with one
                    rt[c] = [*xy[x0, y0], *xy[x1, y1], (x1 - x0 + 1) * (y1 - y0 + 1) - inside, i, vc(c), nxt[0] | nxt[1] << 8 if turns else 0, int(i > 0)]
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
