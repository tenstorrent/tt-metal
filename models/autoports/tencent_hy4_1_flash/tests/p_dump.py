"""What the experts stage of prefill has in L1 on chips that have stopped. Started by a test inside its own job (start()):

  python tests/p_dump.py heartbeat-file seconds l1-address out.npz '{"xdefs": ..., "readers": [[x, y], ...], "workers": [...]}'

Waits until the file has not been touched for so long, reads the stage's tables and the inbox trailers of all cores past the command
queue (tt-exalens, as tools/triage does), prints for each chip which tasks were drawn twice or never and who waits for what, and ends."""
import json, os, subprocess, sys, time
import numpy as np


def start(chain, l1, beat, seconds=40):
    """-> the waiting process; beat: a file that exists and is touched at every sign of progress; kill it before the devices are closed"""
    what = json.dumps(dict(xdefs=chain.mlp.xdefs, readers=chain.mlp.readers, workers=chain.mlp.workers))
    return subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), beat, str(seconds), hex(l1.buffer_address()), beat + ".npz", what])


def main():
    HB, LIMIT, L1, OUT, P = sys.argv[1], float(sys.argv[2]), int(sys.argv[3], 0), sys.argv[4], json.loads(sys.argv[5])
    D, RD, WK = P["xdefs"], P["readers"], P["workers"]
    X, SLOTS, PW, NR = L1 + 0x1000, D["PSLOTS"], D["PW"], 32
    while time.time() - os.path.getmtime(HB) < LIMIT:
        time.sleep(1)
    print("DUMP: no progress behind:", open(HB).read().strip(), flush=True)

    from ttexalens.coordinate import OnChipCoordinate
    from ttexalens.tt_exalens_init import init_ttexalens
    from ttexalens.tt_exalens_lib import read_from_device

    ctx, raw = init_ttexalens(), {}
    for dev in ctx.devices:
        d = ctx.devices[dev]
        tab, inbox = [], []
        for y in range(10):
            for x in range(11):
                at = OnChipCoordinate(x, y, "logical", d, "tensix")
                tab.append(np.frombuffer(read_from_device(at, X, dev, 0x8000, ctx), np.uint32))
                inbox.append(np.frombuffer(read_from_device(at, X + D["PINB"] + 32 * 3072, dev, 512, ctx), np.uint32))
        raw[f"tab{dev}"], raw[f"inbox{dev}"] = np.stack(tab), np.stack(inbox)
    np.savez(OUT, **raw)
    ix = lambda c: c[1] * 11 + c[0]
    for dev in ctx.devices:
        t, box = raw[f"tab{dev}"], raw[f"inbox{dev}"].reshape(110, 32, 4)
        w = lambda c, off: int(t[ix(c), off // 4])
        n = w(WK[0], 0x200)
        drawn = []
        print(f"DUMP chip {dev}: {n} tasks, next ticket {w(RD[0], 0x10)}, workers that reported {w(RD[0], 0x50)}, sums {w(RD[0], 0)} {w(RD[0], 0x40)}, check failed {w(RD[0], 0x164)}, list seen by {int((t[:, 0x20 // 4] == 1).sum())} cores", flush=True)
        for i, c in enumerate(WK):
            st = [w(c, 0x100 + 4 * k) for k in range(64)]
            q, taken = st[14], st[15]
            mine = [st[33 + k % 31] for k in range(max(0, taken - 31), taken)]
            drawn += mine
            freed, flags = w(c, 0x50), [w(c, 0x80 + 16 * s) for s in range(SLOTS)]
            if freed < q or not st[3]:
                print(f"DUMP   worker {i} {tuple(c)}: tickets {mine}, last answer {w(c, 0x40):#x}, slices asked {q}, used {freed}, flags {flags}, done {bool(st[3])}")
                for k in range(freed, q):
                    e = mine[k // 8 - taken] if k // 8 - taken >= -len(mine) else None
                    if e is None:
                        continue
                    bank, r = (k + e) & 7, e & 3
                    m = [w(RD[bank * 4 + r], 0x2E00 + 16 * i + 4 * j) for j in range(4)]
                    print(f"DUMP     slice {k} of ticket {e}: reader {r} of bank {bank} {tuple(RD[bank * 4 + r])}, its mailbox {m}")
        twice = sorted({x for x in drawn if drawn.count(x) > 1})
        print(f"DUMP   {len(drawn)} tickets, twice: {twice}, never: {[x for x in range(n) if x not in set(drawn)][:20]}")
        for i, c in enumerate(RD):
            st = [w(c, 0x100 + 4 * k) for k in range(64)]
            given, added = w(c, 0x30), w(c, 0x70)
            print(f"DUMP   reader {i % 4} of bank {i // 4} {tuple(c)}: requests to serve {(n + 3 - i % 4) // 4}, served {st[17] if st[16] else 'not done'}; rows {D['PT'] // NR * 16}, given {given}, added {added}, trailer of the next {box[ix(c), added % 32, :2].tolist()}")
    print("DUMP end", flush=True)


if __name__ == "__main__":
    main()
