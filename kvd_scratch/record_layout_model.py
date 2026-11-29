"""Host model of sparse_kv_dispatch's replay record layout (kvd3_worker.cpp, kvd3_origin.hpp), with the prefix / REST
stream split: every recorder's ranges inside the allocated buffer, and the 64 B alignment of every NoC transfer
(a DRAM read or write lands at the same offset within 64 B as its source)."""
import itertools


def rec_cap(rows, recorders):
    return (2 * ((5 * rows + recorders - 1) // recorders) + 3 * 5 * 64 + 64 + 3) & ~3


def replay_entries(max_rows, stripe, n):
    rows = -(-(max_rows // stripe) // n) * stripe
    return 256 + max(r * rec_cap(rows, r) for r in range(1, 63))


def check(max_rows, stripe, n, P, batch=64, align_fix=True):
    rows = -(-(max_rows // stripe) // n) * stripe
    rcap = rec_cap(rows, 2 * P)
    alloc = -(-replay_entries(max_rows, stripe, n) * 16 // 4096) * 256
    bad = []
    for rr in range(2 * P):
        rbase = 256 + rr * rcap
        assert rbase % 4 == 0
        for pn, rn in itertools.product((0, 1, 5, 63, 64, 65, rcap // 2), (0, 1, 3, 64, 67, rcap // 2 - 1)):
            if pn + rn > rcap:
                continue
            assert rbase + rcap <= alloc, (rr, rbase + rcap, alloc)
            # recording writes: prefix full batches at rbase + 64k (L1 offset 0); REST batches end-down
            for k in range(rn // batch):
                d = rbase + rcap - (k + 1) * batch
                if d % 4:
                    bad.append(("rest write", rr, pn, rn))
            if rn % batch:  # final REST flush: L1 offset (64 - rinb) * 16, DRAM rbase + rcap - rn
                if ((batch - rn % batch) - (rbase + rcap - rn)) % 4:
                    bad.append(("rest final write", rr, pn, rn))
            # replay reads of the REST stream (part 2): L1 rbatch (offset 0) <- DRAM entries
            i = 0
            while i < rn:
                first = rbase + rcap - rn + i
                skew = first & 3 if align_fix else 0
                nb = min(rn - i, batch - skew)
                if (first - skew) % 4:
                    bad.append(("rest read", rr, pn, rn, i))
                    break
                assert first - skew + nb + skew <= alloc
                i += nb
    return rcap, alloc, bad


for slabs in (8, 4):
    for P in (24, 16, 8):  # worker cores: 8 ports x K
        for fix in (False, True):
            rcap, alloc, bad = check(slabs * 32 * 160, 160, 32, P, align_fix=fix)
            print(f"slabs{slabs} P={P} align_fix={fix}: rcap {rcap}, last end {256 + 2 * P * rcap} <= alloc {alloc}; "
                  f"misaligned transfers {len(bad)} {bad[:2]}")
