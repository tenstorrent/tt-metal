"""CPU: p_plan (pfrate 11-30, pf_zc5 P crash on .45 22:16Z: RESUME base 433,152 + 2,914-token delta split at the halo point m = 435,712 planned its exact last chunk
[433152, 435712) after the model's last_start(435712) = 433,024 -> ValueError in model.py, uncaught -> the P process exited). The model's last_start is mirrored by
p_prefix.last_start_exact (DECODER_SKIP=exact, SKIP_TAIL_START=cap)."""
import random

import pytest

from pf_two_node import p_plan as PL
from pf_two_node import p_prefix as PP

C = 5120
LS = PP.last_start_exact


def check(chunks, bypass, base, n):
    assert chunks and chunks[0][0] == base and chunks[-1][1] == n
    for (lo, hi, last), nxt in zip(chunks, chunks[1:] + [None]):
        assert hi - lo <= C and lo < hi
        if nxt is not None:
            assert nxt[0] == hi
        if last:
            assert lo <= LS(hi) or lo in bypass, (lo, hi, LS(hi), bypass)


def test_the_crash_case():
    n, base = 436066, 433152
    chunks, m, bypass = PL.plan_request(n, base, "resume", C, LS, end=n, halo=True)
    assert m == 435712 and chunks == [(433152, 435712, True), (435712, 436066, True)] and bypass == {433152, 435712}
    check(chunks, bypass, base, n)
    # the old planner's tail start for the split: the tailfit move went UP to base (433152 > last_start 433024); chunks_to never does
    assert PL.chunks_to(435712, base, C, LS) == [(433152, 435712, True)] and LS(435712) == 433024  # (-> a bypass is required, which only a resident cap may get)
    with pytest.raises(ValueError):  # the same plan for a ring CHECKPOINT at that position (layers 0-19 only, no valid decoder rings) is refused, never run
        PL.plan_request(n - 2000, base, "ckpt", C, LS, end=n - 2000, halo=False)


def test_every_kind_small_and_large_deltas_at_large_n_with_and_without_halo():
    rnd = random.Random(7)
    seen = set()
    for _ in range(4000):
        n = rnd.randrange(20000, 1044000)
        delta = rnd.choice([1, 31, 100, 511, 513, 1000, 2000, 2687, 2688, 2914, 3000, 5000, 5120, 8000, 20000])
        cap_e = max(0, (n - delta) // 32 * 32 if rnd.random() < 0.8 else n - delta)
        ckpt_pos = max(0, LS(n) - rnd.randrange(0, 3) * C) // 32 * 32
        opt = PP.resume_option(cap_e, ckpt_pos, n, LS(n), "both", C, 1044480, cap=n, zc=True)
        base, kind = (0, "cold") if opt is None else opt
        if kind == "same":
            continue
        for halo in (False, True):
            chunks, m, bypass = PL.plan_request(n, base, kind, C, LS, end=n, halo=halo)
            check(chunks, bypass, base, n)
            assert all(lo in (base, m) for lo in bypass)
            if m:
                assert m == n // 512 * 512 and (m, n, True) in chunks and any(hi == m for _l, hi, _x in chunks)
            seen.add((kind, bool(m)))
    assert {("resume", True), ("cont", True), ("ckpt", True), ("resume", False)} <= seen, seen


def test_tail_mode_and_short_prompts():
    for n in (1, 16, 100, 511, 513, 5121, 12300):
        chunks, m, bypass = PL.plan_request(n, 0, "cold", C, LS, end=n, halo=True)
        check(chunks, bypass, 0, n)
        assert m == (n // 512 * 512 if n % 512 and n >= 1024 else 0) or (m and n % 512)
    end = (436066 - 1) // 512 * 512  # tail mode: end = cap; no split
    chunks, m, _ = PL.plan_request(436066, 433152 - 5120, "resume", C, LS, end=end, halo=True)
    assert m == 0 and chunks[-1][1] == end


def test_no_split_near_max_seq():
    """gate records on .46 (01-12 02:10Z): N = 1,040,100 split at m = 1,039,872 ran the [m, n) chunk padded to 5120 rows past max_seq 1,044,480 -> the adapter's
    'chunk overruns the slot' (aborted alone, serving went on). Near max_seq there is no split; any chunk that would overrun is refused."""
    MS = 1044480
    chunks, m, bypass = PL.plan_request(1040100, 0, "cold", C, LS, end=1040100, halo=True, max_seq=MS)
    assert m == 0 and all(lo + C <= MS for lo, _h, _l in chunks)
    chunks, m, _ = PL.plan_request(1040100 - 4000, 0, "cold", C, LS, end=1040100 - 4000, halo=True, max_seq=MS)
    assert m == (1040100 - 4000) // 512 * 512 and all(lo + C <= MS for lo, _h, _l in chunks)
    for n in range(1000000, 1044224, 997):
        chunks, m, _ = PL.plan_request(n, 0, "cold", C, LS, end=n, halo=True, max_seq=MS)
        assert all(lo + C <= MS for lo, _h, _l in chunks), n


def test_ship_from_alignment():
    assert PL.ship_from(12288, 14300) == 12288
    assert PL.ship_from(12416, 14300) == 12288  # a page-aligned, not 512-aligned hit: re-ship 128 tokens
    assert PL.ship_from(12300, 12000) == 11776  # clamped to the state, then aligned
    assert PL.ship_from(700, 900, align=0) == 640  # align below the page -> whole pages only
    for d in range(0, 40000, 37):
        s = PL.ship_from(d, 10**6)
        assert s % 512 == 0 and d - 512 < s <= d
        for r, cols in ((2, 8), (1, 8)):
            assert (s // r // cols) % 32 == 0  # first key slab row is a whole bfp8 tile row


def test_align512_last_start(monkeypatch):
    monkeypatch.setenv("P_PLAN_ALIGN", "512")
    for n in (302100, 702100, 1037100, 300100, 12300, 33100):
        ch, hm, bp = PL.plan_request(n, 0, "cold", C, LS, end=n, halo=False, tailfit=True, max_seq=1044480)
        assert all(lo % 512 == 0 for lo, hi, last in ch), (n, ch[-3:])
        assert ch[-1][2] and ch[-1][1] == n and ch[-1][0] <= LS(n) and n - ch[-1][0] <= C
