"""The engram token loop's mode 3 (rows that are one text and its drafts, tt/spec), on the host only: no boards.

  python tests/test_engram_line.py

This script plays the device. Every feed's rows, as they would go to the chips, against the library's lookup of the row's three tokens (which
tests/test_engram_loop.py checks against the reference); then what a reload has to refuse, and ordinary rows before and after."""
import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E

NONE = 0x1FFFF


def main():
    tab = E.Tables(ram=False, populate=False, keep_warm=0)
    lp = E.TokenLoop(tab, [], [(0, 0, 0, 0, 0)] * 4)
    rng, bad, n = np.random.default_rng(0), 0, 0

    def want(rows, bucket=16):
        """rows {b: three tokens} -> uint16 [4, 96, bucket, 16], zeros in the others, and which rows count"""
        w = np.zeros((4, 96, bucket, 16), np.uint16)
        for b, t in rows.items():
            w[:, :, b] = tab.tiles(t, 1, 1)[:, 0].reshape(4, 96, 16)
        return w

    def same(got, rows, what):
        nonlocal bad, n
        g, w = got.view(np.uint16).reshape(4, 96, 16, 16), want(rows)
        for b in rows:
            n += 1
            if not np.array_equal(g[:, :, b], w[:, :, b]):
                bad += 1
                print(f"RES WRONG {what}, row {b}")

    def refused(mode, what):
        nonlocal bad
        try:
            lp.reload(seq + 1, np.full((len(mode), 3), 5), mode)
        except OSError:
            return print(f"RES ok    refused: {what}")
        bad += 1
        print(f"RES WRONG accepted: {what}")

    tok = lambda *s: rng.integers(0, 120000, s).astype(np.int32)
    seq = 0
    for rnd in range(6):
        # ordinary rows, going on by their own tokens
        last = tok(16, 3)
        seq += 1
        lp.reload(seq, last, [1] * 16)
        same(lp.play(seq), dict(enumerate(last)), "ordinary, reload")
        for _ in range(5):
            t = tok(16)
            seq += 1
            last = np.c_[last[:, 1:], t]
            same(lp.play(seq, t), dict(enumerate(last)), "ordinary, line")
        # a text and its drafts in rows 0-4
        k = 1 + rnd % 4
        last = tok(16, 3)
        seq += 1
        lp.reload(seq, last, [3] * (k + 1) + [0] * (15 - k))
        same(lp.play(seq), {b: last[b] for b in range(k + 1)}, "drafts, reload")
        for _ in range(20):
            t = np.full(16, NONE, np.int32)
            t[: 3 + k] = tok(3 + k)
            t[8:10] = rng.integers(0, 1 << 16, 2)  # accepted row, position
            seq += 1
            same(lp.play(seq, t), {b: t[b : b + 3] for b in range(k + 1)}, "drafts, line")
            assert (lp.tokens(seq) == t).all()
        refused([2] + [0] * 15, "a row goes on from a history of drafts")
        refused([3, 1] + [0] * 14, "drafts beside a row of its own")
        refused([3, 2] + [0] * 14, "drafts beside a kept row")
        refused([0] * 14 + [3, 0], "a row whose tokens end behind the line")
        refused([4] + [0] * 15, "no such mode")
        # rows not in use keep the mark; an own reload clears it, and then a kept row is right again
        seq += 1
        lp.reload(seq, tok(16, 3), [0] * 16)
        lp.play(seq)
        refused([2] + [0] * 15, "the same after a feed without rows")
        last = tok(16, 3)
        seq += 1
        lp.reload(seq, last, [1] * 16)
        same(lp.play(seq), dict(enumerate(last)), "ordinary after drafts")
        t = tok(16)
        seq += 1
        last = np.c_[last[:, 1:], t]
        same(lp.play(seq, t), dict(enumerate(last)), "ordinary after drafts, line")
        seq += 1
        lp.reload(seq, tok(16, 3), [2] * 16)
        same(lp.play(seq), dict(enumerate(last)), "kept row after that")
    lp.close()
    tab.close()
    print(f"RES {'PASS' if not bad else 'FAIL'}: {n} rows compared, {bad} wrong")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
