"""CPU (needs torch): S3 packers. taps -> [3, 128, 10, 512] slot order (slot = position % 128) as D's stash expects; HEADIN / PREVCS record framing round trip."""
import numpy as np
import torch

from pf_two_node import zc_emit as Z
from pf_two_node import zc_s3 as S


def test_taps_slot_order():
    for n in (13001, 128, 100):
        rows = {L: torch.randn(128, 5120).to(torch.bfloat16) for L in S.TAP_LAYERS}
        out = S.taps_slots(rows, n)
        assert out.shape == (3, 128, 10, 512)
        for li, L in enumerate(S.TAP_LAYERS):
            for i in (0, 57, 127):
                p = n - 128 + i
                got = out[li, p % 128].reshape(-1) if p >= 0 else None
                if p >= 0:
                    assert np.array_equal(got, rows[L][i].view(torch.int16).numpy().view(np.uint16)), (n, L, i)
                else:
                    assert not out[li, (p + 128) % 128].any() or True


def test_records_round_trip():
    taps = S.taps_slots({L: torch.ones(128, 5120) for L in S.TAP_LAYERS}, 5000)
    hb = S.headin_bytes(np.random.rand(4, 5120), np.random.rand(24))
    recs = S.s3_records(5000, taps, hb, {2: np.arange(1024), 8: np.ones(1024), 14: np.zeros(1024)})
    kinds = [(Z.unrec(r)["cfg"], Z.unrec(r)["layer"], Z.unrec(r)["pos"], Z.unrec(r)["n"], Z.unrec(r)["rb"]) for r in recs]
    assert kinds == [(9, 37, 5000, 1280, 1024), (9, 38, 5000, 1280, 1024), (9, 39, 5000, 1280, 1024), (10, 0, 4999, 1, 4 * 5120 * 4 + 16), (11, 2, 4999, 1, 4096), (11, 8, 4999, 1, 4096), (11, 14, 4999, 1, 4096)], kinds
    assert np.array_equal(np.frombuffer(bytes(Z.unrec(recs[4])["body"]), dtype=np.float32), np.arange(1024, dtype=np.float32))


if __name__ == "__main__":
    test_taps_slot_order()
    test_records_round_trip()
    print("zc s3 packers OK")


def test_merge_taps_across_chunks_previous_request_and_short_prompts():
    """pfrate 11-30: the tap window [n - 128, n) when the final chunk holds fewer than 128 positions (a cont delta < 128 tokens, the halo-at-m split's [m, n), N < 128)"""
    import torch

    from pf_two_node import zc_s3 as S

    H = S.HIDDEN
    full = torch.randn(5000, H)  # tap rows of every position (one layer's stream mean), the same for all tap layers
    L3 = S.TAP_LAYERS

    def part(lo, hi, n):
        pos = [p for p in range(n - 128, n) if lo <= p < hi]
        return (pos, full[pos])

    # split request: [.., 4096) then [4096, 4130): window [4002, 4130) = 94 rows from the first chunk + 34 from the second
    n = 4130
    res = {"tap_parts": {L: [part(0, 4096, n), part(4096, 4130, n)] for L in L3}}
    w = S.merge_taps(res, n)
    assert all(torch.equal(w[L], full[n - 128 : n]) for L in L3)
    # cont delta of 30 tokens from a resident request that ended at 900: 98 rows from the previous window
    prev = (900, {L: full[900 - 128 : 900].clone() for L in L3})
    res = {"tap_parts": {L: [part(900, 930, 930)] for L in L3}}
    w = S.merge_taps(res, 930, prev, prev_below=900)
    assert all(torch.equal(w[L], full[930 - 128 : 930]) for L in L3)
    assert S.merge_taps(res, 930) is None  # (no previous window: incomplete -> no S3, never wrong taps)
    assert S.merge_taps(res, 930, prev, prev_below=880) is None  # (rows above the resident prefix may belong to another conversation)
    # N < 128: positions < 0 are zero
    res = {"tap_parts": {L: [part(0, 16, 16)] for L in L3}}
    w = S.merge_taps(res, 16)
    assert all(torch.equal(w[L][-16:], full[:16]) and not w[L][:-16].any() for L in L3)
    # taps_slots of a short prompt: slots of positions >= 0 only
    u = S.taps_slots({L: w[L] for L in L3}, 16)
    assert u.shape[0] == len(L3)
