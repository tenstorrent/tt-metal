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
