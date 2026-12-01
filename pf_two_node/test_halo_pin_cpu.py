"""CPU: halo_pin (pin_natural / arm / take) against a fake WindowRing with the model's block bookkeeping (pos / vend / own per 32-row block, 192 rows, rows per chip)"""
import torch

from pf_two_node import halo_pin as HP

RING = 192


class FakePin:
    BLOCKS = RING // 32

    def __init__(self, chips=2):
        self.chips = [torch.zeros(RING, 512, dtype=torch.bfloat16) for _ in range(chips)]
        self.reset()

    def reset(self):
        self.pos, self.vend, self.own = [None] * self.BLOCKS, [0] * self.BLOCKS, [None] * self.BLOCKS

    def put_positions(self, rows_by_pos, p0, p1, valid, owner):
        for q in range(p0 // 32 * 32, p1, 32):
            j = (q // 32) % self.BLOCKS
            for p in range(max(q, p0), min(q + 32, p1)):
                self.chips[owner or 0][p % RING] = rows_by_pos[p]
            self.pos[j], self.vend[j], self.own[j] = q, max(q, min(q + 32, valid)), owner

    def host_rows(self):
        return self.chips


class FakeCache:
    def __init__(self):
        self.pin, self.pin_at = FakePin(), 999_999


def test_pin_halo_equals_positions_and_restores():
    m = 4096
    full = torch.randn(5000, 512).to(torch.bfloat16)
    cs = [FakeCache() for _ in range(3)]
    saved = HP.arm(cs, m)
    assert saved == [999_999] * 3 and all(c.pin_at == m for c in cs)
    for i, c in enumerate(cs):  # (the model's _pin_put: only [pin_at - 128, pin_at), blocks owned by different chips)
        c.pin.put_positions(full, m - 128, m - 64, m + 300, owner=0)
        c.pin.put_positions(full, m - 64, m, m + 300, owner=1)
    out = HP.take(cs, m, saved)
    for L in range(3):
        for p in range(m - 128, m):
            assert torch.equal(out[L][p % 128], full[p])
    assert all(c.pin_at == 999_999 and all(x is None for x in c.pin.pos) for c in cs)


def test_incomplete_pin_gives_none():
    m = 4096
    full = torch.randn(5000, 512).to(torch.bfloat16)
    cs = [FakeCache()]
    saved = HP.arm(cs, m)
    cs[0].pin.put_positions(full, m - 64, m, m, owner=0)  # (only half of the window: e.g. a cont request starting above m - 128)
    assert HP.take(cs, m, saved) is None


def test_no_pin_no_arm():
    c = FakeCache()
    c.pin = None
    assert HP.arm([c], 4096) is None
