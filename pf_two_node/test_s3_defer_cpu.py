"""CPU: P_ZC_S3_DEFER (pfrate 12-01): the S3 hooks take device copies inside the forward and read them in take(); the captured rows equal the immediate reads.
(.45 [M]: S3 capture with immediate reads cost ~0.12 s per small-delta request: 0.41 vs 0.28 s with S3 off.) A fake ttnn stands in for the device tensors."""
import sys
import types

import torch

from pf_two_node import zc_s3 as S


class FakeT:
    def __init__(self, shards):
        self.shards = shards
        self.shape = shards[0].shape


def install_fake_ttnn(monkeypatch):
    fake = types.SimpleNamespace(
        DRAM_MEMORY_CONFIG=None,
        clone=lambda t, memory_config=None: FakeT([s.clone() for s in t.shards]),
        deallocate=lambda t: None,
        get_device_tensors=lambda t: t.shards,
        to_torch=lambda s: s,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    return fake


def test_deferred_reads_equal_immediate(monkeypatch):
    install_fake_ttnn(monkeypatch)
    sp, tp, rows = 2, 2, 512  # (4 chips x 128 own rows)
    n, s0 = 400, 0
    streams = FakeT([torch.randn(1, 1, rows // (sp * tp), S.HC * S.HIDDEN) for _ in range(sp * tp)])
    pos = list(range(n - S.TAP_ROWS, n))
    imm = S.own_rows(streams, pos, s0, sp, tp, rows)
    cap = types.SimpleNamespace(sp=sp, tp=tp, res={}, pending=[], armed=(n, s0, rows))
    cap.pending.append(("tap", 37, S._ttnn().clone(streams), pos, s0, rows))
    for q in range(sp * tp):  # the model overwrites its buffer after the layer: the copy must not see it
        streams.shards[q].zero_()
    r = S.S3Capture.take(cap)
    want = imm.reshape(len(pos), S.HC, S.HIDDEN).mean(dim=1)
    assert torch.equal(r["taps"][37], want) and torch.equal(r["tap_parts"][37][0][1], want)


def _fake_slice(t, b, e, memory_config=None):
    return FakeT([s[b[0] : e[0], b[1] : e[1], b[2] : e[2], b[3] : e[3]].clone() for s in t.shards])


def test_sliced_copies_equal_full_reads(monkeypatch):
    """P_ZC_S3_SLICE: only the 32-aligned row ranges holding the positions are copied (and read); the rows equal own_rows() of the whole tensor,
    for own-rows tensors (positions spanning two chips) and row-split TP-replicated ones, single rows and the 128-row tap window."""
    fake = install_fake_ttnn(monkeypatch)
    fake.slice = _fake_slice
    sp, tp, rows = 4, 2, 1280  # own rows: 160 a chip (not a multiple of the 128-row window: windows cross chips)
    for layout_rows in (rows // (sp * tp), rows // sp):
        t = FakeT([torch.randn(1, 1, layout_rows, 64) for _ in range(sp * tp)])
        for n in (128, 150, 161, 300, 777, 1280):
            for pos in (list(range(n - S.TAP_ROWS, n)), [n - 1]):
                sc = S.slice_copy(t, pos, 0, sp, tp, rows)
                assert all((hi := _p[0].shards[0].shape[-2]) <= layout_rows and _p[1] % 32 == 0 for _p in sc["parts"])
                assert sum(_p[0].shards[0].shape[-2] for _p in sc["parts"]) <= len(pos) + 2 * 64
                assert torch.equal(S.own_rows_sliced(sc, pos), S.own_rows(t, pos, 0, sp, tp, rows)), (layout_rows, n, len(pos))


def test_take_with_sliced_copies(monkeypatch):
    fake = install_fake_ttnn(monkeypatch)
    fake.slice = _fake_slice
    monkeypatch.setenv("P_ZC_S3_SLICE", "1")
    sp, tp, rows = 2, 2, 512
    n, s0 = 400, 0
    streams = FakeT([torch.randn(1, 1, rows // (sp * tp), S.HC * S.HIDDEN) for _ in range(sp * tp)])
    pos = list(range(n - S.TAP_ROWS, n))
    want = S.own_rows(streams, pos, s0, sp, tp, rows).reshape(len(pos), S.HC, S.HIDDEN).mean(dim=1)
    cap = types.SimpleNamespace(sp=sp, tp=tp, res={}, pending=[("tap", 37, S.slice_copy(streams, pos, s0, sp, tp, rows), pos, s0, rows)], armed=(n, s0, rows))
    for q in range(sp * tp):
        streams.shards[q].zero_()
    r = S.S3Capture.take(cap)
    assert torch.equal(r["taps"][37], want)
