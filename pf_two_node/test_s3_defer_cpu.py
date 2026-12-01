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
