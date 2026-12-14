# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tests/test_mtp_layer.py's own procedure, host only: the fill of every position and the draft chain with the device's
outputs fed back, run against a model that IS the reference (``HostModel``: MtpLayerModel's interface on
reference/mtp.py) on a small random layer and synthetic recordings. Every draft must then equal the reference file's,
the chain's too: the rows a recording's anchors are dealt to, the fill row run again before its draft rows, the stale
entries the draft rows leave in a row's cache.
"""

import types

import torch

from models.experimental.hy4_preview.fused.mtp import host_reference as HR
from models.experimental.hy4_preview.fused.mtp.tests import test_mtp_layer as T
from models.experimental.hy4_preview.fused.mtp.tests.test_plan_host import HIDDEN, VOCAB, small_mtp
from models.experimental.hy4_preview.reference import mtp as M


class HostModel:
    """step / read_output / reset_row / status of fused/mtp/layer_model.py MtpLayerModel on a reference layer: a row's
    cache is a tensor by position; a step writes the row's entry at its position (whatever was there) and attends
    the entries up to its own."""

    def __init__(self, layer, lm_head):
        self.layer, self.head = layer, lm_head.float()
        self.cache = [torch.zeros(0, 0)] * 8
        self._next = [0] * 8
        self.out = torch.zeros(8, HIDDEN)
        self.st = types.SimpleNamespace(canary_summary=lambda: {})

    def reset_row(self, row, keep=0):
        self._next[row] = keep

    def status(self):
        return {}

    def read_output(self):
        return self.out.clone()

    def step(self, x, positions):
        ids = [None] * 8
        with torch.no_grad():
            for r in range(8):
                if x[r] is None:
                    continue
                p = int(positions[r])
                assert p == self._next[r]
                pos, xr = torch.tensor([p]), x[r][None].float()
                a, q_resid, latent, cos, sin = self.layer.latent(xr, pos)
                c = self.cache[r]
                if p < c.shape[0]:
                    c[p] = latent[0]
                else:
                    assert p == c.shape[0], "a row's positions are written in order"
                    c = torch.cat([c.reshape(-1, latent.shape[1]), latent])
                self.cache[r] = c
                attn = self.layer.attend(a, q_resid, cos, sin, c, torch.tensor([p + 1]))
                out = self.layer.finish(xr, attn)
                self.out[r], ids[r], self._next[r] = out[0], int(M.greedy(out, self.head)), p + 1
        return ids


def test_procedure_on_the_reference(monkeypatch):
    layer = small_mtp()
    g = torch.Generator().manual_seed(21)
    emb, head = torch.randn(VOCAB, HIDDEN, generator=g), torch.randn(VOCAB, HIDDEN, generator=g)
    refs = {}
    for name, (S, N) in {"P": (70, 40), "Q": (55, 31)}.items():
        seq = {
            "rope_pairing": "interleaved",
            "input_ids": torch.randint(0, VOCAB, (S + 1,), generator=g),
            "prompt_len": N,
            "hidden": torch.randn(S, HIDDEN, generator=g),
        }
        refs[name] = HR.run(layer, emb, head, seq, dtype=torch.float32)
    names = ["P", "Q", "P", "Q"] * 2
    monkeypatch.setattr(T, "POSITIONS", 0)
    monkeypatch.setattr(T, "OUT_EVERY", 8)
    monkeypatch.setattr(T, "ANCHORS", 0)
    model = HostModel(layer, head)
    drafts, out_pcc, lengths = T.run_fill(model, refs, names, "host")
    summary, worst = T.report_fill(refs, names, drafts, out_pcc, lengths, "host")
    assert all(same == S for same, S, _, _ in summary.values()) and worst > 0.9999, (summary, worst)
    assert all(torch.equal(drafts[r], drafts[r + 4]) for r in range(4))
    block_input = lambda hidden, tokens, positions: layer.project(
        hidden.float(), emb[torch.as_tensor(tokens)].float(), torch.as_tensor(positions)
    )
    chain = T.run_chain(model, refs, names, block_input, lengths, "host")
    for name, (anchors, equal, a_dev, a_ref) in chain.items():
        assert anchors == refs[name]["anchors"].numel() and equal == [anchors] * T.DEPTH, (name, anchors, equal)
        assert a_dev == a_ref
    # a second fill over the caches the chain left (its draft rows' entries above each anchor): unchanged drafts
    again, _, _ = T.run_fill(model, refs, names, "host")
    assert all(torch.equal(a, b) for a, b in zip(again, drafts))
