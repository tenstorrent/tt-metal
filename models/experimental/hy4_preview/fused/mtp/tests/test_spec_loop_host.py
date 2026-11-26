# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""spec_loop.spec_pass on the host: the verify pass on the plan test's store model (``Toy``), the draft pass on a
small random MTP layer that keeps its cache as the device does (every row of a pass appends its entry, then reads
the entries the host names; nothing is erased). Checked: the tokens are plain greedy's; every draft is the one
reference/mtp.py ``draft`` gives on the whole committed sequence; with a drafter made right on purpose more than one
token a pass is committed.
"""

import types

import torch

from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.fused.mtp import spec_loop
from models.experimental.hy4_preview.fused.mtp.tests.test_blocks_host import HostBlocks
from models.experimental.hy4_preview.fused.mtp.tests.test_plan_host import HIDDEN, VOCAB, Toy, small_mtp
from models.experimental.hy4_preview.reference import mtp as M


class HostSpec(HostBlocks):
    """Blocks' and SpecDecodeModel's interfaces on the Toy and a reference MTP layer."""

    def __init__(self, toy, layer):
        super().__init__(toy)
        self.layer, self.cache, self.hidden = layer, {}, None
        self.emb, self.head = toy.emb.float(), toy.head.float()
        self.model.read_hidden = lambda: self.hidden
        self.model.draft_pass = self.draft_pass
        self.oracle = None  # (key, position of the anchor) -> the draft to give instead of the layer's

    def step(self, plan, probe=None, want_logits=False):
        self.check(plan)
        ids, hidden = self.toy.run_pass(self.slots, plan.rows)
        self.hidden = torch.stack([torch.zeros(HIDDEN) if h is None else h.float() for h in hidden])
        self.positions = [None if r.token is None else r.position for r in plan.rows]
        return (ids, None) if want_logits else ids

    def block_input(self, hidden, tokens, positions):
        return self.layer.project(hidden.float(), self.emb[torch.as_tensor(tokens)], torch.as_tensor(positions))

    def draft_pass(self, x, visible=None):
        if visible is None:  # (the verify pass's own selection: every position up to the row's)
            visible = [None if p is None else (0, p) for p in self.positions]
        layer, rows = self.layer, [r for r, v in enumerate(visible) if v is not None]
        out = [0] * len(visible)
        with torch.no_grad():
            parts = {}
            for r in rows:  # the appends of the whole pass
                assert visible[r][1] == self.positions[r], "a row's own position is the top of what it sees"
                pos = torch.tensor([self.positions[r]])
                a, q_resid, latent, cos, sin = layer.latent(x[r][None], pos)
                self.cache.setdefault(self.slots[r], {})[self.positions[r]] = latent[0]
                parts[r] = (a, q_resid, cos, sin)
            for r in rows:  # then the reads
                lo, hi = visible[r]
                entries = torch.stack([self.cache[self.slots[r]][q] for q in range(lo, hi + 1)])
                attn = layer.attend(*parts[r], entries, torch.tensor([hi - lo + 1]))
                o = layer.finish(x[r][None], attn)
                out[r] = int(M.greedy(o, self.head))
                if self.oracle is not None:
                    out[r] = self.oracle.get((self.slots[r], hi), out[r])
        return out


def run(spec, prompts, slots, limit, width=2, own_table=True):
    layout = P.Layout.uniform(8, width, groups=len(prompts))
    spec.bind_layout(layout, slots)
    convs = [P.Conv.start(p) for p in prompts]
    left, got, passes, hist, drafts = [limit] * len(prompts), [[] for _ in prompts], 0, {}, {}
    history = [[p[0]] for p in prompts]
    while any(left):
        active = [c if left[g] else None for g, c in enumerate(convs)]
        plan, ids, _, verdicts, d = spec_loop.spec_pass(
            spec, spec.model, spec.block_input, layout, active, left, own_table=own_table
        )
        passes += 1
        for g, v in verdicts.items():
            first, n = plan.blocks[g]
            if v.generated and len(v.generated) == len(v.tokens):
                hist[(n, v.accepted)] = hist.get((n, v.accepted), 0) + 1
            got[g] += v.generated
            left[g] -= len(v.generated)
            history[g] += v.tokens
            if convs[g].drafts:
                drafts[(g, v.anchor)] = convs[g].drafts[0]
    return got, passes, hist, drafts, history


def test_spec_pass_on_the_host():
    toy, layer = Toy(), small_mtp()
    g = torch.Generator().manual_seed(4)
    prompts = [torch.randint(0, VOCAB, (n,), generator=g).tolist() for n in (9, 4, 12, 6)]
    # plain greedy: one row a conversation, no drafts
    spec = HostSpec(toy, layer)
    plain, plain_passes, _, _, _ = run(spec, prompts, [0, 1, 2, 3], 20, width=1)
    assert plain_passes == max(len(p) for p in prompts) - 1 + 20
    # blocks of 2 with the MTP layer's own drafts, on other slots
    spec = HostSpec(toy, layer)
    got, passes, hist, drafts, history = run(spec, prompts, [4, 5, 6, 7], 20)
    assert got == plain
    # every draft is reference/mtp.py's on the whole committed sequence (the hidden the verify rows gave)
    assert drafts
    for (gi, anchor), draft in drafts.items():
        key = [4, 5, 6, 7][gi]
        # the committed tokens' hidden: a plain run of the conversation's tokens up to the anchor
        ref_toy = Toy()
        ref_toy.reset([0])
        H = []
        for q in range(anchor + 1):
            _, hidden = ref_toy.run_pass([0] + [None] * 7, [P.Row(history[gi][q], q, q + 1)] + [P.IDLE_ROW] * 7)
            H.append(hidden[0].float())
        T = torch.tensor(history[gi][1 : anchor + 2])
        ref, _ = M.draft(layer, spec.emb, spec.head, torch.stack(H), T, 1, anchors=[anchor])
        assert int(ref[0, 0]) == draft, (gi, anchor, int(ref[0, 0]), draft)
    # drafts made right on purpose at two positions in three: more than one token a pass, the same tokens
    spec = HostSpec(toy, layer)
    truth = [p + t for p, t in zip(prompts, plain)]
    spec.oracle = {
        (key, q): truth[gi][q + 2]
        for gi, key in enumerate([1, 3, 5, 7])
        for q in range(len(truth[gi]) - 2)
        if q % 3
    }
    got, fast, hist, _, _ = run(spec, prompts, [1, 3, 5, 7], 20, own_table=False)
    assert got == plain and fast < passes and hist.get((2, 1), 0) > hist.get((2, 0), 0), (fast, passes, hist)


class HostSpecDevice(HostSpec):
    """DecodeModel.set_draft_input(block, steps=)'s interface on the host: the fill and the draft steps inside
    ``step``. A step runs the rows ``set_step_rows`` named one position further, on the layer's output and draft of
    the step before, and appends its entry; every other row idles in it."""

    def __init__(self, toy, layer, steps):
        super().__init__(toy, layer)
        m = self.model
        self.forced, self.step_rows, self.drafts, self.chain = [None] * 8, {}, None, []
        m.draft_block = types.SimpleNamespace(set_forced=lambda tokens: setattr(self, "forced", list(tokens)))
        m.draft_steps = [None] * steps
        m.set_step_rows = lambda rows, advance=None: setattr(self, "step_rows", dict(rows))
        m.read_drafts = lambda: self.drafts
        m.read_draft_steps = lambda: self.chain
        self.oracle_at = None  # (key, the row's position in the verify pass, depth 0 ..) -> the id to give

    def layer_pass(self, x, positions, depth, base):
        """The layer over the rows with a position: every row appends, then reads the entries up to its own.
        -> (ids, outputs). base[r]: the row's position in the verify pass (the oracle's key)."""
        layer, rows = self.layer, [r for r, p in enumerate(positions) if p is not None]
        ids, outs = [None] * len(positions), torch.zeros(len(positions), HIDDEN)
        with torch.no_grad():
            parts = {}
            for r in rows:
                a, q_resid, latent, cos, sin = layer.latent(x[r][None], torch.tensor([positions[r]]))
                self.cache.setdefault(self.slots[r], {})[positions[r]] = latent[0]
                parts[r] = (a, q_resid, cos, sin)
            for r in rows:
                entries = torch.stack([self.cache[self.slots[r]][q] for q in range(positions[r] + 1)])
                o = layer.finish(x[r][None], layer.attend(*parts[r], entries, torch.tensor([positions[r] + 1])))
                outs[r], ids[r] = o[0], int(M.greedy(o, self.head))
                if self.oracle_at is not None:
                    ids[r] = self.oracle_at.get((self.slots[r], base[r], depth), ids[r])
        return ids, outs

    def step(self, plan, probe=None, want_logits=False):
        out = super().step(plan, probe, want_logits)
        ids = out[0] if want_logits else out
        base = list(self.positions)
        rows = [r for r, p in enumerate(base) if p is not None]
        x = torch.zeros(8, HIDDEN)
        if rows:
            tokens = [ids[r] if self.forced[r] is None else self.forced[r] for r in rows]
            x[rows] = self.block_input(self.hidden[rows], tokens, [base[r] for r in rows]).float()
        self.drafts, outs = self.layer_pass(x, base, 0, base)
        self.chain, prev = [], self.drafts
        for i in range(1, len(self.model.draft_steps) + 1):
            pos = [base[r] + i if r in self.step_rows else None for r in range(8)]
            assert all(self.step_rows[r] == base[r] for r in self.step_rows), (self.step_rows, base)
            rows = [r for r, p in enumerate(pos) if p is not None]
            x = torch.zeros(8, HIDDEN)
            if rows:
                x[rows] = self.block_input(outs[rows], [prev[r] for r in rows], [pos[r] for r in rows]).float()
            prev, outs = self.layer_pass(x, pos, i, base)
            self.chain.append(prev)
        return out


def run_device(spec, prompts, slots, limit, width):
    layout = P.Layout.uniform(8, width, groups=len(prompts))
    spec.bind_layout(layout, slots)
    convs = [P.Conv.start(p) for p in prompts]
    left, got, passes, hist, drafts = [limit] * len(prompts), [[] for _ in prompts], 0, {}, {}
    history = [[p[0]] for p in prompts]
    while any(left):
        active = [c if left[g] else None for g, c in enumerate(convs)]
        plan, ids, _, verdicts, _ = spec_loop.spec_pass_device(spec, spec.model, layout, active, left)
        passes += 1
        for g, v in verdicts.items():
            first, n = plan.blocks[g]
            if v.generated and len(v.generated) == len(v.tokens):
                hist[(n, v.accepted)] = hist.get((n, v.accepted), 0) + 1
            got[g] += v.generated
            left[g] -= len(v.generated)
            history[g] += v.tokens
            if convs[g].drafts:
                # (the chain is the conversation's only when the anchor was the block's last row)
                assert len(convs[g].drafts) == (1 + len(spec.model.draft_steps) if v.accepted == n - 1 else 1)
                drafts[(g, v.anchor)] = convs[g].drafts
    return got, passes, hist, drafts, history


def test_spec_pass_device_with_draft_steps_on_the_host():
    """The draft inside the pass with two draft steps (the last row's chain), blocks of up to 4: the tokens are
    plain greedy's, every chain is reference/mtp.py's ``draft`` of depth 3 at its anchor on the committed sequence
    (stale entries of rejected rows and of earlier chains are never read), and with drafts made right on purpose
    blocks of 4 are accepted whole."""
    toy, layer = Toy(), small_mtp()
    g = torch.Generator().manual_seed(4)
    prompts = [torch.randint(0, VOCAB, (n,), generator=g).tolist() for n in (9, 4)]
    plain, plain_passes, _, _, _ = run(HostSpec(toy, layer), prompts, [0, 1], 24, width=1)
    spec = HostSpecDevice(toy, layer, steps=2)
    got, passes, hist, drafts, history = run_device(spec, prompts, [4, 5], 24, 4)
    assert got == plain
    assert drafts and any(len(d) == 3 for d in drafts.values())
    for (gi, anchor), mine in drafts.items():
        ref_toy = Toy()
        ref_toy.reset([0])
        H = []
        for q in range(anchor + 1):
            _, hidden = ref_toy.run_pass([0] + [None] * 7, [P.Row(history[gi][q], q, q + 1)] + [P.IDLE_ROW] * 7)
            H.append(hidden[0].float())
        T = torch.tensor(history[gi][1 : anchor + 2])
        ref, _ = M.draft(layer, spec.emb, spec.head, torch.stack(H), T, len(mine), anchors=[anchor])
        assert tuple(int(v) for v in ref[0]) == tuple(mine), (gi, anchor, ref[0].tolist(), mine)
    # drafts made right on purpose (four positions in five, every depth): blocks of 4 accepted whole
    spec = HostSpecDevice(toy, layer, steps=2)
    truth = [p + t for p, t in zip(prompts, plain)]
    spec.oracle_at = {
        (key, q, d): truth[gi][q + 2 + d]
        for gi, key in enumerate([2, 6])
        for q in range(len(truth[gi]))
        for d in range(3)
        if q + 2 + d < len(truth[gi]) and (q + d) % 5
    }
    got, fast, hist, _, _ = run_device(spec, prompts, [2, 6], 24, 4)
    assert got == plain and fast < passes, (fast, passes, hist)
    assert hist.get((4, 3), 0) > 0 and any(a < n - 1 for (n, a) in hist), hist
