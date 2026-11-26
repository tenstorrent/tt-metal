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
