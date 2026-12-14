# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fused/mtp/plan.py on a small random model, host only (no device).

The model (``Toy``) is a causal decoder with a cache store per conversation that behaves as the device's does: in
every layer ALL rows of a pass write their cache row at their position first, then every row reads the rows below
its visible length of the conversation it is bound to. Rows are never erased: what a rejected draft's row wrote
stays until a later pass writes that position again. A position nobody ever wrote holds NaN.

Checked: with every drafter (an oracle, one that is always wrong, scripted ones that are right on the first m
drafts for every m, a random mix, and reference/mtp.py's layer driven by the plan) and every block width, in passes
of 8 and of 16 rows shared by 1 to 8 conversations, the tokens a conversation generates are exactly those of plain
greedy decoding, one token a pass; every accepted count 0 .. k occurs; the committed part of the store was written
with the committed tokens; and the MTP chain driven pass by pass (fill of the verified rows, draft rows on the
layer's own output, stale entries left in place, a ring cache) gives the drafts reference/mtp.py ``draft`` gives
when it recomputes the whole sequence.
"""

import math

import pytest
import torch

from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.reference import mtp as M
from models.experimental.hy4_preview.reference.attention import AttentionConfig
from models.experimental.hy4_preview.reference.decoder import DecoderConfig
from models.experimental.hy4_preview.reference.ihc import IHCConfig
from models.experimental.hy4_preview.reference.indexer import IndexerConfig
from models.experimental.hy4_preview.reference.moe import MoEConfig

HIDDEN, VOCAB, MAX_POSITIONS = 96, 211, 192


def small_mtp():
    """A small random MTP layer (reference/test_mtp_host.py's, with a top-k the test's sequences stay under)."""
    cfg = M.MTPConfig(
        decoder=DecoderConfig(
            attention=AttentionConfig(
                hidden_size=HIDDEN,
                num_heads=4,
                q_lora_rank=48,
                kv_lora_rank=24,
                qk_nope_head_dim=12,
                qk_rope_head_dim=8,
                v_head_dim=16,
            ),
            moe=MoEConfig(hidden_size=HIDDEN, num_experts=16, top_k=4, intermediate_size=40),
            ihc=IHCConfig(dim=HIDDEN),
            index_topk=MAX_POSITIONS,
        ),
        indexer=IndexerConfig(
            hidden_size=HIDDEN, q_lora_rank=48, num_heads=2, head_dim=16, qk_rope_head_dim=8, topk=MAX_POSITIONS
        ),
    )
    torch.manual_seed(7)
    layer = M.Hy4MTP(cfg).eval()
    with torch.no_grad():
        for p in (layer.enorm, layer.hnorm, layer.final_layernorm, layer.input_layernorm):
            p.add_(0.1 * torch.randn_like(p))
        layer.self_attn.learnable_sink_param.add_(torch.randn(4))
        layer.mlp.router_bias.add_(0.05 * torch.randn(16))
        for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "linear_gate"):
            getattr(layer.self_attn, name).mul_(20)
    return layer


class Toy:
    """The small backbone. Float64 and one row at a time, so that a row's result is a function of its token, its
    position and the store rows it reads, to the last bit, whatever else is in the pass."""

    def __init__(self, layers=3, seed=11):
        g = torch.Generator().manual_seed(seed)
        rnd = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
        self.layers = layers
        self.emb, self.head = rnd(VOCAB, HIDDEN), rnd(VOCAB, HIDDEN)
        scale = 1.0 / math.sqrt(HIDDEN)
        self.wk = [rnd(HIDDEN, HIDDEN) * scale for _ in range(layers)]
        self.wq = [rnd(HIDDEN, HIDDEN) * scale for _ in range(layers)]
        self.wv = [rnd(HIDDEN, HIDDEN) * scale for _ in range(layers)]
        self.wm = [rnd(HIDDEN, HIDDEN) * scale for _ in range(layers)]
        self.pos = rnd(MAX_POSITIONS, HIDDEN) * 0.5
        self.store, self.writer, self.passes, self.row_passes = {}, {}, 0, 0

    def reset(self, keys):
        self.store = {
            k: torch.full((self.layers, MAX_POSITIONS, HIDDEN), float("nan"), dtype=torch.float64) for k in keys
        }
        self.writer = {k: [None] * MAX_POSITIONS for k in keys}
        self.passes = self.row_passes = 0

    def run_pass(self, bound, rows):
        """bound[r]: the conversation row r is bound to (its frame table); rows[r]: plan.Row. Returns (greedy ids,
        final normed hidden), one per row (None for an idle row)."""
        live = [r for r, row in enumerate(rows) if row.token is not None]
        h = {r: self.emb[rows[r].token].clone() for r in live}
        for r in live:
            assert rows[r].position != P.IDLE and bound[r] is not None
            self.writer[bound[r]][rows[r].position] = rows[r].token
        for l in range(self.layers):
            for r in live:  # the appends of the whole pass
                self.store[bound[r]][l, rows[r].position] = torch.tanh(self.wk[l] @ h[r]) + self.pos[rows[r].position]
            for r in live:  # then the reads
                entries = self.store[bound[r]][l, : rows[r].visible]
                p = torch.softmax(entries @ (self.wq[l] @ h[r]) / math.sqrt(HIDDEN), dim=0)
                h[r] = h[r] + torch.tanh(self.wv[l] @ (p @ entries))
                h[r] = h[r] + 0.5 * torch.tanh(self.wm[l] @ h[r])
        ids, hidden = [None] * len(rows), [None] * len(rows)
        for r in live:
            hn = h[r] * torch.rsqrt(h[r].square().mean())
            assert bool(torch.isfinite(hn).all()), f"row {r} read a position nobody wrote: {rows[r]}"
            ids[r], hidden[r] = int((self.head @ hn).argmax()), hn
        self.passes += 1
        self.row_passes += len(live)
        return ids, hidden


def prompts_of(n, seed=5, lengths=(7, 12, 3, 9, 1, 5, 10, 4)):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randint(0, VOCAB, (lengths[k % len(lengths)],), generator=g).tolist() for k in range(n)}


def generate(toy, prompts, limit, rows=8, max_width=1, drafter=None, stop=(), layout=None, stats=None):
    """Every conversation of ``prompts`` decoded greedily for ``limit`` tokens, in passes of ``rows`` rows shared
    by the conversations still running (plan.Layout.spread, or the fixed ``layout`` with group g = conversation
    g). Returns {key: generated tokens}. stats: a dict that receives [(rows of the block, accepted)] of every
    draft block."""
    toy.reset(prompts)
    convs = {k: P.Conv.start(v) for k, v in prompts.items()}
    history = {k: [prompts[k][0]] for k in prompts}  # the committed tokens by position
    out, left = {k: [] for k in prompts}, {k: limit for k in prompts}
    active = sorted(prompts)
    while active:
        lay = layout or P.Layout.spread(rows, len(active), max_width, first=toy.passes)
        keys = active if layout is None else sorted(prompts)
        group_convs = [convs[k] if k in active else None for k in keys]
        plan = P.plan_pass(lay, group_convs, MAX_POSITIONS)
        for g, (first, n) in plan.blocks.items():
            conv, key = group_convs[g], keys[g]
            P.check_visibility(conv, plan.rows[first : first + n])
            assert history[key][conv.position] == conv.token and len(history[key]) == conv.committed
            # every committed position below the block was last written with its committed token
            assert toy.writer[key][: conv.position] == history[key][: conv.position], key
        bound = [keys[g] if g is not None and g < len(keys) else None for g in lay.binding()]
        ids, hidden = toy.run_pass(bound, plan.rows)
        verdicts = P.verify_pass(plan, group_convs, ids, limits=[left.get(k) for k in keys], stop=stop)
        for g, v in verdicts.items():
            key, conv = keys[g], group_convs[g]
            first, n = plan.blocks[g]
            was_draft = any(r.depth for r in plan.rows[first : first + n]) and len(v.generated) == len(v.tokens)
            if stats is not None and was_draft:
                stats.setdefault(key, []).append((n, v.accepted))
            out[key] += v.generated
            left[key] -= len(v.generated)
            history[key] += v.tokens
            assert conv.position == len(history[key]) - 1 and conv.written >= conv.position
            assert list(v.stale) == list(range(conv.position, v.position + n))
            done = v.stopped or left[key] == 0
            if drafter is not None:
                depth = 0 if done or conv.forced else max_width - 1
                drafts = drafter.after(key, conv, v, [hidden[first + j] for j, _, _ in v.fill], depth)
                if not done and not conv.forced:
                    conv.drafts = tuple(drafts)
            if done:
                active = [k for k in active if k != key]
    for key in prompts:  # the committed part of every store, at the end
        assert toy.writer[key][: len(history[key]) - 1] == history[key][:-1]
    return out


class Scripted:
    """Drafts from the known continuation: right on the first ``right(key, position)`` drafts, then wrong; behind
    the first wrong one the true tokens again when ``resume`` (the walk must stop at the first wrong draft)."""

    def __init__(self, truth, right, resume=False):
        self.truth, self.right, self.resume = truth, right, resume

    def after(self, key, conv, verdict, hiddens, depth):
        want = self.truth[key][conv.position + 1 : conv.position + 1 + depth]
        m = self.right(key, conv.position)
        return tuple(t if j < m or (self.resume and j > m) else (t + 1 + j) % VOCAB for j, t in enumerate(want))


class MtpChain:
    """The MTP layer driven by the plan: after every pass the fill of the block's verified rows, then the draft
    rows. The layer's cache holds one entry per slot (plan.Ring) and is never cleared: stale entries of draft rows
    stay until a fill or a later draft row writes the position again."""

    def __init__(self, layer, embedding, lm_head, ring=None, ahead=0, check=True):
        self.layer, self.emb, self.head = layer, embedding.float(), lm_head.float()
        self.ring = P.Ring(ring or MAX_POSITIONS, ahead=ahead if ring else 0)
        self.check = check
        self.cache, self.hidden, self.next = {}, {}, {}
        self.calls = self.fill_rows = self.step_rows = 0

    def _row(self, key, hidden, token, position):
        """One row of the layer at ``position``: its entry is written, then it attends what its ring shows."""
        layer, pos = self.layer, torch.tensor([position])
        x = layer.project(hidden[None].float(), self.emb[token][None], pos)
        a, q_resid, latent, cos, sin = layer.latent(x, pos)
        self.cache.setdefault(key, {})[self.ring.slot(position)] = latent[0]
        return x, a, q_resid, cos, sin

    def _attend(self, key, x, a, q_resid, cos, sin, position):
        slots = self.ring.slots(position)
        entries = torch.stack([self.cache[key][s] for s in slots])
        out = self.layer.attend(a, q_resid, cos, sin, entries, torch.tensor([len(slots)]))
        return self.layer.finish(x, out)[0]

    def after(self, key, conv, verdict, hiddens, depth):
        self.calls += 1
        with torch.no_grad():
            rows = [self._row(key, h, token, position) for h, (_, position, token) in zip(hiddens, verdict.fill)]
            for h, (_, position, token) in zip(hiddens, verdict.fill):
                self.hidden.setdefault(key, {})[position] = h.float()
                self.next.setdefault(key, {})[position] = token
            outs = [self._attend(key, *row, position) for row, (_, position, _) in zip(rows, verdict.fill)]
            self.fill_rows += len(rows)
            if depth == 0 or not rows:
                return ()
            anchor = verdict.anchor
            assert anchor == conv.position - 1
            out = outs[-1]
            drafts, outputs = [int(M.greedy(out[None], self.head))], [out]
            for step in P.draft_steps(anchor, depth):
                row = self._row(key, out, drafts[-1], step.position)
                assert self.ring.count(step.position) == min(self.ring.size - self.ring.ahead, step.visible)
                out = self._attend(key, *row, step.position)
                drafts.append(int(M.greedy(out[None], self.head)))
                outputs.append(out)
                self.step_rows += 1
            if self.check:
                self._against_reference(key, anchor, drafts, outputs)
            return tuple(drafts)

    def _against_reference(self, key, anchor, drafts, outputs):
        """reference/mtp.py on the whole committed sequence: the drafts after ``anchor``. With a ring: a first pass
        over the window each row sees (an entry depends on its own row only)."""
        layer, depth = self.layer, len(drafts)
        H = torch.stack([self.hidden[key][q] for q in range(anchor + 1)])
        T = torch.tensor([self.next[key][q] for q in range(anchor + 1)])
        if self.ring.size >= MAX_POSITIONS:
            ref, ref_out = M.draft(layer, self.emb, self.head, H, T, depth, anchors=[anchor])
            assert ref[0].tolist() == drafts, (key, anchor, ref[0].tolist(), drafts)
            assert torch.allclose(ref_out[:, 0], torch.stack(outputs), atol=2e-5)
            return
        h, t = H, T
        for j in range(depth):
            lo = anchor + j - self.ring.count(anchor + j) + 1
            positions = torch.arange(lo, anchor + j + 1)
            out = layer.fill(h[lo:], self.emb[t[lo:]], positions)[0][-1]
            assert int(M.greedy(out[None], self.head)) == drafts[j], (key, anchor, j)
            assert torch.allclose(out, outputs[j], atol=2e-5)
            h, t = torch.cat([h, out[None]]), torch.cat([t, torch.tensor([drafts[j]])])


@pytest.fixture(scope="module")
def toy():
    return Toy()


@pytest.fixture(scope="module")
def plain(toy):
    """Plain greedy: one row a conversation and pass. {number of conversations: {key: tokens}}."""
    out = {}
    for n in (1, 2, 3, 5, 8):
        prompts = prompts_of(n)
        out[n] = generate(toy, prompts, limit=40)
        assert all(len(v) == 40 for v in out[n].values())
    return out


def truth_of(prompts, generated):
    return {k: prompts[k] + generated[k] for k in prompts}


# ---------------------------------------------------------------------------------------------------------------
def test_layouts():
    for rows in (8, 16):
        for width in range(1, P.MAX_WIDTH + 1):
            lay = P.Layout.uniform(rows, width)
            assert lay.groups == rows // width
            seen = [r for g in range(lay.groups) for r in lay.rows_of(g)]
            assert seen == list(range(lay.groups * width)) and lay.binding()[: len(seen)] == [
                g for g in range(lay.groups) for _ in range(width)
            ]
            assert all(b is None for b in lay.binding()[len(seen) :])
            # a block's rows are on different S-blocks
            assert all(len({r % P.SBLOCKS for r in lay.rows_of(g)}) == width for g in range(lay.groups))
        for n in range(1, rows + 1):
            for first in (0, 3):
                # (spread's default is the MTP form's 4 rows; the DFly2 form's blocks go up to MAX_WIDTH = 7)
                for width in range(1, P.MAX_WIDTH + 1):
                    lay = P.Layout.spread(rows, n, max_width=width, first=first)
                    assert lay.groups == n and sum(lay.widths) <= rows
                    assert max(lay.widths) - min(lay.widths) <= 1 and max(lay.widths) <= width
                    assert sum(lay.widths) == min(rows, n * width)
                    live = [r for g in range(n) for r in lay.rows_of(g)]
                    assert lay.shared_sblocks(live) == max(0, len(live) - P.SBLOCKS)  # the fewest possible
                assert P.Layout.spread(rows, n, first=first) == P.Layout.spread(rows, n, P.MTP_WIDTH, first=first)
    # the layouts of the requirement: 8 users
    assert P.Layout.spread(8, 8).widths == (1,) * 8
    assert P.Layout.spread(16, 8).widths == (2,) * 8
    assert P.Layout.spread(8, 5).widths == (2, 2, 2, 1, 1)
    assert P.Layout.spread(8, 5, first=3).widths == (2, 1, 1, 2, 2)
    assert P.Layout.spread(16, 5).widths == (4, 3, 3, 3, 3)
    assert P.Layout.spread(16, 4).widths == (4, 4, 4, 4)
    assert P.Layout.spread(16, 2).widths == (4, 4)
    assert P.Layout.spread(8, 6, max_width=2).widths == (2, 2, 1, 1, 1, 1)


def test_block_rows_and_walk():
    conv = P.Conv(position=100, token=7, drafts=(11, 12, 13))
    rows = P.block_rows(conv, 4, group=2)
    assert [(r.token, r.position, r.visible, r.depth) for r in rows] == [
        (7, 100, 101, 0),
        (11, 101, 102, 1),
        (12, 102, 103, 2),
        (13, 103, 104, 3),
    ]
    assert [(r.token, r.position) for r in P.block_rows(conv, 2)] == [(7, 100), (11, 101)]
    assert len(P.block_rows(conv, 4, max_positions=102)) == 2  # the store ends at position 101
    assert P.frames_needed(P.Conv(position=8190, token=1, drafts=(2, 3, 4)), 4) == 2
    assert P.frames_needed(P.Conv(position=8190, token=1, drafts=(2, 3, 4)), 2) == 1
    # drafts 11, 12 right, 13 wrong: g_0 .. g_2 committed, the block's last row is stale
    v = P.verify(conv, 4, [11, 12, 99, 55])
    assert (v.accepted, v.tokens, v.generated) == (2, (11, 12, 99), (11, 12, 99))
    assert (conv.position, conv.token, conv.drafts, conv.written) == (103, 99, (), 104)
    assert list(v.stale) == [103] and v.fill == ((0, 100, 11), (1, 101, 12), (2, 102, 99)) and v.anchor == 102
    # the next block starts at the stale position and rewrites it whatever its width
    assert P.rewritten_by(conv, 1)[0] == 103
    assert [s.position for s in P.draft_steps(v.anchor, 3)] == [103, 104] and P.draft_steps(v.anchor, 1) == []
    # nothing accepted: one token, three stale rows; a narrower block follows: 105 and 106 stay above every reader
    conv.drafts = (1, 2, 3)
    v = P.verify(conv, 4, [9, 1, 2, 3])
    assert (v.accepted, v.tokens, list(v.stale), conv.position, conv.written) == (0, (9,), [104, 105, 106], 104, 107)
    conv.drafts = (5,)
    rows = P.block_rows(conv, 2)
    assert max(r.visible for r in rows) == 106 and list(P.rewritten_by(conv, 2)) == [104, 105]
    # everything accepted: 1 + k tokens
    v = P.verify(conv, 2, [5, 6])
    assert (v.accepted, v.tokens, list(v.stale), conv.position, conv.token) == (1, (5, 6), [], 106, 6)
    # the token limit and a stop token cut what is committed; rows behind the cut are stale
    conv.drafts = (20, 21, 22)
    v = P.verify(conv, 4, [20, 21, 22, 23], limit=2)
    assert (v.tokens, v.stopped, conv.position, list(v.stale)) == ((20, 21), True, 108, [108, 109])
    conv.drafts = (30, 31)
    v = P.verify(conv, 3, [30, 31, 32], stop=(30,))
    assert (v.tokens, v.stopped, conv.position, conv.token) == ((30,), True, 109, 30)


def test_forced_tokens():
    conv = P.Conv.start([3, 4, 5, 6, 7, 8])
    rows = P.block_rows(conv, 4)
    assert [(r.token, r.position, r.visible) for r in rows] == [(3, 0, 1), (4, 1, 2), (5, 2, 3), (6, 3, 4)]
    v = P.verify(conv, 4, [90, 91, 92, 93])  # the model's choices are ignored while tokens are forced
    assert (v.tokens, v.generated, conv.position, conv.token, conv.forced) == ((4, 5, 6, 7), (), 4, 7, [8])
    rows = P.block_rows(conv, 4)
    assert [(r.token, r.position) for r in rows] == [(7, 4), (8, 5)]
    v = P.verify(conv, 2, [70, 71])  # the last forced token's row gives the first generated token
    assert (v.tokens, v.generated, conv.position, conv.token, conv.forced) == ((8, 71), (71,), 6, 71, [])
    assert v.fill == ((0, 4, 8), (1, 5, 71)) and v.anchor == 5
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        P.block_rows(P.Conv(position=3, token=1, drafts=(2,), forced=[4]), 2)


def test_ring():
    # a chain of 2 draft rows above the anchor takes the 2 oldest slots: a row sees the newest 6 of 8
    ahead = P.Ring(8, ahead=2)
    assert ahead.visible(20) == list(range(15, 21)) and ahead.count(3) == 4
    for anchor in range(8, 40):
        taken = {ahead.slot(anchor + i) for i in (1, 2)}  # what the anchor's draft rows overwrite
        assert not taken & set(ahead.slots(anchor + 1)[:-1])  # the next fill's first row loses nothing it sees
    ring = P.Ring(8, start=5)
    assert ring.count(4) == 0 and ring.visible(5) == [5] and ring.slots(5) == [5]
    assert ring.visible(9) == [5, 6, 7, 8, 9] and ring.slots(9) == [5, 6, 7, 0, 1]
    assert ring.visible(20) == list(range(13, 21)) and ring.slots(20) == [5, 6, 7, 0, 1, 2, 3, 4]
    full = P.Ring(1 << 20)
    assert full.visible(1000) == list(range(1001)) and full.slots(3) == [0, 1, 2, 3]
    for top in range(5, 60):  # a slot is held by one visible position, and the newest W are the ones visible
        assert len(set(ring.slots(top))) == ring.count(top) == min(8, top - 4)


@pytest.mark.parametrize("rows", (8, 16))
@pytest.mark.parametrize("width", (2, 3, 4, 5, 6, 7))  # (5 .. 7: the DFly2 form's blocks, plan.MAX_WIDTH)
@pytest.mark.parametrize("n", (1, 2, 3, 5, 8))
def test_speculative_equals_plain(toy, plain, rows, width, n):
    prompts, want = prompts_of(n), plain[n]
    truth = truth_of(prompts, want)
    plain_passes = max(len(prompts[k]) for k in prompts) - 1 + 40
    k = min(width, P.Layout.spread(rows, n, width).widths[0]) - 1  # drafts the widest block can verify
    drafters = {
        "none": None,  # blocks only while the prompt is fed
        "oracle": Scripted(truth, lambda key, p: 99),
        "wrong": Scripted(truth, lambda key, p: 0),
        "mixed": Scripted(truth, lambda key, p: (p * 7 + key * 3) % (width + 1)),
        "resume": Scripted(truth, lambda key, p: (p * 5 + key) % width, resume=True),
    }
    drafters.update({f"right{m}": Scripted(truth, lambda key, p, m=m: m) for m in range(1, width - 1)})
    seen = set()
    for name, drafter in drafters.items():
        stats = {}
        got = generate(toy, prompts, 40, rows=rows, max_width=width, drafter=drafter, stats=stats)
        assert got == want, f"{name}: the generated tokens are not plain greedy's"
        blocks = [b for v in stats.values() for b in v]
        seen |= set(blocks)
        if name == "oracle" and k:
            # every draft accepted (the last block of a conversation may be cut by the token limit)
            assert all(a == nrows - 1 for nrows, a in blocks)
            assert toy.passes < plain_passes
        if name == "wrong":
            assert all(a == 0 for _, a in blocks)
        if name == "none":
            assert not blocks
    if k:  # every accepted count of the widest block occurred
        assert {a for nrows, a in seen if nrows == k + 1} == set(range(k + 1)), seen


def test_prompt_through_blocks(toy, plain):
    """A prompt fed 4 positions a pass leaves the store a prompt fed 1 a pass leaves: the same tokens follow, in
    fewer passes."""
    prompts = prompts_of(3)
    generate(toy, prompts, 40)
    one = toy.passes
    got = generate(toy, prompts, 40, max_width=4)
    assert got == plain[3] and toy.passes < one
    # a fixed layout with an idle group: group g = conversation g, the third group's conversation ends early
    got = generate(toy, prompts, 40, layout=P.Layout(16, (4, 2, 3, 1)), max_width=4)
    assert got == plain[3]


def test_limit_and_stop(toy, plain):
    prompts, want = prompts_of(2), plain[2]
    truth = truth_of(prompts, want)
    for limit in (1, 2, 5, 7):
        got = generate(toy, prompts, limit, max_width=4, drafter=Scripted(truth, lambda key, p: 99))
        assert got == {k: want[k][:limit] for k in prompts}
    stop = (want[0][9],)
    cut = lambda seq: seq[: next((i for i, t in enumerate(seq) if t in stop), len(seq) - 1) + 1]
    for drafter in (None, Scripted(truth, lambda key, p: 99), Scripted(truth, lambda key, p: p % 3)):
        got = generate(toy, prompts, 40, max_width=4, drafter=drafter, stop=stop)
        assert got == {k: cut(want[k]) for k in prompts}


@pytest.mark.parametrize("ring", (None, 16, 5))
@pytest.mark.parametrize("width", (2, 4))
def test_mtp_drafter(toy, plain, ring, width):
    """reference/mtp.py's layer as the drafter, driven by the plan: plain greedy's tokens, and at every anchor the
    drafts the reference gives on the whole sequence (MtpChain._against_reference)."""
    layer = small_mtp()
    for n, rows in ((1, 8), (3, 8), (5, 16)):
        prompts = prompts_of(n)
        chain = MtpChain(layer, toy.emb, toy.head, ring=ring, ahead=width - 2)
        stats = {}
        got = generate(toy, prompts, 24, rows=rows, max_width=width, drafter=chain, stats=stats)
        assert got == {k: plain[n][k][:24] for k in prompts}
        blocks = [b for v in stats.values() for b in v]
        assert (chain.step_rows or width == 2) and chain.fill_rows and blocks
        # (a random layer drafts a random backbone's tokens by chance only: the accepted counts are reported)
        print(
            f"MTP drafter, ring {ring}, width {width}, {n} conversations in {rows} rows: {len(blocks)} draft blocks, "
            f"accepted {sum(a for _, a in blocks)} of {sum(k - 1 for k, _ in blocks)} drafts; {chain.fill_rows} fill rows, "
            f"{chain.step_rows} draft rows, every anchor's drafts equal to reference/mtp.py's"
        )


def test_mtp_drafter_accepts(toy):
    """The chain with drafts that ARE accepted (the first m of them are taken from the continuation, m changing from
    block to block): the stale entries of the layer's draft rows are rewritten by the next fill, the ring keeps
    turning, and the tokens stay plain greedy's."""

    class Cycle(MtpChain):
        """The chain's bookkeeping with a drafter that knows the first tokens of the continuation."""

        def __init__(self, truth, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.truth = truth

        def after(self, key, conv, verdict, hiddens, depth):
            drafts = super().after(key, conv, verdict, hiddens, depth)  # (the layer runs: its entries are written)
            want = self.truth[key][conv.position + 1 : conv.position + 1 + len(drafts)]
            m = ((conv.position + 3 * key) * 2654435761 >> 9) % 4  # right on the first m drafts, then the layer's own
            return tuple(
                t if j < m else (d if d != t else (t + 1) % VOCAB) for j, (t, d) in enumerate(zip(want, drafts))
            )

    layer = small_mtp()
    prompts = prompts_of(2)
    want = generate(toy, prompts, 30)
    chain = Cycle(truth_of(prompts, want), layer, toy.emb, toy.head, ring=16, ahead=2, check=False)
    stats = {}
    got = generate(toy, prompts, 30, max_width=4, drafter=chain, stats=stats)
    assert got == want
    blocks = [b for v in stats.values() for b in v]
    assert {a for _, a in blocks} >= {0, 1, 2, 3}
