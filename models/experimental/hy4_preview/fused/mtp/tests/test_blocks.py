# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Verify blocks on the decode model as it is (MTP.md 4e step 1; fused/mtp/blocks.py): 8 rows of a pass as two blocks
of 4 consecutive positions of two conversations, and as four blocks of 2, against 8 rows of 8 conversations.

One model (fused/model DecodeModel(tables=True), traced), phases in this order:

  plain      8 conversations, one a row (identity tables): HY4_BLK_PROMPT tokens of each forced, then HY4_BLK_GEN
             tokens generated greedily on the device. Its tokens are the truth of everything below; the logits of
             the generated positions are kept.
  time       at the last positions of the plain run, three passes on the SAME stores: 8 rows of 8 conversations;
             two blocks of 4 (conversations 0 and 4); four blocks of 2 (0, 2, 4, 6). Each: one pass launched
             program by program (the rows' picked experts after every MoE layer: the union), then the traced pass
             HY4_BLK_REPLAYS times back to back with one synchronize, three times.
  b4_oracle  conversations 0 and 4 again FROM POSITION 0 as blocks of 4 rows, each on a store slot that holds
             ANOTHER conversation's rows of the plain run (a row that read a position its own run had not
             rewritten would read the other conversation): the prompt 4 positions a pass (forced tokens), then
             drafts that are all right (taken from the plain run): 4 tokens a pass.
  b4_mixed   the same on other slots with drafts right on the first m, m changing from pass to pass (0 .. 3):
             rejected rows stay in the store and are rewritten by the next pass.
  b2_mixed   four conversations (0, 2, 4, 6) as blocks of 2.
In every block phase the tokens committed by the accept walk (fused/mtp/plan.py on the device's greedy ids) must be
the plain run's, and the logits of every committed row are compared with the plain run's at that position.

    HY4_MOCK=1 ... pytest <this file>          (builds and compiles; nothing runs)
    HY4_BLK_LAYERS (6) HY4_BLK_SPLIT (tp8g4) HY4_BLK_PROMPT (96) HY4_BLK_GEN (64) HY4_BLK_REPLAYS (20)
    HY4_BLK_PHASES (plain,time,b4_oracle,b4_mixed,b2_mixed)   HY4_MTP_REC (the recordings' directory)
Lines start with HY4_G50D.
"""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel
from models.experimental.hy4_preview.fused.model.program import is_mock, worker_l1_size
from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.fused.mtp.blocks import Blocks
from models.experimental.hy4_preview.tests.common import pcc
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_BLK_LAYERS", "6"))
SPLIT = os.environ.get("HY4_BLK_SPLIT", "tp8g4")
PROMPT = int(os.environ.get("HY4_BLK_PROMPT", "96"))
GEN = int(os.environ.get("HY4_BLK_GEN", "64"))
REPLAYS = int(os.environ.get("HY4_BLK_REPLAYS", "20"))
PHASES = os.environ.get("HY4_BLK_PHASES", "plain,time,b4_oracle,b4_mixed,b2_mixed").split(",")
# "0": the model built WITHOUT frame tables (DecodeModel(tables=False): the slot arithmetic): phases plain and time, 8 conversations only
FRAMES = os.environ.get("HY4_BLK_FRAMES", "1") == "1"
# "0": DecodeModel(feed=False): the host writes the pass's ids, positions, RoPE tiles and contexts (the form before)
FEED = os.environ.get("HY4_BLK_FEED", "1") == "1"
# "long": 8 windows of the longest recording, for prompts above the top-k (2048), where a selection is made by scores
SEQS = os.environ.get("HY4_BLK_SEQS", "mixed")
KEEP_DIR = os.environ.get("HY4_BLK_KEEP", "generated/hy4_preview/draft/plain")
REC = os.environ.get("HY4_MTP_REC", "generated/hy4_preview/mtp/rec")
BOS = 120000
TRACE_REGION = 64 << 20
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=worker_l1_size()), MESH)],
    indirect=True,
    ids=["8x4"],
)


def sequences():
    """8 token sequences, one a conversation: the four recorded texts from their start (0: C, 2: A, 4: E, 6: L) and
    four windows of the two long ones behind a BOS (1, 3, 5, 7)."""
    rec = {}
    for name in "CEAL":
        path = f"{REC}/{name}/seq0_greedy.pt"
        if not os.path.isfile(path):
            pytest.skip(f"no recording {path}")
        rec[name] = [int(v) for v in torch.load(path, weights_only=False)["input_ids"]]
    window = lambda name, at: [BOS] + rec[name][at:]
    if SEQS == "long":
        seqs = [rec["L"]] + [window("L", 200 * i) for i in range(1, 8)]
        assert all(len(s) >= PROMPT for s in seqs), [len(s) for s in seqs]
        return seqs
    seqs = [rec["C"], window("L", 900), rec["A"], window("L", 1800), rec["E"], window("L", 2700), rec["L"]]
    seqs.append(window("A", 500))
    assert all(len(s) >= PROMPT for s in seqs), [len(s) for s in seqs]
    return seqs


class Unions:
    """After every MoE layer's program of a pass launched program by program: the live rows' picked experts."""

    def __init__(self, model, live):
        self.st, self.live, self.picks = model.st, live, {}
        self.root = model.root

    def __call__(self, name):
        if not name.startswith("mlp["):
            return
        state = self.st.layers[int(name[4:-1])]
        if state.mlp.dense:
            return
        picks = ttnn.to_torch(ttnn.get_device_tensors(state.mlp.op.picks)[self.root]).to(torch.int32) & 0xFFFF
        self.picks[state.key] = picks[:, :8].clone()

    def union(self, rows=None):
        rows = self.live if rows is None else rows
        return [len(set(p[rows].flatten().tolist())) for p in self.picks.values()]

    def group_max(self, per_group=64):
        """Per MoE layer the largest number of picked experts one expert group holds (tp8g4: a mesh column owns 64)."""
        out = []
        for p in self.picks.values():
            ids = set(p[self.live].flatten().tolist())
            out.append(max(sum(1 for e in ids if e // per_group == g) for g in range(256 // per_group)))
        return out


def run_plain(blocks, seqs, label):
    """8 conversations, one a row. Returns (truth: per conversation prompt + generated tokens, kept: per
    conversation {position: (greedy id, logits)} of the rows from the last prompt position on)."""
    model = blocks.model
    blocks.bind(list(range(8)))
    for r in range(8):
        model.reset_row(r)
    layout = P.Layout.uniform(8, 1)
    convs = [P.Conv.start(s[:PROMPT]) for s in seqs]
    truth, kept, left = [list(s[:PROMPT]) for s in seqs], [{} for _ in seqs], [GEN] * 8
    t0, passes = time.perf_counter(), 0
    while any(left):
        plan = P.plan_pass(layout, [c if left[g] else None for g, c in enumerate(convs)])
        # (a block whose rows use up the forced tokens: its last row's greedy token is a generated one)
        generating = any(len(convs[g].forced) < n for g, (_, n) in plan.blocks.items())
        out = blocks.step(plan, want_logits=generating)
        ids, logits = out if generating else (out, None)
        passes += 1
        for g, v in P.verify_pass(plan, convs, ids, limits=left).items():
            truth[g] += v.generated
            left[g] -= len(v.generated)
            if v.generated:
                kept[g][v.position] = (ids[g], logits[g].clone())
    status = model.status()
    assert not status, f"{label}: {status}"
    margins = [
        sorted(float(lg.topk(2).values[0] - lg.topk(2).values[1]) for _, lg in kept[g].values()) for g in range(8)
    ]
    logger.info(
        f"HY4_G50D {label} PLAIN: 8 conversations x ({PROMPT} forced + {GEN} generated) in {passes} passes, {time.perf_counter() - t0:.0f} s "
        f"on the host; status at rest; top-1 margins of the generated tokens per conversation (min, median) "
        f"{[(round(m[0], 2), round(m[len(m) // 2], 2)) for m in margins]}"
    )
    return truth, kept


def run_blocks(blocks, name, layout, conv_ids, slots, truth, kept, right, label):
    """Conversations ``conv_ids`` from position 0 as the layout's groups on store slots ``slots``. right(conv,
    position, k) -> how many of the k drafts are right (taken from the plain run; the others are wrong tokens)."""
    model = blocks.model
    vocab = model.vocab
    blocks.bind_layout(layout, slots)
    convs = [P.Conv.start(truth[c][:PROMPT]) for c in conv_ids]
    got = {c: [] for c in conv_ids}
    left = [GEN] * len(conv_ids)
    diverged, pccs, bits, compared = {}, [], 0, 0
    hist, passes, gen_passes, t0 = {}, 0, 0, time.perf_counter()
    while any(left):
        plan = P.plan_pass(layout, [c if left[g] else None for g, c in enumerate(convs)])
        # (a block whose rows use up the forced tokens: its last row's greedy token is a generated one)
        generating = any(len(convs[g].forced) < n for g, (_, n) in plan.blocks.items())
        out = blocks.step(plan, want_logits=generating)
        ids, logits = out if generating else (out, None)
        passes += 1
        gen_passes += int(generating)
        for g, v in P.verify_pass(plan, convs, ids, limits=left).items():
            c, conv = conv_ids[g], convs[g]
            first, n = plan.blocks[g]
            if v.generated and len(v.generated) == len(v.tokens):
                hist[(n, v.accepted)] = hist.get((n, v.accepted), 0) + 1
            for j, _, token in v.fill:  # the committed rows of the block
                q = v.position + j
                if q in kept[c] and c not in diverged:
                    want, plain_logits = kept[c][q]
                    compared += 1
                    pccs.append(pcc(plain_logits, logits[first + j]))
                    bits += int(torch.equal(plain_logits, logits[first + j]))
                    if ids[first + j] != want:
                        top2 = plain_logits.topk(2).values
                        diverged[c] = (q, want, ids[first + j], round(float(top2[0] - top2[1]), 3), pccs[-1])
            got[c] += v.generated
            left[g] -= len(v.generated)
            if left[g] and not conv.forced:
                k = layout.widths[g] - 1
                want = truth[c][conv.position + 1 : conv.position + 1 + k]
                m = right(c, conv.position, k) if c not in diverged else 0
                conv.drafts = tuple(t if j < m else (t + 17 + j) % vocab for j, t in enumerate(want))
    status = model.status()
    assert not status, f"{label} {name}: {status}"
    same = {c: sum(a == b for a, b in zip(got[c], truth[c][PROMPT:])) for c in conv_ids}
    tokens = sum(len(v) for v in got.values())
    logger.info(
        f"HY4_G50D {label} {name}: conversations {conv_ids} on store slots {slots} as groups of {layout.widths} rows: {PROMPT} "
        f"prompt positions and {GEN} generated tokens each in {passes} passes ({gen_passes} with generation: "
        f"{tokens / max(gen_passes, 1):.2f} tokens a pass for {len(conv_ids)} conversations), {time.perf_counter() - t0:.0f} s; "
        f"generated tokens equal to the plain run's {same} of {GEN}; committed rows compared with the plain run's row at the "
        f"same position: {compared}, logits pcc min {min(pccs):.6f} mean {sum(pccs) / len(pccs):.6f}, equal in every bit on "
        f"{bits}; blocks by (rows, accepted): {dict(sorted(hist.items()))}; first row that chose another token than the "
        f"plain run, per conversation (position, plain's, this run's, plain's top-1 margin, logits pcc) {diverged}; status at rest"
    )
    return same, diverged, min(pccs)


def keep_plain(model, truth, kept, label):
    """The plain run's generated tokens, the logits of its last generated rows and the last full layer's selection of
    its last pass, kept per variant of the build (frame tables / no frame tables; before the trunk's
    Stack gave the scan its rank there was a third, "norank": goal50/draft/NOTES.md), and compared with the variants already kept: the same rows on the same stores must give the same bits.
    """
    # (HY4_DM_WALK=1: a variant of its own, held against the same build with the switch off: "frames_feed")
    variant = (
        ("frames" if FRAMES else "noframes")
        + ("_feed" if FEED else "")
        + ("_walk" if getattr(model, "walk", False) else "")
    )
    name = lambda v: os.path.join(KEEP_DIR, f"plain_L{LAYERS}_{SPLIT}_{SEQS}_P{PROMPT}_G{GEN}_{v}.pt")
    os.makedirs(KEEP_DIR, exist_ok=True)
    last = [sorted(k)[-min(GEN, 6) :] for k in kept]
    mine = {
        "tokens": [t[PROMPT:] for t in truth],
        "logits": [torch.stack([kept[c][q][1] for q in last[c]]) for c in range(8)],
        "selection": model.read_selection(),
    }
    torch.save(mine, name(variant))
    for other in ("frames", "noframes", "frames_feed", "noframes_feed", "frames_feed_walk"):
        if other == variant or not os.path.isfile(name(other)):
            continue
        old = torch.load(name(other), weights_only=False)
        tokens = [sum(a == b for a, b in zip(x, y)) for x, y in zip(mine["tokens"], old["tokens"])]
        bits = [int(sum(torch.equal(a, b) for a, b in zip(x, y))) for x, y in zip(mine["logits"], old["logits"])]
        low = min(pcc(a, b) for x, y in zip(mine["logits"], old["logits"]) for a, b in zip(x, y))
        shared = [len(set(a.tolist()) & set(b.tolist())) for a, b in zip(mine["selection"], old["selection"])]
        logger.info(
            f"HY4_G50D {label} PLAIN [{variant}] against [{other}] ({name(other)}): generated tokens equal per conversation "
            f"{tokens} of {GEN}; the last {len(last[0])} generated rows' logits equal in every bit on {bits} (lowest pcc {low:.6f}); "
            f"the last full layer's selection of the last pass: positions shared {shared} of {[int(a.numel()) for a in mine['selection']]}"
        )


def time_pass(model):
    return model.time_pass(REPLAYS)


def run_time(blocks, truth, label):
    """The three passes at the plain run's last positions. Returns {name: (ms a pass, mean union)}."""
    model = blocks.model
    assert model._trace_id is not None
    base = PROMPT + GEN - 4  # positions base .. base + 3 hold committed tokens whose rows the plain run wrote
    one = P.Layout.uniform(8, 1)
    configs = {
        "8 conversations": (one, list(range(8)), list(range(8))),
        "2 blocks of 4": (P.Layout.uniform(8, 4), [0, 4], [0, 4]),
        "4 blocks of 2": (P.Layout.uniform(8, 2), [0, 2, 4, 6], [0, 2, 4, 6]),
        "8 conversations again": (one, list(range(8)), list(range(8))),
    }
    if not blocks.framed:
        configs = {k: v for k, v in configs.items() if k.startswith("8 conversations")}
    out = {}
    for name, (layout, conv_ids, slots) in configs.items():
        blocks.bind_layout(layout, slots)
        convs = []
        for c in conv_ids:
            k = layout.widths[0] - 1
            convs.append(P.Conv(position=base, token=truth[c][base], drafts=tuple(truth[c][base + 1 : base + 1 + k])))
        plan = P.plan_pass(layout, convs)
        probe = Unions(model, plan.live())
        ids = blocks.step(plan, probe=probe)
        # every row's greedy token is the plain run's token one position on (the last block row's is not known)
        known = [
            (ids[r], truth[conv_ids[row.group]][row.position + 1])
            for r, row in enumerate(plan.rows)
            if row.token is not None and row.position + 1 < len(truth[conv_ids[row.group]])
        ]
        unions = probe.union()
        largest = probe.group_max()
        per_group = [round(statistics.mean(probe.union(list(layout.rows_of(g)))), 2) for g in range(layout.groups)]
        blocks.step(plan)  # (the traced pass on these inputs)
        runs = [time_pass(model) for _ in range(3)]
        status = model.status()
        assert not status, f"{label} {name}: {status}"
        out[name] = (min(runs), statistics.mean(unions))
        logger.info(
            f"HY4_G50D {label} TIME {name}: rows at positions {sorted(set(plan.positions()))} of slots {blocks.slots}: the traced pass "
            f"{[round(v, 3) for v in runs]} ms ({REPLAYS} replays back to back, one synchronize, 3 times); expert union of the 8 rows "
            f"per MoE layer: mean {statistics.mean(unions):.2f}, min {min(unions)}, max {max(unions)} over {len(unions)} layers, the largest 64-expert "
            f"group's share mean {statistics.mean(largest):.2f} max {max(largest)}; of each group's rows alone (mean over layers) {per_group}; greedy token = the plain run's next token on "
            f"{sum(a == b for a, b in known)} of {len(known)} rows whose next token is known"
        )
    if not blocks.framed:
        logger.info(
            f"HY4_G50D {label} TIME SUMMARY ({LAYERS} layers, {SPLIT}, context {base + 1}, readers WITHOUT frame tables): 8 "
            f"conversations {out['8 conversations'][0]:.3f} ms at a union of {out['8 conversations'][1]:.1f}; again "
            f"{out['8 conversations again'][0]:.3f} ms"
        )
        return out
    a, b, c = out["8 conversations"], out["2 blocks of 4"], out["4 blocks of 2"]
    logger.info(
        f"HY4_G50D {label} TIME SUMMARY ({LAYERS} layers, {SPLIT}, context {base + 1}): 8 conversations {a[0]:.3f} ms at a union of "
        f"{a[1]:.1f}; 2 blocks of 4: {b[0]:.3f} ms at {b[1]:.1f}; 4 blocks of 2: {c[0]:.3f} ms at {c[1]:.1f}; 8 conversations "
        f"again {out['8 conversations again'][0]:.3f} ms; per MoE layer and expert of union between 8 conversations and 2 blocks "
        f"of 4: {1e3 * (a[0] - b[0]) / max(a[1] - b[1], 1e-9) / max(LAYERS - 1, 1):.2f} us"
    )
    return out


class Planted(DecodeModel):
    """DecodeModel(walk=True) without the draft tail: the read pack's draft pages are the test's (run_walk plants
    them), read as a model with two draft steps reads them."""

    def walk_collect(self, h):
        return super().walk_collect(h)._replace(steps=2)


def run_walk(blocks, name, layout, conv_ids, slots, truth, kept, right, label):
    """HY4_DM_WALK=1: the phase run_blocks runs from the host, with the acceptance walk ON THE DEVICE (fused/model
    walk.py; DecodeModel.decode_blocks_walk): conversations ``conv_ids`` from position 0 on store slots ``slots``. The
    prompt in host-written passes (every row forced: its drafts are the prompt's tokens whatever the model says),
    then generation in the serving loop's terms (engine.Block / BlockResult): the next pass is queued AHEAD behind
    a pass's read and its rows, tokens and positions are the device's own walk of that pass (every third pass is
    not queued ahead: the next is then host-written). The draft pages a pass's tail would write are planted by
    this test before every HOST-WRITTEN pass (the model has no drafter here): per row the next three tokens of the
    plain run, right on the first right(conv, position, 3) of them: every acceptance pattern is forced. Checked: the
    driver's two checks of every pass (the device fed what the host's walk gives; the walk gives what the loop
    asks: no mismatch), the committed tokens against the plain run's, and on the passes that are not queued ahead
    the committed rows' logits against the plain run's rows."""
    from models.experimental.hy4_preview.fused.model import ends_fused as EF
    from models.experimental.hy4_preview.fused.serve.engine import Block

    model, vocab = blocks.model, blocks.model.vocab
    assert model.walk and model.rpack is not None
    blocks.bind_layout(layout, slots)
    widths = [layout.widths[g] for g in range(len(conv_ids))]
    firsts = [layout.first_row(g) for g in range(len(conv_ids))]
    pages, held = [[0] * 16 for _ in range(3)], {"ids": [0] * 16, "fed": [0] * 16}
    rpack = model.rpack
    rpack.content[0], rpack.content[4] = (lambda: held["ids"]), (lambda: held["fed"])
    for i in range(3):
        rpack.content[1 + i] = lambda i=i: pages[i]

    def plant(starts):
        """The draft pages of the pass whose blocks start at ``starts`` ({group: position}): row j of a block as
        the anchor: the tokens at its position + 2, + 3, + 4."""
        words = model.feed.last_read
        if words is not None:  # (the pack is written whole: HEAD's ids and the fed page as they are)
            held["ids"], held["fed"] = words[0].tolist(), words[EF._DRAM_BANKS * 4].tolist()
        for g, start in starts.items():
            c = conv_ids[g]
            for j in range(widths[g]):
                q = start + j
                m = right(c, q, 3)
                for i in range(3):
                    t = truth[c][q + 2 + i] if q + 2 + i < len(truth[c]) else 0
                    pages[i][firsts[g] + j] = t if i < m else (t + 17 + i) % vocab
        rpack.touch()
        rpack.flush()

    # the prompt, host-written: positions 0 .. PROMPT - 2 (the last prompt token is the first block's)
    last, t0 = PROMPT + GEN - 2, time.perf_counter()
    at = 0
    while at < PROMPT - 1:
        blks = []
        for g, c in enumerate(conv_ids):
            w = min(widths[g], PROMPT - 1 - at)
            rows = tuple(range(firsts[g], firsts[g] + w))
            blks.append(Block(rows, truth[c][at], at, tuple(truth[c][at + 1 : at + w]), widths[g] - 1, 0, last))
        model.decode_blocks_walk(blks, ahead=False)
        at += min(min(widths), PROMPT - 1 - at)
    state = [dict(token=truth[c][PROMPT - 1], position=PROMPT - 1, drafts=(), left=GEN) for c in conv_ids]
    got, diverged, hist, pccs, compared, passes = {c: [] for c in conv_ids}, {}, {}, [], 0, 0
    live = lambda: [g for g in range(len(conv_ids)) if state[g]["left"] > 0]

    def make():
        out = []
        for g in live():
            s = state[g]
            w = max(1, min(widths[g], 1 + len(s["drafts"]), s["left"]))
            rows = tuple(range(firsts[g], firsts[g] + w))
            out.append(
                Block(rows, s["token"], s["position"], tuple(s["drafts"][: w - 1]), widths[g] - 1, PROMPT - 1, last)
            )
        return out

    while live():
        groups, blks = live(), make()
        if not model.in_flight:  # (a host-written pass: its tail's pages before it runs)
            plant({g: state[g]["position"] for g in groups})
        # H, D1, D2, H, ..: the pass behind a host-written one (D1) feeds the planted drafts (right on the first m),
        # the pass behind that (D2) starts where the DEVICE's walk of D1 puts it (m + 1 on); D2's own drafts are the
        # pages as they stand (no tail rewrote them: the host cannot write between a pass's IN and its read), wrong
        # by construction, so the pass behind D2 is host-written again.
        ahead = passes % 3 != 2
        results = model.decode_blocks_walk(blks, ahead=(lambda: True) if ahead else False)
        logits = None if model.in_flight else model.read_logits()
        passes += 1
        for g, b, (a, tokens, drafts) in zip(groups, blks, results):
            c, s = conv_ids[g], state[g]
            hist[(len(b.drafts), a)] = hist.get((len(b.drafts), a), 0) + 1
            for j, tok in enumerate(tokens[: s["left"]]):
                q = b.position + j
                want = truth[c][q + 1]
                if logits is not None and q in kept[c]:
                    compared += 1
                    pccs.append(pcc(kept[c][q][1], logits[b.rows[j]]))
                if tok != want:
                    top2 = kept[c][q][1].topk(2).values
                    diverged[c] = (q, want, tok, round(float(top2[0] - top2[1]), 3))
                    s["left"] = 0  # (the conversation ends here: its rows of a pass queued ahead run once more, stale)
                    break
                got[c].append(tok)
                s["left"] -= 1
            s["token"], s["position"], s["drafts"] = tokens[-1], b.position + a + 1, tuple(drafts)
    if model.in_flight:
        model.drop_flight()
    status = model.status()
    assert not status, f"{label} {name}: {status}"
    c = model.walk_stats()
    same = {c_: sum(x == y for x, y in zip(got[c_], truth[c_][PROMPT:])) for c_ in conv_ids}
    logger.info(
        f"HY4_G50D {label} {name}: conversations {conv_ids} on store slots {slots} as groups of {layout.widths} rows with the "
        f"walk ON THE DEVICE: {GEN} generated tokens each in {passes} passes, {time.perf_counter() - t0:.0f} s; the driver's "
        f"counters {c}; generated tokens equal to the plain run's {same} of {GEN}; blocks by (drafts, accepted): "
        f"{dict(sorted(hist.items()))}; committed rows' logits against the plain run's on the passes not queued ahead: "
        f"{compared}, pcc min {min(pccs, default=1.0):.6f}; first row that chose another token than the plain run "
        f"(position, plain's, this run's, plain's top-1 margin) {diverged}; status at rest"
    )
    assert c["mismatch"] == 0 and c["device"] > 0, c
    return same, diverged, min(pccs, default=1.0), hist


def check_pass_host(model, label, expect_error):
    """DecodeModel._check_pass off the board (the mock runs no pass, so the method is called as the pass's forms call
    it): what ONE status() read is in host calls (its milliseconds are the board's: /stats pass_clock "status read"
    of a serving life, or this file's board run with check_every=1), and that an id outside the vocabulary and a
    status that is not at rest raise, on the walk's read too."""
    names = ("synchronize_device", "get_device_tensors", "to_torch")
    kept, calls, words = {n: getattr(ttnn, n) for n in names}, {}, [0]

    def counted(name):
        def call(*a, **k):
            calls[name] = calls.get(name, 0) + 1
            out = kept[name](*a, **k)
            if name == "to_torch":
                words[0] += out.numel()
            return out

        return call

    for name in names:
        # (SAST: the name comes from a fixed list in this file; no outside input reaches it)
        # bearer:disable python_lang_code_injection
        setattr(ttnn, name, counted(name))
    try:
        status = model.status()
    finally:
        for name in names:
            # bearer:disable python_lang_code_injection
            setattr(ttnn, name, kept[name])
    logger.info(
        f"HY4_G50D {label}: ONE status() read on {model.mesh.get_num_devices()} chips is {calls} host calls, {words[0]} "
        f"words read; on the mock it says {'at rest' if not status else str(status)[:200]}"
    )
    vocab, every, live = model.vocab, model.check_every, [True] * 4 + [False] * 4
    assert every > 1, every
    reads = []
    model.status = lambda: reads.append(1) or {}
    try:
        model._check_pass([5] * 4 + [vocab] * 4, live, 0.01, every + 1)  # (an idle row's id is nobody's)
        assert not reads, "a pass that is neither slow nor the check_every-th reads no status"
        model._check_pass([5] * 8, live, 0.01, 2 * every)
        model._check_pass([5] * 8, live, model.slow_pass_s + 0.5, every + 1)
        model._check_pass([5] * 8, live, model.slow_pass_s + 0.5, every + 1, probed=True)
        assert len(reads) == 2 == model.status_reads, (reads, model.status_reads)
        with expect_error(RuntimeError, "outside the vocabulary"):
            model._check_pass([5, vocab] + [5] * 6, live, 0.01, every + 1)
        model.status = lambda: {("mlp", "moe", (0, 0), (1, 1)): {5: "0x1"}}
        with expect_error(RuntimeError, "left a status"):
            model._check_pass([5] * 8, live, 0.01, 3 * every)
        with expect_error(RuntimeError, "left a status"):
            model._check_pass([5] * 8, live, model.slow_pass_s + 0.5, every + 1)
        if getattr(model, "walk", False):  # (the walk's read: the same checks, nothing queued behind the pass)
            read, model.feed.read = model.feed.read, lambda: [vocab] * 8
            h = {"t0": time.perf_counter(), "level": 1, "step": every + 1, "live": 1, "active": [True] + [False] * 7}
            try:
                with expect_error(RuntimeError, "outside the vocabulary"):
                    model.walk_collect(h)
                model.feed.read = lambda: [5] * 8
                with expect_error(RuntimeError, "left a status"):
                    model.walk_collect(dict(h, step=4 * every))
            finally:
                model.feed.read = read
    finally:
        del model.status


@galaxy
def test_blocks(mesh_device, expect_error):
    label = (
        f"blocks [{LAYERS} layers, {SPLIT}, prompt {PROMPT}, generated {GEN}{'' if FRAMES else ', no frame tables'}{', inputs on the device' if FEED else ', inputs from the host'}"
        f"{'' if SEQS == 'mixed' else ', sequences ' + SEQS}]"
    )
    seqs = sequences()
    walked = os.environ.get("HY4_DM_WALK", "0") == "1"  # (the acceptance walk on the device: phases walk4, walk2)
    model = (Planted if walked else DecodeModel)(
        mesh_device,
        layers=LAYERS,
        max_positions=8192,
        trace=True,
        keep_logits=True,
        mlp_split=SPLIT,
        tables=FRAMES,
        feed=FEED,
    )
    blocks = Blocks(model)
    if is_mock():
        one, four = P.Layout.uniform(8, 1), P.Layout.uniform(8, 4)
        blocks.step(P.plan_pass(one, [P.Conv.start(s[:2]) for s in seqs]))
        if FRAMES:
            blocks.bind_layout(four, [1, 5])
            blocks.step(P.plan_pass(four, [P.Conv.start(seqs[0][:8]), P.Conv.start(seqs[4][:8])]))
            if walked:  # (the walk's path through the model: on the mock every pass is host-written)
                from models.experimental.hy4_preview.fused.serve.engine import Block

                both = [
                    Block((0, 1), seqs[0][8], 8, (seqs[0][9],), 3, 0, 100),
                    Block((4,), seqs[4][8], 8, (), 3, 0, 100),
                ]
                out = model.decode_blocks_walk(both, ahead=True)
                assert len(out) == 2 and not model.in_flight and model.walk_stats()["host"] == 1, (
                    out,
                    model.walk_stats(),
                )
        check_pass_host(model, label, expect_error)
        logger.info(
            f"HY4_G50D {label}: built {'with' if FRAMES else 'WITHOUT'} the readers' frame tables and compiled on the mock: {len(model.programs) + 2} "
            f"programs a step, L1 tensors {model.st.l1_bytes()} B per core"
        )
        return
    truth, kept = run_plain(blocks, seqs, label)
    keep_plain(model, truth, kept, label)
    results = {}
    if "time" in PHASES:
        results["time"] = run_time(blocks, truth, label)
    # (right drafts 0 .. k, changing with the position: a multiplicative hash, so that no accepted count repeats itself)
    mixed = lambda c, p, k: ((p + 3 * c) * 2654435761 >> 9) % (k + 1)
    if not FRAMES:
        return
    if "b4_oracle" in PHASES:
        results["b4_oracle"] = run_blocks(
            blocks, "B4 ORACLE", P.Layout.uniform(8, 4), [0, 4], [1, 5], truth, kept, lambda c, p, k: k, label
        )
    if "b4_mixed" in PHASES:
        results["b4_mixed"] = run_blocks(
            blocks, "B4 MIXED", P.Layout.uniform(8, 4), [0, 4], [2, 6], truth, kept, mixed, label
        )
    if "b2_mixed" in PHASES:
        results["b2_mixed"] = run_blocks(
            blocks, "B2 MIXED", P.Layout.uniform(8, 2), [0, 2, 4, 6], [3, 7, 1, 5], truth, kept, mixed, label
        )
    if walked and "walk" in os.environ.get("HY4_BLK_PHASES", "walk"):
        results["walk4"] = run_walk(blocks, "WALK 4", P.Layout.uniform(8, 4), [0, 4], [3, 7], truth, kept, mixed, label)
        results["walk2"] = run_walk(
            blocks, "WALK 2", P.Layout.uniform(8, 2), [0, 2, 4, 6], [1, 5, 2, 6], truth, kept, mixed, label
        )
        for name in ("walk4", "walk2"):
            same, diverged, low, hist = results.pop(name)
            assert all(d[3] < 0.5 for d in diverged.values()), f"{name}: {diverged}"
            assert low > 0.99, f"{name}: a committed row's logits are far from the plain run's ({low})"
            assert all(v == GEN for c, v in same.items() if c not in diverged), (name, same)
            k = 3 if name == "walk4" else 1
            assert all(
                hist.get((k, a), 0) > 0 for a in range(k + 1)
            ), f"{name}: not every acceptance pattern ran: {hist}"
    logger.info(f"HY4_G50D {label}: canary {model.st.canary_summary()}")
    for name in ("b4_oracle", "b4_mixed", "b2_mixed"):
        if name in results:
            same, diverged, low = results[name]
            # a conversation may leave the plain run's tokens only at a near tie of the plain run itself
            assert all(d[3] < 0.5 for d in diverged.values()), f"{name}: {diverged}"
            assert low > 0.99, f"{name}: a committed row's logits are far from the plain run's ({low})"
            assert all(v == GEN for c, v in same.items() if c not in diverged), (name, same)
