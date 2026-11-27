# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The first chain that commits more than one token a pass on the board, with the host as the relay (k = 1):
fused/mtp/spec_model.py SpecDecodeModel (the backbone and the MTP layer in one Stack) driven by spec_loop.spec_pass.

  plain   4 conversations (the recorded texts C, A, E, L) as groups of 2 rows WITHOUT drafts: the prompt as forced
          blocks of 2, then one token a pass. Its tokens are the truth.
  spec    the same conversations from position 0 on other store slots: after every verify pass the host reads the
          rows' final normed hidden, computes the MTP layer's block inputs and runs the draft pass (the layer's
          cache then holds every position, as vLLM's); the anchor row's id is the draft of the next pass's second
          row. Committed: 1 token a pass and conversation, 2 when the draft is the model's own next token.
Checked: every generated token is the plain run's. Reported: accepted drafts and tokens a pass per conversation, the
verify pass and the draft pass on the device (each its trace, 20 replays back to back).

    HY4_MOCK=1 ... pytest <this file>      builds and compiles both passes
    HY4_SPEC_LAYERS (6; at 6 layers the backbone's hidden is not what the layer was trained on: the drafts are
    rarely right, the chain's mechanics are what is tested; 78: the figure)   HY4_SPEC_SPLIT (tp8g4)
    HY4_SPEC_PROMPT (0: each recording's own prompt + 8 tokens of its answer; n: the first n tokens of each)
    HY4_SPEC_GEN (48)   HY4_MTP_REC   HY4_MTP_STREAMS
    HY4_SPEC_INPUT=device   the block input on the device, the draft inside the pass's trace
    HY4_SPEC_STEPS (0; 1, 2: with INPUT=device)   draft steps in the trace, the device's own draft ids fed back: the
          last row of each block runs them, and when every draft of the block was right the next block has 1 + STEPS
          drafts.   HY4_SPEC_WIDTH (2; up to 4)   rows a conversation's group has in the speculative run: 8 / WIDTH
          conversations at a time (the recordings in rounds of that many)
Lines start with HY4_G50D.
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model.decode_model import ring_worker_l1
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.fused.mtp import spec_loop
from models.experimental.hy4_preview.fused.mtp.blocks import Blocks
from models.experimental.hy4_preview.fused.mtp.layer_model import BlockInput
from models.experimental.hy4_preview.fused.mtp.spec_model import HIDDEN, SpecDecodeModel
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_SPEC_LAYERS", "6"))
SPLIT = os.environ.get("HY4_SPEC_SPLIT", "tp8g4")
PROMPT = int(os.environ.get("HY4_SPEC_PROMPT", "0"))
GEN = int(os.environ.get("HY4_SPEC_GEN", "48"))
REC = os.environ.get("HY4_MTP_REC", "/mnt/data/zni/hy4/kernel/goal50/mtp/rec")
NAMES = os.environ.get("HY4_SPEC_RECS", "C,A,E,L").split(",")
# "1": the draft pass's selection is a table the host writes before it (positions lo .. own of each row); default:
# the selection the verify pass's last full-indexer layer left (no host write)
OWN_TABLE = os.environ.get("HY4_SPEC_OWN_TABLE", "0") == "1"
# "device": the block input on the device and the draft pass inside the verify pass's trace (DecodeModel
# .set_draft_input: no host between verify and draft); "host" (default): the host as the relay
INPUT = os.environ.get("HY4_SPEC_INPUT", "host")
WEIGHTS = os.environ.get("HY4_MTP_TABLE_DIR", "/mnt/data/zni/hy4/kernel/weights/mtp")
STEPS = int(os.environ.get("HY4_SPEC_STEPS", "0"))
# the fp32 reference's drafts of the recordings (host_reference.py's files): the device's drafts are compared with them
# at every anchor up to which the device's tokens are the recording's
REF = os.environ.get("HY4_SPEC_REF", "/mnt/data/zni/hy4/kernel/goal50/draft/ref")
WIDTH = int(os.environ.get("HY4_SPEC_WIDTH", "2"))
# "blocks": once a round's prompts are through, its passes go through the serving loop's call
# (DecodeModel.decode_blocks with fused/serve/engine.py Block objects) instead of spec_loop.spec_pass_device
API = os.environ.get("HY4_SPEC_API", "loop")
# "0": DecodeModel(feed=False): the host writes the pass's ids, positions, RoPE tiles and contexts (the form before)
FEED = os.environ.get("HY4_SPEC_FEED", "1") == "1"
# DecodeModel(check_every=): 0: no status read between passes (0.42 s each: the host's times of a pass are then the
# pass's own); the status is read at the end of every run either way
CHECK = int(os.environ.get("HY4_SPEC_CHECK", "64"))
# "0": the draft's selections in the forms before the range form (the fill: the table the verify pass's last
# full-indexer layer left; a step: a table the host writes before every pass)
RANGES = os.environ.get("HY4_SPEC_RANGES", "1") == "1"
# which rows run the draft steps (DecodeModel.set_draft_input(chain=)): "rows" (every live row; the default with the
# range form) or "last" (a block's last row: the chain of a block accepted whole)
CHAIN = os.environ.get("HY4_SPEC_CHAIN", "rows" if RANGES else "last")
# DecodeModel(expert_order=): "shared": every MoE layer, the MTP layer too, on its shared-order streams (the form of
# a model beside a prefill stack that shares experts; HY4_SHARED_STREAMS, HY4_MTP_SHARED_STREAMS)
ORDER = os.environ.get("HY4_SPEC_ORDER", "present")
# "1": DecodeModel(shard_tables=True): the embedding table and the draft form's token table sharded by token id
SHARDED = os.environ.get("HY4_SPEC_SHARDED", "0") == "1"
# the paged form as serving has it: every conversation STARTS at position START (the layer has no entry below it:
# the starts page of the range form; the stores hold zeros there) and HY4_SPEC_FRAMES=scatter binds it to pool frames
# that are not its slot's, in another order (HY4_SPEC_MAXPOS=16384: two frames a conversation; START = 8100 with a
# prompt of 200 crosses the frame boundary at 8,192)
START = int(os.environ.get("HY4_SPEC_START", "0"))
SCATTER = os.environ.get("HY4_SPEC_FRAMES", "identity") == "scatter"
MAXPOS = int(os.environ.get("HY4_SPEC_MAXPOS", "8192"))
# the drafts every run handed on are kept per form of the draft's selection and compared with the other form's
KEEP_DIR = os.environ.get("HY4_SPEC_KEEP", "/mnt/data/zni/hy4/kernel/goal50/draft/plain")
KEEP_TAG = os.environ.get("HY4_SPEC_KEEP_TAG", "")  # (a suffix of the kept files' names: runs of one tree and sitting)
assert STEPS == 0 or INPUT == "device", "draft steps run in the pass's trace: HY4_SPEC_INPUT=device"
REPLAYS = 20
TRACE_REGION = 64 << 20
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=ring_worker_l1(draft=True)), MESH)],
    indirect=True,
    ids=["8x4"],
)


CLOCK = {}  # the host's seconds by part of a speculative pass with the draft inside the trace
STEP_WRITES = "its draft steps' writes"
API_CLOCK = {"calls": 0, "the call": 0.0, STEP_WRITES: 0.0}  # DecodeModel.decode_blocks on the host


def prompts():
    out = []
    for name in NAMES:
        path = f"{REC}/{name}/seq0_greedy.pt"
        if not os.path.isfile(path):
            pytest.skip(f"no recording {path}")
        seq = torch.load(path, weights_only=False)
        n = PROMPT or int(seq["prompt_len"]) + 8
        out.append([int(v) for v in seq["input_ids"][:n]])
    return out


def blocks_pass(model, layout, convs, limits):
    """spec_loop.spec_pass_device's pass through DecodeModel.decode_blocks (no conversation has a forced token
    left). The call's results are checked against plan.verify's walk of the same ids, which also moves the
    conversations on; the drafts handed on are the call's."""
    from models.experimental.hy4_preview.fused.serve.engine import Block, BlockResult

    plan = P.plan_pass(layout, convs)
    blocks, groups = [], []
    for g, (first, n) in plan.blocks.items():
        c = convs[g]
        assert not c.forced
        blocks.append(
            Block(tuple(range(first, first + n)), c.token, c.position, tuple(c.drafts[: n - 1]), layout.widths[g] - 1)
        )
        groups.append(g)
    t0, before = time.perf_counter(), model.host_s.get("step rows", 0.0)
    results = [BlockResult(*r) for r in model.decode_blocks(blocks)]
    API_CLOCK["calls"] += 1
    API_CLOCK["the call"] += time.perf_counter() - t0
    API_CLOCK[STEP_WRITES] += model.host_s.get("step rows", 0.0) - before
    ids = list(model._last)
    verdicts = P.verify_pass(plan, convs, ids, limits)
    for g, b, r in zip(groups, blocks, results):
        v = verdicts[g]
        assert r.accepted == v.accepted and (v.stopped or r.tokens == v.tokens), (g, r, v)
        assert len(r.drafts) <= b.want and (is_mock() or len(r.drafts) >= 1), (g, r)
        if not v.stopped:
            convs[g].drafts = r.drafts
    return plan, ids, None, verdicts, None


def conv_at(tokens):
    """A conversation that begins with ``tokens`` at position START."""
    conv = P.Conv.start(tokens)
    conv.position = conv.written = START
    return conv


def run(blocks, model, block_input, seqs, slots, drafting, label, width=2):
    """The conversations as groups of ``width`` rows on ``slots``. drafting: the draft pass after every verify pass.
    Returns (generated tokens per conversation, facts)."""
    layout = P.Layout.uniform(8, width, groups=len(seqs))
    blocks.bind_layout(layout, slots)
    convs = [conv_at(s) for s in seqs]
    left, got = [GEN] * len(seqs), [[] for _ in seqs]
    hist = [dict() for _ in seqs]
    history, chains = [list(s[:1]) for s in seqs], [
        dict() for _ in seqs
    ]  # committed tokens; anchor -> drafts handed on
    passes, gen_passes, t0, host = 0, [0] * len(seqs), time.perf_counter(), {"verify": 0.0, "relay": 0.0}
    api_passes = [0]  # passes that went through DecodeModel.decode_blocks
    while any(left):
        active = [c if left[g] else None for g, c in enumerate(convs)]
        t1 = time.perf_counter()
        if drafting and INPUT == "device" and API == "blocks" and not any(c is not None and c.forced for c in active):
            plan, ids, _, verdicts, _ = blocks_pass(model, layout, active, left)
            api_passes[0] += 1
        elif drafting and INPUT == "device":
            plan, ids, _, verdicts, _ = spec_loop.spec_pass_device(blocks, model, layout, active, left, clock=CLOCK)
            CLOCK["passes"] = CLOCK.get("passes", 0) + 1
        elif INPUT == "device":  # (the plain run of a model whose pass always carries the draft tail)
            model.draft_block.set_forced([None] * 8)
            if model.draft_steps:
                model.set_step_rows({})
            plan = P.plan_pass(layout, active)
            ids = blocks.step(plan)
            verdicts = P.verify_pass(plan, active, ids, left)
        elif drafting:
            plan, ids, _, verdicts, _ = spec_loop.spec_pass(
                blocks, model, block_input, layout, active, left, own_table=OWN_TABLE
            )
        else:
            plan = P.plan_pass(layout, active)
            ids = blocks.step(plan)
            verdicts = P.verify_pass(plan, active, ids, left)
        host["verify" if not drafting else "relay"] += time.perf_counter() - t1
        passes += 1
        for g, v in verdicts.items():
            first, n = plan.blocks[g]
            if v.generated:
                gen_passes[g] += 1
                if len(v.generated) == len(v.tokens):
                    hist[g][(n, v.accepted)] = hist[g].get((n, v.accepted), 0) + 1
            got[g] += v.generated
            left[g] -= len(v.generated)
            history[g] += v.tokens
            if drafting and active[g].drafts:
                chains[g][v.anchor] = tuple(active[g].drafts)
        if passes % 256 == 0:
            logger.info(f"HY4_G50D {label}: {passes} passes, {time.perf_counter() - t0:.0f} s; left {left}")
    status = model.status()
    assert not status, f"{label}: {status}"
    return got, {
        "passes": passes,
        "gen_passes": gen_passes,
        "hist": hist,
        "chains": chains,
        "api_passes": api_passes[0],
        "history": history,
        "seconds": time.perf_counter() - t0,
        "per_pass_ms": 1e3 * (time.perf_counter() - t0) / passes,
    }


def against_reference(chains, history):
    """Per conversation, by draft depth: (drafts equal to the fp32 reference's at the same anchor, drafts compared)."""
    out = []
    if START:
        return None
    for name, mine, tokens in zip(NAMES, chains, history):
        path = f"{REF}/{name}.pt"
        if not os.path.isfile(path):
            return None
        ref = torch.load(path, weights_only=False)
        ids, first = [int(v) for v in ref["input_ids"]], int(ref["anchors"][0])
        counts = [[0, 0] for _ in range(ref["drafts"].shape[1])]
        for anchor, drafts in mine.items():
            i = anchor - first
            if 0 <= i < ref["drafts"].shape[0] and tokens[: anchor + 2] == ids[: anchor + 2]:
                for j, d in enumerate(drafts[: len(counts)]):
                    counts[j][0] += int(d == int(ref["drafts"][i, j]))
                    counts[j][1] += 1
        out.append([tuple(c) for c in counts])
    return out


def keep_chains(chains, history, label):
    """The drafts handed on (per conversation {anchor: drafts}) kept for this form of the draft's selection (range /
    tables, the chain's form, the frames) and compared with the kept runs that should give the same drafts: the
    other form of the selection, and the same form on the other frames (identity / scattered: the same rows of the
    same conversations through other pool frames)."""
    variant = ("ranges" if RANGES else "tables") + ("_rows" if CHAIN == "rows" else "")
    order = "" if ORDER == "present" else f"_{ORDER}"
    name = lambda v, scatter=SCATTER, sharded=SHARDED: os.path.join(
        KEEP_DIR,
        f"chains_L{LAYERS}_{SPLIT}_{'-'.join(NAMES)}_P{PROMPT}_G{GEN}_W{WIDTH}_S{STEPS}_at{START}_M{MAXPOS}"
        f"_{'scatter_' if scatter else ''}{v}{order}{'_sharded' if sharded else ''}{KEEP_TAG}.pt",
    )
    os.makedirs(KEEP_DIR, exist_ok=True)
    torch.save({"chains": chains, "history": history}, name(variant))
    # (the other form of the selection; the other frames; the tables replicated / sharded by token id)
    others = [
        ("tables" if variant == "ranges" else "ranges", SCATTER, SHARDED),
        (variant, not SCATTER, SHARDED),
        (variant, SCATTER, not SHARDED),
    ]
    for other, scatter, sharded in others:
        path = name(other, scatter, sharded)
        if not os.path.isfile(path):
            continue
        old = torch.load(path, weights_only=False)
        rows = []
        for mine, theirs, h, ho in zip(chains, old["chains"], history, old["history"]):
            both = sorted(set(mine) & set(theirs))
            depth = max([len(mine[a]) for a in both] + [1])
            equal = [
                sum(1 for a in both if len(mine[a]) > j and len(theirs[a]) > j and mine[a][j] == theirs[a][j])
                for j in range(depth)
            ]
            had = [sum(1 for a in both if len(mine[a]) > j and len(theirs[a]) > j) for j in range(depth)]
            rows.append((len(mine), len(theirs), len(both), list(zip(equal, had)), h == ho))
        logger.info(
            f"HY4_G50D {label} DRAFTS [{variant}{', scattered frames' if SCATTER else ''}{', sharded tables' if SHARDED else ''}] "
            f"against [{other}{', scattered frames' if scatter else ''}{', sharded tables' if sharded else ''}] ({path}), per conversation (anchors here, anchors there, anchors in "
            f"both, by depth 1 .. (drafts equal, drafts in both), the committed texts equal): {rows}"
        )


def arm_all(blocks, model, seqs, got, slots, width=2):
    """One more pass with ALL rows live: every conversation as a block of ``width`` at its last positions but one
    (the committed tokens as the block's rows: positions the run wrote; the pass rewrites them with the same rows).
    The model's trace then holds the 8-row pass, for the device times. A model with draft steps: every block's last
    row runs them."""
    layout = P.Layout.uniform(8, width, groups=len(seqs))
    blocks.bind_layout(layout, slots)
    convs = []
    for s, g in zip(seqs, got):
        hist = list(s) + list(g)
        q = len(hist) - width - 1
        convs.append(P.Conv(position=START + q, token=hist[q], drafts=tuple(hist[q + 1 : q + width])))
    plan = P.plan_pass(layout, convs)
    if model.draft_block is not None:
        model.draft_block.set_forced([None] * 8)
        if model.draft_steps:
            model.set_step_rows({first + n - 1: plan.rows[first + n - 1].position for first, n in plan.blocks.values()})
    ids = blocks.step(plan)
    return plan, ids


def arm_plain8(blocks, model, seqs, got, n):
    """One more pass with 8 rows of 8 conversations, a row each (a plain pass of this model: blocks of one row): the
    speculative run's conversations two positions before their end, and the plain run's copies of the same texts 40
    positions earlier (other tokens, other positions: 8 unrelated rows as far as 4 texts give them)."""
    layout = P.Layout.uniform(8, 1, groups=2 * n)
    blocks.bind_layout(layout, list(range(n, 2 * n)) + list(range(n)))
    convs = []
    for back in (2, 42):
        for s, g in zip(seqs, got):
            hist = list(s) + list(g)
            q = len(hist) - min(back, len(hist) // 2 + 2)
            convs.append(P.Conv(position=START + q, token=hist[q]))
    plan = P.plan_pass(layout, convs)
    if model.draft_block is not None:
        model.draft_block.set_forced([None] * 8)
    blocks.step(plan)
    return plan


def time_verify(model):
    return model.time_pass(REPLAYS)


@galaxy
def test_spec_chain(mesh_device):
    selection = "its own table" if OWN_TABLE else "the last full layer's"
    label = (
        f"spec chain [{LAYERS} layers + the MTP layer, {SPLIT}, generated {GEN}, recordings {NAMES}, the draft's selection "
        f"{selection}, block input on the {INPUT}, {STEPS} draft steps in the trace, groups of {WIDTH} rows, inputs {'on the device' if FEED else 'from the host'}, the draft's selection "
        f"{'in the range form' if RANGES else 'by tables'}, chain {CHAIN}{', experts in the shared order' if ORDER == 'shared' else ''}{', tables sharded by token id' if SHARDED else ''}"
        f"{f', conversations from position {START}' if START else ''}{', scattered pool frames' if SCATTER else ''}]"
    )
    seqs = prompts()
    model = SpecDecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=MAXPOS,
        trace=True,
        keep_logits=False,
        mlp_split=SPLIT,
        feed=FEED,
        check_every=CHECK,
        expert_order=ORDER,
        shard_tables=SHARDED,
    )
    blocks = Blocks(model)
    if SCATTER:  # conversation key s on the frames of slot 7 - s, last frame first
        blocks.frames_of = lambda s: list(reversed(model.identity_frames(7 - s)))
    if INPUT == "device":
        from models.experimental.hy4_preview.fused.mtp import block_input as BI
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        parts = BI.Parts()
        if is_mock():
            table = torch.zeros(model.vocab, HIDDEN, dtype=torch.bfloat16)
        else:
            table = BI.token_table(parts, PP.checkpoint_tensors(["model.embed_tokens.weight"])[0], WEIGHTS)
        model.set_draft_input(BI.DeviceBlockInput(model, parts, table), steps=STEPS, ranges=RANGES, chain=CHAIN)
        model.set_draft_starts([START] * 8)
    per_round = 8 // WIDTH  # conversations of the speculative run at a time
    if is_mock() and INPUT == "device":
        some = seqs[:per_round]
        layout = P.Layout.uniform(8, WIDTH, groups=len(some))
        blocks.bind_layout(layout, list(range(len(some))))
        convs = [conv_at(s[:3]) for s in some]
        widths = []
        for i in range(6):  # (the mock's ids are 0: forced blocks, then blocks of the drafts the walk hands on)
            if API == "blocks" and not any(c.forced for c in convs):
                plan = blocks_pass(model, layout, convs, None)[0]
            else:
                plan = spec_loop.spec_pass_device(blocks, model, layout, convs)[0]
            widths.append([n for _, n in plan.blocks.values()])
        arm_all(blocks, model, some, [[0] * 8 for _ in some], list(range(len(some))), WIDTH)
        logger.info(
            f"HY4_G50D {label}: built and compiled on the mock, the draft inside the pass: {len(model.programs) + 2} programs of "
            f"the verify pass + 4 of the block input + {len(model.draft_programs) + 1} of the draft + {len(model.draft_steps)} "
            f"steps of 4 + {len(model.draft_programs) + 1}; block widths of the passes {widths}; L1 tensors "
            f"{model.st.l1_bytes()} B per core"
        )
        return
    if is_mock():
        layout = P.Layout.uniform(8, 2, groups=len(seqs))
        blocks.bind_layout(layout, list(range(len(seqs))))
        convs = [P.Conv.start(s[:6]) for s in seqs]
        for _ in range(2):
            plan = P.plan_pass(layout, convs)
            ids = blocks.step(plan)
            P.verify_pass(plan, convs, ids)
            visible = [None if r.token is None else (0, r.position) for r in plan.rows]
            model.draft_pass(torch.zeros(8, HIDDEN), visible if OWN_TABLE else None)
        logger.info(
            f"HY4_G50D {label}: built and compiled on the mock: the verify pass {len(model.programs) + 2} programs, the "
            f"draft pass {len(model.draft_programs) + 1} ({[n for n, _, _ in model.draft_programs]} + its head); L1 tensors "
            f"{model.st.l1_bytes()} B per core"
        )
        return
    block_input = BlockInput() if INPUT == "host" else None
    n = len(seqs)
    plain, pf = run(blocks, model, block_input, seqs, list(range(n)), False, label + " plain")
    logger.info(
        f"HY4_G50D {label} PLAIN (groups of 2 rows, no drafts): prompts of {[len(s) for s in seqs]} tokens as forced blocks, "
        f"{GEN} generated each: {pf['passes']} passes, {pf['seconds']:.0f} s on the host ({pf['per_pass_ms']:.0f} ms a pass with "
        f"its host work); passes that generated, per conversation {pf['gen_passes']}"
    )
    verify_ms = [time_verify(model) for _ in range(3)]
    spec, sf = [], None
    for lo in range(0, n, per_round):  # (rounds of the conversations the 8 rows hold at WIDTH rows each)
        hi = min(lo + per_round, n)
        got, facts = run(
            blocks,
            model,
            block_input,
            seqs[lo:hi],
            list(range(n + lo, n + hi)),
            True,
            f"{label} spec {NAMES[lo:hi]}",
            WIDTH,
        )
        spec += got
        if sf is None:
            sf = facts
        else:
            for k in ("passes", "seconds", "api_passes"):
                sf[k] += facts[k]
            sf["gen_passes"] += facts["gen_passes"]
            sf["hist"] += facts["hist"]
            sf["chains"] += facts["chains"]
            sf["history"] += facts["history"]
            sf["per_pass_ms"] = 1e3 * sf["seconds"] / sf["passes"]
    if INPUT == "device":
        draft_ms, relay = [float("nan")], {}
        logger.info(
            f"HY4_G50D {label} IN ONE TRACE: the pass (verify + block input + draft) as the last pass's trace {REPLAYS} times back "
            f"to back, 3 times: {[round(time_verify(model), 3) for _ in range(3)]} ms; the plain run's last pass measured the same "
            f"way before {[round(v, 3) for v in verify_ms]} ms (both carry the draft tail); a speculative pass with its host work "
            f"{sf['per_pass_ms']:.1f} ms, a plain one {pf['per_pass_ms']:.1f} ms; the block input's units at rest: "
            f"{model.draft_block.read_status() or 'yes'}"
        )
        if API_CLOCK["calls"]:
            calls = API_CLOCK["calls"]
            logger.info(
                f"HY4_G50D {label} DecodeModel.decode_blocks, the serving loop's call, {calls} passes (while generating; up to "
                f"{per_round} conversations): {1e3 * API_CLOCK['the call'] / calls:.3f} ms a call on the host, of which its draft "
                f"steps' writes (step pages / positions and RoPE, the selection tables) "
                f"{1e3 * API_CLOCK[STEP_WRITES] / calls:.3f} ms; writes of the starts page {getattr(model, 'starts_writes', 0)}; the host's writes of the pass's "
                f"inputs over the whole test: {model.feed.writes if model.feed is not None else 'every pass (feed=False)'}"
            )
        n_passes = max(CLOCK.pop("passes", 1), 1)
        logger.info(
            f"HY4_G50D {label} HOST WORK of a speculative pass, ms a pass over {n_passes} passes: "
            f"{ {k: round(1e3 * v / n_passes, 3) for k, v in CLOCK.items()} }"
        )
    else:
        draft_ms = [model.time_draft(REPLAYS) for _ in range(3)]
        relay = {k: round(1e3 * v / max(model.draft_passes, 1), 2) for k, v in model.host_s.items()}
        logger.info(
            f"HY4_G50D {label} RELAY on the host, ms a pass over {model.draft_passes} draft passes: {relay}; the whole "
            f"speculative pass {sf['per_pass_ms']:.1f} ms against the plain pass's {pf['per_pass_ms']:.1f} ms (both with their host work)"
        )
    # the device times with all 8 rows live (4 blocks of 2; with WIDTH 4 also 2 blocks of 4, on the same trace)
    if WIDTH != 2 and n >= per_round:
        lo = n - per_round
        planw, _ = arm_all(blocks, model, seqs[lo:], spec[lo:], list(range(n + lo, 2 * n)), WIDTH)
        wide_ms = [time_verify(model) for _ in range(3)]
        logger.info(
            f"HY4_G50D {label} DEVICE TIME, 8 ROWS LIVE ({per_round} blocks of {WIDTH} at positions "
            f"{sorted(set(planw.positions()))}; the blocks' last rows run the {STEPS} draft steps): the pass's trace {REPLAYS} "
            f"times back to back, 3 times: {[round(v, 3) for v in wide_ms]} ms (verify + block input + draft + steps in ONE trace)"
        )
    if 2 * n == 8:
        plan1 = arm_plain8(blocks, model, seqs, spec, n)
        plain8_ms = [time_verify(model) for _ in range(3)]
        logger.info(
            f"HY4_G50D {label} DEVICE TIME, 8 ROWS LIVE AS 8 CONVERSATIONS OF ONE ROW (a plain pass of this model, its "
            f"draft tail in the trace; positions {sorted(set(plan1.positions()))}): the pass's trace {REPLAYS} times back to "
            f"back, 3 times: {[round(v, 3) for v in plain8_ms]} ms"
        )
    plan8, _ = arm_all(blocks, model, seqs, spec, list(range(n, 2 * n)))
    full_ms = [time_verify(model) for _ in range(3)]
    if INPUT == "host":
        x8 = torch.zeros(8, HIDDEN)
        model.draft_pass(x8, [(max(0, r.position - 2047), r.position) for r in plan8.rows] if OWN_TABLE else None)
        full_draft_ms = [model.time_draft(REPLAYS) for _ in range(3)]
    else:
        full_draft_ms = None
    logger.info(
        f"HY4_G50D {label} DEVICE TIME, 8 ROWS LIVE (4 blocks of 2 at positions {sorted(set(plan8.positions()))}): the pass's "
        f"trace {REPLAYS} times back to back, 3 times: {[round(v, 3) for v in full_ms]} ms"
        + (
            " (verify + block input + draft in ONE trace)"
            if full_draft_ms is None
            else f" (the verify pass); the draft pass's own trace {[round(v, 3) for v in full_draft_ms]} ms"
        )
    )
    same = [sum(a == b for a, b in zip(x, y)) for x, y in zip(spec, plain)]
    first = [next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), None) for x, y in zip(spec, plain)]
    rate, depth = [], []
    for g in range(n):
        h = sf["hist"][g]
        drafted = sum(v * (rows - 1) for (rows, _), v in h.items())
        accepted = sum(v * a for (rows, a), v in h.items())
        rate.append((accepted, drafted, round(GEN / max(sf["gen_passes"][g], 1), 3)))
        # by depth j = 1 ..: (blocks whose draft j was accepted, blocks that had a draft j)
        depth.append(
            [
                (sum(v for (rows, a), v in h.items() if a >= j), sum(v for (rows, a), v in h.items() if rows > j))
                for j in range(1, WIDTH)
            ]
        )
    total_passes = sum(sf["gen_passes"])
    keep_chains(sf["chains"], sf["history"], label)
    against = against_reference(sf["chains"], sf["history"])
    if against:
        logger.info(
            f"HY4_G50D {label} DRAFTS AGAINST THE fp32 REFERENCE's ({REF}; anchors up to which the device's tokens are the "
            f"recording's), per conversation by depth 1 .. (equal, compared): {against}; the reference's are computed from the "
            f"recorded fp32 hidden, the device's from its own"
        )
    logger.info(
        f"HY4_G50D {label} SPEC (groups of {WIDTH} rows, {STEPS} draft steps, the MTP layer's draft "
        f"{'INSIDE every pass: one trace, no host between verify and draft' if INPUT == 'device' else 'after every pass, the host as the relay'}): {sf['passes']} "
        f"passes, {sf['seconds']:.0f} s on the host ({sf['per_pass_ms']:.0f} ms a pass with the relay's host work); generated tokens "
        f"equal to the plain run's per conversation {same} of {GEN} (first that differs: {first}); passes through "
        f"DecodeModel.decode_blocks (the serving loop's call) {sf['api_passes']}; per conversation (drafts "
        f"accepted, drafts verified, tokens a pass while generating) {rate}; by draft depth 1 .. (accepted, blocks that had it) {depth}; all: {n * GEN} tokens in {total_passes} "
        f"conversation-passes = {n * GEN / total_passes:.3f} tokens a pass and conversation (plain: 1.000); blocks by (rows, "
        f"accepted) per conversation {sf['hist']}"
    )
    logger.info(
        f"HY4_G50D {label} DEVICE TIME: the verify pass (8 rows, {LAYERS} layers, its trace {REPLAYS} times back to back, 3 times) "
        f"{[round(v, 3) for v in verify_ms]} ms; the draft pass (the MTP layer P1 | P2 | MLP and its head on the same 8 rows, its "
        f"trace) {[round(v, 3) for v in draft_ms]} ms; draft passes {model.draft_passes}; canary {model.st.canary_summary()}"
    )
    assert same == [GEN] * n, f"the speculative run's tokens are not the plain run's: {same}, first {first}"
