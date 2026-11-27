# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DecodeModel(rows=16): a decode pass of 16 token rows as a model (program.py Stack(rows16=True) with set_indexer:
the 16-row full-indexer layers; decode_model.py).

    HY4_MOCK=1 HY4_DM_LAYERS=2 HY4_DM_SPLIT=tp8g4 pytest <this file> -k mock
    HY4_DM_LAYERS=2 HY4_DM_SPLIT=tp8g4 HY4_R16_OUT=<file> pytest <this file> -x -k rows          (the 16-row model)
    HY4_DM_LAYERS=2 HY4_DM_SPLIT=tp8g4 HY4_R16_OUT=<file> HY4_R16_ROWS=8 pytest <this file> -x -k rows   (the 8-row one)

test_mock    every program of a 16-row pass built and compiled on the mock mesh; the L1 by program.
test_rows    16 conversations (HY4_R16_ROWS=8: the first or, HY4_R16_HALF=1, the second 8 of them on the 8-row
             model), each a text of its own fed token by token from position 0 for HY4_R16_STEPS passes; per pass and
             row the greedy id and the logits are kept in HY4_R16_OUT. A file of another run named by HY4_R16_REF is
             compared row by row (the same conversation, the same pass): ids equal, the logits' pcc and, where an id
             differs, the reference's own top-1 margin. HY4_R16_LIVE: a comma list of passes' live-row counts to time
             the last pass's trace with (default: all rows).
Lines start with HY4_R16."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD

N_ROWS = int(os.environ.get("HY4_R16_ROWS", "16"))
HALF = int(os.environ.get("HY4_R16_HALF", "0"))  # the 8-row model: conversations 8 HALF .. 8 HALF + 7
STEPS = int(os.environ.get("HY4_R16_STEPS", "24"))
TABLES = os.environ.get("HY4_R16_TABLES", "0") == "1"
OUT = os.environ.get("HY4_R16_OUT")
REF = [v for v in os.environ.get("HY4_R16_REF", "").split(",") if v]
STRIDE = 37  # conversation c is the golden text from token 37 c on


def texts():
    """16 texts: the 3000-token golden's ids from 16 different offsets."""
    # (the text only: the 6-layer golden's ids serve a model of any depth)
    g = TD.hf_harness.find_decode_golden(TD.LAYERS, 3000) or TD.hf_harness.find_decode_golden(6, 3000)
    assert g is not None, f"no decode golden of a 3000-token prompt under {TD.hf_harness.GOLDEN_ROOT}"
    ids = [int(t) for t in g["input_ids"]]
    assert len(ids) >= 15 * STRIDE + STEPS + 1
    return [ids[STRIDE * c :] for c in range(2 * ROWS)]


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


@pytest.mark.timeout(0)
def test_mock():
    if not is_mock():
        pytest.skip("the mock's compile and size check")
    model = DM.DecodeModel.open(
        layers=TD.LAYERS, rows=16, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT, tables=TABLES
    )
    try:
        st, mesh = model.st, model.mesh
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        tensors, core = view.total_bytes_allocated_per_bank, view.total_bytes_per_bank
        logger.info(
            f"HY4_R16 mock [{TD.LAYERS} layers, 16 rows, tables {TABLES}]: built; L1 tensors {tensors} of {core} B a "
            f"core ({core - tensors} for a program's own buffers); arena {st.arena_bytes} B; full layers {model.full}"
        )
        model.step([0] * 16, [0] * 16)
        model.step([0] * 16, [1] * 16)
        names = [name for name, _, _ in model.programs]
        logger.info(f"HY4_R16 mock: a 16-row pass of {TD.LAYERS} layers: IN | {len(names)} programs | HEAD compiled: {names}")
        # the largest program-buffer set of each kind of program, on the root, a head and another chip
        from models.experimental.hy4_preview.fused.collective import collective as cl
        from models.experimental.hy4_preview.fused.model.tests.test_rows16 import cb_sets

        coords = [(0, 0), (1, 0), (0, 1)]
        new = lambda: ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        rows = {}
        kinds = {}
        for state in st.layers:
            kinds.setdefault((state.full, state.mlp16 is None), state)
        for (full, dense), state in kinds.items():
            a = st._set16_of(state)
            st._use16(state)
            tag = f"{'full' if full else 'shared'}{' dense' if dense else ''} layer {state.key}"
            rows[f"P1 {tag}"] = cb_sets(lambda c: a._p1_chip(c, True)[0], coords)
            rows[f"P2 {tag}"] = cb_sets(lambda c: a._p2_chip(c, "all")[0], coords)
            if state.mlp16 is not None:
                rows[f"MLP {tag}"] = cb_sets(lambda c: state.mlp16._chip_program(c, True)[0], coords)
            else:
                rows[f"MLP (site 1) {tag}"] = cb_sets(lambda c: state.mlp._chip_program(c, True)[0], coords)
                rows[f"MLP (site 2) {tag}"] = cb_sets(lambda c: state.dense2._chip_program(c, True)[0], coords)
            a._programs = {}
            if full:
                slots = [u * st.full_layers + state.rank for u in range(st.scan.total)]
                rows["scan (a block)"] = cb_sets(
                    lambda c: st.scan.append_to(new(), c, slots=slots, rank=state.rank, block=1), coords
                )

                def merge_chip(c):
                    desc, hub = new(), st.merge
                    frag = cl.Fragment(mesh, c, desc, hub.sender_core, [hub.hub_core], hub.wait_limit, timing=hub.timing)
                    hub.append_to(desc, frag, c, user_base=ROWS, cuts=st.cut.cuts_of[1])
                    frag.finish()
                    return desc

                rows["merge (a block)"] = cb_sets(merge_chip, coords)
        for name, by_chip in rows.items():
            worst = max(by_chip.values())
            logger.info(
                f"HY4_R16 mock L1 {name}: largest program-buffer set (root, head, other) {[by_chip[c] for c in coords]}; "
                f"with the tensors {worst[0] + tensors} of {core} B ({core - worst[0] - tensors} free)"
            )
        logger.info(f"HY4_R16 mock: host-write registry: {len(st.hw.entries) if hasattr(st.hw, 'entries') else 'n/a'}")
    finally:
        model.close()


@pytest.mark.timeout(0)
def test_mock_draft():
    """The draft form at 16 rows on the mock: DecodeModel(rows=16, tables=True, mtp=True) with the block input on the
    device and HY4_R16_DRAFT_STEPS draft steps (default 2) in the pass; passes of 4 blocks of 4 rows through
    decode_blocks. Every program compiled; the L1 that is left."""
    if not is_mock():
        pytest.skip("the mock's compile and size check")
    from models.experimental.hy4_preview.fused.mtp import block_input as BI
    from models.experimental.hy4_preview.fused.serve.engine import Block

    steps = int(os.environ.get("HY4_R16_DRAFT_STEPS", "2"))
    model = DM.DecodeModel.open(
        layers=TD.LAYERS, rows=16, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT, tables=True, mtp=True
    )
    try:
        st, mesh = model.st, model.mesh
        parts = BI.Parts()
        table = torch.zeros(model.vocab, BI.HIDDEN, dtype=torch.bfloat16)
        model.set_draft_input(BI.DeviceBlockInput(model, parts, table), steps=steps)
        model.set_draft_starts([0] * 16)
        width = model.max_block
        groups = 16 // width
        model.set_tables([model.identity_frames(width * (r // width)) for r in range(16)])
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        tensors, core = view.total_bytes_allocated_per_bank, view.total_bytes_per_bank
        position = 0
        for n in range(3):
            blocks = [
                Block(
                    rows=tuple(range(width * g, width * g + width)),
                    token=1,
                    position=position,
                    drafts=(1,) * (width - 1),
                    want=width - 1,
                )
                for g in range(groups)
            ]
            out = model.decode_blocks(blocks)
            position += 1 + out[0][0]
        logger.info(
            f"HY4_R16 mock draft [{TD.LAYERS} layers + the MTP layer, 16 rows, {steps} draft steps, blocks of {width}]: "
            f"{len(model.programs) + 2} programs of the verify pass + 4 of the block input + {len(model.draft_programs) + 1} "
            f"of the draft + {len(model.draft_steps)} steps compiled; three passes of {groups} blocks through "
            f"decode_blocks: {out}; L1 tensors {tensors} of {core} B a core ({core - tensors} for a program's own buffers; "
            f"the 16-row MoE program takes 636,544)"
        )
    finally:
        model.close()


@pytest.mark.timeout(0)
def test_rows():
    """HY4_R16_RUNS (default: the one run HY4_R16_ROWS / HY4_R16_HALF name): a comma list of runs of this ONE job,
    each with a mesh of its own, in order: "8.0" / "8.1": the 8-row model on conversations 0..7 / 8..15, "16": the
    16-row model. A run's file is HY4_R16_OUT + "_<run>.pt"; every later run is compared with the earlier ones'."""
    if is_mock():
        pytest.skip("needs the board")
    assert OUT, "HY4_R16_OUT=<file prefix>: where the runs' ids and logits go"
    runs = [v for v in os.environ.get("HY4_R16_RUNS", "").split(",") if v]
    if not runs:
        runs = ["16" if N_ROWS == 2 * ROWS else f"8.{HALF}"]
    done = []
    for run in runs:
        rows, half = (2 * ROWS, 0) if run == "16" else (ROWS, int(run.split(".")[1]))
        path = f"{OUT}_{run}.pt"
        one_run(rows, half, path, REF + done)
        done.append(path)


def one_run(rows, HALF, OUT, REF):
    convs = list(range(2 * ROWS)) if rows == 2 * ROWS else list(range(ROWS * HALF, ROWS * HALF + ROWS))
    text = texts()
    keep = min(STEPS, int(os.environ.get("HY4_R16_KEEP", "24")))  # passes (the last ones) whose logits are kept
    probe = int(os.environ.get("HY4_R16_PROBE", "0"))  # the first passes program by program (a first board run)
    prefixes = [int(v) for v in os.environ.get("HY4_R16_PREFIXES", "").split(",") if v]
    label = f"rows [{TD.LAYERS} layers, experts {TD.SPLIT}, {rows} rows, conversations {convs[0]}..{convs[-1]}, {STEPS} passes]"
    model = DM.DecodeModel.open(
        layers=TD.LAYERS,
        max_positions=16_384,
        check_every=0,
        mlp_split=TD.SPLIT,
        keep_logits=True,
        tables=TABLES,
        **({"rows": rows} if rows != ROWS else {}),
    )
    try:
        mesh, st = model.mesh, model.st
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        logger.info(
            f"HY4_R16 {label}: built; L1 tensors {view.total_bytes_allocated_per_bank} of {view.total_bytes_per_bank} B "
            f"a core; inputs {'on the device (feed)' if model.feed is not None else 'written by the host'}"
        )
        ids, logits, ms = [], [], []
        t0 = time.perf_counter()
        for s in range(STEPS):
            t1 = time.perf_counter()
            tokens, positions = [text[c][s] for c in convs], [s] * rows
            kept = s >= STEPS - keep
            if s < probe:
                seen = []

                def after(name):
                    seen.append(name)
                    logger.info(f"HY4_R16 {label}: pass {s}: program {name} ended on every chip")

                out = model.step_probed(tokens, positions, after)
                lg = model.read_logits() if kept else None
            elif kept:
                out, lg = model.step(tokens, positions, want_logits=True)
            else:
                out, lg = model.step(tokens, positions), None
            ms.append(1e3 * (time.perf_counter() - t1))
            ids.append([int(v) for v in out])
            if lg is not None:
                logits.append(lg.float().clone())
            if s < 3 or s == STEPS - 1 or s % 512 == 511:
                status = model.status()
                logger.info(f"HY4_R16 {label}: pass {s}: ids {out}; {ms[-1]:.1f} ms on the host; status {status or 'at rest'}")
                assert not status, status
        logger.info(f"HY4_R16 {label}: {STEPS} passes in {time.perf_counter() - t0:.1f} s")
        result = {
            "convs": convs,
            "ids": torch.tensor(ids),
            "logits": torch.stack(logits),
            "first_kept": STEPS - keep,
            "layers": TD.LAYERS,
            "rows": rows,
        }
        torch.save(result, OUT)
        logger.info(f"HY4_R16 {label}: ids of {STEPS} passes and logits of the last {keep} saved to {OUT}")
        compare(result, label, REF)
        # the pass's trace alone: all rows, then fewer live rows (the last rows idle)
        tokens = [text[c][STEPS] for c in convs]
        if model._trace_id is not None:
            # (HY4_R16_LIVE: the live-row counts to time; those above the model's rows are another run's)
            lives = [int(v) for v in os.environ.get("HY4_R16_LIVE", str(rows)).split(",") if v and int(v) <= rows]
            for live in lives:
                model._inputs([tokens[r] if r < live else None for r in range(rows)], [STEPS] * rows)
                rounds = [model.time_pass(20) for _ in range(3)]
                status = model.status()
                logger.info(
                    f"HY4_R16 {label}: the pass's trace alone with {live} of {rows} rows live: "
                    f"{' / '.join(f'{v:.3f}' for v in rounds)} ms (20 replays a round); status {status or 'at rest'}"
                )
                assert not status, status
        # the layers one by one: a trace of IN | layers 0..k-1 for each k (the difference of two is a layer with its
        # launch gaps), and one that ends with layer k-1's P2 (the layer's attention half with its selection chain |
        # its MLP program); needs the host-written inputs (HY4_DM_FEED=0: a replay is then the same pass)
        if prefixes:
            from models.experimental.hy4_preview.fused.model.program import Stack

            assert model.feed is None, "HY4_R16_PREFIXES: HY4_DM_FEED=0 (a replay must be the same pass)"
            model._inputs(tokens, [STEPS] * rows)
            layer_of = lambda name: int(name.split("[")[1].rstrip("]"))

            def timed(progs):
                def launch():
                    model._launch_in()
                    Stack.launch(progs)

                launch()
                ttnn.synchronize_device(mesh)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    launch()
                finally:
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                rounds = []
                for _ in range(3):
                    ttnn.synchronize_device(mesh)
                    t1 = time.perf_counter()
                    for _ in range(20):
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    rounds.append(1e3 * (time.perf_counter() - t1) / 20)
                ttnn.release_trace(mesh, tid)
                return rounds

            got = {0: min(timed([]))}
            logger.info(f"HY4_R16 {label}: PREFIX IN alone: {got[0]:.3f} ms")
            for k in prefixes:
                whole = [p for p in model.programs if layer_of(p[0]) < k]
                mine = [p[0].split("[")[0] for p in whole if layer_of(p[0]) == k - 1]
                cut_at = max(i for i, p in enumerate(whole) if layer_of(p[0]) == k - 1 and p[0].startswith("p2["))
                to_p2 = timed(whole[: cut_at + 1])
                rounds = timed(whole)
                got[k] = min(rounds)
                below = max(j for j in got if j < k)
                logger.info(
                    f"HY4_R16 {label}: PREFIX IN | layers 0..{k - 1}: {' / '.join(f'{v:.3f}' for v in rounds)} ms; "
                    f"layer {k - 1} ({' | '.join(mine)}): {1e3 * (got[k] - got[below]):.1f} us over prefix {below}"
                    + (
                        f" = up to its P2's end {1e3 * (min(to_p2) - got[below]):.1f} + its MLP program(s) "
                        f"{1e3 * (got[k] - min(to_p2)):.1f}"
                        if below == k - 1
                        else ""
                    )
                )
            status = model.status()
            logger.info(f"HY4_R16 {label}: after the prefix traces: status {status or 'at rest'}")
        # a decode golden on EVERY row at once (HY4_R16_GOLDEN: its prompt length; "": none): the rows start again at
        # position 0, the golden's tokens are fed, the golden's steps are compared
        gold = os.environ.get("HY4_R16_GOLDEN", "31")
        if gold and TD.hf_harness.find_decode_golden(TD.LAYERS, int(gold)) is None:
            logger.info(f"HY4_R16 {label}: no {TD.LAYERS}-layer decode golden of a {gold}-token prompt: no golden phase")
            gold = ""
        if gold:
            g = TD.golden_of(int(gold))
            n, g_steps, g_ids = g["meta"]["prompt_len"], g["meta"]["steps"], g["input_ids"]
            for r in range(rows):
                model.reset_row(r)
            hits, low, agree, flips = 0, 1.0, 0, []
            for s in range(n - 1 + g_steps):
                j = s - (n - 1)
                if j < 0:
                    model.step([int(g_ids[s])] * rows, [s] * rows)
                    continue
                out, lg = model.step([int(g_ids[s])] * rows, [s] * rows, want_logits=True)
                want = int(g["cached_logits_argmax"][j])
                ref = g["logits"][j].float()
                top = torch.topk(ref, 2).values
                agree += int(len(set(out)) == 1)
                for r in range(rows):
                    hits += int(out[r] == want)
                    low = min(low, pcc(ref, lg[r].float()))
                    if out[r] != want and (j, out[r], want, round(float(top[0] - top[1]), 3)) not in flips:
                        flips.append((j, out[r], want, round(float(top[0] - top[1]), 3)))
            status = model.status()
            logger.info(
                f"HY4_R16 {label}: GOLDEN prompt {gold} on all {rows} rows from position 0: tokens = the golden's "
                f"{hits} of {rows * g_steps}; logits pcc min {low:.6f}; the rows agree with each other on {agree} of "
                f"{g_steps} steps; differing (step, mine, golden, the golden's top-1 margin), a line a distinct one: "
                f"{flips[:16]}{' ...' if len(flips) > 16 else ''}; status {status or 'at rest'}"
            )
            assert not status, status
    finally:
        model.close()


@pytest.mark.timeout(0)
def test_blocks():
    """The draft form on the board (DecodeModel(tables=True, mtp=True) with the block input on the device and
    HY4_R16_WIDTH - 2 draft steps): HY4_R16_ROWS / HY4_R16_WIDTH conversations, each on a group of WIDTH rows, a
    prompt of HY4_R16_PROMPT tokens fed row by row, then HY4_R16_GEN tokens generated greedily through decode_blocks,
    twice: with blocks of one row (the plain run: no draft is used) and with blocks up to WIDTH rows (the drafts the
    pass before handed on). Checked: the generated tokens of the two runs are the same; status at rest. Timed: a
    decode_blocks call on the host; the pass's trace alone with every row live in full blocks."""
    if is_mock():
        pytest.skip("needs the board")
    from models.experimental.hy4_preview.fused.mtp import block_input as BI
    from models.experimental.hy4_preview.fused.projections import prepare as PP
    from models.experimental.hy4_preview.fused.serve.engine import Block

    rows = N_ROWS
    width = int(os.environ.get("HY4_R16_WIDTH", "4"))
    n_prompt, gen = int(os.environ.get("HY4_R16_PROMPT", "32")), int(os.environ.get("HY4_R16_GEN", "48"))
    weights = os.environ.get("HY4_MTP_TABLE_DIR", "/mnt/data/zni/hy4/kernel/weights/mtp")
    groups = rows // width
    label = (
        f"blocks [{TD.LAYERS} layers + the MTP layer, experts {TD.SPLIT}, {rows} rows, {groups} conversations on groups "
        f"of {width} rows, prompt {n_prompt}, generated {gen}]"
    )
    model = DM.DecodeModel.open(
        layers=TD.LAYERS,
        max_positions=16_384,
        check_every=0,
        mlp_split=TD.SPLIT,
        tables=True,
        mtp=True,
        **({"rows": rows} if rows != ROWS else {}),
    )
    try:
        parts = BI.Parts()
        table = BI.token_table(parts, PP.checkpoint_tensors(["model.embed_tokens.weight"])[0], weights)
        model.set_draft_input(BI.DeviceBlockInput(model, parts, table), steps=width - 2)
        assert model.max_block == width, (model.max_block, width)
        keep_draft = model.draft_kept is not None  # (HY4_DM_DRAFT_LOGITS=1)
        model.set_draft_starts([0] * rows)
        view = ttnn.get_memory_view(model.mesh, ttnn.BufferType.L1)
        logger.info(
            f"HY4_R16 {label}: built; L1 tensors {view.total_bytes_allocated_per_bank} of {view.total_bytes_per_bank} B a core"
        )
        text = texts()
        # (HY4_R16_CONV0: the first conversation's text: a run of fewer groups can take any of a wider run's)
        conv0 = int(os.environ.get("HY4_R16_CONV0", "0"))
        prompts = [text[conv0 + c][:n_prompt] for c in range(groups)]
        # HY4_R16_RECS (e.g. "C,A,E,L"): the draft tests' recordings as the conversations (goal50/mtp/rec: each one's
        # prompt and 8 tokens of its answer, as fused/mtp/tests/test_spec_chain.py feeds them), conversation conv0 on
        recs = [v for v in os.environ.get("HY4_R16_RECS", "").split(",") if v]
        if recs:
            rec_dir = os.environ.get("HY4_MTP_REC", "/mnt/data/zni/hy4/kernel/goal50/mtp/rec")
            prompts = []
            for name in recs[conv0 : conv0 + groups]:
                seq = torch.load(f"{rec_dir}/{name}/seq0_greedy.pt", weights_only=False)
                prompts.append([int(v) for v in seq["input_ids"][: int(seq["prompt_len"]) + 8]])
            assert len(prompts) == groups, (recs, conv0, groups)
            logger.info(f"HY4_R16 {label}: the conversations are the recordings {recs[conv0:conv0 + groups]}: prompts of {[len(p) for p in prompts]} tokens")
        model.set_tables([model.identity_frames(width * (r // width)) for r in range(rows)])
        # HY4_R16_PROBE: the first passes program by program (a first board run): a synchronize behind IN, every
        # layer program, HEAD and the whole draft tail
        probe, probed, plain_step = int(os.environ.get("HY4_R16_PROBE", "0")), [0], model.step

        def step(tokens, positions, want_logits=False):
            if probed[0] >= probe:
                return plain_step(tokens, positions, want_logits=want_logits)
            n = probed[0]
            probed[0] += 1
            return model._step(
                tokens, positions, after=lambda name: logger.info(f"HY4_R16 {label}: pass {n}: {name} ended on every chip")
            )

        model.step = step

        def run(w, fed=False):
            """Greedy generation with blocks of up to ``w`` rows. -> (tokens a conversation, passes, the accepted
            drafts' histogram, ms of a generating decode_blocks call on the host). fed: the prompts' rows are in the
            stores already (a run before on the same frames fed them): start at each prompt's last token."""
            state = [{"P": 0, "token": p[0], "fed": 1, "drafts": (), "out": [], "handed": []} for p in prompts]
            if fed:
                state = [
                    {"P": len(p) - 1, "token": p[-1], "fed": len(p), "drafts": (), "out": [], "handed": []} for p in prompts
                ]
            passes, hist, ms = 0, {}, []
            while any(len(st["out"]) < gen for st in state):
                blocks, who, generating = [], [], False
                for g, st in enumerate(state):
                    if len(st["out"]) >= gen:
                        continue
                    base = width * g
                    if st["fed"] < len(prompts[g]):
                        blocks.append(Block(rows=(base,), token=st["token"], position=st["P"], drafts=(), want=0))
                    else:
                        d = tuple(st["drafts"][: w - 1])
                        generating = True
                        # (the plain run asks for the drafts too and uses none: its anchors' drafts are the record
                        # another run's are compared with)
                        blocks.append(
                            Block(
                                rows=tuple(range(base, base + 1 + len(d))),
                                token=st["token"],
                                position=st["P"],
                                drafts=d,
                                want=width - 1,
                            )
                        )
                    who.append(g)
                t0 = time.perf_counter()
                results = model.decode_blocks(blocks)
                if generating:
                    ms.append(1e3 * (time.perf_counter() - t0))
                passes += 1
                draft_logits = model.read_draft_logits() if (keep_draft and w == 1 and generating) else None
                for g, (accepted, tokens, nxt) in zip(who, results):
                    st = state[g]
                    if st["fed"] < len(prompts[g]):
                        st["P"], st["token"], st["fed"], st["drafts"] = st["P"] + 1, prompts[g][st["fed"]], st["fed"] + 1, ()
                    else:
                        hist[accepted] = hist.get(accepted, 0) + 1
                        st["out"] += [int(t) for t in tokens]
                        st["handed"].append((st["P"] + accepted, tuple(int(t) for t in nxt)))  # (anchor position, drafts)
                        if draft_logits is not None and w == 1:  # (the plain run: the anchor is the block's row)
                            st.setdefault("logits", []).append(draft_logits[width * g].clone())
                        st["P"], st["token"], st["drafts"] = st["P"] + accepted + 1, int(tokens[-1]), tuple(nxt)
                if passes <= 2:
                    status = model.status()
                    assert not status, status
            status = model.status()
            assert not status, status
            return [st["out"][:gen] for st in state], passes, hist, ms, state

        plain, plain_passes, _, plain_ms, plain_state = run(1)
        # the plain run's record: per conversation its tokens and the drafts every anchor handed on; compared with
        # another run's (HY4_R16_REF: e.g. the 8-row model's of the same conversations)
        record = {"rows": rows, "width": width, "tokens": plain, "handed": [st["handed"] for st in plain_state]}
        record["convs"] = list(range(conv0, conv0 + groups))
        if keep_draft:
            record["logits"] = [torch.stack(st["logits"]) for st in plain_state]
        if OUT:
            torch.save(record, f"{OUT}_blocks{rows}.pt")
        for path in REF:
            if not os.path.exists(path):
                continue
            ref = torch.load(path)
            ref_convs = ref.get("convs", list(range(len(ref["tokens"]))))
            pairs = [(record["convs"].index(c), ref_convs.index(c)) for c in record["convs"] if c in ref_convs]
            if not pairs:
                continue
            tok = tok_n = 0
            depth, depth_n = [0, 0, 0], [0, 0, 0]
            lows, flips, small, margins = [], 0, 0, []
            for i, j in pairs:
                mine, theirs = plain[i], ref["tokens"][j]
                tok += sum(int(a == b) for a, b in zip(mine, theirs))
                tok_n += min(len(mine), len(theirs))
                # anchor k's input text is the same in both runs while the tokens before it are equal
                same_text = next((k for k, (a, b) in enumerate(zip(mine, theirs)) if a != b), len(mine))
                for k in range(min(same_text + 1, len(plain_state[i]["handed"]), len(ref["handed"][j]))):
                    da, db = plain_state[i]["handed"][k][1], ref["handed"][j][k][1]
                    for d in range(min(len(da), len(db), 3)):
                        depth_n[d] += 1
                        depth[d] += int(da[d] == db[d])
                    if keep_draft and "logits" in ref:
                        la, lb = record["logits"][i][k].float(), ref["logits"][j][k].float()
                        lows.append(pcc(la, lb))
                        top = torch.topk(lb, 2).values
                        margins.append(float(top[0] - top[1]))
                        if int(la.argmax()) != int(lb.argmax()):
                            flips += 1
                            small += int(margins[-1] < 0.1)
            logger.info(
                f"HY4_R16 {label}: the plain run against {os.path.basename(path)} ({ref['rows']} rows a pass), "
                f"conversations {[record['convs'][i] for i, _ in pairs]}: tokens equal {tok} of {tok_n}; the drafts handed "
                f"on at the anchors with the same text equal, by depth (fill, step 1, step 2): "
                f"{[f'{a} of {b}' for a, b in zip(depth, depth_n)]}"
            )
            if lows:
                logger.info(
                    f"HY4_R16 {label}: THE FILL'S DRAFT LOGITS against {os.path.basename(path)} at those {len(lows)} "
                    f"anchors: pcc min {min(lows):.6f} mean {sum(lows) / len(lows):.6f}; the top-1 differs at {flips}, "
                    f"{small} of them where the reference's own top-1 margin is below 0.1; the reference's margins there: "
                    f"median {sorted(margins)[len(margins) // 2]:.3f}, share below 0.1 "
                    f"{sum(m < 0.1 for m in margins) / len(margins):.2f}"
                )
        logger.info(
            f"HY4_R16 {label}: the plain run (blocks of one row): {plain_passes} passes; a generating decode_blocks call "
            f"{sum(plain_ms[2:]) / max(1, len(plain_ms[2:])):.2f} ms on the host; status at rest"
        )
        got, passes, hist, ms, state = run(width, fed=True)
        same = sum(int(a == b) for x, y in zip(plain, got) for a, b in zip(x, y))
        total = sum(len(x) for x in plain)
        gen_passes = sum(hist.values()) / max(1, groups)
        logger.info(
            f"HY4_R16 {label}: blocks up to {width} (from the prompts' ends: their rows are the plain run's): generated "
            f"tokens = the plain run's {same} of {total}; {passes} passes; accepted drafts a block {dict(sorted(hist.items()))}: "
            f"{sum((a + 1) * n for a, n in hist.items()) / max(1, sum(hist.values())):.3f} tokens a pass and conversation; "
            f"a generating decode_blocks call {sum(ms[2:]) / max(1, len(ms[2:])):.2f} ms on the host; status at rest"
        )
        # the pass's trace alone with every row live: full blocks at the conversations' next positions (the drafts'
        # tokens are whatever: the rows' work does not depend on them)
        blocks = [
            Block(
                rows=tuple(range(width * g, width * g + width)),
                token=st["token"],
                position=st["P"],
                drafts=(st["token"],) * (width - 1),
                want=width - 1,
            )
            for g, st in enumerate(state)
        ]
        model.decode_blocks(blocks)
        rounds = [model.time_pass(20) for _ in range(3)]
        t0 = time.perf_counter()
        status = model.status()
        logger.info(
            f"HY4_R16 {label}: THE PASS WITH DRAFTS, {rows} rows live in {groups} blocks of {width}: its trace alone "
            f"{' / '.join(f'{v:.3f}' for v in rounds)} ms (20 replays a round); status {status or 'at rest'}; the units "
            f"{model.draft_block.read_status() or 'at rest'}"
        )
        assert not status, status
        assert same == total, f"{label}: the block run's tokens differ from the plain run's ({same} of {total})"
    finally:
        model.close()


def compare(mine, label, refs):
    """This run's rows against the same conversations of the runs in the files ``refs``: the ids of every pass, the
    logits of the passes both kept."""
    for path in refs:
        if not os.path.exists(path):
            logger.info(f"HY4_R16 {label}: no reference file {path}")
            continue
        ref = torch.load(path)
        common = [c for c in mine["convs"] if c in ref["convs"]]
        if not common:
            continue
        steps = min(mine["ids"].shape[0], ref["ids"].shape[0])
        first = max(mine["first_kept"], ref["first_kept"])
        same = total = 0
        low, lows, flips = 1.0, [], []
        for c in common:
            a, b = mine["convs"].index(c), ref["convs"].index(c)
            worst = 1.0
            for s in range(steps):
                total += 1
                equal = int(mine["ids"][s, a]) == int(ref["ids"][s, b])
                same += int(equal)
                margin = None
                if s >= first:
                    la = mine["logits"][s - mine["first_kept"], a]
                    lb = ref["logits"][s - ref["first_kept"], b]
                    worst = min(worst, pcc(la, lb))
                    top = torch.topk(lb, 2).values
                    margin = round(float(top[0] - top[1]), 3)
                if not equal:
                    flips.append((c, s, int(mine["ids"][s, a]), int(ref["ids"][s, b]), margin))
            lows.append(round(worst, 6))
            low = min(low, worst)
        logger.info(
            f"HY4_R16 {label}: against {os.path.basename(path)} ({ref['rows']} rows a pass), conversations "
            f"{common[0]}..{common[-1]}, {steps} passes: ids equal {same} of {total}; logits of passes {first}.."
            f"{steps - 1}: pcc min {low:.6f} (per conversation {lows}); differing ids (conversation, pass, mine, "
            f"reference, the reference's top-1 margin): {flips[:16]}{' ...' if len(flips) > 16 else ''}"
        )
