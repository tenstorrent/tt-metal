# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP layer's entries of the PROMPT, made by the prefill stack's own MTP level
(``PrefillDecodeModel(prompt_entries=True)`` -> tt/prefill_bridge.py ``PrefillBridge(mtp_levels=1)``): the drafter of
a conversation whose prompt came from the stack reads its layer's entries from position 0 instead of from the
request's first decode position. goal50/draft/PROMPT_ENTRIES.md (stage A).

    HY4_MOCK=1 pytest <this file>                 (the engine's side only: the pool, the copies and the decode programs
                                                   on stores of the stack's layout with the level's slots; no stack)
    TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x

The model is the serving one: the workbench + pool form with the draft form (blocks of up to 4 rows), one conversation.
Stages (HY4_PE_STAGES, in this order):
  rows    the level's rows of a recorded prompt (the workbench's layer slot ``layers``) against the host's
          (fused/mtp/host_reference.py --prompt-rows: HF's model of the same depth, reference/mtp.py), and its index keys
  rows2   (not by default) the stack's rows against the decode model's of the same positions, layer by layer
  drafts  the same prompt, then HY4_PE_GEN tokens through ``decode_blocks``:
            own    the stack's prompt, the layer reading its own entries only (from the first decode position: today)
            wN     ... and the newest N prompt entries below it (HY4_PE_WINDOWS)
            level  ... and every prompt entry (the level's)
          the committed tokens of every arm are the same (asserted: the verify pass decides them); tokens a pass by arm.
            fed    (HY4_PE_FED=1) the SAME tokens with the prompt fed by decode passes (the layer's entries made by
                   the decode model's own fill, the next token forced) and the generated tokens forced behind it: the
                   drafts at ``level``'s anchors against ``level``'s
  layouts (not by default) the lone conversation of the serving form by the layout of its passes: see ``layouts``
  cross   (not by default) decode across a frame boundary into a pool frame that was never written: see ``cross``
  multi   (not by default) HY4_PE_MULTI="i,j;i,j,k,l": groups of prompts (indices into the job's list) decoding AT
          ONCE, each on its own rows: 2 conversations in blocks of 4 + 4, 4 in blocks of 2: arms own and level; per
          conversation the tokens a pass and the acceptance by depth, the pass on the device by arm
  turns   (not by default; HY4_PE_GRID=512 HY4_PE_TURNS=n1,n2) a SECOND TURN as the serving loop makes it, on the
          model's own calls: the prompt ids[:n1] through the stack into pool frames, tokens decoded behind it, the
          workbench overwritten by another prompt; then ids[:n2]: the frames of [0, restart) copied in (restart: n1 down
          to the grid), the passes from restart, the frames copied out, a fork's pool copy. Every layer slot of the
          fork's frames (the level's with it) against the same ids[:n2] prefilled ALONE on the period.
  time    HY4_PE_TIME full passes of the stack, each timed (run with HY4_PE_ENTRIES=0 for the stack without the level)
  soak    HY4_PE_SOAK prefill passes in a row, a decode pass of the conversation's blocks behind each: the same block
          gives the same ids and drafts every time, status at rest
Env: HY4_PE_LAYERS (6 | 78), HY4_PE_SPLIT, HY4_PDM_SHARED, HY4_PE_MAX_SEQ, HY4_PE_POOL, HY4_PE_ENTRIES (1),
HY4_PE_REC (C: recordings of goal50/mtp/rec, comma separated; stages rows and drafts run for each) and HY4_PE_PROMPT
(.pt files with ``input_ids``, the whole of each is a prompt: stage drafts for each, behind the recordings),
HY4_PE_ROWS (the host's rows), HY4_PE_GEN (64), HY4_PE_MARGINS (1: the deepest draft's top-1 margin from the draft
head's hub). time and soak run once, on the last prompt. Lines start with HY4_PE.
The serving form's switches are the environment's (HY4_DM_PACK, HY4_DM_WALK, the tail set ...); HY4_PE_SHARD_TABLES=1:
the token tables sharded by token id. On a model that walks the blocks on the device (HY4_DM_WALK=1) the arms' passes
are host-written unless HY4_PE_AHEAD=1 (every pass queues the next behind its read, as the serving loop does: the
device's own walk makes it; no hub read then), and the passes with forced tokens (arm fed, rows2) are host-written
passes of PrefillDecodeModel.decode_blocks_host. HY4_PE_KEEP=<prefix>: every arm's tokens and counters of every
prompt as <prefix>_<prompt>.pt (to compare two jobs: the switch off against on).
"""

import os
import time
from typing import NamedTuple

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.kv_store import device as kv_device
from models.experimental.hy4_preview.fused.kv_store import frames as fr
from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION, PrefillDecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock, worker_l1_size
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.projections import prepare as PP
from models.experimental.hy4_preview.tt import prefill_bridge as pb

LAYERS = int(os.environ.get("HY4_PE_LAYERS", "6"))
SPLIT = os.environ.get("HY4_PE_SPLIT", "tp8g4")
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
MAX_SEQ = int(os.environ.get("HY4_PE_MAX_SEQ", "16384"))
POOL = os.environ.get("HY4_PE_POOL", "8")  # (frames; "auto": what the DRAM has free, as the server)
POOL = POOL if POOL == "auto" else int(POOL)
GRID = int(os.environ.get("HY4_PE_GRID", "0")) or None  # (PrefillDecodeModel(prefill_grid=): the serving loop's 512)
TURNS = [int(v) for v in os.environ.get("HY4_PE_TURNS", "").split(",") if v]
ENTRIES = os.environ.get("HY4_PE_ENTRIES", "1") == "1"
STAGES = os.environ.get("HY4_PE_STAGES", "rows,drafts").split(",")
REC = os.environ.get("HY4_MTP_REC", "/mnt/data/zni/hy4/kernel/goal50/mtp/rec")
NAMES = [v for v in os.environ.get("HY4_PE_REC", "C").split(",") if v]
PROMPTS = [v for v in os.environ.get("HY4_PE_PROMPT", "").split(",") if v]
ROWS_REF = os.environ.get("HY4_PE_ROWS", "/mnt/data/zni/hy4/kernel/goal50/draft/ref_rows")
GEN = int(os.environ.get("HY4_PE_GEN", "64"))
WINDOWS = [int(v) for v in os.environ.get("HY4_PE_WINDOWS", "").split(",") if v]
FED = os.environ.get("HY4_PE_FED", "1") == "1"
MARGINS = os.environ.get("HY4_PE_MARGINS", "1") == "1"
TIME = int(os.environ.get("HY4_PE_TIME", "6"))
TIMEPASS = os.environ.get("HY4_PE_TIMEPASS", "1") == "1"  # stage drafts: every arm's last pass timed on the device
SOAK = int(os.environ.get("HY4_PE_SOAK", "200"))
SHARD_TABLES = os.environ.get("HY4_PE_SHARD_TABLES", "0") == "1"
AHEAD = os.environ.get("HY4_PE_AHEAD", "0") == "1"
KEEP = os.environ.get("HY4_PE_KEEP", "")
# HY4_PE_STARTS=1: behind an arm's passes 1, 2, 8, 16 the chips' STARTS page read back (words 8 .. 15: the first
# position the MTP layer's P2 reads for a row) with the rows' positions of that pass: the range the fill read
STARTS = os.environ.get("HY4_PE_STARTS", "0") == "1"
# HY4_PE_ARMS (stage drafts; default: own, the windows, level): the arms by name, comma separated: "own" (the layer's
# entries from the prompt's end), "wN" (and the newest N prompt entries), "level" (every prompt entry), each with an
# optional "@W": the layer reads at most the newest W positions, EMULATED on a model built with a wider window
# (HY4_MTP_WINDOW): the block's start is written before every pass as max(the arm's start, the block's position + 1 - W)
# (rows 1 .. 3 of a block and the draft steps then read up to 3 + 2 entries more than a window of W would).
ARMS = [v for v in os.environ.get("HY4_PE_ARMS", "").split(",") if v]
# HY4_PE_GENS: the tokens to generate per prompt of the job's list (recordings first), in place of HY4_PE_GEN
GENS = [int(v) for v in os.environ.get("HY4_PE_GENS", "").split(",") if v]
MULTI = [[int(i) for i in g.split(",") if i] for g in os.environ.get("HY4_PE_MULTI", "").split(";") if g]
CHUNK, FRAME = fr.PERIOD, fr.FRAME_TOKENS

# HY4_PE_RING: bytes the kernel config ring is longer than the device's default (unset: the default ring, the serving
# form's; 16384 with HY4_MLP_ROLE_BUFFERS=1: the serving life's of 2026-11-26 23:26)
RING = os.environ.get("HY4_PE_RING", "")
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [
        (
            dict(
                pb.device_params(),
                trace_region_size=int(os.environ.get("HY4_PE_TRACE_MB", TRACE_REGION >> 20)) << 20,
                **({"worker_l1_size": worker_l1_size(int(RING))} if RING else {}),
            ),
            TD.MESH,
        )
    ],
    indirect=True,
    ids=["8x4"],
)


class Block(NamedTuple):
    """fused/serve/engine.py Block, and ``forced``: the tokens behind the block's rows where they are not the
    model's to choose (forced[j] follows row j: the row's fill takes it; DecodeModel.decode_blocks)."""

    rows: tuple
    token: int
    position: int
    drafts: tuple = ()
    want: int = 0
    start: int = 0
    forced: tuple = ()


def mock_bench(mesh, layers, level):
    """The stack's two cache tensors of one user slot, as the mock's stand-in: with the level's slots when ``level``."""
    full = sum(PP.is_full(n) for n in range(layers))
    lat = fr.Kind("latent", layers + level, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full + level, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    return tuple(kv_device.allocate(mesh, fr.Store(kind, 1, MAX_SEQ // FRAME).geometry, 1) for kind in (lat, idx))


def pcc(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def row_pcc(a, b):
    a, b = a.float(), b.float()
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-30)


def prefill(model, ids, n):
    """Positions [0, n) of ``ids`` through the stack into the workbench, a chunk a pass; the seconds of each pass.
    A chunk's lookahead ids are ``ids``'s (0 behind its end)."""
    times = []
    for start in range(0, n, CHUNK):
        t0 = time.perf_counter()
        model.prefill_bench(ids, start, min(start + CHUNK, n))
        times.append(time.perf_counter() - t0)
    return times


class Hub:
    """The deepest draft's logits of a row, on the host: the draft head's hub on the root (the layer's final normed
    output of the pass's LAST draft launch) times the LM head."""

    def __init__(self, model):
        from models.experimental.hy4_preview.reference import hf_harness

        self.dm, self.failed = model.dm, None
        (self.head,) = hf_harness.checkpoint_tensors(["lm_head.weight"], None, torch.float32)

    def top(self, row):
        """(id, top-1 margin) of ``row``, or None when the hub cannot be read."""
        if self.failed is not None:
            return None
        try:
            x = self.dm.draft_head.read_hub(self.dm.st.topo.root)["x"]
            top = torch.topk(x[row].float() @ self.head.T, 2)
            return int(top.indices[0]), float(top.values[0] - top.values[1])
        except Exception as e:  # (a measurement beside the test: said once, not fatal)
            self.failed = repr(e)[:300]
            logger.info(f"HY4_PE the draft head's hub could not be read: {self.failed}")
            return None


def generate(model, rows, ids, n, gen, start, hub=None, window=None):
    """``gen`` tokens behind the prompt ids[:n] (in the rows' frames), blocks of up to ``model.max_block`` rows of
    ``rows`` through ``decode_blocks``; the layer reads its entries from ``start`` on (None: the model's
    prompt_entries decides); window: an emulated read window (HY4_PE_ARMS). Returns (tokens, anchors {position: (drafts, deepest draft's (id, margin) | None)},
    passes, the model's seconds a call, blocks by (drafts, accepted))."""
    token, pos, drafts, out, anchors, passes, spent = int(ids[n - 1]), n - 1, (), [], {}, 0, 0.0
    hist = {}  # blocks by (drafts, drafts accepted): the serving loop's counter
    keep = model.prompt_entries
    model.prompt_entries = keep if start is None and window is None else False
    ahead = AHEAD and model.walk and hub is None and window is None
    floor = (0 if keep else n - 1) if start is None else start  # (the arm's own start)
    try:
        while len(out) < gen:
            w = min(1 + len(drafts), model.max_block, len(rows))
            b = Block(
                tuple(rows[:w]),
                token,
                pos,
                tuple(drafts[: w - 1]),
                model.max_block - 1,
                (n - 1 if start is None else start) if window is None else max(floor, pos - window + 1),
            )
            t0 = time.perf_counter()
            ((a, tokens, nxt),) = model.decode_blocks([b], ahead=True) if ahead else model.decode_blocks([b])
            spent += time.perf_counter() - t0
            passes += 1
            if STARTS and not ahead and not is_mock() and passes in (1, 2, 8, 16):
                import ttnn

                dm, pages = model.dm, {}
                shards = ttnn.get_device_tensors(dm.draft_starts_page)
                for chip in sorted({0, dm.root, len(shards) - 1}):
                    words = ttnn.to_torch(shards[chip]).to(torch.int64).flatten() & 0xFFFFFFFF
                    pages[chip] = [int(v) for v in words[8:16]]
                tops = [p for p in dm._pass[1]]
                page = pages[dm.root]
                logger.info(
                    f"HY4_PE STARTS n={n} start={'level' if start is None else start} pass {passes} (rows {b.rows} at "
                    f"{[b.position + j for j in range(w)]}, accepted {a}, drafts handed on {tuple(nxt)}): the chips' starts page "
                    f"words 8..15 on chips {sorted(pages)}: {[pages[c] for c in sorted(pages)]}; the host's draft_start "
                    f"{list(dm.draft_start)}; so the fill's range of the block's rows [max(start, top - {dm.draft_window - 1}), top]: "
                    f"{[(max(page[r], tops[r] - dm.draft_window + 1), tops[r]) for r in b.rows]}"
                )
            hist[(w - 1, a)] = hist.get((w - 1, a), 0) + 1
            anchors[pos + a] = (
                tuple(nxt),
                hub.top(rows[a]) if hub is not None and len(nxt) == model.max_block - 1 else None,
            )
            out += [int(t) for t in tokens]
            token, pos, drafts = int(tokens[-1]), pos + a + 1, tuple(nxt)
    finally:
        if ahead:
            model.drop_flight()
        model.prompt_entries = keep
    return out[:gen], anchors, passes, spent / max(passes, 1), hist


def feed(model, rows, ids, first, last, hub=None):
    """Positions [first, last) of ``ids`` by decode passes of forced tokens, len(rows) positions a pass, every row's
    fill taking the token behind it from ``ids``: -> ({position: the model's own token there}, {position: (the
    layer's drafts there, deepest (id, margin) | None)})."""
    dm, own, drafts = model.dm, {}, {}
    for p in range(first, last, len(rows)):
        w = min(len(rows), last - p)
        # (want: every draft, so that a split tail runs the steps; a pass with forced tokens is host-written)
        b = Block(
            tuple(rows[:w]), int(ids[p]), p, tuple(int(t) for t in ids[p + 1 : p + w]), model.max_block - 1, 0,
            tuple(int(t) for t in ids[p + 1 : p + w + 1]),
        )  # fmt: skip
        model.decode_blocks_host([b])
        got, d1, steps = EF.read_ids(dm.ids_out, chip=dm.root), dm.read_drafts(), dm.read_draft_steps()
        for j, r in enumerate(rows[:w]):
            own[p + j] = int(got[r])
            mine = (int(d1[r]),) + tuple(int(s[r]) for s in steps if s[r] is not None)
            drafts[p + j] = (mine, hub.top(r) if hub is not None and j == w - 1 else None)
    return own, drafts


def one_prompt(model, label, rows, FA, FB, hub, name, ids, N, has_rows):  # noqa: C901
    """Stages rows and drafts for one prompt: ids[:N] (a recording has the tokens behind it too)."""
    n_layers = model.layers
    if "rows" in STAGES and ENTRIES and has_rows:
        ref = torch.load(f"{ROWS_REF}/{name}_rows_L{n_layers}.pt", weights_only=False)
        assert [int(t) for t in ref["input_ids"][: N + 1]] == ids[: N + 1], "the host's rows are another prompt's"
        # (N + 1 positions: the level's row of position N - 1 takes the recorded token at N from the chunk's own
        # input; the row of the LAST position of a pass is made with the pass's pad token: not compared)
        times = prefill(model, ids[: N + 1], N + 1)
        host = model.bridge.read_host()
        got, want = host.latent(0, n_layers, N), ref["rows"][:N].float()
        lat = 512  # (k_pass | k_rope: 512 + 64)
        p_lat, p_rope = row_pcc(got[:, :lat], want[:, :lat]), row_pcc(got[:, lat:], want[:, lat:])
        rel = (got - want).norm(dim=-1) / want.norm(dim=-1)
        worst = int(p_lat.argmin())
        logger.info(
            f"HY4_PE {label} ROWS of {name}'s {N} prompt positions, the level's slot {n_layers} of the workbench against the "
            f"host's (fp32): latent part pcc min {float(p_lat.min()):.6f} (position {worst}) mean {float(p_lat.mean()):.6f}; "
            f"RoPE part pcc min {float(p_rope.min()):.6f} mean {float(p_rope.mean()):.6f}; |difference| / |row| mean "
            f"{float(rel.mean()):.4f} max {float(rel.max()):.4f}; rows' RMS device {float(got.pow(2).mean().sqrt()):.4f} host "
            f"{float(want.pow(2).mean().sqrt()):.4f}; positions 0, 1, {N - 1}: pcc {[round(float(p_lat[i]), 5) for i in (0, 1, N - 1)]}; "
            f"the trunk's last slot against the level's (they must differ): pcc "
            f"{pcc(host.latent(0, n_layers - 1, N), got):.4f}; passes {[round(t, 2) for t in times]} s"
        )
        from models.experimental.hy4_preview.tt import frames as F

        keys = host.index_key(0, n_layers, N)
        want_k = F.index_to_device(ref["index_keys"][:N].float(), 64)
        p_key = row_pcc(keys, want_k)
        logger.info(
            f"HY4_PE {label} ROWS: the level's index keys (the index cache's last slot) against the host's: pcc min "
            f"{float(p_key.min()):.6f} mean {float(p_key.mean()):.6f}"
        )
        qs = lambda v: [round(float(torch.quantile(v, q)), 4) for q in (0.01, 0.1, 0.5)]
        logger.info(
            f"HY4_PE {label} ROWS {name}: latent pcc by position: quantiles 1 % / 10 % / 50 % {qs(p_lat)}, below 0.9 at "
            f"{int((p_lat < 0.9).sum())} of {N} positions (the first {[int(i) for i in (p_lat < 0.9).nonzero().flatten()[:12]]})"
        )
        assert os.environ.get("HY4_PE_ASSERT", "1") != "1" or (
            float(p_lat.mean()) > 0.99 and float(p_rope.mean()) > 0.99
        ), "the level's rows are not the layer's"

    if "rows2" in STAGES and ENTRIES and has_rows:
        # The stack's rows against the DECODE model's rows of the same positions (the prompt fed by decode passes,
        # every fill with the prompt's next token), layer by layer, and the two MTP slots against the host's: where
        # the level's rows leave the host's, do the decode model's leave them too (the trunk's own numerics)?
        spare = [len(FA) + k for k in range(fr.frames_for(N))]
        assert spare[-1] < model.pool_frames, "rows2: a pool frame behind the conversations' (HY4_PE_POOL)"
        ref = torch.load(f"{ROWS_REF}/{name}_rows_L{n_layers}.pt", weights_only=False)
        want = ref["rows"][: N - 1].float()
        prefill(model, ids[: N + 1], N + 1)
        layers = [n_layers - 2, n_layers - 1, n_layers]
        host = model.bridge.read_host()
        stack = {k: host.latent(0, k, N - 1).clone() for k in layers}
        del host
        model.copy_out([(k, spare[k]) for k in range(len(spare))])  # (the frames hold rows before a pass reads them)
        model.set_tables([spare if r in rows else None for r in range(ROWS)])
        feed(model, rows, ids, 0, N - 1)
        model.copy_in([(spare[k], k) for k in range(len(spare))])
        host = model.bridge.read_host()
        dec = {k: host.latent(0, k, N - 1).clone() for k in layers}
        del host
        qs = lambda v: [round(float(torch.quantile(v, q)), 4) for q in (0.01, 0.1, 0.5)]
        text = []
        for k in layers:
            pk = row_pcc(stack[k][:, :512], dec[k][:, :512])
            text.append(f"slot {k}: {qs(pk)}, below 0.9 at {int((pk < 0.9).sum())}")
        ps, pd = row_pcc(stack[n_layers][:, :512], want[:, :512]), row_pcc(dec[n_layers][:, :512], want[:, :512])
        low_s, low_d = ps < 0.9, pd < 0.9
        logger.info(
            f"HY4_PE {label} ROWS2 {name}, {N - 1} positions, latent part, pcc by position (quantiles 1 % / 10 % / 50 %): the "
            f"stack's rows against the decode model's rows of the same positions: {'; '.join(text)}. The MTP slot "
            f"against the host's (fp32, HF's hidden): the stack's level {qs(ps)}, below 0.9 at {int(low_s.sum())}; the decode "
            f"model's fill {qs(pd)}, below 0.9 at {int(low_d.sum())}; both below 0.9 at {int((low_s & low_d).sum())}; "
            f"correlation of the two (1 - pcc) over the positions {pcc(1 - ps, 1 - pd):.3f}"
        )

    if "drafts" in STAGES:
        times = prefill(model, ids[:N], N)  # (as the serving loop: the prompt alone)
        model.copy_out([(k, FA[k]) for k in range(fr.frames_for(N))])
        model.set_tables([FA if r in rows else None for r in range(ROWS)])
        arms = (
            [("own", N - 1, None)]
            + [(f"w{w}", max(0, N - 1 - w), None) for w in WINDOWS]
            + ([("level", None, None)] if ENTRIES else [])
        )
        if ARMS:
            arms = []
            for spec in ARMS:
                base, _, win = spec.partition("@")
                assert base == "own" or ENTRIES, f"arm {spec}: the level"
                start = N - 1 if base == "own" else None if base == "level" else max(0, N - 1 - int(base[1:]))
                arms.append((spec, start, int(win) if win else None))
        runs = {}
        for arm, start, window in arms:
            tokens, anchors, passes, call_s, hist = generate(
                model, rows, ids, N, GEN, start, hub if arm == "level" else None, window
            )
            three = sum(v for (d, _), v in hist.items() if d == 3)
            # (the arm's last pass on the device alone: its trace 20 times back to back, 3 times)
            device_ms = [round(model.dm.time_pass(20), 3) for _ in range(3)] if TIMEPASS else None
            ahead = ids[N : N + GEN]
            recorded = sum(a == b for a, b in zip(tokens, ahead))
            runs[arm] = (tokens, anchors, passes)
            if KEEP:
                kept = torch.load(f"{KEEP}_{name}.pt", weights_only=False) if os.path.exists(f"{KEEP}_{name}.pt") else {}
                kept[arm] = dict(tokens=tokens, passes=passes, hist=dict(hist), prompt=N, gen=GEN, device_ms=device_ms,
                                 anchors={q: d for q, (d, _) in anchors.items()}, prefill_s=times)  # fmt: skip
                torch.save(kept, f"{KEEP}_{name}.pt")
            by = {}
            for q, (d, _) in sorted(anchors.items()):
                by[len(d)] = by.get(len(d), 0) + 1
            status = model.status()
            logger.info(
                f"HY4_PE {label} DRAFTS {name} ({N} prompt tokens through the stack in {len(times)} passes of "
                f"{sum(times) / len(times):.2f} s) arm {arm} (the layer's entries from position "
                f"{0 if start is None else start}"
                + (f", at most the newest {window} (emulated)" if window else f", at most the newest {model.dm.draft_window}")
                + f"): {GEN} tokens in {passes} passes: {GEN / passes:.3f} tokens a pass; "
                f"{1e3 * call_s:.2f} ms a call"
                + (f", its last pass on the device {device_ms} ms" if device_ms else "")
                + (f"; {recorded} of the first {len(ahead)} tokens are the recording's" if has_rows else "")
                + f"; anchors by drafts handed on {by}; blocks by drafts:accepted "
                f"{ {f'{d}:{a}': v for (d, a), v in sorted(hist.items())} }; of the {three} blocks with 3 drafts: none accepted "
                f"{sum(v for (d, a), v in hist.items() if d == 3 and a == 0) / max(three, 1):.3f}, all "
                f"{sum(v for (d, a), v in hist.items() if d == 3 and a == 3) / max(three, 1):.3f}; draft 1 right in "
                f"{sum(v for (d, a), v in hist.items() if d and a) / max(sum(v for (d, a), v in hist.items() if d), 1):.3f} of the "
                f"blocks that had one; accepted at depth 1 / 2 / 3 of the blocks with 3 drafts "
                f"{[round(sum(v for (d, a), v in hist.items() if d == 3 and a >= k) / max(three, 1), 3) for k in (1, 2, 3)]}"
                + (f"; walk {model.dm.walk_stats()}" if model.walk else "")
                + f"; status {status or 'at rest'}"
                + (
                    f"; the hub's top id = the device's deepest draft at "
                    f"{sum(h[0] == d[-1] for d, h in anchors.values() if h is not None)} of "
                    f"{sum(h is not None for _, h in anchors.values())} anchors"
                    if arm == "level" and hub is not None
                    else ""
                )
            )
            assert not status, status
            first_arm = arms[0][0]
            assert tokens == runs[first_arm][0], f"arm {arm}: the committed tokens differ from arm {first_arm}'s"
        if FED and ENTRIES and has_rows and "level" in runs:  # (a prompt fed by decode passes: the short recordings only)
            tokens, anchors, _ = runs["level"]
            line = ids[:N] + tokens
            if os.environ.get("HY4_PE_FED_INIT", "0") == "1":
                # (the fed conversation's frames hold the stack's rows of the prompt before the decode passes write
                # theirs over them: nothing in them is what the pool's allocation left)
                model.copy_out([(k, FB[k]) for k in range(fr.frames_for(N))])
            model.set_tables([FB if r in rows else None for r in range(ROWS)])
            t0 = time.perf_counter()
            fed_prompt, _ = feed(model, rows, line, 0, N - 1)
            own, fed = feed(model, rows, line, N - 1, len(line) - 1, hub)
            same_tokens = sum(own[q] == line[q + 1] for q in own if own[q] is not None)
            prompt_same = sum(fed_prompt[q] == line[q + 1] for q in fed_prompt)
            first_bad = [(q, own[q], line[q + 1]) for q in sorted(own) if own[q] != line[q + 1]][:6]
            common = [q for q in sorted(anchors) if q in fed and anchors[q][0]]
            eq = [
                (
                    sum(anchors[q][0][:d] == fed[q][0][:d] for q in common if len(anchors[q][0]) >= d),
                    sum(len(anchors[q][0]) >= d for q in common),
                )
                for d in (1, 2, 3)
            ]
            first = {}
            for q in common:
                a, b = anchors[q][0], fed[q][0][: len(anchors[q][0])]
                d = next((i for i in range(len(a)) if a[i] != b[i]), None)
                if d is not None:
                    first[d + 1] = first.get(d + 1, 0) + 1
            deep = [
                (q, anchors[q][1], fed[q][1]) for q in common if anchors[q][1] is not None and fed[q][1] is not None
            ]
            differ = [(q, round(a[1], 2), round(b[1], 2)) for q, a, b in deep if a[0] != b[0]]
            margins = sorted(a[1] for _, a, _ in deep)
            status = model.status()
            logger.info(
                f"HY4_PE {label} DRAFTS {name} arm fed (the prompt's {N - 1} positions by decode passes of {len(rows)} forced rows, "
                f"then arm level's {len(tokens)} tokens forced; {time.perf_counter() - t0:.0f} s): the model's own token = "
                f"arm level's on {same_tokens} of {len(own)} generated positions (first that differ: position, fed's, level's "
                f"{first_bad}; in the prompt the fed model's own token is the prompt's next at {prompt_same} of "
                f"{len(fed_prompt)} positions); the drafts at arm level's {len(common)} "
                f"anchors against arm level's: equal at depth 1 / 1-2 / 1-3 on {eq} (equal, anchors with that many); the "
                f"first draft that differs is draft {dict(sorted(first.items()))}; the deepest draft where both arms' hub "
                f"was read ({len(deep)} anchors): differs at {len(differ)}: (position, level's top-1 margin, fed's) "
                f"{differ[:24]}; level's margins there over all {len(margins)}: median "
                f"{margins[len(margins) // 2] if margins else None}; status {status or 'at rest'}"
            )
            assert not status, status


def layouts(model, label, FA, name, ids, N):
    """The serving form's lone conversation by the layout of its passes (fused/mtp/tests/test_draft_layouts.py on the
    workbench + pool model): the prompt through the stack, HY4_PE_GEN tokens in one-row passes (the reference: every
    position's drafts), then the same text again from the prompt's last position as blocks whose drafts are all right
    (4 rows a pass, the positions the chips' own) or right on the first m, alone on its rows, and with a prefill pass
    of another prompt in the workbench before every k-th decode pass (the stack's programs over the step's L1, the
    restore, the tables written again). Every row's drafts must be the reference's."""
    from models.experimental.hy4_preview.fused.mtp.tests import test_draft_layouts as DL

    dm, t0 = model.dm, time.perf_counter()
    times = prefill(model, ids[:N], N)
    model.copy_out([(k, FA[k]) for k in range(fr.frames_for(N))])
    bind = lambda rows: model.set_tables([FA if r in rows else None for r in range(ROWS)])
    bind((0,))
    text, ref, token = list(ids[:N]), {}, int(ids[N - 1])
    for q in range(N - 1, N - 1 + GEN):
        ref[q] = DL.a_pass(model, [DL.Block((0,), token, q, (), model.max_block - 1, N - 1)], dm)[0]
        token = ref[q][0]
        text.append(token)
    status = model.status()
    logger.info(
        f"HY4_PE {label} LAYOUTS {name}: {N} prompt tokens through the stack ({len(times)} passes), the reference: {GEN} "
        f"one-row passes ({time.perf_counter() - t0:.0f} s with the prompt); status {status or 'at rest'}"
    )
    assert not status, status
    junk = [int(t) for t in torch.randint(0, dm.vocab, (CHUNK,), generator=torch.Generator().manual_seed(9))]
    cases = [
        ("1x4", (0, 1, 2, 3), False, 0),
        ("1x4, a prefill pass before every 3rd pass", (0, 1, 2, 3), False, 3),
        ("1x4, a prefill pass before every pass", (0, 1, 2, 3), False, 1),
        ("1x4 on rows 4..7", (4, 5, 6, 7), False, 0),
        ("1x3", (0, 1, 2), False, 0),
        ("1x2", (0, 1), False, 0),
        ("1x4 mixed", (0, 1, 2, 3), True, 0),
        ("1x4 mixed, a prefill pass before every 2nd pass", (0, 1, 2, 3), True, 2),
    ]
    pick = os.environ.get("HY4_PE_LAY", "")  # (indices of the cases to run; default: all)
    if pick:
        cases = [cases[int(i)] for i in pick.split(",")]
    bad = {}
    for case, rows, mixed, every in cases:
        bind(rows)
        done = [0]

        def between(passes, every=every):
            if every and passes and passes % every == 0:
                model.prefill_bench(junk, 0, CHUNK)
                done[0] += 1
                return True
            return False

        got, passes = DL.replay(model, text, [rows], mixed, 0, first=N - 1, start=N - 1, dm=dm, between=between)
        tokens, by_depth, unequal, differ = DL.against(got, ref, text, N)
        status = model.status()
        logger.info(
            f"HY4_PE {label} LAYOUTS {name} {case} (rows {rows}): {passes} passes, {done[0]} prefill passes between them; the "
            f"model's own tokens = the reference's at {tokens[0]} of {tokens[1]} rows; drafts equal to the reference's by "
            f"depth 1 / 2 / 3 (equal, compared): {by_depth}; cells not all equal (depth, the row's place in its block, whose "
            f"pages, where): {unequal or 'none'}; first rows that differ (group, position, place, depth, pages, here, the "
            f"reference): {differ or 'none'}; status {status or 'at rest'}"
        )
        assert not status, status
        if unequal or tokens[0] != tokens[1]:
            bad[case] = (by_depth, tokens)
    assert (
        os.environ.get("HY4_PE_ASSERT", "1") != "1" or not bad
    ), f"layouts whose drafts are not the reference's: {bad}"


def cross(model, label, name, ids):
    """Decode across a frame boundary into a pool frame that was NEVER written (the pool's tensors are allocated
    uninitialised: kv_store/device.py allocate) against the same conversation into a frame that holds rows: a prompt
    of 8,192 - 24 tokens through the stack into pool frame A, HY4_PE_GEN tokens in one-row passes with the row's
    table [A, B]; the tokens (and the drafts) must not depend on what B held."""
    from models.experimental.hy4_preview.fused.mtp.tests import test_draft_layouts as DL

    dm, N = model.dm, FRAME - 24
    assert len(ids) >= N and model.pool_frames >= 8 and model.bench_frames >= 2
    prefill(model, ids[:N], N)
    runs = {}
    # (A, B, what B holds): B = 1, 5, 6 were not written by this process; 7 gets the workbench's frame 0 (the prompt's)
    for case, a, b, init in (("holding rows", 3, 7, True), ("never written: frame 1", 0, 1, False),
                             ("never written: frame 5", 2, 5, False), ("never written: frame 6", 4, 6, False)):  # fmt: skip
        model.copy_out([(0, a)] + ([(0, b)] if init else []))
        model.set_tables([[a, b] if r == 0 else None for r in range(ROWS)])
        token, out = int(ids[N - 1]), []
        for q in range(N - 1, N - 1 + GEN):
            got = DL.a_pass(model, [DL.Block((0,), token, q, (), model.max_block - 1, N - 1)], dm)[0]
            out.append(got)
            token = got[0]
        runs[case] = out
        status = model.status()
        ref = runs["holding rows"]
        same = [x[0] == y[0] for x, y in zip(out, ref)]
        first = next((i for i, v in enumerate(same) if not v), None)
        logger.info(
            f"HY4_PE {label} CROSS {name} [{case}; frames {a}, {b}]: {GEN} tokens from position {N - 1} (the boundary at "
            f"8,192 is its {FRAME - (N - 1)}th pass): tokens = the first case's at {sum(same)} of {GEN}"
            + (
                ""
                if first is None
                else f", the first that differs at position {N - 1 + first} (here {out[first][0]}, there {ref[first][0]})"
            )
            + f"; the fill's draft equal at {sum(x[1][:1] == y[1][:1] for x, y in zip(out, ref))}; status {status or 'at rest'}"
        )
    bad = [c for c, out in runs.items() if [x[0] for x in out] != [x[0] for x in runs["holding rows"]]]
    assert (
        os.environ.get("HY4_PE_ASSERT", "1") != "1" or not bad
    ), f"the tokens depend on what the next frame held: {bad}"


def turns(model, label, name, ids, n1, n2):
    """A second turn through the workbench and the pool (the docstring's stage turns)."""
    grid, dm = model.prefill_grid, model.dm
    restart = n1 // grid * grid
    assert 0 < restart < n1 - 1 and n1 + GEN + 8 < n2 <= len(ids) and n2 + 8 <= model.max_positions, (n1, n2, restart)
    frames = fr.frames_for(n2 + 8)
    assert 2 * frames <= model.pool_frames, (frames, model.pool_frames)
    FA, FB = list(range(frames)), list(range(frames, 2 * frames))
    slots = list(range(model.layers + int(model.prompt_entries)))
    chunks = -(-n2 // CHUNK)
    junk = [int(t) for t in torch.randint(0, dm.vocab, (chunks * CHUNK,), generator=torch.Generator().manual_seed(11))]

    def wipe():  # (another conversation's prompt in the workbench: nothing of this one is left in it)
        for c in range(chunks):
            model.prefill_bench(junk, c * CHUNK, (c + 1) * CHUNK)

    def rows():
        host = model.bridge.read_host()
        out = {k: host.latent(0, k, n2).clone() for k in slots}
        del host
        return out

    prefill(model, ids[:n2], n2)  # the reference: the whole prompt alone, on the period
    ref = rows()
    wipe()
    prefill(model, ids[:n1], n1)  # turn 1
    model.copy_out([(k, FA[k]) for k in range(fr.frames_for(n1))])
    rows4 = list(range(model.max_block))
    model.set_tables([FA if r in rows4 else None for r in range(ROWS)])
    tokens, _, passes, _, _ = generate(model, rows4, ids, n1, GEN, None if model.prompt_entries else n1 - 1)
    wipe()
    model.copy_in([(FA[k], k) for k in range(fr.frames_for(restart))])  # turn 2: the shared prefix's frames
    times = []
    for start in range(restart, n2, CHUNK):
        t0 = time.perf_counter()
        model.prefill_bench(ids[:n2], start, min(start + CHUNK, n2))
        times.append(time.perf_counter() - t0)
    model.copy_out([(k, FA[k]) for k in range(restart // FRAME, fr.frames_for(n2))])
    model.copy_pool([(FA[k], FB[k]) for k in range(fr.frames_for(n2))])  # a fork
    wipe()
    model.copy_in([(FB[k], k) for k in range(fr.frames_for(n2))])
    got = rows()
    text, bad = [], []
    for k in slots:
        same = (got[k] == ref[k]).all(dim=-1)
        p = row_pcc(got[k][:, :512], ref[k][:, :512])
        zero = int((got[k].abs().sum(-1) == 0).sum())
        first = [int(i) for i in (~same).nonzero().flatten()[:6]]
        if not bool(same.all()):
            bad.append(k)
        if k >= model.layers - 1 or not bool(same.all()):
            text.append(
                f"slot {k}{' (the level)' if k == model.layers else ''}: rows equal in every bit {int(same.sum())} of {n2}"
                + (f" (first that differ {first})" if first else "")
                + f", latent pcc min {float(p.min()):.6f}, all-zero rows {zero}"
            )
    status = model.status()
    logger.info(
        f"HY4_PE {label} TURNS {name}: turn 1 {n1} prompt tokens + {GEN} decoded ({passes} passes), turn 2 {n2} tokens: "
        f"restart {restart} (grid {grid}), {fr.frames_for(restart)} frames copied in, passes from {restart} "
        f"{[round(t, 3) for t in times]} s, frames {restart // FRAME}..{fr.frames_for(n2) - 1} copied out, the pool's copy "
        f"of {fr.frames_for(n2)} frames (a fork), read back through the workbench: the {len(slots)} layer slots' rows of "
        f"positions [0, {n2}) against the same prompt prefilled alone on the period: slots with a row that differs "
        f"{bad or 'none'}; {'; '.join(text)}; status {status or 'at rest'}"
    )
    assert not status, status
    assert os.environ.get("HY4_PE_ASSERT", "1") != "1" or not bad, bad


def multi(model, label, group, work):  # noqa: C901
    """len(group) conversations decoding at once, each alone on its rows (2: blocks of 4 + 4; 4: blocks of 2): the
    prompts through the stack into frames of their own, then passes of all the blocks until every conversation has
    HY4_PE_GEN tokens, arm own (the layer's entries from each prompt's end) and arm level (from 0)."""
    K, gen = len(group), 6 if is_mock() else GEN
    width = min(model.max_block, ROWS // K)
    convs, frame = [], 0
    for c, i in enumerate(group):
        name, ids, N, _ = work[i]
        need = fr.frames_for(N + (width + 1) * GEN + 16)  # (a conversation runs on until the slowest has GEN tokens)
        frames = list(range(frame, frame + need))
        frame += need
        assert frame <= model.pool_frames, f"multi {group}: {frame} pool frames (HY4_PE_POOL {model.pool_frames})"
        prefill(model, ids[:N], N)
        model.copy_out([(k, frames[k]) for k in range(fr.frames_for(N))])
        convs.append((name, ids, N, frames, tuple(range(c * width, (c + 1) * width))))
    table = [None] * ROWS
    for _, _, _, frames, rows in convs:
        for r in rows:
            table[r] = frames
    model.set_tables(table)
    arms, keep, texts = [("own", False)] + ([("level", True)] if ENTRIES else []), model.prompt_entries, {}
    for arm, level in arms:
        model.prompt_entries = keep and level
        state = [[int(ids[N - 1]), N - 1, (), [], {}] for _, ids, N, _, _ in convs]  # token, position, drafts, out, hist
        passes, spent = 0, 0.0
        try:
            while min(len(st[3]) for st in state) < gen:
                blocks = []
                for (_, _, N, _, rows), (token, pos, drafts, _, _) in zip(convs, state):
                    w = min(1 + len(drafts), width)
                    blocks.append(Block(rows[:w], token, pos, tuple(drafts[: w - 1]), width - 1, 0 if level else N - 1))
                t0 = time.perf_counter()
                got = model.decode_blocks(blocks)
                spent += time.perf_counter() - t0
                passes += 1
                for st, b, (a, tokens, nxt) in zip(state, blocks, got):
                    st[4][(len(b.drafts), a)] = st[4].get((len(b.drafts), a), 0) + 1
                    st[3] += [int(t) for t in tokens]
                    st[0], st[1], st[2] = int(tokens[-1]), b.position + a + 1, tuple(nxt)
        finally:
            model.prompt_entries = keep
        device_ms = [round(model.dm.time_pass(20), 3) for _ in range(3)] if TIMEPASS and not is_mock() else None
        status = {} if is_mock() else model.status()
        texts[arm] = [st[3] for st in state]
        total = {}
        for (name, _, N, _, rows), st in zip(convs, state):
            hist, full = st[4], sum(v for (d, _), v in st[4].items() if d == width - 1)
            for key, v in hist.items():
                total[key] = total.get(key, 0) + v
            logger.info(
                f"HY4_PE {label} MULTI {K} x {width} arm {arm}: {name} ({N} prompt tokens, rows {rows}): {len(st[3])} tokens "
                f"in {passes} passes: {len(st[3]) / passes:.3f} tokens a pass; blocks by drafts:accepted "
                f"{ {f'{d}:{a}': v for (d, a), v in sorted(hist.items())} }; accepted by depth of the {full} blocks with "
                f"{width - 1} drafts {[round(sum(v for (d, a), v in hist.items() if d == width - 1 and a >= k) / max(full, 1), 3) for k in range(1, width)]}"
            )
        full = sum(v for (d, _), v in total.items() if d == width - 1)
        logger.info(
            f"HY4_PE {label} MULTI {K} x {width} arm {arm} TOGETHER: {sum(len(st[3]) for st in state)} tokens in {passes} "
            f"passes of {K} blocks: {sum(len(st[3]) for st in state) / (K * passes):.3f} tokens a pass and conversation; "
            f"accepted by depth of the {full} blocks with {width - 1} drafts "
            f"{[round(sum(v for (d, a), v in total.items() if d == width - 1 and a >= k) / max(full, 1), 3) for k in range(1, width)]}; "
            f"{1e3 * spent / passes:.2f} ms a call"
            + (f", its last pass on the device {device_ms} ms" if device_ms else "")
            + (f"; walk {model.dm.walk_stats()}" if model.walk else "")
            + f"; status {status or 'at rest'}"
        )
        assert not status, status
        if KEEP:
            torch.save(
                dict(group=group, names=[c[0] for c in convs], tokens=texts[arm], passes=passes, device_ms=device_ms,
                     hist=[dict(st[4]) for st in state]),
                f"{KEEP}_multi{K}_{arm}.pt",
            )  # fmt: skip
    if "level" in texts:  # (the committed text is the verify pass's: the same whatever the layer read)
        same = [(min(len(a), len(b)), a[: min(len(a), len(b))] == b[: min(len(a), len(b))]) for a, b in zip(texts["own"], texts["level"])]
        logger.info(f"HY4_PE {label} MULTI {K} x {width}: the arms' committed tokens on their common length (tokens, equal): {same}")
        assert os.environ.get("HY4_PE_ASSERT", "1") != "1" or all(ok for _, ok in same), same


@galaxy
@pytest.mark.timeout(0)
def test_prompt_entries(mesh_device):
    mesh, n_layers = mesh_device, LAYERS
    label = (
        f"[{n_layers} layers, experts {SPLIT}, workbench {MAX_SEQ} positions, pool {POOL} frames"
        + (f", layers {SHARED[0]}..{SHARED[-1]} ({len(SHARED)}) on one copy of the experts" if SHARED else "")
        + f", drafts: the fill and 2 steps, the stack's MTP level {'ON' if ENTRIES else 'off'}"
        + "".join(f", {k[4:]}={os.environ[k]}" for k in ("HY4_DM_PACK", "HY4_DM_WALK", "HY4_TAIL_HEADS") if os.environ.get(k))
        + (", tables sharded" if SHARD_TABLES else "")
        + (f", MTP window {os.environ['HY4_MTP_WINDOW']}" if os.environ.get("HY4_MTP_WINDOW") else "")
        + (f", ring + {RING} B" if RING else ", the default ring")
        + (", per-role buffers]" if os.environ.get("HY4_MLP_ROLE_BUFFERS") == "1" else "]")
    )
    work = []  # (name, ids, prompt tokens, the host has its rows)
    for rec in NAMES:
        seq = torch.load(f"{REC}/{rec}/seq0_greedy.pt", weights_only=False)
        work.append((rec, [int(t) for t in seq["input_ids"]], int(seq["prompt_len"]), True))
    for path in PROMPTS:
        seq = torch.load(path, weights_only=False)
        work.append((os.path.basename(path), [int(t) for t in seq["input_ids"]], int(seq["input_ids"].numel()), False))
    assert work, "HY4_PE_REC or HY4_PE_PROMPT"
    assert ENTRIES or not WINDOWS, "a window of prompt entries needs the level"
    assert not GENS or len(GENS) == len(work), (GENS, len(work))
    gen0 = GEN
    globals()["GEN"] = max(GENS + [GEN])  # (the frames and the workbench are sized for the longest answer)
    longest = max(n for _, _, n, _ in work) if STAGES not in (["cross"], ["turns"]) else FRAME
    assert longest + GEN + 8 <= MAX_SEQ, (longest, GEN, MAX_SEQ)
    assert POOL == "auto" or fr.frames_for(longest + GEN + 8) * (2 if FED and ENTRIES and "drafts" in STAGES else 1) <= POOL, (
        longest,
        POOL,
    )
    t0 = time.perf_counter()
    model = PrefillDecodeModel(
        mesh,
        layers=n_layers,
        max_positions=MAX_SEQ,
        mlp_split=SPLIT,
        stores=mock_bench(mesh, n_layers, int(ENTRIES)) if is_mock() else None,
        shared_layers=() if is_mock() else SHARED,
        pool_frames=POOL,
        draft_steps=2,
        prompt_entries=ENTRIES,
        shard_tables=SHARD_TABLES,
        prefill_grid=GRID,
    )
    logger.info(
        f"HY4_PE {label}: built in {time.perf_counter() - t0:.0f} s; DRAM a chip {pb.dram(mesh)}; the stack's capture had "
        f"{model.capture_free_mb} MB free before it and took at least {model.capture_peak_mb} MB; pool "
        f"{model.pool_frames} frames, prefill grid {model.prefill_grid}"
    )
    try:
        frames = fr.frames_for(longest + GEN + 8)
        FA, FB = list(range(frames)), list(range(frames, 2 * frames))
        rows = list(range(model.max_block))
        name, ids, N, _ = work[0]
        if is_mock():  # (the programs of every kind of pass compile; nothing runs)
            model.set_tables([FA if r in rows else None for r in range(ROWS)])
            generate(model, rows, ids, N, 6, None)
            generate(model, rows, ids, N, 6, N - 1)
            feed(model, rows, ids, 0, 8)
            for group in MULTI:
                multi(model, label, group, work)
            if "layouts" in STAGES:
                layouts(model, label, FA, name, ids, N)
            logger.info(f"HY4_PE {label}: the mock compiled the pool, the copies and the passes (free and forced)")
            return
        hub = Hub(model) if MARGINS else None
        for i, (name, ids, N, has_rows) in enumerate(work):
            globals()["GEN"] = GENS[i] if GENS else gen0
            one_prompt(model, label, rows, FA, FB, hub, name, ids, N, has_rows)
        globals()["GEN"] = gen0
        name, ids, N, _ = work[-1]

        if "layouts" in STAGES:
            layouts(model, label, FA, name, ids, N)

        if "cross" in STAGES:
            cross(model, label, name, ids)

        if "multi" in STAGES:
            for group in MULTI:
                multi(model, label, group, work)

        if "turns" in STAGES:
            turns(model, label, name, ids, *TURNS)

        if "time" in STAGES:
            reps = [
                int(t)
                for t in torch.randint(0, model.dm.vocab, (2 * CHUNK,), generator=torch.Generator().manual_seed(5))
            ]
            times = []
            for i in range(TIME):
                t0 = time.perf_counter()
                model.prefill_bench(reps, (i % 2) * CHUNK, (i % 2 + 1) * CHUNK)
                times.append(time.perf_counter() - t0)
            logger.info(
                f"HY4_PE {label} TIME: {TIME} full passes of the stack (4,096 tokens each, its restore behind it): "
                f"{[round(t, 3) for t in times]} s; min {min(times):.3f} median {sorted(times)[len(times) // 2]:.3f}; the stack's "
                f"part {model.prefill_s / max(model.passes, 1):.3f} s a pass over all {model.passes} passes of this run"
            )

        if "soak" in STAGES:
            n = min(N, MAX_SEQ - GEN - 8)
            times = prefill(model, ids[:N], N)
            model.copy_out([(k, FA[k]) for k in range(fr.frames_for(N))])
            model.set_tables([FA if r in rows else None for r in range(ROWS)])
            probe = Block(tuple(rows[:1]), int(ids[N - 1]), N - 1, (), model.max_block - 1, N - 1)
            first, bad, t0 = None, [], time.perf_counter()
            chunks = max(1, -(-N // CHUNK))
            for i in range(SOAK):
                c = i % chunks
                model.prefill_bench(ids[:N], c * CHUNK, min((c + 1) * CHUNK, N))
                got = model.decode_blocks([probe])
                if first is None:
                    first = got
                elif got != first:
                    bad.append((i, got))
            status = model.status()
            logger.info(
                f"HY4_PE {label} SOAK: {SOAK} prefill passes in a row (the prompt's {chunks} chunks in turn, {n} tokens), a "
                f"decode pass of the conversation's first block behind each: {(time.perf_counter() - t0) / SOAK:.3f} s a pair; "
                f"the block's result {first}; passes that gave another: {bad[:8]} ({len(bad)}); status {status or 'at rest'}"
            )
            assert not status, status
            assert not bad, bad[:8]
    finally:
        model.close()


@galaxy
@pytest.mark.timeout(0)
def test_stack_level_build(mesh_device, monkeypatch):
    """HY4_PE_STACK=1: the prefill stack ALONE with its MTP level (no decode side), as far as this mesh takes it:
    the runtime's build (the weights: from the caches, converted from the checkpoint where missing and cached), the
    caches' slots, the eager warm-up pass, the trace capture. On the mock nothing executes: what it shows is that the
    level's weights convert and cache, that every program of the eager pass and of the capture compiles and fits,
    and the Python of the level's path; which stage it reached is logged, a failure is logged and raised."""
    if os.environ.get("HY4_PE_STACK", "0") != "1":
        pytest.skip("HY4_PE_STACK=1")
    import ttnn

    mesh, stage, t0 = mesh_device, "build_runtime + caches + eager warm-up", time.perf_counter()
    bridge = pb.PrefillBridge(
        mesh,
        num_layers=LAYERS,
        num_users=1,
        max_seq_len=MAX_SEQ,
        use_trace=True,
        layout="tp32",
        mtp_levels=int(ENTRIES),
    )
    if is_mock():  # (the eager pass's sub-device programs do not load on the mock: the build without its warm-up)
        from models.demos.deepseek_v3_d_p.tt.hy4.runtime import TtHy4Runtime

        monkeypatch.setattr(TtHy4Runtime, "compile", lambda self, kv_caches: None)
        stage = "build_runtime + caches (no warm-up: the mock)"
    try:
        bridge.build()
        rt = bridge.runtime
        logger.info(
            f"HY4_PE stack alone [{LAYERS} layers, level {'ON' if ENTRIES else 'off'}]: built and warmed up in "
            f"{time.perf_counter() - t0:.0f} s ({ {k: round(v, 1) for k, v in bridge.seconds.items() if isinstance(v, float)} }); "
            f"caches (KVPE, index) slots {int(bridge.kv_caches.kvpe.storage.shape[0])}, {int(bridge.kv_caches.index.shape[0])}; "
            f"the level's block built kv-only: {getattr(rt, '_mtp_block_kv_only', None)}; LM head: "
            f"{getattr(rt.model, 'lm_head', None) is not None}; DRAM a chip {pb.dram(mesh)}"
        )
        if is_mock():
            return
        stage = "trace capture"
        t1 = time.perf_counter()
        rt.capture_trace(bridge.kv_caches)
        ttnn.synchronize_device(mesh)
        logger.info(
            f"HY4_PE stack alone: the capture in {time.perf_counter() - t1:.0f} s; DRAM a chip {pb.dram(mesh)}; variants "
            f"{sorted(getattr(getattr(rt.model, '_trace_controller', None), 'variants', None) or [])}"
        )
        stage = "a traced pass"
        from models.experimental.hy4_preview.fused.kv_store.engine import StackPrefill

        pf = StackPrefill(rt, bridge.kv_caches, mesh, pb.MESH, trace=True)
        ids = [int(t) for t in torch.randint(0, 1000, (CHUNK + 600,), generator=torch.Generator().manual_seed(3))]
        got = [pf(0, 0, CHUNK, ids), pf(0, CHUNK, CHUNK + 600, ids)]
        logger.info(f"HY4_PE stack alone: two traced passes (4,096 and 600 tokens): {got}")
        stage = "the caches read back"
        host = bridge.read_host()
        n = CHUNK + 600
        for layer in range(LAYERS - 1, LAYERS + int(ENTRIES)):
            r = host.latent(0, layer, n + 64)
            k = host.index_key(0, layer, n + 64) if host.is_full(layer) else None
            logger.info(
                f"HY4_PE stack alone: layer slot {layer}{' (the level)' if layer == LAYERS else ''}: rows' RMS over the "
                f"{n} positions written {float(r[:n].pow(2).mean().sqrt()):.4f}, rows that are all zero {int((r[:n].abs().sum(-1) == 0).sum())}; "
                f"the 64 positions behind them: RMS {float(r[n:].pow(2).mean().sqrt()):.4f}"
                + (
                    ""
                    if k is None
                    else f"; its index keys' RMS {float(k[:n].pow(2).mean().sqrt()):.4f}, all-zero rows {int((k[:n].abs().sum(-1) == 0).sum())}"
                )
            )
    except BaseException as e:
        logger.info(f"HY4_PE stack alone: FAILED at stage '{stage}': {repr(e)[:800]}")
        raise
    finally:
        try:
            bridge.close()
        except Exception as e:
            logger.info(f"HY4_PE stack alone: release: {repr(e)[:200]}")
