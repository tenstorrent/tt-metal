# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""WP1's board proofs of the DFly2 backbone form (DecodeModel(dfly=True); hy4_specs/dfly2_device_spec.md section 6,
row WP1, proofs (b) to (e), and the latent eps at both norm sites). Preview weights (the mechanical configuration).

    board (the lead's job; NOT run without HY4_DFLY2_BOARD=1):
        HY4_DFLY2_BOARD=1 [HY4_DFB_LAYERS=78] pytest <this file>
    mock (every model is built and every program of the passes compiled; nothing is compared):
        HY4_MOCK=1 pytest <this file>

  test_plain_bit_equal[walk off | walk on]   (b) eps 1e-6, delta 0, no drafts: the ids and the logits of every pass
        of DecodeModel(dfly=True) are bit-equal to today's DecodeModel(tables=True) (mtp=False), 8 rows free-running
        greedy from position 0; with the walk on, both models walk (embed_hub.cpp HY4_IN_WALK == 2 against == 1)
  test_block_of_forced_rows                   (c) a block of 7 prompt-forced rows (Block.forced) at P .. P + 6 behind
        a history of P positions fed one a pass: each row's logits bit-equal to the same position fed alone, on the
        same row, in a pass of its own; the block's result is the prompt's tokens (spec 3.6.4)
  test_walk_drafts[oracle | wrong | mixed]    (d) the walk with host-fed drafts through DRAFT rows (the driver's
        ``drafter`` hook writes the DRAFT page before every pass): the committed tokens are plain greedy's; walk
        mismatches and fallbacks 0; on every pass the fed page equals the DRAFT page on DRAFT rows, the SOURCES page
        the host's mirror on live rows, and on device passes every block's source row is first + accepted of the
        pass before; device passes ran
  test_rope_delta                             (e) set_rope_deltas non-zero: right behind IN, every chip's RoPE row
        tiles and cos / sin are the table's at index + delta (clamped), its positions and the scan's contexts the
        token index's, as StepInputs.expected gives them; the rows with a moving delta differ from delta 0
  test_latent_eps_sites                       latent eps 1e-5 at both norm sites, read back from the descriptors of
        every layer's P1: the append's compute kernel carries 1e-5's float bits, the query group's projection kernels
        HY4P_NORM_EPS = 1e-05f; at 1e-6 neither (the preview's binaries). Both values given explicitly; the one that
        is not the checkpoint's is a foreign eps (warned, marked in the stamp); the model at the checkpoint's eps has
        the define exactly when that eps is not 1e-6 (the preview: none; tencent/Hy4: 1e-05f). The index-key
        LayerNorm's eps (the key compute kernel's last compile-time word, full layers only) is the checkpoint's
        index_key_eps in both models, whatever the latent eps. (Board and mock alike: the descriptors.)
    (b) to (e) run at the checkpoint's eps (DecodeModel's default: the preview 1e-6, tencent/Hy4 1e-5).

    HY4_DFB_LAYERS (6) HY4_DFB_SPLIT (tp8g4) HY4_DFB_PASSES (8: passes of (b)) HY4_DFB_P (40: (c)'s history)
    HY4_DFB_TOKENS (40: tokens a run of (d))
Lines start with HY4_DFW.
"""

import gc
import os

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.checkpoint import checkpoint
from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock, worker_l1_size
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_DFB_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DFB_SPLIT", "tp8g4")
PASSES = int(os.environ.get("HY4_DFB_PASSES", "8"))
HISTORY = int(os.environ.get("HY4_DFB_P", "40"))
TOKENS = int(os.environ.get("HY4_DFB_TOKENS", "40"))
BOARD = os.environ.get("HY4_DFLY2_BOARD") == "1"
TRACE_REGION = 64 << 20
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=worker_l1_size()), MESH)],
    indirect=True,
    ids=["8x4"],
)
board_or_mock = pytest.mark.skipif(not (is_mock() or BOARD), reason="mock (HY4_MOCK=1) or HY4_DFLY2_BOARD=1")


class DBlock:
    """A block in the terms of DecodeModel.decode_blocks / DflyWalkDriver (walk.py)."""

    def __init__(self, rows, token, position, drafts=(), want=0, start=0, last=-1, src=-1, forced=()):
        self.rows, self.token, self.position, self.drafts = tuple(rows), int(token), int(position), tuple(drafts)
        self.want, self.start, self.last, self.src = int(want), int(start), int(last), src
        self.forced = tuple(int(v) for v in forced)


def build(mesh_device, monkeypatch, walk=False, **kw):
    """A model of this file: frame tables (sharded), feed with the packs (HY4_DM_PACK=1: the DFly2 form's walk and
    the delta words need the step page), trace on, logits kept."""
    monkeypatch.setenv("HY4_DM_PACK", "1")
    return DecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=8192,
        trace=True,
        mlp_split=SPLIT,
        tables=True,
        shard_tables=True,
        keep_logits=True,
        walk=walk,
        **kw,
    )


def drop(holder: dict):
    """Close the model in holder["model"] and let it go (the caller must hold no other reference: a second model's
    L1 tensors are allocated only where the first one's were freed)."""
    holder.pop("model").close()  # (the mesh is the fixture's: close() releases the model's trace and registrations)
    gc.collect()


def prompt_tokens(n, seed):
    g = torch.Generator().manual_seed(seed)
    return [int(v) for v in torch.randint(100, 100_000, (n,), generator=g)]


# ---------------------------------------------------------------------------------------------------------------
# (b) the DFly2 form against today's model
# ---------------------------------------------------------------------------------------------------------------
def free_run(model, first, passes):
    """8 rows, each its own conversation from position 0, greedy: [(ids, logits)] a pass (logits None on the mock)."""
    model.set_tables([model.identity_frames(r) for r in range(ROWS)])
    for r in range(ROWS):
        model.bind_row(r, 0)
    tokens, out = list(first), []
    for p in range(passes):
        ids = model.step(tokens, [p] * ROWS)
        out.append((list(ids), None if is_mock() else model.read_logits().clone()))
        tokens = [int(v) if v is not None else 0 for v in ids]
    return out


@galaxy
@board_or_mock
@pytest.mark.timeout(0)
@pytest.mark.parametrize("walk", [False, True], ids=["walk-off", "walk-on"])
def test_plain_bit_equal(mesh_device, monkeypatch, walk):
    first = prompt_tokens(ROWS, 1)
    runs = {}
    for form in ("plain", "dfly2"):
        held = {"model": build(mesh_device, monkeypatch, walk=walk, **({"dfly": True} if form == "dfly2" else {}))}
        # (the checkpoint's eps: the preview's 1e-6, tencent/Hy4's 1e-5; both forms alike)
        assert held["model"].latent_eps == checkpoint().latent_eps and held["model"].stamp["form"] == form
        if form == "dfly2":
            assert held["model"].sin.deltas == [0] * ROWS
        runs[form] = free_run(held["model"], first, PASSES)
        drop(held)
    label = f"(b) [{LAYERS} layers, walk {'on' if walk else 'off'}, {PASSES} passes]"
    if is_mock():
        logger.info(f"HY4_DFW {label}: both forms built and compiled on the mock")
        return
    same_ids = [a[0] == b[0] for a, b in zip(runs["plain"], runs["dfly2"])]
    same_logits = [bool(torch.equal(a[1], b[1])) for a, b in zip(runs["plain"], runs["dfly2"])]
    logger.info(
        f"HY4_DFW {label}: ids equal by pass {same_ids}, logits bit-equal by pass {same_logits}; the DFly2 form's "
        f"ids {[i for i, _ in runs['dfly2']][:3]} .."
    )
    assert all(same_ids) and all(same_logits)


# ---------------------------------------------------------------------------------------------------------------
# (c) a block of 7 prompt-forced rows against one row a pass
# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_or_mock
@pytest.mark.timeout(0)
def test_block_of_forced_rows(mesh_device, monkeypatch):
    model = build(mesh_device, monkeypatch, dfly=True)
    P, width = HISTORY, 7
    prompt = prompt_tokens(P + width, 2)
    conv = model.identity_frames(0)
    model.set_tables([conv] * width + [model.identity_frames(7)])
    # the history: positions 0 .. P - 1 one a pass on row 0
    for p in range(P):
        model.bind_row(0, p)
        model.step([prompt[p]] + [None] * 7, [p] + [0] * 7)
    # the block: rows 0 .. 6 at P .. P + 6, the prompt's tokens (row 0 its token, rows 1 .. 6 Block.forced)
    block = DBlock(range(width), prompt[P], P, (), width - 1, forced=prompt[P + 1 : P + width])
    ((a, tokens, nxt),) = model.decode_blocks([block])
    block_logits = None if is_mock() else model.read_logits().clone()
    assert a == width - 1 and nxt == () and tokens[: width - 1] == tuple(prompt[P + 1 : P + width]), (a, tokens)
    # the same positions one a pass, each on the row the block ran it on
    alone = []
    for j in range(width):
        model.bind_row(j, P + j)
        tok = [None] * ROWS
        tok[j] = prompt[P + j]
        ids = model.step(tok, [P + j if r == j else 0 for r in range(ROWS)])
        alone.append((ids[j], None if is_mock() else model.read_logits()[j].clone()))
    label = f"(c) [{LAYERS} layers, history {P}, a block of {width} prompt-forced rows]"
    if is_mock():
        logger.info(f"HY4_DFW {label}: built and compiled on the mock")
        return
    same = [bool(torch.equal(block_logits[j], alone[j][1])) for j in range(width)]
    worst = [float((block_logits[j] - alone[j][1]).abs().max()) for j in range(width)]
    logger.info(
        f"HY4_DFW {label}: each row's logits bit-equal to the position fed alone {same} (max |diff| {worst}); the "
        f"block's last token {tokens[-1]} (the model's id of row 6 {alone[-1][0]})"
    )
    assert all(same) and tokens[-1] == alone[-1][0]


# ---------------------------------------------------------------------------------------------------------------
# (d) the walk with host-fed drafts through DRAFT rows
# ---------------------------------------------------------------------------------------------------------------
def greedy(model, first, n):
    """Plain greedy of one conversation on row 0 (one row a pass, host-written): [t_0 .. t_n] by position."""
    model.set_tables([model.identity_frames(0)] + [None] * 7)
    out = [int(first)]
    for p in range(n):
        model.bind_row(0, p)
        ids = model.step([out[-1]] + [None] * 7, [p] + [0] * 7)
        out.append(int(ids[0]))
    return out


DRAFTERS = {
    "oracle": lambda text, q: text[q],
    "wrong": lambda text, q: (text[q] + 1) % 100_000,
    "mixed": lambda text, q: text[q] if q % 3 else (text[q] + 1) % 100_000,
}


@galaxy
@board_or_mock
@pytest.mark.timeout(0)
@pytest.mark.parametrize("kind", list(DRAFTERS))
def test_walk_drafts(mesh_device, monkeypatch, kind):
    model = build(mesh_device, monkeypatch, walk=True, dfly=True)
    wd = model.wd
    assert isinstance(wd, W.DflyWalkDriver)
    n = TOKENS if not is_mock() else 4
    first = prompt_tokens(1, 3)[0]
    text = greedy(model, first, n)  # the plain greedy text, positions 0 .. n
    width = {"oracle": 7, "wrong": 4, "mixed": 5}[kind]
    draft = DRAFTERS[kind]
    conv = model.identity_frames(7)
    model.set_tables([conv] * width + [model.identity_frames(r) if r != 7 else None for r in range(width, ROWS)])

    def drafter(tokens, positions, kinds, src):  # the DRAFT page: the draft of a DRAFT row at position q
        return [draft(text, positions[r]) if kinds[r] == W.KIND_DRAFT else 0 for r in range(ROWS)]

    wd.drafter = drafter
    seen = []  # per pass: (host-written, mirror (tokens, positions, kinds, src), fed, sources, drafts, blocks)
    took = wd._took

    def recording(got, flight):
        seen.append((flight["host"], flight["fed"], got.fed, got.source, flight.get("drafts"), current[0]))
        return took(got, flight)

    wd._took = recording
    current = [None]
    P, token, src, out = 0, first, -1, []
    while len(out) < n:
        rows = min(width if src >= 0 else 1, n - P)
        block = DBlock(range(rows), token, P, (), width - 1, 0, n - 1, src)
        current[0] = block
        ((a, tokens, nxt),) = model.decode_blocks_walk([block], ahead=True)
        assert nxt == ()
        out += list(tokens[: n - len(out)])
        P, token, src = P + a + 1, tokens[-1], block.rows[0] + a
        assert len(seen) < 4 * n
    if model.in_flight:
        model.drop_flight()
    c = model.walk_stats()
    label = f"(d) [{LAYERS} layers, {kind} drafts, blocks of {width}, {n} tokens]"
    if is_mock():
        logger.info(f"HY4_DFW {label}: built and compiled on the mock; passes {c}")
        return
    bad_fed, bad_src, bad_block = [], [], []
    for i, (host, (tk, pos, kinds, msrc), fed, source, drafts, block) in enumerate(seen):
        for r in range(ROWS):
            if kinds[r] == W.KIND_DRAFT and int(fed[r]) != int(drafts[r]):
                bad_fed.append((i, r, int(fed[r]), drafts[r]))
            if pos[r] < W.IDLE_FROM and int(source[r]) != int(msrc[r]):
                bad_src.append((i, r, int(source[r]), msrc[r]))
        if not host and block is not None and int(block.src) >= 0 and int(source[block.rows[0]]) != int(block.src):
            bad_block.append((i, int(source[block.rows[0]]), int(block.src)))
    device = sum(1 for s in seen if not s[0])
    logger.info(
        f"HY4_DFW {label}: committed == plain greedy {out == text[1:]}; passes {c}; device passes {device} of "
        f"{len(seen)}; DRAFT rows whose fed token is not the DRAFT page's {bad_fed[:4]}; rows whose SOURCES word is "
        f"not the mirror's {bad_src[:4]}; device passes whose block source is not first + accepted {bad_block[:4]}"
    )
    assert out == text[1:], [(k, a, b) for k, (a, b) in enumerate(zip(out, text[1:])) if a != b][:8]
    assert c["mismatch"] == 0 and c["fallback"] == 0 and c["draft_rows"] > 0 and device > 0, c
    assert not bad_fed and not bad_src and not bad_block


# ---------------------------------------------------------------------------------------------------------------
# (e) the M-RoPE delta words
# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_or_mock
@pytest.mark.timeout(0)
def test_rope_delta(mesh_device, monkeypatch):
    model = build(mesh_device, monkeypatch, dfly=True)
    sin = model.sin
    model.set_tables([model.identity_frames(r) for r in range(ROWS)])
    positions = [0, 1, 2, 3, 4, 5, 6, 7]
    tokens = prompt_tokens(ROWS, 4)
    for r in range(ROWS):
        model.bind_row(r, 0)
    model.step(tokens, [0] * ROWS)  # (pass 0 at delta 0: the rows hold position 0)
    deltas = [0, -1, 3, -5, 0, 7, -100, 1]  # (row 6: below 0 -> the table's position 0, the kernel's clamp)
    model.set_rope_deltas(deltas)
    positions = [1] * ROWS
    got = {}

    def after(name):
        if name == "in" and not is_mock():
            ttnn.synchronize_device(mesh_device)
            got.update({chip: sin.read_targets(chip) for chip in (0, 13, 31)})

    model.step_probed(tokens, positions, after)
    label = f"(e) [{LAYERS} layers, deltas {deltas}]"
    if is_mock():
        logger.info(f"HY4_DFW {label}: built and compiled on the mock")
        return
    want = sin.expected(positions)
    sin_deltas, sin.deltas = sin.deltas, [0] * ROWS
    plain = sin.expected(positions)
    sin.deltas = sin_deltas
    bad = []
    for chip, t in got.items():
        for key in ("positions", "rope", "cs", "contexts"):
            if not torch.equal(t[key].flatten(), want[key].flatten()):
                bad.append((chip, key))
    moved = [r for r, d in enumerate(deltas) if max(0, 1 + d) != 1]
    rows_differ = [bool(not torch.equal(want["cs"][r], plain["cs"][r])) for r in range(ROWS)]
    logger.info(
        f"HY4_DFW {label}: chips {sorted(got)}: targets not as expected {bad}; rows whose RoPE moved {moved}, "
        f"the expected cos / sin differ from delta 0 on rows {[r for r, d in enumerate(rows_differ) if d]}"
    )
    assert not bad and [r for r, d in enumerate(rows_differ) if d] == moved
    assert torch.equal(want["positions"], plain["positions"]) and torch.equal(want["contexts"], plain["contexts"])


# ---------------------------------------------------------------------------------------------------------------
# the latent eps at both norm sites
# ---------------------------------------------------------------------------------------------------------------
def eps_sites(model) -> dict:
    """{layer name: (the append compute kernel's eps word, the query group's HY4P_NORM_EPS defines, the index-key
    compute kernel's eps word: its last compile-time argument, on full layers only)} read from the descriptors of
    every layer's P1 on chip (0, 0)."""
    mc = ttnn.MeshCoordinate(0, 0)
    out = {}
    for name, _, desc in model.programs:
        if not name.startswith("p1"):
            continue
        prog = desc[ttnn.MeshCoordinateRange(mc, mc)]
        words, norm, key = set(), set(), set()
        for k in prog.kernels:
            src = str(k.kernel_source)
            if src.endswith("attn_append_compute.cpp"):
                words |= {int(v) for v in k.compile_time_args}
            if src.endswith("attn_key_compute.cpp"):
                key.add(int(list(k.compile_time_args)[-1]))
            norm |= {str(v) for d, v in k.defines if str(d) == "HY4P_NORM_EPS"}
        out[name] = (words, norm, key)
    return out


@galaxy
@board_or_mock
@pytest.mark.timeout(0)
def test_latent_eps_sites(mesh_device, monkeypatch):
    bits = lambda e: int.from_bytes(np.float32(e).tobytes(), "little")
    own = checkpoint().latent_eps
    assert own in (1e-5, 1e-6), own
    found = {}
    for eps in (1e-5, 1e-6):  # (both explicit: the one that is not the checkpoint's is foreign, warned and marked)
        held = {"model": build(mesh_device, monkeypatch, dfly=True, latent_eps=eps)}
        model = held["model"]
        model.set_tables([model.identity_frames(r) for r in range(ROWS)])
        for r in range(ROWS):
            model.bind_row(r, 0)
        model.step(prompt_tokens(ROWS, 5), [0] * ROWS)
        found[eps] = (model.latent_eps, model.st.a.kv_norm_eps, eps_sites(model), model.stamp)
        del model
        drop(held)
    hy4, preview = found[1e-5], found[1e-6]
    assert hy4[0] == hy4[1] == 1e-5 and preview[0] == preview[1] == 1e-6
    for eps, (_, _, _, stamp) in found.items():
        assert stamp.get("latent_eps_foreign", False) == (eps != own), (eps, own, stamp)
    for name, (words, norm, _) in hy4[2].items():
        assert bits(1e-5) in words and bits(1e-6) not in words and norm == {"1e-05f"}, (name, norm)
    for name, (words, norm, _) in preview[2].items():
        assert bits(1e-6) in words and bits(1e-5) not in words and not norm, (name, norm)
    # the checkpoint's eps has a define exactly when it is not the kernels' own 1e-6: none on the preview
    assert all(bool(norm) == (own != 1e-6) for _, norm, _ in found[own][2].values()), own
    # the index-key eps: the checkpoint's, in both models, on every full layer's P1 (the first 6 layers hold full ones)
    key_eps = checkpoint().index_key_eps
    keyed = {eps: [name for name, (_, _, key) in sites[2].items() if key] for eps, sites in found.items()}
    for eps, sites in found.items():
        assert keyed[eps], f"no full layer's index-key kernel among {sorted(sites[2])}"
        for name, (_, _, key) in sites[2].items():
            assert key in (set(), {bits(key_eps)}), (eps, name, [hex(v) for v in key], key_eps)
    logger.info(
        f"HY4_DFW latent eps [{LAYERS} layers]: at 1e-5 every layer's P1 ({len(hy4[2])}) has the append's eps word "
        f"{bits(1e-5):#x} and the query group's HY4P_NORM_EPS 1e-05f; at 1e-6 the word {bits(1e-6):#x} and no "
        f"define; the checkpoint's eps {own} (the other one foreign, marked); the index-key kernel's word "
        f"{bits(key_eps):#x} (the checkpoint's {key_eps}) on full layers {keyed[own]}; "
        f"{'on the mock' if is_mock() else 'on the board'}"
    )
