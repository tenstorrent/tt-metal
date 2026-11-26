# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The full-indexer layer's P1 and selection at 16 token rows against the 8-row program set on the same layout
(AttnLayer(rows=16, full=True, index_query=True); indexer_scan Scan(blocks=2), Cut for 16 users).

    HY4_MOCK=1 pytest <this file> -k mock
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "rung and solo"      (then pair_row, galaxy)

A rung, on the chips that take part (the absent chips' Xa payloads host-written from the host golden, as the 8-row
rungs do): checkpoint site and norm of layer 1 on the golden's streams of 16 rows, random projection and indexer
weights, a key store of 16 users.
  8-row runs   the 8-row full set (host = the 16-row layer) on token rows 0..7 and then on rows 8..15 (their
               streams, positions and key frame tables): what each leaves is kept: the scan's query tiles and
               multiplier words, the keys before the Hadamard basis and the packed rows of the key core, the store.
  16-row run   P1 of the 16-row full set on the 16 rows. Checked: every word at rest; the query tiles of rows 0..7
               and 8..15 against the two 8-row runs (pcc; bit-equal where a tile is not computed by a chip that takes
               part) and the chip's own index head against the host golden; the multiplier words; the keys before
               the Hadamard basis and the packed rows against the 8-row runs'; the store after the pass: every row
               a chip that takes part owns holds the packed row's values, nothing else moved.
  selection    the scan run once per block of 8 users on the 16-user tensors, then the cut for 16 users with
               host-given cut words; against an 8-user Scan and Cut fed (by the host) the same query pages, step
               pages and slots: the survivors of every user word for word, the table's count row and id rows.
Lines start with HY4_F16."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.indexer_scan import indexer_scan as isc
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_attn.tests.test_append import IDLE, RUNGS, AppendCase
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p1 import ALL, KW16, galaxy, golden_layer, streams16
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.reference.attention import AttentionConfig, rope_cos_sin
from models.experimental.hy4_preview.tests.common import pcc
from models.experimental.hy4_preview.tt import frames

Q_LAYERS, Q_RANK = 2, 1  # layer slots a user in the key store, and this layer's
Q_ROWS = 4096  # stripe rows a slot
CHIPS = 32
UNMAPPED_USER = 6  # (test_append.py: its tables map one frame only)
# the 16 token rows' positions: test_idx_query.py's 8, then 8 more (chip 0 twice more, chips 2, 9, 30, 16, 23, idle)
POSITIONS = [
    5,
    4096 + 3,
    128 + 9,
    20 * 4096 + 4 * 128 + 127,
    10 * 4096 + 17 * 128 + 64,
    30 * 4096 + 31 * 128 + 1,
    2 * 4096 + 11,
    IDLE,
    6,
    7 * 4096 + 2 * 128 + 40,
    9 * 128 + 100,
    25 * 4096 + 30 * 128 + 2,
    IDLE,
    16 * 128 + 77,
    3 * 4096 + 7,
    12 * 4096 + 23 * 128 + 127,
]
FIRST_WAIT = 100_000_000


class Full(AppendCase):
    """A full-indexer layer with the index query. rows=16: the 16-row set (the layout's host); host=<its layer>: the
    8-row set on its layout, bound to the token rows 8 half .. 8 half + 7 by ``bind``."""

    def __init__(self, mesh_device, chips=None, keys=None, host=None):
        kw = dict(KW16) if host is None else dict(host=host, fidelity=KW16["fidelity"])
        super().__init__(
            mesh_device, "truncate", chips=chips, full=True, index_query=True, wait_limit=FIRST_WAIT, **kw
        )
        a = self.a
        self.rows = a.rows
        if keys is None:
            g = torch.Generator().manual_seed(17)
            keys_host = torch.randn(2 * L.ROWS * Q_LAYERS, Q_ROWS, L.IDX_DIM, generator=g).bfloat16().float()
            keys = isc.keys_to_device(mesh_device, keys_host)
        self.keys = keys
        self.geometry = kv_frames.Geometry.contiguous(
            kv_frames.Kind("index", Q_LAYERS, L.IDX_DIM, A.KEY_BLOCK_BYTES, 0), Q_ROWS // 256
        )
        self.coords = list(ALL) if chips is None else list(chips)
        cfg = isc.ScanConfig(
            users=L.ROWS, stripe_rows=Q_ROWS, num_chips=CHIPS, chip_block=128, mode="tree", query_rows=True
        )
        blocks = self.rows // L.ROWS
        self.scan = isc.Scan(
            mesh_device, cfg, keys, [self.slot(u) for u in range(self.rows)], coords=self.coords, blocks=blocks
        )
        self.cut = isc.Cut(self.scan)
        a.set_keys(keys, Q_RANK, Q_LAYERS, tables=self.key_tables(range(self.rows)))
        a.set_scan(self.scan)
        # (an 8-row set: the absent chips' key and index tiles of ITS rows from the 16-row golden, so that both sets are
        # given the same bits: {chip: (pool [16, 32] or None, idx_q_dev [16, 128])}, set by the test)
        self.golden16 = None
        self.bind(0)

    @staticmethod
    def slot(u):
        return u * Q_LAYERS + Q_RANK

    def key_tables(self, users):
        tables = [self.geometry.identity_table(u) for u in users]
        for k, u in enumerate(users):
            if u == UNMAPPED_USER:
                tables[k] = self.geometry.identity_table(u, frames=1)
        return tables

    def bind(self, half):
        """The token rows this set runs: all 16, or (an 8-row set) rows 8 half .. 8 half + 7: their positions, RoPE
        tables, contexts and key frame tables."""
        a = self.a
        self.users = list(range(self.rows)) if self.rows != L.ROWS else list(range(8 * half, 8 * half + 8))
        self.positions = [POSITIONS[u] for u in self.users]
        real = torch.tensor([p if p != IDLE else 0 for p in self.positions])
        self.cos, self.sin = frames.rope_tables(*rope_cos_sin(real, AttentionConfig()))
        a.set_rope(self.cos, self.sin)
        a.set_positions(self.positions)
        a.set_key_frames(self.key_tables(self.users))
        contexts = [0 if p == IDLE else p + 1 for p in self.positions]
        self.scan.set_contexts(contexts + [0] * (self.scan.total - len(contexts)))
        ttnn.synchronize_device(self.mesh)

    def prefill_absent(self, x):
        """Xa of the chips that do not take part: q_a, lane sums, the latent row's pool tiles (AppendCase), the
        key's, the index-query tiles and the head weights."""
        super().prefill_absent(x)
        a = self.a
        updates = {}
        for coord in ALL:
            if coord in a.topo.chips:
                continue
            chip = a.topo.chip(coord)
            kind = (L.pool_of(chip, True) or ("", 0))[0]
            pool, idx_q = self.absent_tiles(x, chip)
            if kind == "key":
                for key, items in a.key_prefill(coord, pool).items():
                    updates.setdefault(key, []).extend(items)
            for key, items in a.idx_prefill(coord, idx_q, pool if kind == "head_w" else None).items():
                updates.setdefault(key, []).extend(items)
        if updates:
            a.write_arena(updates)

    def absent_tiles(self, x, chip):
        """(pool tile, index-query tiles) of an absent chip for this set's rows, BF16 values: the host golden on x,
        or (golden16 given) the 16-row set's own rows of them."""
        bf = lambda t: None if t is None else t.to(torch.bfloat16).float()
        if self.golden16 is not None:
            pool, idx_q = self.golden16[chip]
            rows = self.users
            return (None if pool is None else pool[rows]), idx_q[rows]
        g = L.pre_golden(x, torch.ones(self.a.rows), self.share(chip)[1], self.cos, self.sin)
        return bf(g.get("pool")), bf(g["idx_q_dev"])

    def run(self, streams):
        """P1 on ``streams`` ([rows, 4, 6144]); returns what it left: the scan's query [rows, 32 heads, 128] and
        multiplier words [rows, 16] on every chip that takes part, the key core's keys and packed rows, the status."""
        a, mesh = self.a, self.mesh
        _, _, x = self.golden_x(streams)
        self.prefill_absent(x.to(torch.bfloat16).float())
        a.set_streams(streams)
        ttnn.synchronize_device(mesh)
        a.run_p1()
        ttnn.synchronize_device(mesh)
        out = {"status": a.status(p1_only=True), "chips": {}}
        for coord in a.topo.chips:
            d = a.topo.chip(coord)
            qt = ttnn.to_torch(ttnn.get_device_tensors(self.scan.qt)[d]).float()
            step = ttnn.to_torch(ttnn.get_device_tensors(self.scan.step)[d]).to(torch.int64) & 0xFFFFFFFF
            image = a.read_arena(coord)
            key = a.read_key(coord, image)
            idx = a.read_idx(coord, image)
            out["chips"][coord] = {
                "qt": qt.reshape(-1, isc.HEADS, isc.KEY_DIM)[: self.rows].clone(),
                "mult": step.reshape(-1, 32)[: self.rows, 16:].clone(),
                "context": step.reshape(-1, 32)[: self.rows, 4].clone(),
                "rot": key["rot"],
                "packed": torch.from_numpy(key["packed"].copy()),
                "where": key["where"],
                "own": idx["own"],
                "landed": idx["landed"],
            }
        out["x"] = x
        a.reset_words()
        return out

    def chip_keys(self, coord):
        """[slots, stripe rows, 128]: a chip's key store as ttnn reads it."""
        t = ttnn.to_torch(ttnn.get_device_tensors(self.keys)[self.a.topo.chip(coord)]).float()
        return t.reshape(-1, Q_ROWS, L.IDX_DIM).clone()


def packed_row(packed, u):
    """Tile row u of the 4 packed BFP8 tiles (bytes [4352]) as bytes: per tile 2 exponent bytes and 2 x 16 mantissas."""
    out = []
    for t in range(4):
        base = t * 1088
        for h in range(2):
            out.append(packed[base + 16 * h + u : base + 16 * h + u + 1])
            out.append(packed[base + 64 + 256 * h + 16 * u : base + 64 + 256 * h + 16 * u + 16])
    return torch.cat(out)


@galaxy
def test_mock(mesh_device):
    """Compiles P1 of the 16-row full set and of the 8-row full set on its layout, the scan per block and the cut for
    16 users; the L1 by program."""
    if not A.is_mock():
        pytest.skip("the mock's compile and size check")
    from models.experimental.hy4_preview.fused.layer_attn.tests.test_p1 import cb_report

    hf = golden_layer(1)
    case16 = Full(mesh_device)
    case8 = Full(mesh_device, keys=case16.keys, host=case16.a)
    a16, a8 = case16.a, case8.a
    streams = streams16(hf, 0)
    a16.set_streams(streams)
    a16.run_p1()
    a8.run_p1()
    for block in range(2):
        ttnn.experimental.prepare_generic_op(case16.scan.io_tensors(), case16.scan.descriptor(block=block))
    case16.cut.compile()
    case8.scan.compile()
    case8.cut.compile()
    cb_report(mesh_device, a16, lambda c: a16._p1_chip(c, False), (("root", (0, 0)), ("other", (0, 1))))
    total = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_per_bank
    logger.info(
        f"HY4_F16 mock: P1 of the 16-row full set and of the 8-row full set on its layout, the scan of both blocks "
        f"and the cut for 16 users compiled; persistent L1 {a16.l1_bytes()} of {total} B a core; idx cores "
        f"{a16.idx_cores}; arena {a16.lay.arena} B (idx landing {a16.lay.idx_land}, work {a16.lay.idx_work}, end "
        f"{a16.lay.idx_end}; key landing {a16.lay.key_raw}, keep {a16.lay.key_keep})"
    )


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS))
def test_rung(mesh_device, rung):
    if A.is_mock():
        pytest.skip("needs the board")
    hf = golden_layer(1)
    label = f"full layer at 16 rows [{rung}]"
    case16 = Full(mesh_device, chips=RUNGS[rung])
    case8 = Full(mesh_device, chips=RUNGS[rung], keys=case16.keys, host=case16.a)
    a16, a8 = case16.a, case8.a
    topo = a16.topo
    streams = streams16(hf, 0)
    failed = []
    before = {c: case16.chip_keys(c) for c in topo.chips}
    # the absent chips' key and index tiles of all 16 rows, once: both sets are given the same bits
    _, _, x16 = case16.golden_x(streams)
    absent = [a16.topo.chip(c) for c in ALL if c not in topo.chips]
    golden16 = {chip: case16.absent_tiles(x16.to(torch.bfloat16).float(), chip) for chip in absent}
    case16.golden16 = case8.golden16 = golden16

    # ---- the 8-row set on rows 0..7, then on rows 8..15
    ref = []
    for half in range(2):
        case8.bind(half)
        ref.append(case8.run(streams[8 * half : 8 * half + 8]))
        logger.info(f"HY4_F16 {label}: the 8-row P1 on rows {8 * half}..{8 * half + 7}: status {ref[-1]['status'] or 'at rest'}")
        if ref[-1]["status"]:
            failed.append(f"8-row P1, half {half}: words not at rest: {ref[-1]['status']}")
    after8 = {c: case16.chip_keys(c) for c in topo.chips}

    # ---- the 16-row set, two steps (the second repeats the first: a second launch of every kernel)
    for step in (1, 2):
        got = case16.run(streams)
        if got["status"]:
            failed.append(f"16-row P1 step {step}: words not at rest: {got['status']}")
        worst = {"qt own vs 8-row": 1.0, "qt own vs golden": 1.0, "rot vs 8-row": 1.0}
        bits = {"qt others": 0, "qt own": 0, "mult": 0, "rot": 0, "packed rows": 0, "context": 0}
        total = {k: 0 for k in bits}
        present = [topo.chip(c) for c in topo.chips]
        ones = torch.ones(16)
        for coord in topo.chips:
            chip = topo.chip(coord)
            mine = got["chips"][coord]
            g = L.pre_golden(got["x"].to(torch.bfloat16).float(), ones, case16.share(chip)[1], case16.cos, case16.sin)
            worst["qt own vs golden"] = min(worst["qt own vs golden"], pcc(g["idx_q_dev"].float(), mine["own"]))
            if not torch.equal(mine["own"], mine["landed"][chip]):
                failed.append(f"step {step} chip {chip}: its own index-query tiles are not what landed")
            if not torch.equal(mine["qt"][:, chip], mine["own"]):
                failed.append(f"step {step} chip {chip}: the scan's query pages are not the landed tiles (head {chip})")
            for half in range(2):
                theirs = ref[half]["chips"][coord]
                rows = slice(8 * half, 8 * half + 8)
                for h in range(isc.HEADS):
                    a, b = mine["qt"][rows, h], theirs["qt"][:, h]
                    if h in present:
                        worst["qt own vs 8-row"] = min(worst["qt own vs 8-row"], pcc(a, b))
                        bits["qt own"] += int(torch.equal(a, b))
                        total["qt own"] += 1
                    else:
                        bits["qt others"] += int(torch.equal(a, b))
                        total["qt others"] += 1
                bits["mult"] += int(torch.equal(mine["mult"][rows], theirs["mult"]))
                total["mult"] += 1
                bits["context"] += int(torch.equal(mine["context"][rows], theirs["context"]))
                total["context"] += 1
                worst["rot vs 8-row"] = min(worst["rot vs 8-row"], pcc(mine["rot"][rows], theirs["rot"]))
                bits["rot"] += int(torch.equal(mine["rot"][rows], theirs["rot"]))
                total["rot"] += 1
                for u in range(8):
                    bits["packed rows"] += int(
                        torch.equal(packed_row(mine["packed"], 8 * half + u), packed_row(theirs["packed"], u))
                    )
                    total["packed rows"] += 1
                if mine["where"][rows] != theirs["where"]:
                    failed.append(
                        f"step {step} chip {chip} rows {8 * half}..: key blocks {mine['where'][rows]}, the 8-row run's {theirs['where']}"
                    )
        logger.info(
            f"HY4_F16 {label} step {step}: status {got['status'] or 'at rest'}; pcc {({k: round(v, 6) for k, v in worst.items()})}; "
            f"bit-equal to the 8-row runs {({k: f'{bits[k]} of {total[k]}' for k in bits})}"
        )
        # (what no chip that takes part computes must be the same bits in both sets; the head weights are chip 22's)
        for k in ("qt others", "context") + (() if 22 in present else ("mult",)):
            if bits[k] != total[k]:
                failed.append(f"step {step}: {k}: {bits[k]} of {total[k]} bit-equal to the 8-row runs")
        if worst["qt own vs 8-row"] < 0.999 or worst["qt own vs golden"] < 0.99 or worst["rot vs 8-row"] < 0.999:
            failed.append(f"step {step}: pcc {worst}")
        # the store after the pass: the rows the chips that take part own hold the same values as after the 8-row runs
        after16 = {c: case16.chip_keys(c) for c in topo.chips}
        moved, same_as8 = 0, 0
        for c in topo.chips:
            moved += int((after16[c] != before[c]).any(dim=-1).sum())
            same_as8 += int(torch.equal(after16[c], after8[c]))
        owned = 0
        for u, p in enumerate(POSITIONS):
            if p == IDLE or u == UNMAPPED_USER and kv_frames.stripe_row(p) >= 256:
                continue
            if kv_frames.chip_of(p) in present:
                owned += 1
        logger.info(
            f"HY4_F16 {label} step {step}: key store: {moved} rows differ from before the passes on the chips that take "
            f"part ({owned} token rows are owned by them); identical to the store after the 8-row runs on "
            f"{same_as8} of {len(topo.chips)} chips"
        )
        if moved > owned:
            failed.append(f"step {step}: {moved} store rows moved, {owned} are owned")

    # ---- the selection: the scan per block on the 16-user tensors, the cut for 16 users, against an 8-user Scan / Cut
    # fed the same query pages, step pages and slots by the host
    cut_words = [isc.cut_by_count(64 + 16 * u) for u in range(16)]
    case16.cut.set_cuts(cut_words)
    ttnn.synchronize_device(mesh_device)
    for block in range(2):
        ttnn.generic_op(case16.scan.io_tensors(), case16.scan.descriptor(block=block))
    ttnn.synchronize_device(mesh_device)
    case16.cut()
    ttnn.synchronize_device(mesh_device)
    equal_words = equal_rows = equal_counts = users_seen = 0
    visible = []
    for coord in topo.chips[:4]:
        d = topo.chip(coord)
        s16 = case16.scan.read(d)
        counts16, rows16 = case16.cut.read(d)
        qt = ttnn.to_torch(ttnn.get_device_tensors(case16.scan.qt)[d]).float()
        step = ttnn.to_torch(ttnn.get_device_tensors(case16.scan.step)[d]).to(torch.int32).reshape(-1, 32)
        for block in range(2):
            users = range(8 * block, 8 * block + 8)
            # (the same pages on every chip: the 8-user Scan's tensors are replicated host writes)
            case8.scan._write(case8.scan.qt, qt[8 * block : 8 * block + 8], ttnn.bfloat16, ttnn.TILE_LAYOUT)
            case8.scan._step[:8] = step[8 * block : 8 * block + 8]
            case8.scan._write_step()
            case8.cut.set_cuts(cut_words[8 * block : 8 * block + 8])
            if case8.scan.frame_tables is not None:  # (HY4_SCAN_FRAMES=1: the block's users' tables)
                case8.scan.set_frames([case8.scan.geometry.identity_table(u) for u in users])
            ttnn.synchronize_device(mesh_device)
            ttnn.generic_op(case8.scan.io_tensors(), case8.scan.descriptor(slots=[case8.slot(u) for u in users]))
            ttnn.synchronize_device(mesh_device)
            case8.cut()
            ttnn.synchronize_device(mesh_device)
            s8 = case8.scan.read(d)
            counts8, rows8 = case8.cut.read(d)
            for k, u in enumerate(users):
                users_seen += 1
                equal_words += int(torch.equal(s16["word"][u], s8["word"][k]))
                n = int(counts8[k])
                equal_counts += int(int(counts16[u]) == n)
                equal_rows += int(torch.equal(rows16[u, :n], rows8[k, :n]))
                visible.append(int(s16["valid"][u].sum()))
    logger.info(
        f"HY4_F16 {label} selection: the scan per block and the cut for 16 users against the 8-user Scan and Cut on the "
        f"same pages: survivors word for word {equal_words} of {users_seen} (chip, user); counts {equal_counts}; "
        f"id rows {equal_rows}; visible entries a user (min / max) {min(visible)} / {max(visible)}"
    )
    if not (equal_words == equal_counts == equal_rows == users_seen):
        failed.append("the 16-user selection differs from the 8-user chain on the same pages")
    assert not failed, f"{label}: " + "; ".join(failed[:10])
