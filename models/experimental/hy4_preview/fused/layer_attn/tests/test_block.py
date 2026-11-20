# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A BLOCK in the attention half of a full-indexer layer (PLAN.md sections 19.2, 19.16): 1 + k token rows of ONE
conversation at consecutive positions L + 1 .. L + 1 + k in one pass (what a pass with speculative drafts is), with
nothing of the selection from the host (test_full.py FullQueryCase: P1 with the latent append, the key append and the
index query | scan | merge | cut | P2).

    HY4_MOCK=1 run_in_ktree.sh mk8a_block_mock <this file> -k mock
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mk8a_block_solo <this file> -x -k "rung and solo"
    ... -k "rung and galaxy"                                              (after a note to the lead)

Token rows 0..3 are the block: one conversation (store slot 0), read and written through fused/kv_store's frame
tables (four rows, one table: the slot arithmetic cannot say that); rows 4..7 are four other conversations at AgentX
contexts, as in test_full.py. The block's conversation is SHORT (below the top-k), so every position a row may see is
in its table and the rows P2 reads are exactly known.
  pass 1   block rows at positions B .. B + 3
  pass 2   one draft accepted: block rows at B + 1 .. B + 4 (the rows of the rejected drafts B + 1 .. B + 3 are
           written again, by other token rows with other contents)
Before pass 1 every key row the two passes will write, and the one behind them (B + 5: a draft of an earlier, longer
block that nobody accepts), holds a PLANTED key that outscores every real row several times for every row of the
block. Checked, on top of everything test_full.py checks for a step:
  visible     row j's survivors and table hold positions up to its own and none beyond (the rows its pass wrote
              for later drafts are in the store when its scan and its reader run)
  this pass   the scan scores every position of the block up to the row's own with the key THIS pass's P1 wrote
              (exact arithmetic on the store as it is after the pass; a planted or a stale key scores differently)
              and P2 attends over the latent rows this pass's append wrote: on the heads where those rows carry
              weight the device's partial is the one of the rows as they are after the pass, not as they were
  key writer  the block's keys go into their 32-row blocks by one read and one write per block (pass 1: one block,
              four rows; pass 2: two blocks)
  rejected    after pass 2 the rows of the rejected drafts hold pass 2's rows; B + 5 still holds its planted key
              and was never seen
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheGeometry, reconstruct_scaled_fp8_kv_cache
from models.experimental.hy4_preview.fused.indexer_scan import indexer_scan as isc
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_attn.tests import test_full as TF
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p1 import galaxy
from models.experimental.hy4_preview.fused.sparse_mla import layout as SL

CONV = [0, 0, 0, 0, 4, 5, 6, 7]  # token row -> conversation (store slot)
BLOCK = [0, 1, 2, 3]  # the block's token rows
# the block's first position in pass 1: on one chip a conversation that lives on chip 0 alone; on 32 chips one whose
# rows are spread over chips 0 .. 11 (chip 11 owns the block's positions; pass 2 crosses a 32-row block there too)
BASE = {"solo": 92, "galaxy": 1500}
RUNGS = {"solo": [(0, 0)], "galaxy": None}


class BlockCase(TF.FullQueryCase):
    def __init__(self, mesh_device, base, chips=None, **kw):
        self.base = int(base)
        self.before, self.sharp = {}, []
        super().__init__(mesh_device, chips=chips, reader_frames=True, **kw)
        a = self.a
        # one frame table per token row; the block's four rows carry their conversation's
        tables = lambda geometry: [geometry.identity_table(CONV[u]) for u in range(self.cfg.users)]
        assert a.sm.geometry is not None and self.scan.geometry is not None, "the readers go through frame tables"
        a.sm.set_frames(tables(a.sm.geometry))
        a.set_frames(tables(a.append_geometry()))
        a.set_key_frames(tables(a.key_geometry))
        self.scan.set_frames(tables(self.scan.geometry))
        ttnn.synchronize_device(mesh_device)

    # ---- who is where
    def slot_of(self, user):
        return CONV[user]

    def positions_of(self, step):
        return [self.base + step - 1 + j for j in range(len(BLOCK))] + [c - 2 + step for c in TF.CONTEXTS[len(BLOCK) :]]

    def written(self, slot, upto):
        """{position: (the last step that wrote it, its token row)} of conversation ``slot`` after step ``upto``."""
        out = {}
        for step in range(1, upto + 1):
            for u, p in enumerate(self.positions_of(step)):
                if CONV[u] == slot:
                    out[p] = (step, u)
        return out

    # ---- storage
    def make_storage(self, counts):
        keep, isc.FRAMES_DEFAULT = isc.FRAMES_DEFAULT, True  # (the scan of this case reads its keys through frame tables)
        try:
            super().make_storage(counts)
        finally:
            isc.FRAMES_DEFAULT = keep

    def edit_keys(self, chip, keys):
        """One planted key per conversation on every position its two passes write (the block's: and the one behind
        them), built from ALL the queries that may meet it, so that it stands out for each of them."""
        for slot in sorted(set(CONV)):
            members = [(u, step) for u in range(len(CONV)) if CONV[u] == slot for step in (1, 2)]
            spots = {self.positions_of(step)[u] for u, step in members}
            if slot == CONV[BLOCK[0]]:
                spots.add(max(spots) + 1)  # the draft nobody accepts
            mine = sorted((self.owner(p)[1], p) for p in spots if self.owner(p)[0] == chip)
            if not mine:
                continue
            first = mine[0][0]
            best, units = 0.0, []
            for u, step in members:
                qt, w = self.estimate[step]
                best = max(best, float(isc.golden_scores(qt[u], w[u], keys[slot, :first]).max()))
                unit = (qt[u].double() * torch.relu(w[u].double())[None, :]).sum(dim=1)
                score = float(isc.golden_scores(qt[u], w[u], unit[None])[0])
                assert score > 0, (u, step, score)
                units.append(unit / score)
            total = torch.stack(units).sum(dim=0)
            low = min(float(isc.golden_scores(self.estimate[step][0][u], self.estimate[step][1][u], total[None])[0]) for u, step in members)
            assert low > 0, (slot, low)
            plant = (total * (self.PLANT * best / low)).float()
            for row, _ in mine:
                keys[slot, row] = plant
            self.planted[(slot, chip)] = plant

    # ---- what the stores hold
    def refresh_rows(self):
        """Every latent row the passes so far have written, as its owner chip's store holds it now; ``before``: as it
        was before this pass's refresh (the slab's row, or an earlier pass's)."""
        present = {self.device_index(c): c for c in self.scan_coords}
        geometry = MlaKvCacheGeometry(latent_dim=self.cfg.latent, rope_dim=self.cfg.rope)
        everything = ttnn.to_torch(self.kv, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        changed = total = 0
        self.before = {k: dict(v) for k, v in self.appended.items()}
        for slot in sorted(set(CONV)):
            for p in self.written(slot, self.step_no):
                chip, row = self.owner(p)
                if chip not in present:
                    continue
                physical = everything[chip * self.cfg.users : (chip + 1) * self.cfg.users]
                value = reconstruct_scaled_fp8_kv_cache(physical[slot : slot + 1, :, row : row + 1].clone(), geometry).float().reshape(-1)
                old = self.before.get((chip, slot), {}).get(row, self.small_rows[slot][row % TF.SMALL])
                changed += int(not torch.equal(value, old))
                total += 1
                self.appended.setdefault((chip, slot), {})[row] = value
        del everything
        logger.info(
            f"HY4_MK8A block pass {self.step_no}: latent rows of the positions written so far, read back from their owner "
            f"chips' stores: {total}, of which {changed} differ from what the store held before this pass"
        )

    def rows_for(self, coord, user, table):
        ids = self.lists_of[coord][user]
        rows = self.small_rows[CONV[user]][ids % TF.SMALL].clone()
        for row, value in (table.get((self.device_index(coord), CONV[user])) or {}).items():
            rows[ids == row] = value
        return ids, rows

    def selected(self, coord, user):
        return self.rows_for(coord, user, self.appended)

    # ---- the checks of a block
    def check_own(self, coord, user, exact, sv, failed):
        """A (chip, token row) pair's survivors against exact scores on the key store AS IT IS AFTER THE PASS: every
        position the conversation's passes have written, up to the row's own, must be scored with the stored key."""
        d = self.device_index(coord)
        slot = CONV[user]
        valid = sv["valid"][user]
        rows, scores = sv["row"][user][valid], sv["score"][user][valid]
        step_bf16 = float(exact.abs().max()) / 128
        own = self.positions_of(self.step_no)[user]
        plant = self.planted.get((slot, d))
        for p, (step, writer) in sorted(self.written(slot, self.step_no).items()):
            chip, row = self.owner(p)
            if chip != d:
                continue
            if p > own:  # written by this pass for a later draft: beyond what the row may see
                seen = bool((rows == row).any())
                self.own_lines.append(f"token row {user} (position {own}): position {p}, written by token row {writer} in pass {step}, is beyond it: {'SEEN' if seen else 'not among its survivors'}")
                if seen:
                    failed.append(f"chip {coord} token row {user}: position {p} beyond its own {own} is among its survivors")
                continue
            planted = float(isc.golden_scores(self.qt[user], self.s[user], plant[None].double())[0])
            best = float(exact.max())
            at = (rows == row).nonzero().flatten()
            rank = int((exact > exact[row]).sum())
            seen = f"{float(scores[at[0]]):+.3f} at rank {int(at[0])}" if at.numel() else "not among the survivors"
            self.own_lines.append(
                f"token row {user} (position {own}): position {p}, written by token row {writer} in pass {step} (chip {d}, row "
                f"{row}): exact score with the stored key {float(exact[row]):+.3f} (rank {rank} of {exact.numel()} visible), the "
                f"planted key would score {planted:+.3f} (best visible row {best:+.3f}); the scan: {seen}"
            )
            if planted < 1.5 * best:
                failed.append(f"token row {user}: the planted key would not stand out ({planted:.3f} against {best:.3f})")
            if at.numel() and abs(float(scores[at[0]]) - float(exact[row])) > 2 * step_bf16:
                failed.append(f"chip {coord} token row {user}: the score of position {p} is not the one of the key this pass's P1 wrote")
            if not at.numel() and rank < isc.TOPK - 64:
                failed.append(f"chip {coord} token row {user}: position {p} (exact rank {rank}) is not among the survivors")

    def check_block(self, label):
        """The block-only checks after a pass (read_selection and check_p2 have passed). Returns the failures."""
        a, cfg = self.a, self.cfg
        failed = []
        slot = CONV[BLOCK[0]]
        positions = self.positions_of(self.step_no)
        chip, _ = self.owner(positions[BLOCK[0]])
        present = {self.device_index(c): c for c in self.scan_coords}
        # visible: every table of a block row, on every chip, holds positions up to the row's own, all of them
        for u in BLOCK:
            got, beyond = 0, 0
            for c in self.scan_coords:
                d = self.device_index(c)
                ids = self.lists_of[c][u]
                seen = isc.row_position(ids, d, TF.CHIPS, 128)
                got += int(ids.numel())
                beyond += int((seen > positions[u]).sum())
            want = min(isc.TOPK, sum(isc.visible_rows(positions[u] + 1, d, TF.CHIPS, 128, TF.ROWS) for d in present))
            logger.info(f"HY4_MK8A {label}: token row {u} at position {positions[u]}: {got} picks on the chips that take part (wanted {want}: every position it may see there), {beyond} beyond its own")
            if got != want or beyond:
                failed.append(f"token row {u}: {got} picks (wanted {want}), {beyond} beyond its own position")
        if chip not in present:
            return failed
        coord = present[chip]
        # the key writer: the block's token rows by 32-row block of the key store
        groups = a.read_key(coord)["groups"]
        mine = [g["rows"] for g in groups if set(g["rows"]) & set(BLOCK)]
        want_groups = {}
        for u in BLOCK:
            want_groups.setdefault(self.owner(positions[u])[1] // 32, []).append(u)
        logger.info(f"HY4_MK8A {label}: the key core of chip {coord}: blocks read and written once each, with the token rows {[g['rows'] for g in groups]}")
        if sorted(mine) != sorted(want_groups.values()):
            failed.append(f"the key writer's groups {mine}, wanted {sorted(want_groups.values())}")
        # this pass's latent rows in P2: on the heads where they carry weight, the device's partial is the one of
        # the rows as they are AFTER the pass
        image = a.read_arena(coord)
        dev = a.read_p2(coord, image)
        q_lat = self.queries(coord, image)
        sharp = worst = 0
        for u in BLOCK:
            ids, after = self.rows_for(coord, u, self.appended)
            _, was = self.rows_for(coord, u, self.before)
            if ids.numel() == 0 or torch.equal(after, was):
                continue
            norm = lambda o, s: o.double() / s.double().clamp_min(1e-30)[:, None]
            o1, _, s1 = SL.partial(q_lat[:, u], after, cfg)
            o0, _, s0 = SL.partial(q_lat[:, u], was, cfg)
            n1, n0, nd = norm(o1, s1), norm(o0, s0), norm(dev["o"][u], dev["sum"][u])
            moved = (n1 - n0).norm(dim=1) / n1.norm(dim=1).clamp_min(1e-30)
            for h in (moved > 0.2).nonzero().flatten().tolist():
                sharp += 1
                err = float((nd[h] - n1[h]).norm() / (n1[h] - n0[h]).norm())
                worst = max(worst, err)
                if err > 0.25:
                    failed.append(f"token row {u} head {h}: the partial is {err:.2f} of the way from the rows after the pass to the rows before it")
        logger.info(
            f"HY4_MK8A {label}: chip {coord}, the block's rows: heads whose attention over the chip's rows moves by more than "
            f"20 % when this pass's latent rows replace what the store held: {sharp}; on them the device's partial lies at most "
            f"{worst:.3f} of that distance from the partial of the rows as they are after the pass"
        )
        if not sharp:
            failed.append("no head on which this pass's latent rows carry weight: the latent side of the block is not shown")
        return failed

    def check_rejected(self, label):
        """After pass 2: the draft nobody accepted (the position behind the block) still holds its planted key."""
        slot = CONV[BLOCK[0]]
        p = self.positions_of(2)[BLOCK[-1]] + 1
        chip, row = self.owner(p)
        present = {self.device_index(c): c for c in self.scan_coords}
        if chip not in present:
            return []
        keys = ttnn.to_torch(ttnn.get_device_tensors(self.keys)[chip]).float()[:, 0]
        want = ttnn.to_torch(ttnn.from_torch(self.planted[(slot, chip)].reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()[0, 0, 0]
        close = float((keys[slot, row] - want).abs().max()) <= 2.0 ** -5 * float(want.abs().max())
        logger.info(f"HY4_MK8A {label}: position {p} (chip {chip}, row {row}), the draft nobody accepted: its key row {'still holds the planted key' if close else 'CHANGED'}")
        return [] if close else [f"the key row of position {p} changed"]


def run_pass(case, label, guarded=False):
    TF.run_and_check(case, label, guarded=guarded)
    failed = case.check_block(label)
    assert not failed, f"{label}: " + "; ".join(failed[:8])


@galaxy
def test_mock(mesh_device):
    if not A.is_mock():
        pytest.skip("the mock's compile and size check")
    case = BlockCase(mesh_device, BASE["galaxy"])
    case.compile()
    logger.info(f"HY4_MK8A block mock: the five programs compiled with the readers on frame tables; persistent L1 {case.a.l1_bytes()} B per core")


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS))
def test_rung(mesh_device, rung):
    """Two passes of a block of 1 + 3 rows (the second after one accepted draft), pass 1 program by program with the
    host's guard before P2."""
    case = BlockCase(mesh_device, BASE[rung], chips=RUNGS[rung])
    if A.is_mock():
        case.compile()
        return
    run_pass(case, f"block {rung} pass 1", guarded=True)
    case.set_step(2)
    run_pass(case, f"block {rung} pass 2")
    failed = case.check_rejected(f"block {rung}")
    assert not failed, "; ".join(failed)
