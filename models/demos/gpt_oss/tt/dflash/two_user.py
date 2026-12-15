# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two users per DFlash round on the batch-1 runner (concurrency 2): both users advance every round instead of taking
turns. One round = draft pass of user 0, draft pass of user 1 (the batch-1 drafter, pointed at each user's drafter
cache ring and inputs), one 8-row verify pass of both blocks (FusedVerify users=2: rows 0-3 user 0's [last, d1 .. d3],
rows 4-7 user 1's), then each user's drafter context pass. The verify pass's argmax merge computes each user's
acceptance on device and writes each user's next draft / context inputs into that user's tensors, so rounds chain on
the device like the one-user runner's.

A user's drafter state lives in the drafter's caches, reached through the drafter page table (a ring of RING blocks per
user, as in dflash/vllm_batched.py), so switching users is pointing the drafter at that user's page table and input
tensors (the programs take their buffers' addresses as runtime arguments).

DFLASH_B2_R8=1 also builds the 8-rows-per-user round (round_pass_r8): both users' draft passes write their whole
[last, d1 .. d7] blocks into a 16-row verify (FusedVerify users=2, rows=16: rows 0-7 user 0, 8-15 user 1), then each
user's drafter context pass over its 8 rows (two 8-row context buffers, set_context_halves). The 16-row merge has no
device acceptance (as the 16-row lookup verify): the host reads [16 block tokens, 16 argmaxes], decides each user's
acceptance and writes the next round's inputs (set_round_r8), including the context positions of all 8 rows (the rows
past the accepted length sit past every later drafter bound until accepted rows overwrite them). With the 16-row lookup
verify built (DFLASH_B1_LOOK16 / DFLASH_B1_K15) the 16-row two-user verify is a view of it (its buffers, no new resident
L1; DFLASH_B2_R8_OWN=1: its own buffers instead)."""

import copy
import os
import time

import os

import torch

import ttnn

from .verify import FusedVerify

RING = int(
    __import__("os").environ.get(
        "DFLASH_RING", str(int(__import__("os").environ.get("GPT_OSS_DFLASH_WINDOW", "1024")) // 64 + 8)
    )
)  # drafter cache blocks per user (window / 64 + 8: 24 at the 1024 window; matches vllm_batched.RING)
NAMES = ("t_toks", "t_pos", "t_rot", "t_bound", "t_cpos", "t_crot")
# (DFLASH_B2_JOINT) one drafter pass for both users: rows 4 u .. 4 u + 3 = user u's 4-row block (dflash/fused_draft.py)
JOINT = os.environ.get("DFLASH_B2_JOINT", "0") == "1"
R = 4  # verify rows per user
R8_ROWS = 8  # (DFLASH_B2_R8) verify rows per user of the 16-row round


class TwoUserRunner:
    def __init__(self, runner, rings=(0, 1)):
        """runner: a DFlashRunner (dflash/runner.py) whose drafter has a window (RING blocks hold it); rings: the drafter
        cache rings of the two users."""
        self.r = r = runner
        d = r.draft
        assert d.block >= R and d.window and d.window + d.block <= RING * d.block_size
        self.v2 = FusedVerify(r.model, r.page_table, r.verify.kv_cache, rows=2 * R, capture_layers=d.target_layer_ids,
                              users=2, share=r.verify)  # fmt: skip
        self.v2.set_context_buffer(r.fused.ctx_buf, r.fused.ctx_split)
        # the prefill ops fit their circular buffers below the two-user verify pass's resident L1 too (DFlashRunner)
        mesh = r.model.mesh_device
        r.model.set_prefill_l1_end(mesh.lowest_occupied_compute_l1_address() or 0)
        rep = ttnn.ReplicateTensorToMesh(d.mesh_device)
        self.base = {k: getattr(d, k) for k in NAMES + ("page_table", "user_table")}
        self.inp = []
        for u in range(2):
            t = {}
            for k in NAMES:
                src = self.base[k]
                t[k] = ttnn.from_torch(torch.zeros(tuple(src.shape), dtype=torch.int32), dtype=src.dtype,
                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=d.mesh_device,
                                       memory_config=src.memory_config(), mesh_mapper=rep)  # fmt: skip
            row = (rings[u] * RING + torch.arange(d.num_blocks) % RING).int()
            t["page_table"] = ttnn.from_torch(row[None].repeat(int(self.base["page_table"].shape[0]), 1),
                                              dtype=ttnn.int32, device=d.mesh_device, mesh_mapper=rep)  # fmt: skip
            t["user_table"] = row[None]  # (host: the drafter's prompt context writes through it)
            self.inp.append(t)
        self.jinp = None
        if JOINT:  # (DRAM, like the drafter's own inputs: no resident L1)
            t = {}
            for k in NAMES:
                src = self.base[k]
                t[k] = ttnn.from_torch(torch.zeros(tuple(src.shape), dtype=torch.int32), dtype=src.dtype,
                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=d.mesh_device,
                                       memory_config=src.memory_config(), mesh_mapper=rep)  # fmt: skip
            n_ = int(self.base["page_table"].shape[0])
            t["page_table"] = ttnn.from_torch(self._joint_rows([self.inp[u]["user_table"][0] for u in range(2)], n_),
                                              dtype=ttnn.int32, device=d.mesh_device, mesh_mapper=rep)  # fmt: skip
            t["user_table"] = self.inp[0]["user_table"]
            self.jinp = t
            r.fused.enable_joint()
        self.v2.accept = (d.mask_token_id, [self.v2.pos] + [self.inp[u][k] for u in range(2) for k in NAMES]
                          + ([self.jinp[k] for k in NAMES[:4]] if self.jinp is not None else []), d.block)  # fmt: skip
        self.trace = None
        self.tlook8 = {}  # (DFLASH_B2_R8_LOOK) mask -> trace of round_pass_r8_look
        self.tlook = {}  # (DFLASH_B2_LOOK) (user 0 lookup, user 1 lookup) -> trace of round_pass_look
        self.v8 = self.ctx_b = self.trace8 = None  # (DFLASH_B2_R8)
        self.r8_view = False
        self.dead = None

    def build_r8(self):
        """(DFLASH_B2_R8) build the 16-row two-user verify with all its L1 in dead space (after the 8-row two-user
        verify's sharing and compile pass, so every dead-space owner is a settled resident buffer), compile it."""
        mesh = self.r.model.mesh_device
        if True:
            low0 = mesh.lowest_occupied_compute_l1_address()
            from .deadspace import DeadSpace

            from .deadspace import leftover

            self.dead = DeadSpace(mesh)
            before = self.dead.live()
            with self.dead.capture("r8 verify"):
                self._init_r8()
            new = set(self.dead.live()) - set(before)
            n_tree = self.dead.relocate_tree([self, self.r], new, "r8 verify (tree)")
            low1 = mesh.lowest_occupied_compute_l1_address()
            from loguru import logger

            logger.info(f"gpt-oss batched DFlash: DFLASH_B2_R8 tree relocation moved {n_tree}; left after build: "
                        f"{leftover(self.dead, before)}")  # fmt: skip
            self._r8_before = before

            logger.info(f"gpt-oss batched DFlash: DFLASH_B2_R8 16-row two-user verify: {self.dead.moved} L1 buffers in "
                        f"dead space, kept {self.dead.kept}, lowest resident L1 {low0} -> {low1}")  # fmt: skip
            self._r8_low = (low0, low1)

    def first_pass_r8(self):
        """(DFLASH_B2_R8) the 16-row round's first (eager) pass, after its inputs are seeded: compiles it, its lazily
        built L1 buffers into dead space too; checks the resident L1 floor did not move."""
        mesh = self.r.model.mesh_device
        low0, low1 = self._r8_low
        from loguru import logger

        if True:
            from .deadspace import leftover

            snap = self.dead.live()
            with self.dead.capture("r8 first pass"):
                self.round_pass_r8()  # (compiles it, its lazily built buffers into dead space too)
            ttnn.synchronize_device(mesh)
            new = set(self.dead.live()) - set(snap)
            n_tree = self.dead.relocate_tree([self, self.r], new, "r8 first pass (tree)")
            logger.info(f"gpt-oss batched DFlash: DFLASH_B2_R8 first pass tree relocation moved {n_tree}; left: "
                        f"{leftover(self.dead, self._r8_before)}")  # fmt: skip
            low2 = mesh.lowest_occupied_compute_l1_address()
            logger.info(f"gpt-oss batched DFlash: DFLASH_B2_R8 after its first pass: {self.dead.moved} in dead space, "
                        f"kept {self.dead.kept}, lowest resident L1 {low2}, owners {self.dead.check()}")  # fmt: skip
            assert (
                low2 == low0 or os.environ.get("DFLASH_B2_R8_LOWOK") == "1"
            ), f"DFLASH_B2_R8 lowered the resident L1 floor {low0} -> {low1} -> {low2} (prefill configs would change)"

    def _init_r8(self):
        """(DFLASH_B2_R8) the 16-row two-user verify: its own FusedVerify (rows 16, users 2) sharing the 8-row verify's
        weights and mask library, with its own boundary, partial and receive slots (all placed in dead L1 by the
        caller), and a second drafter context buffer for user 1."""
        r, d = self.r, self.r.draft
        assert d.block == R8_ROWS, "DFLASH_B2_R8: the drafter drafts 8-row blocks"
        mesh = r.model.mesh_device
        rep = ttnn.ReplicateTensorToMesh(mesh)
        from .block_attention import BlockAttention

        BlockAttention._shared_mask_libs.setdefault(id(mesh), r.verify.block_attn.mask_lib)
        # receive slots: views at the 8-row verify boundary's slot addresses (its helpers (0..3, 2) hold the same
        # ring x 6 pages per core; the 16-row helpers (0..2, 4..8, 2) share them where they overlap, the two boundaries
        # never run at once, and on the other helpers that range is dead)
        from ..fused_decode.boundary import shared_helper_slots
        from .verify import LOOK16_HELPERS

        b8 = r.verify.boundary
        if self.dead is not None:
            self.dead.pause = True
        slots = shared_helper_slots(mesh, r.model.hf_config.hidden_size, LOOK16_HELPERS, mesh.shape[1], 6)
        if self.dead is not None:
            self.dead.pause = False
        for name, t in list(slots.items()):
            own = b8.sites[name][0]
            assert tuple(own.memory_config().shard_spec.shape) == tuple(t.memory_config().shard_spec.shape), (
                "DFLASH_B2_R8: 8-row boundary slot shard differs",
                own.memory_config().shard_spec.shape,
            )
            sz = int(t.memory_config().shard_spec.shape[0]) * int(t.memory_config().shard_spec.shape[1]) * 2
            v_ = t.experimental_view_at_address(own.buffer_address())
            ttnn.copy_host_to_device_tensor(t.cpu(), v_)
            ttnn.deallocate(t)
            if self.dead is not None:
                self.dead.reserve({h for h in LOOK16_HELPERS}, own.buffer_address(), sz)
            slots[name] = v_
        v = FusedVerify(r.model, r.page_table, r.verify.kv_cache, rows=2 * R8_ROWS, capture_layers=d.target_layer_ids,
                        users=2, share=r.verify, ba_shared_mask_lib=True, own_partial=True, boundary_slots=slots,
                        act_dram=os.environ.get("DFLASH_B2_R8_ACT_L1", "0") != "1")  # fmt: skip
        buf = r.fused.ctx_buf
        self.ctx_b = ttnn.from_torch(torch.zeros(list(buf.shape)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=mesh, memory_config=buf.memory_config(), mesh_mapper=rep)  # fmt: skip
        v.set_context_halves(buf, self.ctx_b, r.fused.ctx_split)
        assert v.M == 2 * R8_ROWS and v.U == 2 and v.accept is None
        self.v8 = v

    @staticmethod
    def _joint_rows(rows2, n):
        """(DFLASH_B2_JOINT) the joint page table: rows 0 .. 3 user 0's, 4 .. n - 1 user 1's."""
        return torch.stack([rows2[0] if r < 4 else rows2[1] for r in range(n)]).int()

    def use_joint(self):
        """(DFLASH_B2_JOINT) point the drafter at the joint inputs (both users' 4-row blocks)."""
        d = self.r.draft
        for k, t in self.jinp.items():
            setattr(d, k, t)

    def use(self, u):
        """Point the drafter at user u's cache ring and inputs (None: the runner's own)."""
        d = self.r.draft
        for k, t in (self.base if u is None else self.inp[u]).items():
            setattr(d, k, t)

    def prefill(self, u, prompt_ids, page_table):
        """User u's target prefill (into its KV pages) and drafter prompt context (into its ring)."""
        r = self.r
        r.page_table = page_table.reshape(1, -1)
        self.use(u)
        try:
            return r._prefill(prompt_ids)
        finally:
            self.use(None)

    def set_draft_tables(self, phys):
        """Point user u's drafter page table at drafter cache ring phys[u] (dflash/vllm_batched.py: a request's slot)."""
        d = self.r.draft
        rep = ttnn.ReplicateTensorToMesh(d.mesh_device)
        for u in range(2):
            row = (phys[u] * RING + torch.arange(d.num_blocks) % RING).int()
            self.inp[u]["user_table"] = row[None]
            dst = self.inp[u]["page_table"]
            host = ttnn.from_torch(row[None].repeat(int(dst.shape[0]), 1), dtype=ttnn.int32, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(host, dst)
        if self.jinp is not None:
            dst = self.jinp["page_table"]
            rows_ = self._joint_rows([self.inp[u]["user_table"][0] for u in range(2)], int(dst.shape[0]))
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(rows_, dtype=ttnn.int32, mesh_mapper=rep), dst)

    def set_target_tables(self, page_tables):
        """The verify pass's page-table rows: user u's target row page_tables[u] at block rows 4 u .. 4 u + 3."""
        v = self.v2
        pt = torch.stack([page_tables[r // R].reshape(-1).int() for r in range(v.M)])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pt, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh)),
                                        v.page_table)  # fmt: skip

    def set_round(self, lasts, starts):
        """A round's inputs from the host: user u's block [lasts[u], mask ..] at positions starts[u] .. (later rounds
        of the same two users: written on device by the verify pass)."""
        d, v = self.r.draft, self.v2
        B, ROWS = d.block, int(self.base["t_toks"].shape[-1])
        for u in range(2):
            vals = {
                "t_toks": [lasts[u]] + [d.mask_token_id] * (ROWS - 1),
                "t_pos": [starts[u] + i for i in range(B)] + [-1] * (ROWS - B),
                "t_rot": [starts[u] + i for i in range(B)] + [0] * (ROWS - B),
                "t_bound": [starts[u] + B - 1] * B + [-1] * (ROWS - B),
            }
            for k, vals_k in vals.items():
                dst = self.inp[u][k]
                ttnn.copy_host_to_device_tensor(d._host_rows(vals_k, dst.dtype, tuple(dst.shape)), dst)
        if self.jinp is not None:  # (DFLASH_B2_JOINT) rows 4 u .. 4 u + 3: user u's 4-row block, bound at its 4th row
            jv = {
                "t_toks": [
                    (lasts[r // 4] if r % 4 == 0 else d.mask_token_id) if r < 8 else d.mask_token_id
                    for r in range(ROWS)
                ],
                "t_pos": [starts[r // 4] + r % 4 if r < 8 else -1 for r in range(ROWS)],
                "t_rot": [starts[r // 4] + r % 4 if r < 8 else 0 for r in range(ROWS)],
                "t_bound": [starts[r // 4] + 3 if r < 8 else -1 for r in range(ROWS)],
            }
            for k, vals_k in jv.items():
                dst = self.jinp[k]
                ttnn.copy_host_to_device_tensor(d._host_rows(vals_k, dst.dtype, tuple(dst.shape)), dst)
        pos = torch.tensor([starts[r // R] + r % R for r in range(v.M)], dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh)),
                                        v.pos)  # fmt: skip

    def set_inputs(self, page_tables, lasts, starts):
        """The first round's inputs (target page tables, blocks and positions; the drafter rings stay as they are)."""
        self.set_target_tables(page_tables)
        self.set_round(lasts, starts)

    def set_target_tables_r8(self, page_tables):
        """(DFLASH_B2_R8) the 16-row verify's page-table rows: user u's target row at rows 8 u .. 8 u + 7."""
        v = self.v8
        pt = torch.stack([page_tables[r // R8_ROWS].reshape(-1).int() for r in range(v.M)])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pt, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh)),
                                        v.page_table)  # fmt: skip

    def set_round_r8(self, lasts, starts):
        """(DFLASH_B2_R8) a 16-row round's inputs, all from the host (no device acceptance): user u's drafter block
        [lasts[u], mask ..] at positions starts[u] .. starts[u] + 7, its context pass over the same 8 positions, and the
        verify rows' positions. 13 host writes (set_round: 9)."""
        d, v = self.r.draft, self.v8
        B, ROWS = d.block, int(self.base["t_toks"].shape[-1])
        for u in range(2):
            blk = [starts[u] + i for i in range(B)]
            t = self.inp[u]
            vals = {
                "t_toks": [lasts[u]] + [d.mask_token_id] * (ROWS - 1),
                "t_pos": blk + [-1] * (ROWS - B),
                "t_rot": blk + [0] * (ROWS - B),
                "t_bound": [starts[u] + B - 1] * B + [-1] * (ROWS - B),
            }
            host = {k: d._host_rows(x, t[k].dtype, tuple(t[k].shape)) for k, x in vals.items()}
            # the context positions / RoPE rows equal the block's (same dtype and shape: one host tensor each)
            assert t["t_cpos"].dtype == t["t_pos"].dtype and tuple(t["t_cpos"].shape) == tuple(t["t_pos"].shape)
            assert t["t_crot"].dtype == t["t_rot"].dtype and tuple(t["t_crot"].shape) == tuple(t["t_rot"].shape)
            host["t_cpos"], host["t_crot"] = host["t_pos"], host["t_rot"]
            for k, h in host.items():
                ttnn.copy_host_to_device_tensor(h, t[k])
        pos = torch.tensor([starts[r // R8_ROWS] + r % R8_ROWS for r in range(v.M)], dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh)),
                                        v.pos)  # fmt: skip

    def round_pass_r8(self):
        """(DFLASH_B2_R8) both users' draft passes (8 rows each into the 16-row verify's token input), the 16-row verify
        (its argmax merge: [16 block tokens, 16 argmaxes], host acceptance), the 8-row pad of the shared boundary
        partial zeroed (as after the 16-row lookup verify), then each user's drafter context pass over its 8 rows."""
        r, f, v = self.r, self.r.fused, self.v8
        for u in range(2):
            self.use(u)
            f.forward(tokens_out=v.tokens, out_rows=R8_ROWS, out_off=R8_ROWS * u)
        self.use(None)
        v.forward()
        r._zero_partial(device=True)
        keep = f.ctx_buf
        try:
            for u in range(2):
                self.use(u)
                f.ctx_buf = self.ctx_b if u else keep
                f.context()
        finally:
            f.ctx_buf = keep
            self.use(None)

    def round_pass_r8_look(self, mask):
        """(DFLASH_B2_R8_LOOK) round_pass_r8 where user u with mask[u] verifies host-written lookup tokens
        (set_look_tokens_r8: [anchor, 7 lookup tokens] in its 8 verify rows) and skips its draft pass."""
        r, f, v = self.r, self.r.fused, self.v8
        for u in range(2):
            if not mask[u]:
                self.use(u)
                f.forward(tokens_out=v.tokens, out_rows=R8_ROWS, out_off=R8_ROWS * u)
        self.use(None)
        v.forward()
        r._zero_partial(device=True)
        keep = f.ctx_buf
        try:
            for u in range(2):
                self.use(u)
                f.ctx_buf = self.ctx_b if u else keep
                f.context()
        finally:
            f.ctx_buf = keep
            self.use(None)

    def set_look_tokens_r8(self, block):
        """(DFLASH_B2_R8_LOOK) all 16 verify-input tokens from the host (a drafted user's rows are rewritten by its
        draft pass)."""
        t = ttnn.from_torch(
            torch.tensor(block, dtype=torch.int32).reshape(1, -1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.v8.mesh),
        )
        ttnn.copy_host_to_device_tensor(t, self.v8.tokens)

    def _lev_params(self):
        """(DFLASH_SAMPLE_LEV) the two-user verify's sampling parameters (user u's at words 4 u ..)."""
        ag = getattr(self.v2, "argmax_gather", None)
        return getattr(ag, "params", None) if getattr(ag, "lev", False) else None

    def round_pass(self):
        f = self.r.fused
        if self.jinp is not None:  # (DFLASH_B2_JOINT) one draft pass for both users
            self.use_joint()
            f.forward(tokens_out=self.v2.tokens, joint=True, lev_params=self._lev_params())
        else:
            for u in range(2):
                self.use(u)
                f.forward(tokens_out=self.v2.tokens, out_rows=R, out_off=R * u, lev_params=self._lev_params())
        self.v2.forward()
        for u in range(2):
            self.use(u)
            f.context()
        self.use(None)

    def round_pass_look(self, mask):
        """(DFLASH_B2_LOOK) a two-user round where user u with mask[u] verifies host-written lookup tokens
        (set_look_tokens: [anchor, 3 lookup tokens] in its 4 verify rows) and skips its draft pass."""
        f = self.r.fused
        for u in range(2):
            if not mask[u]:
                self.use(u)
                f.forward(tokens_out=self.v2.tokens, out_rows=R, out_off=R * u, lev_params=self._lev_params())
        self.v2.forward()
        for u in range(2):
            self.use(u)
            f.context()
        self.use(None)

    def set_look_tokens(self, block):
        """(DFLASH_B2_LOOK) all 8 verify-input tokens from the host (a drafted user's rows are rewritten by its
        draft pass)."""
        t = ttnn.from_torch(
            torch.tensor(block, dtype=torch.int32).reshape(1, -1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.v2.mesh),
        )
        ttnn.copy_host_to_device_tensor(t, self.v2.tokens)

    def capture(self):
        mesh = self.r.model.mesh_device
        self.release()
        self.round_pass()  # compile
        self.trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        self.round_pass()
        ttnn.end_trace_capture(mesh, self.trace, cq_id=0)
        if os.environ.get("DFLASH_B2_LOOK", "0") == "1":
            for m in ((True, False), (False, True), (True, True)):
                self.round_pass_look(m)  # compile
                t = ttnn.begin_trace_capture(mesh, cq_id=0)
                self.round_pass_look(m)
                ttnn.end_trace_capture(mesh, t, cq_id=0)
                self.tlook[m] = t
        if self.v8 is not None:  # (DFLASH_B2_R8)
            from loguru import logger

            looks = (
                ((True, False), (False, True), (True, True)) if os.environ.get("DFLASH_B2_R8_LOOK", "0") == "1" else ()
            )
            low0 = mesh.lowest_occupied_compute_l1_address()
            ttnn.synchronize_device(mesh)
            snap = set(self.dead.live())
            with self.dead.capture("r8 compile"):
                self.round_pass_r8()  # compile (lazily built buffers into dead space too)
                for m in looks:
                    self.round_pass_r8_look(m)
            ttnn.synchronize_device(mesh)
            new = set(self.dead.live()) - snap
            n_tree = self.dead.relocate_tree([self, self.r], new, "r8 capture (tree)") if new else 0
            low1 = mesh.lowest_occupied_compute_l1_address()
            logger.info(f"gpt-oss batched DFlash: DFLASH_B2_R8 capture compile: {len(new)} new L1 buffers, tree moved "
                        f"{n_tree}, lowest resident L1 {low0} -> {low1}")  # fmt: skip
            self.trace8 = ttnn.begin_trace_capture(mesh, cq_id=0)
            self.round_pass_r8()
            ttnn.end_trace_capture(mesh, self.trace8, cq_id=0)
            if looks:
                for m in looks:
                    t = ttnn.begin_trace_capture(mesh, cq_id=0)
                    self.round_pass_r8_look(m)
                    ttnn.end_trace_capture(mesh, t, cq_id=0)
                    self.tlook8[m] = t

    def release(self):
        if self.trace is not None:
            ttnn.synchronize_device(self.r.model.mesh_device)
            ttnn.release_trace(self.r.model.mesh_device, self.trace)
        self.trace = None
        if self.tlook:
            ttnn.synchronize_device(self.r.model.mesh_device)
            for t in self.tlook.values():
                ttnn.release_trace(self.r.model.mesh_device, t)
        self.tlook = {}
        if self.trace8 is not None:
            ttnn.synchronize_device(self.r.model.mesh_device)
            ttnn.release_trace(self.r.model.mesh_device, self.trace8)
        self.trace8 = None
        if getattr(self, "tlook8", None):
            ttnn.synchronize_device(self.r.model.mesh_device)
            for t in self.tlook8.values():
                ttnn.release_trace(self.r.model.mesh_device, t)
        self.tlook8 = {}

    @staticmethod
    def accepted(block, post, R=R):
        """Per user: the round's new tokens (accepted drafts + the target's next token)."""
        out = []
        for u in range(2):
            d, p = block[R * u + 1 : R * u + R], post[R * u : R * u + R]
            k = 0
            while k < R - 1 and d[k] == p[k]:
                k += 1
            out.append(d[:k] + [p[k]])
        return out

    def generate_r8(self, page_tables, lasts, starts, max_new_tokens):
        """(DFLASH_B2_R8, tests) generate with 16-row rounds only: per round the host writes the inputs, runs the round
        (traced once captured), reads [16 block tokens, 16 argmaxes] and accepts. Returns (tokens, accepted counts,
        wall times) like generate."""
        assert self.v8 is not None, "DFLASH_B2_R8=1"
        self.set_target_tables_r8(page_tables)
        mesh = self.r.model.mesh_device
        toks = [[lasts[0]], [lasts[1]]]
        last, pos = list(lasts), list(starts)
        accept, times = [], []
        t = time.perf_counter()
        while min(map(len, toks)) < max_new_tokens:
            self.set_round_r8(last, pos)
            if self.trace8 is None:
                self.round_pass_r8()
            else:
                ttnn.execute_trace(mesh, self.trace8, cq_id=0, blocking=False)
            res = ttnn.to_torch(ttnn.get_device_tensors(self.v8.result.cpu())[0]).reshape(-1).long().tolist()
            M = self.v8.M
            for u in range(2):
                assert (
                    res[R8_ROWS * u] == last[u]
                ), f"16-row two-user round: user {u} anchor {res[R8_ROWS * u]} != {last[u]}"
            new = self.accepted(res[:M], res[M : 2 * M], R8_ROWS)
            for u in range(2):
                toks[u] += new[u]
                pos[u] += len(new[u])
                last[u] = new[u][-1]
            accept.append([len(n) for n in new])
            now = time.perf_counter()
            times.append(now - t)
            t = now
        return toks, accept, times

    def generate(self, page_tables, lasts, starts, max_new_tokens):
        """Both users' tokens (each starting with lasts[u], the prefill's next token) and per-round accepted counts and
        wall times. Eager without a captured trace, traced (the next round queued before reading this one) with."""
        self.set_inputs(page_tables, lasts, starts)
        toks = [[lasts[0]], [lasts[1]]]
        accept, times = [], []
        mesh = self.r.model.mesh_device
        t = time.perf_counter()

        def launch():
            if self.trace is None:
                self.round_pass()
                return self.v2.result.cpu(), None
            ttnn.execute_trace(mesh, self.trace, cq_id=0, blocking=False)
            return self.v2.result.cpu(blocking=False), ttnn.record_event(mesh, 0)

        pending = [launch()]
        while pending:
            if self.trace is not None and len(pending) == 1 and min(map(len, toks)) + R < max_new_tokens:
                pending.append(launch())
            host, event = pending.pop(0)
            if event is not None:
                ttnn.event_synchronize(event)
            res = ttnn.to_torch(ttnn.get_device_tensors(host)[0]).reshape(-1).long().tolist()
            new = self.accepted(res[: 2 * R], res[2 * R : 4 * R])
            for u in range(2):
                toks[u] += new[u]
            accept.append([len(n) for n in new])
            now = time.perf_counter()
            times.append(now - t)
            t = now
            if min(map(len, toks)) >= max_new_tokens:
                break
            if not pending:
                pending.append(launch())
        if pending:
            ttnn.synchronize_device(mesh)
        return toks, accept, times
