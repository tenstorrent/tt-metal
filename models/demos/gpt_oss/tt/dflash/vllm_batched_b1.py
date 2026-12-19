# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The batch-1 and two-user round paths (DFLASH_B1, DFLASH_B2): the batch-1 runner's page / drafter / sliding tables
(DFLASH_B1TAB, DFLASH_B1STAGE), launching batch-1 rounds (one by one or staged), launching and collecting two-user
rounds."""

import time

import torch
from loguru import logger

import ttnn

from .vllm import K, RetainedProposal
from .vllm_batched_config import (
    B1_DEVIN,
    B1_ROWS,
    B1_V4,
    B1_V4_T,
    B1TAB,
    B2_DEVIN,
    LOOKUP,
    RING,
    SAMPLE,
    SWR,
    TABSTAT,
    USERS,
)


class _B1Mixin:
    """GptOssBatchedDFlashForCausalLM (vllm_batched.py) methods: the batch-1 and two-user rounds."""

    def _b1tab_alloc(self):
        v, d = self._b1.verify, self._b1.draft
        rep_ = lambda m: ttnn.ReplicateTensorToMesh(m)
        dev = lambda x, like, m: ttnn.from_torch(x.contiguous(), dtype=ttnn.int32, layout=like.layout, device=m,
                                                 memory_config=like.memory_config(), mesh_mapper=rep_(m))  # fmt: skip
        assert tuple(v.page_table.shape)[-2:] == (v.M, self._dflash_pt_width), (v.page_table.shape, v.M)
        zero = torch.zeros(v.M, self._dflash_pt_width, dtype=torch.int32)
        self._b1tab_pt = [dev(zero, v.page_table, v.mesh) for _ in range(USERS)]
        self._b1tab_ptm = [None] * USERS
        nr = int(d.page_table.shape[0])
        self._b1tab_dt = [dev((p * RING + torch.arange(d.num_blocks) % RING).int()[None].repeat(nr, 1), d.page_table,
                              d.mesh_device) for p in range(USERS + 1)]  # fmt: skip
        self._b1tab_sw = None
        if SWR and getattr(self, "_swr", None) is not None:
            self._b1tab_sw = [dev(self._swr.rows[p].reshape(1, -1).repeat(v.M, 1).int(), v.swa_page_table, v.mesh)
                              for p in range(int(self._swr.rows.shape[0]))]  # fmt: skip
        ttnn.synchronize_device(v.mesh)
        logger.info(
            f"gpt-oss batched DFlash: DFLASH_B1TAB {USERS} verify tables {tuple(v.page_table.shape)}, "
            f"{USERS + 1} drafter tables {tuple(d.page_table.shape)}, "
            f"{0 if self._b1tab_sw is None else len(self._b1tab_sw)} sliding tables"
        )

    def _tabstat(self, k, t):
        z = self._lstat.setdefault(k, [0, 0.0])
        z[0] += 1
        z[1] += (time.perf_counter() - t) * 1e3

    def _b1_swa(self, p):
        if not SWR or getattr(self, "_b1_swp", None) == p:
            return
        v = self._b1.verify
        t_ = time.perf_counter()
        if B1TAB and getattr(self, "_b1tab_sw", None) is not None and p < len(self._b1tab_sw):
            ttnn.copy(self._b1tab_sw[p], v.swa_page_table)
            self._b1_swp = p
            self._tabstat("tab_swc", t_)
            return
        host = ttnn.from_torch(self._swr.rows[p].reshape(1, -1).repeat(v.M, 1), dtype=ttnn.int32,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, v.swa_page_table)
        self._b1_swp = p
        if TABSTAT:
            self._tabstat("tab_sw", t_)

    def _b1_page_table(self, row, u=None):
        if self._b1_pt is not None and torch.equal(row, self._b1_pt):
            return
        v = self._b1.verify
        self._b1_pt = row.clone()
        t_ = time.perf_counter()
        if B1TAB and u is not None and getattr(self, "_b1tab_pt", None) is not None and u < len(self._b1tab_pt):
            m_ = self._b1tab_ptm[u]
            if m_ is None or not torch.equal(row, m_):  # (the row's own table: rewritten when vLLM adds a block)
                host = ttnn.from_torch(row.reshape(1, -1).int().repeat(v.M, 1), dtype=ttnn.int32,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, self._b1tab_pt[u])
                self._b1tab_ptm[u] = row.clone()
                self._tabstat("tab_ptw", t_)
                t_ = time.perf_counter()
            ttnn.copy(self._b1tab_pt[u], v.page_table)
            self._tabstat("tab_ptc", t_)
            return
        host = ttnn.from_torch(row.reshape(1, -1).int().repeat(v.M, 1), dtype=ttnn.int32,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, v.page_table)
        if TABSTAT:
            self._tabstat("tab_pt", t_)

    def _b1_draft_table(self, phys):
        """Point the batch-1 drafter at drafter cache phys: logical block b at physical phys * RING + b % RING."""
        if self._b1_dt == phys:
            return
        d = self._b1.draft
        self._b1_dt = phys
        t_ = time.perf_counter()
        if B1TAB and getattr(self, "_b1tab_dt", None) is not None and phys < len(self._b1tab_dt):
            ttnn.copy(self._b1tab_dt[phys], d.page_table)
            self._tabstat("tab_dtc", t_)
            return
        row = (phys * RING + torch.arange(d.num_blocks) % RING).int()
        host = ttnn.from_torch(row[None].repeat(int(d.page_table.shape[0]), 1), dtype=ttnn.int32,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(d.mesh_device))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, d.page_table)
        if TABSTAT:
            self._tabstat("tab_dt", t_)

    def _dl_b1(self, us):
        """(DFLASH_DEV_LOOK) rows run batch-1 / two-user rounds: their host gate state moves on without the device's."""
        if self._dlh is not None:
            self._dlh.st_stale.update(self._phys[u] for u in us)

    def _b1stage_alloc(self):
        """(r1x B1STAGE) B1_ROWS - 1 staging sets of the batch-1 round's host-written inputs (same specs as the inputs);
        one eager copy of each into its input compiles the copies (the seed pass rewrites the inputs after)."""
        r = self._b1
        v, d = r.verify, r.draft
        rep_ = ttnn.ReplicateTensorToMesh(v.mesh)
        live = dict(toks=d.t_toks, dpos=d.t_pos, rot=d.t_rot, bound=d.t_bound, vpos=v.pos, tok=v.tokens)

        def like(t):
            return ttnn.from_torch(
                torch.zeros(tuple(t.shape), dtype=torch.int32),
                dtype=t.dtype,
                layout=t.layout,
                device=v.mesh,
                memory_config=t.memory_config(),
                mesh_mapper=rep_,
            )

        self._b1stage_live = live
        self._b1stage = [{k: like(t) for k, t in live.items()} for _ in range(max(1, B1_ROWS - 1))]
        for k, t in live.items():
            ttnn.copy(self._b1stage[0][k], t)
        ttnn.synchronize_device(v.mesh)
        logger.info(
            f"gpt-oss batched DFlash: DFLASH_B1STAGE {len(self._b1stage)} staging sets "
            f"{ {k: tuple(t.shape) for k, t in live.items()} }"
        )

    def _b1tab_refresh(self, u):
        """(r1x B1STAGE) row u's device page table rewritten now if vLLM changed it (the round's copy comes later)."""
        row = self._pt[u]
        m_ = self._b1tab_ptm[u]
        if m_ is None or not torch.equal(row, m_):
            v = self._b1.verify
            t_ = time.perf_counter()
            host = ttnn.from_torch(row.reshape(1, -1).int().repeat(v.M, 1), dtype=ttnn.int32,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
            ttnn.copy_host_to_device_tensor(host, self._b1tab_pt[u])
            self._b1tab_ptm[u] = row.clone()
            self._tabstat("tab_ptw", t_)

    def _launch_b1_staged(self, rows):
        """(r1x B1STAGE) the batch-1 rounds of 2+ live rows: all host work and writes first (the device is idle after the
        collect), then per round: table copies, staging copies (rounds 2..), the trace. Same inputs as _launch_b1."""
        from .draft import ROWS as DR_

        r = self._b1
        v, d = r.verify, r.draft
        dv = self._b1_dev
        first = None
        self._dl_b1(rows)
        if (
            B1_DEVIN
            and dv is not None
            and dv[0] in rows
            and (int(rows[dv[0]][0]), int(rows[dv[0]][1])) == tuple(dv[1:])
        ):
            first = dv[0]  # (the device already holds its inputs: no writes)
        us = ([first] if first is not None else []) + [u for u in sorted(rows) if u != first]
        rep_ = ttnn.ReplicateTensorToMesh(v.mesh)
        plans = []
        for k, u in enumerate(us):
            anchor, pos = int(rows[u][0]), int(rows[u][1])
            self._b1tab_refresh(u)
            self._shadow = None
            look = self._lookup(u, anchor, pos) if LOOKUP and r.lookup_trace is not None else None
            pl = dict(u=u, anchor=anchor, pos=pos, look=look, lsrc=self._lsrc, shadow=self._shadow, k=k)
            self._shadow = None
            if k > 0:
                st = self._b1stage[k - 1]
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(
                        torch.arange(pos, pos + v.M, dtype=torch.int32), dtype=ttnn.int32, mesh_mapper=rep_
                    ),
                    st["vpos"],
                )
                if look is not None:
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(
                            torch.tensor([anchor] + list(look), dtype=torch.int32).reshape(1, -1),
                            dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=rep_,
                        ),
                        st["tok"],
                    )
                else:
                    B = d.block
                    ttnn.copy_host_to_device_tensor(
                        d._host_rows([anchor] + [d.mask_token_id] * (DR_ - 1), ttnn.uint32, (1, DR_)), st["toks"]
                    )
                    ttnn.copy_host_to_device_tensor(
                        d._host_rows([pos + i for i in range(B)] + [-1] * (DR_ - B), ttnn.int32), st["dpos"]
                    )
                    ttnn.copy_host_to_device_tensor(
                        d._host_rows([pos + i for i in range(B)] + [0] * (DR_ - B), ttnn.uint32, (1, DR_)), st["rot"]
                    )
                    ttnn.copy_host_to_device_tensor(
                        d._host_rows([pos + B - 1] * B + [-1] * (DR_ - B), ttnn.int32), st["bound"]
                    )
            plans.append(pl)
        subs = []
        mesh = v.mesh
        live = self._b1stage_live
        for pl in plans:
            u, anchor, pos, look, k = pl["u"], pl["anchor"], pl["pos"], pl["look"], pl["k"]
            self._b1_page_table(self._pt[u], u)
            self._b1_draft_table(self._phys[u])
            self._b1_swa(self._phys[u])
            self._samp_b1(u)
            own = k == 0 and B1_DEVIN and self._b1_dev == (u, anchor, pos)
            self._b1_dev = None
            self._b1_seq += 1
            self._bstats["rounds"] += 1
            t_l = time.perf_counter()
            if getattr(self, "_t_coll", None) is not None:
                kk_ = "crit_l" if look is not None else "crit_d"
                if t_l - self._t_coll < 0.02:
                    self._lstat[kk_] = self._lstat.get(kk_, 0.0) + (t_l - self._t_coll) * 1e3
                    self._lstat[kk_ + "n"] = self._lstat.get(kk_ + "n", 0) + 1
                self._t_coll = None
            if look is not None:
                if k == 0:
                    if not own:
                        v.set_positions(pos)
                    host, event = r._enqueue_lookup([anchor] + list(look))
                else:
                    st = self._b1stage[k - 1]
                    ttnn.copy(st["vpos"], live["vpos"])
                    ttnn.copy(st["tok"], live["tok"])
                    ttnn.execute_trace(mesh, r.lookup_trace, cq_id=0, blocking=False)
                    host, event = r._read_result(), ttnn.record_event(mesh, 0)
                subs.append((u, host, event, self._b1_seq, 1 + pl["lsrc"]))
                continue
            if k == 0:
                if not own:
                    d.set_draft_inputs(anchor, pos)
                    v.set_positions(pos)
            else:
                st = self._b1stage[k - 1]
                for nm in ("toks", "dpos", "rot", "bound", "vpos"):
                    ttnn.copy(st[nm], live[nm])
            sh = pl["shadow"]
            if sh is not None and sh[0] == u:
                self._shseq = (self._b1_seq, sh)
            self._bstats.setdefault("lane_rounds", {}).setdefault(1, 0)
            self._bstats["lane_rounds"][1] += 1
            host, event = r._enqueue_round()
            subs.append((u, host, event, self._b1_seq, False))
        self._lstat["stage"] = self._lstat.get("stage", 0) + 1
        return subs

    def _collect_b2(self, pending):
        """{row: RetainedProposal} of a two-user round (its event already waited for)."""
        from .two_user import R as R2

        res = ttnn.to_torch(ttnn.get_device_tensors(pending["host"])[0]).reshape(-1).long().tolist()
        out = {}
        for s_, u in enumerate(pending["b2"]):
            anchor, pos = pending["rows"][u]
            assert res[R2 * s_] == anchor, f"two-user DFlash round anchor {res[R2 * s_]} != {anchor} (row {u})"
            post = res[2 * R2 + R2 * s_ : 2 * R2 + R2 * s_ + R2]
            # R2 - 1 drafts, then valid ids that cannot match (acceptance stops at R2 - 1)
            drafts = res[R2 * s_ + 1 : R2 * s_ + R2] + [(post[-1] + 1) % 200000] * (K + 1 - R2)
            post = post + [post[-1]] * (K + 1 - R2)
            out[u] = RetainedProposal(anchor, pos, drafts, post)
            a = out[u].accepted() + 1
            self._lstat["b2r"] = self._lstat.get("b2r", 0) + 1
            self._lstat["b2a"] = self._lstat.get("b2a", 0) + a
            if u in (pending.get("look") or ()):  # (DFLASH_B2_LOOK) a lookup row's tokens
                self._lstat["b2la"] = self._lstat.get("b2la", 0) + a
        if B2_DEVIN and pending.get("seq2") is not None and pending["seq2"] == getattr(self, "_b2_seq", -1):
            self._b2_dev = tuple((u, *(int(x) for x in out[u].device_next())) for u in pending["b2"])
        return out

    def _b2_any_lookup(self, rows):
        """(r1x B2_GATE) each row's lookup for this round (kept for its batch-1 round); True if any row has one."""
        pre, anyl = {}, False
        for u in sorted(rows):
            a_, p_ = int(rows[u][0]), int(rows[u][1])
            self._shadow, self._lsrc = None, 0
            lk = self._lookup(u, a_, p_)
            pre[u] = ((a_, p_), lk, self._lsrc, self._shadow)
            anyl = anyl or lk is not None
        self._shadow = None
        self._lkpre = pre if anyl else None
        return anyl

    def _b2_pair(self, rows):
        """(r1x B2_3) two rows without a lookup draft this round (each row's lookup kept for its batch-1 round), or
        None."""
        pre, free = {}, []
        for u in sorted(rows):
            a_, p_ = int(rows[u][0]), int(rows[u][1])
            self._shadow, self._lsrc = None, 0
            lk = self._lookup(u, a_, p_) if LOOKUP and self._b1.lookup_trace is not None else None
            pre[u] = ((a_, p_), lk, self._lsrc, self._shadow)
            if lk is None:
                free.append(u)
        self._shadow = None
        self._lkpre = pre
        return tuple(free[:2]) if len(free) >= 2 else None

    def _lookup_pre(self, u, anchor, pos):
        """_lookup, or this step's precomputed result for row u (B2_GATE)."""
        pre = getattr(self, "_lkpre", None)
        if pre is not None and u in pre and pre[u][0] == (anchor, pos):
            _, lk, self._lsrc, self._shadow = pre.pop(u)
            return lk
        return self._lookup(u, anchor, pos)

    def _launch_b2(self, rows, look=None):
        """Queue one two-user round of the 2 live rows (inputs from the host). look: (DFLASH_B2_LOOK) {row: lookup
        tokens} of the rows that verify lookup tokens this round."""
        b2 = self._b2
        us = sorted(rows)
        self._dl_b1(us)
        tables = ([self._pt[u].clone() for u in us], [self._phys[u] for u in us])
        old = self._b2_tables
        if old is None or any(not torch.equal(a, b) for a, b in zip(tables[0], old[0])):
            b2.set_target_tables(tables[0])
        if old is None or tables[1] != old[1]:
            b2.set_draft_tables(tables[1])
            if SWR:  # (r1x) the sliding layers' ring rows: verify rows 4 u .. 4 u + 3 read user u's ring
                from .two_user import R as R2_

                v2_ = b2.v2
                sw_ = torch.stack([self._swr.rows[tables[1][r_ // R2_]].reshape(-1).int() for r_ in range(v2_.M)])
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(sw_, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(v2_.mesh)),
                    v2_.swa_page_table,
                )
        self._b2_tables = tables
        if SAMPLE:
            self._samp_apply(b2.v2, us)
        key_ = tuple((u, int(rows[u][0]), int(rows[u][1])) for u in us)
        dk_, self._b2_devk = getattr(self, "_b2_devk", None), None
        if B2_DEVIN and b2.trace is not None and dk_ is not None and dk_ == key_:
            self._lstat["b2devin"] = self._lstat.get("b2devin", 0) + 1
        else:
            b2.set_round([int(rows[u][0]) for u in us], [int(rows[u][1]) for u in us])
        self._b2_seq = getattr(self, "_b2_seq", 0) + 1
        self._b1_dev = None
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(2, 0)
        self._bstats["lane_rounds"][2] += 1
        mesh = self._b1.model.mesh_device
        if look:
            from .two_user import R as R2_

            blk, mask = [], []
            for u in us:
                lk = [int(t) for t in look.get(u, [])]
                if lk:
                    lk = (lk + [lk[-1]] * R2_)[: R2_ - 1]
                    blk += [int(rows[u][0])] + lk
                else:
                    blk += [int(rows[u][0])] * R2_
                mask.append(bool(lk))
            b2.set_look_tokens(blk)
            self._lstat["b2l"] = self._lstat.get("b2l", 0) + 1
            self._lstat["b2lu"] = self._lstat.get("b2lu", 0) + sum(mask)
            ttnn.execute_trace(mesh, b2.tlook[tuple(mask)], cq_id=0, blocking=False)
            host, event = b2.v2.result.cpu(blocking=False), ttnn.record_event(mesh, 0)
            return dict(
                rows=dict(rows),
                host=host,
                event=event,
                users=2,
                b2=us,
                t2=time.perf_counter(),
                seq2=self._b2_seq,
                look=[u for u, m in zip(us, mask) if m],
            )
        if b2.trace is not None:
            ttnn.execute_trace(mesh, b2.trace, cq_id=0, blocking=False)
            host, event = b2.v2.result.cpu(blocking=False), ttnn.record_event(mesh, 0)
        else:  # (before the warmup's capture)
            b2.round_pass()
            host, event = b2.v2.result.cpu(), None
        return dict(rows=dict(rows), host=host, event=event, users=2, b2=us, t2=time.perf_counter(), seq2=self._b2_seq)

    def _launch_b1(self, u, anchor, pos):
        """Queue row u's round on the batch-1 runner. Returns (row, host result, event)."""
        r = self._b1
        self._dl_b1((u,))
        self._b1_page_table(self._pt[u], u)
        self._b1_draft_table(self._phys[u])
        self._b1_swa(self._phys[u])
        self._samp_b1(u)
        look = self._lookup_pre(u, int(anchor), int(pos)) if LOOKUP and r.lookup_trace is not None else None
        if look is not None:
            if not B1_DEVIN or self._b1_dev != (u, int(anchor), int(pos)):
                r.verify.set_positions(int(pos))
            self._b1_dev = None
            self._b1_seq += 1
            self._bstats["rounds"] += 1
            t_l = time.perf_counter()
            if getattr(self, "_t_coll", None) is not None:
                if t_l - self._t_coll < 0.02:
                    self._lstat["crit_l"] = self._lstat.get("crit_l", 0.0) + (t_l - self._t_coll) * 1e3
                    self._lstat["crit_ln"] = self._lstat.get("crit_ln", 0) + 1
                self._t_coll = None
            t_e8 = time.perf_counter()
            host, event = r._enqueue_lookup([int(anchor)] + look)
            z_ = self._lstat.setdefault("l8_enq", [0.0, 0])  # (host ms of the 8-row lookup round's enqueue)
            z_[0] += (time.perf_counter() - t_e8) * 1e3
            z_[1] += 1
            return u, host, event, self._b1_seq, 1 + self._lsrc
        if not B1_DEVIN or self._b1_dev != (u, int(anchor), int(pos)) or r.round_trace is None:
            # (else the previous round's verify pass wrote these inputs on the device: host writes of them would
            # queue behind the running round and hold the host until it ends)
            r.draft.set_draft_inputs(int(anchor), int(pos))
            r.verify.set_positions(int(pos))
        self._b1_dev = None
        self._b1_seq += 1
        sh = getattr(self, "_shadow", None)
        if sh is not None and sh[0] == u:
            self._shseq = (self._b1_seq, sh)
        self._shadow = None
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(1, 0)
        self._bstats["lane_rounds"][1] += 1
        if r.round_trace is not None:
            t_l = time.perf_counter()
            if getattr(self, "_t_coll", None) is not None:
                if t_l - self._t_coll < 0.02:
                    self._lstat["crit_d"] = self._lstat.get("crit_d", 0.0) + (t_l - self._t_coll) * 1e3
                    self._lstat["crit_dn"] = self._lstat.get("crit_dn", 0) + 1
                self._t_coll = None
            if B1_V4 and getattr(r, "round4_trace", None) is not None and self._dema[u] < B1_V4_T:
                if getattr(self, "_v4seq", None) is None:
                    self._v4seq = set()
                self._v4seq.add(self._b1_seq)
                self._lstat["v4"] = self._lstat.get("v4", 0) + 1
                host, event = r._enqueue_round4()
            else:
                host, event = r._enqueue_round()
        else:  # (before the warmup's capture)
            r.compile()
            host, event = r.verify.result.cpu(), None
        return u, host, event, self._b1_seq, False
