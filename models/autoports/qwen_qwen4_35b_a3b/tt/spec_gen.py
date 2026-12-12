# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Speculative-decoding verify steps for Qwen4Generator (workstream S, doc/SPEC_DESIGN.md sections 3b, 3c, 6).

Off unless QWEN4_SPEC_K > 0. A verify step runs K + 1 rows per user on a chain stack: B = U (K + 1) rows, user u =
generator slot u, rows u CH + i at positions pos0 + i (CH = K + 1 <= 3). The chain stack has GDN chain mode + slot
selector, QSA_CHAIN, and the PLE 18-slot position ring.

GDN slots:
  - Plain stacks read and write slot s.
  - A verify step's row 0 of user s reads gcur[s] (the slot holding s's committed state) and writes s. Row i >= 1
    writes the draft slot B + s K + i - 1.
  - The next call's accepted count a sets gcur[s] = the slot row a - 1 wrote. Rollback needs no copies.
  - Switching back to a plain stack copies gcur[s] -> s (only when it differs).

PLE ring:
  - Plain stacks use the batch-uniform counter layout, the spec stacks a per-user position layout.
  - Both convert through the logical history (hist k = time p - 9 + k, p = the next token's position) at a switch.
  - Rows admitted by a prefill while a spec stack is resident are stashed (pending) and written when they join.

Verify-call contract (vLLM TT plugin docs/SPEC_DECODE_CONTRACT.md):
  - Inputs: tokens / start_pos [B, 1 + K] (column 0 = the last committed token), num_valid_drafts [B],
    accepted_counts [B] (tokens the previous step committed).
  - Returns ids [B, 1 + K]: column i is the device draw (greedy or sampled: the head's (seed, position) hash, so
    the same draw plain decode makes at that position) after row i; -1 past a row's valid drafts.
  - A step with more than N live rows, or no valid draft, runs the plain stack (column 0 only).

Not yet handled: slot_remap while a spec stack is resident (switch to plain first: done), async / chained verifies.
"""

from __future__ import annotations

import os
import time

import torch
from loguru import logger

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC

_TRACE = os.environ.get("QWEN4_SPEC_TRACE", "0") == "1"
# QWEN4_SPEC_CHAIN=1 (M4b, needs QWEN4_MTP_DEV=1): the device builds a verify's rows from the unread previous verify
# (tt/mk/chain_stage.py ChainDev): SpecGen.chain_call / chain_read
_CHAIN = os.environ.get("QWEN4_SPEC_CHAIN", "0") == "1"
# QWEN4_LEAD_BEFORE=0 (debug): the MTP lead row stays in propose (the M4a order) also in chain mode
_LEAD_BEFORE = os.environ.get("QWEN4_LEAD_BEFORE", "1") == "1"

# chain stacks bitwise equal to the plain stacks (F2 / F3a compare tokens bitwise). QWEN4_SPEC_INVARIANT=0: the stacks'
# own fastest sum order (lossless in distribution, the serving contract since 2026-12-11 16:45Z); keeps the GR-XL layout
_INV = os.environ.get("QWEN4_SPEC_INVARIANT", "1") == "1"
INVARIANT_ENV = (
    dict(QMK_XP_IDDEAL="1", QMK_GR_XL="1", QMK_GLUE_RB_MIN="4", QMK_TINY_MIN="4") if _INV else dict(QMK_GR_XL="1")
)


def spec_k() -> int:
    return int(os.environ.get("QWEN4_SPEC_K", "0"))


def spec_users() -> list:
    """chain-stack user buckets (QWEN4_SPEC_USERS, default "1,2": B 3 / 6, bitwise equal to the plain stacks; B 12
    uses the 16-row glue, not bitwise to B 8: F2 20:30Z)"""
    return sorted(int(x) for x in os.environ.get("QWEN4_SPEC_USERS", "1,2").split(",") if x.strip())


def gdn_rows_needed(B: int) -> int:
    """GDN state slots: B home slots + K draft slots per spec user"""
    k = spec_k()
    return B + max(spec_users()) * k if k > 0 else B


class SpecGen:
    def __init__(self, gen, K: int):
        assert 1 <= K <= 2, "PLE chain ring: K <= 2 (doc/SPEC_DESIGN.md 3c)"
        self.gen, self.K, self.CH = gen, K, K + 1
        self.users = spec_users()
        self.N = max(self.users)
        assert gen.state.gdn_rows >= gen.B + self.N * K, (gen.state.gdn_rows, gen.B, self.N, K)
        self.stacks = {}  # U -> chain DecodeStack (B = U CH)
        self.tr_cap = {}  # U -> the chain stack's QSA batch-sum limit (compressed-key tile rows over its rows)
        self.res = None  # the resident chain stack's U (None: a plain stack is resident)
        self.gcur = list(range(32))  # slot -> GDN slot holding its committed state
        self.prev = {}  # slot -> (pos0, tokens of the last verify [nv + 1], write slots) awaiting its accept count
        self.hist = {}  # slot -> {position: committed token} (the last few, for the n-gram context)
        self.pending = {}  # slot -> (p, conv [8192, 9]) admitted by a prefill while a chain stack was resident
        self.saved = None  # (logical counter ring [9, B, 8192], counter) of the plain stack at the switch to spec
        self.plain_bk = None  # the plain bucket that was resident before the switch
        self.sel_host = torch.zeros(1, 32, dtype=torch.int32)
        self.sel_t = ttnn.from_torch(self.sel_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=gen.mesh,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(gen.mesh))  # fmt: skip
        self.timing = dict(verify_steps=0, plain_steps=0, to_spec=0, to_plain=0, switch_s=0.0, gdn_copies=0)
        # QWEN4_SPEC=mtp: the MTP drafter inside the chain stacks (tt/decode.py mtp_head_dir, tt/spec_mtp.py)
        from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM

        self.mtp = _Mtp(gen) if SM.spec_mode() == "mtp" else None
        self.dry, self.dry_max = 0, int(
            os.environ.get("QWEN4_SPEC_DRY", "16")
        )  # draftless steps before leaving the chain stack

    # ------------------------------------------------------------------------------------------------------- build
    def build(self, dl):
        """the chain stacks, each built while every other stack is parked (as Qwen4Generator._build_buckets)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack

        g, st = self.gen, self.gen.state
        top = g.ds
        rings = st.ple_rings
        top.park_arena = True
        top.park_l1()
        try:
            for U in self.users:
                t0 = time.time()
                env_old = {k: os.environ.get(k) for k in INVARIANT_ENV}
                os.environ.update(INVARIANT_ENV)
                st.ple_rings = [torch.zeros(9, 8192) for _ in range(U)]
                try:
                    ds = DecodeStack(g.mesh, U * self.CH, st, cache_dir=g.cache_dir, layers=dl, tiny=True,
                                     probe=False, head=True, gdn_pos=True, verbose=g.verbose,
                                     ple_table=top.ple_table, chain=self.CH, gdn_sel=self.sel_t,
                                     mtp_head_dir=self.mtp.head_dir if self.mtp else None,
                                     mtp_state=self.mtp.dec if self.mtp else None)  # fmt: skip
                finally:
                    st.ple_rings = rings
                    for k, v in env_old.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                ds.keep_shared = getattr(top, "keep_shared", False)
                ds.park_arena = True
                ds.park_l1()
                self.stacks[U] = ds
                from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import qsa_max_tile_rows
                from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QSA_LAYERS as QL

                qnc = min(len(h.qsa.cores) for L, h in ds.handles.items() if L in QL)
                self.tr_cap[U] = qsa_max_tile_rows(U * self.CH, qnc)
                logger.info(f"Qwen4 spec chain stack U={U} (B={U * self.CH}, K={self.K}): {time.time() - t0:.1f}s")
        finally:
            top.restore_l1()

    def all_stacks(self):
        return list(self.stacks.values())

    # ------------------------------------------------------------------------------------------- residency / rings
    def _resident(self, ds):
        g = self.gen
        if g.ds is ds:
            return
        g.ds.park_l1()
        ds.restore_l1()
        g.ds = ds
        g.ple = ds.ple_handle.ple

    def _spec_ring_read(self, U) -> torch.Tensor:
        """the resident chain stack's ring -> [9, B, 8192] (slot = time % 9, row u + U ((time % 18) // 9))"""
        pl = self.stacks[U].ple_handle.ple
        lay = pl.stream.lay
        ring = ttnn.to_torch(ttnn.get_device_tensors(pl.ring)[0]).float()
        return torch.stack([lay.from_flat(ring[k * lay.NG : (k + 1) * lay.NG], lay.B) for k in range(9)])

    @staticmethod
    def _hist_from_spec(dev, U, u, p) -> torch.Tensor:
        """user u's logical history [8192, 9] (hist k = time p - 9 + k) from a chain ring"""
        out = torch.zeros(8192, 9)
        for k in range(9):
            t = p - 9 + k
            out[:, k] = dev[t % 9, u + U * ((t % 18) // 9)]
        return out

    def _spec_ring_write(self, U, users: dict):
        """users {slot u: (p, hist [8192, 9])} -> the chain stack's ring (rows of other users zero)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS

        pl = self.stacks[U].ple_handle.ple
        rings = [torch.zeros(9, 8192) for _ in range(U)]
        pos = [0] * U
        for u, (p, hist) in users.items():
            rings[u] = PS.ring_rows(hist, p)
            pos[u] = p
        PS.set_ring(pl, rings, pos=pos)

    def _gdn_copy(self, src: int, dst: int):
        """GDN state + conv record slot src -> slot dst, every GDN layer (device page copies, as _remap)"""
        g = self.gen
        for lset in g._gdn_layer_sets():
            key = ("xs", tuple(lset))
            if key not in g.copier.tables:
                lay = [(g.state.gdn[L][1].buffer_address(), g.state.gdn[L][0].buffer_address(), 0) for L in lset]
                g.copier.arena_table(key, GC.xfer_table(lay, None))
            g.copier.multi(g.copier.tables[key], GC.bases(slot_a=src, slot_b=dst))
        self.timing["gdn_copies"] += 1

    def to_spec(self, U, live_pos: dict):
        """make chain stack U resident. live_pos {slot: p (the position of its column-0 token)}"""
        g = self.gen
        t0 = time.time()
        ttnn.synchronize_device(g.mesh)
        hists = {}
        if self.res is None:  # plain -> spec: the logical counter ring of every slot, rows of the live ones
            nb = max(live_pos) + 1
            pos = [live_pos.get(i, -1) for i in range(nb)]
            g._ring_idle(pos, nb)  # rows that were idle / freshly admitted rotated onto the device counter
            g.pos = pos + [-1] * (len(g.pos) - nb)
            g.fresh = {}
            dev, c = g._ring_read()
            self.saved = (dev.clone(), c)
            self.plain_bk = g.ds.B
            for s, p in live_pos.items():
                hists[s] = (p, torch.stack([dev[(c + k) % 9, s] for k in range(9)], 1))
        else:  # spec U' -> spec U
            dev = self._spec_ring_read(self.res)
            for s, p in live_pos.items():
                if s < self.res:
                    hists[s] = (p, self._hist_from_spec(dev, self.res, s, p))
        for s, (p, conv) in list(self.pending.items()):
            if s in live_pos:
                assert p == live_pos[s], f"spec: slot {s} admitted at {p}, verify at {live_pos[s]}"
                hists[s] = (p, conv)
                del self.pending[s]
        self._resident(self.stacks[U])
        self._spec_ring_write(U, {s: v for s, v in hists.items() if s < U})
        self.res = U
        self.timing["to_spec"] += 1
        self.timing["switch_s"] += time.time() - t0

    def to_plain(self, next_pos: dict):
        """make a plain stack resident again. next_pos {slot: p}: the live slots' next column-0 positions (their
        committed GDN state already resolved into gcur)"""
        g = self.gen
        t0 = time.time()
        ttnn.synchronize_device(g.mesh)
        U = self.res
        devs = self._spec_ring_read(U)
        hists = {s: self._hist_from_spec(devs, U, s, p) for s, p in next_pos.items() if s < U}
        for s in range(32):
            if self.gcur[s] != s:
                self._gdn_copy(self.gcur[s], s)
                self.gcur[s] = s
        # the plain stack that was resident at the switch: the saved ring and its step counter are its own (decode()
        # moves to another bucket through _switch, which carries both)
        self._resident(g.stacks[self.plain_bk])
        self.res = None
        dev, c = self.saved
        for s, h in hists.items():
            for k in range(9):
                dev[(c + k) % 9, s] = h[:, k]
        g._ring_write(dev)
        for s, (p, conv) in self.pending.items():  # admitted while the chain stack was resident
            g._ring_rmw({s: conv})
        self.pending = {}
        g.pos = [next_pos.get(i, -1) for i in range(len(g.pos))]
        for s, p in next_pos.items():  # rows aligned on the counter above: active, not idle, context from history
            g.idle_at.pop(s, None)
            g.ctx_hint[s] = (p, self.ctx(s, p))
        self.timing["to_plain"] += 1
        self.timing["switch_s"] += time.time() - t0

    # ------------------------------------------------------------------------------------------- token history
    def ctx(self, s, p):
        h = self.hist.get(s, {})
        return (h.get(p - 2, GC.EOS_CTX), h.get(p - 1, GC.EOS_CTX))

    def _commit(self, s, p, tok):
        h = self.hist.setdefault(s, {})
        h[p] = int(tok)
        for q in [q for q in h if q < p - 4]:
            del h[q]

    def admitted(self, slot, end, conv, ctx):
        """Qwen4Generator._admit while a chain stack is resident: keep the PLE history until the slot joins"""
        self.pending[slot] = (end, conv.clone())
        self.gcur[slot] = slot
        self.prev.pop(slot, None)
        self.hist[slot] = {end - 2: int(ctx[0]), end - 1: int(ctx[1])}

    def released(self, slot):
        self.prev.pop(slot, None)
        self.pending.pop(slot, None)
        self.gcur[slot] = slot

    # ------------------------------------------------------------------------------------------------- the step
    def _pre_remap(self, remap, start_pos, acc):
        """slot_remap[i] = j (row i takes old slot j's state), with this call's start_pos / accepted_counts in the NEW
        row order: resolve every pending acceptance in old-slot terms, bring each committed state home on a plain stack
        (to_plain: GDN copy-back, ring), then the generator's own _remap moves the home rows"""
        g = self.gen
        nxt = {}
        for i in range(start_pos.shape[0]):
            p0 = int(start_pos[i, 0])
            if p0 < 0:
                continue
            j = int(remap[i])
            nxt[j] = p0
            pv = self.prev.pop(j, None)
            if pv is not None:
                q0, toks, wsl = pv
                a = int(acc[i]) if acc is not None else p0 - q0  # an ordinary decode carries no counts: positions
                assert q0 + a == p0 and 1 <= a <= len(
                    toks
                ), f"remap row {i} <- slot {j}: verify at {q0}, accepted {a}, next start {p0}"
                self.gcur[j] = wsl[a - 1]
                for k in range(1, a):
                    self._commit(j, q0 + k, toks[k])
        self.prev = {}
        if self.res is not None:
            self.to_plain(nxt)
        else:
            for s in range(32):
                if self.gcur[s] != s:
                    self._gdn_copy(self.gcur[s], s)
                    self.gcur[s] = s
            for j, p in nxt.items():
                g.ctx_hint[j] = (p, self.ctx(j, p))
        g._remap(remap)
        g.ctx_hint = {int(i): g.ctx_hint[int(j)] for i, j in enumerate(remap) if int(j) in g.ctx_hint}
        n = len(remap)
        self.hist = {i: self.hist[int(remap[i])] for i in range(n) if int(remap[i]) in self.hist} | {
            s: h for s, h in self.hist.items() if s >= n
        }

    def stay_on_chain(self, nb: int) -> bool:
        """an ordinary decode of nb rows should run on the resident chain stack (switch hysteresis, QWEN4_SPEC_DRY)"""
        fits = any(u >= nb for u in self.users)
        if self.mtp is not None:
            return fits  # the drafter needs every step's layer-39 rows (verify's spec_step)
        return self.res is not None and self.dry + 1 < self.dry_max and fits

    def before_plain(self, start_pos, slot_remap=None) -> bool:
        """an ordinary decode call (no spec_mode: a step with a non-speculable row) while speculation is on: resolve
        the last verify's acceptance from the positions (next start - verify start), bring the committed states home on
        a plain stack, the rows' n-gram context into gen.fresh. Applies slot_remap itself (returns True then: the
        caller passes no remap on)"""
        g = self.gen
        sp = torch.as_tensor(start_pos).to(torch.int64).reshape(-1, 1)
        if slot_remap is not None and any(int(j) != i for i, j in enumerate(slot_remap)):
            self._pre_remap(slot_remap, sp, None)
            return True
        nxt = {}
        for s in range(sp.shape[0]):
            p0 = int(sp[s, 0])
            if p0 < 0:
                continue
            nxt[s] = p0
            if s in g.fresh and g.fresh[s][0] == p0:
                continue
            pv = self.prev.pop(s, None)
            if pv is not None:
                q0, toks, wsl = pv
                a = p0 - q0
                assert 1 <= a <= len(toks), f"slot {s}: verify at {q0} with {len(toks) - 1} drafts, next start {p0}"
                self.gcur[s] = wsl[a - 1]
                for i in range(1, a):
                    self._commit(s, q0 + i, toks[i])
        if self.res is not None:
            self.to_plain(nxt)
        else:
            for s in range(32):
                if self.gcur[s] != s:
                    self._gdn_copy(self.gcur[s], s)
                    self.gcur[s] = s
            for s, p in nxt.items():
                if s in self.hist and not (s in g.fresh and g.fresh[s][0] == p) and (p - 1) in self.hist[s]:
                    g.ctx_hint[s] = (p, self.ctx(s, p))
        return False

    def steady_plain(self):
        """an ordinary decode fed from the device (reload_inputs False: the host tokens / positions are stale; only
        after plain steps): the host history goes stale, the next verify rebuilds it from the decode rows (step 0)"""
        self.hist = {}
        self.timing["steady_plain"] = self.timing.get("steady_plain", 0) + 1

    def after_plain(self, tokens, start_pos):
        """the plain step's column-0 tokens into the history (their positions are committed)"""
        t = torch.as_tensor(tokens).to(torch.int64).reshape(torch.as_tensor(tokens).shape[0], -1)
        sp = torch.as_tensor(start_pos).to(torch.int64).reshape(-1)
        for s in range(t.shape[0]):
            if int(sp[s]) >= 0:
                self._commit(s, int(sp[s]), int(t[s, 0]))

    def verify(self, tokens, start_pos, page_table, sampling, num_valid, accepted_counts, *, reload_sampling_params,
               reset_sampling_state, slot_remap=None):  # fmt: skip
        """one verify call -> ids [B, 1 + K] int64 (host)"""
        tv0 = time.time()
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

        g, K, CH = self.gen, self.K, self.CH
        tokens = torch.as_tensor(tokens).to(torch.int64)
        start_pos = torch.as_tensor(start_pos).to(torch.int64)
        nb = tokens.shape[0]
        W = tokens.shape[1]
        assert W == 1 + K, f"verify width {W} != 1 + K {1 + K}"
        nv = torch.as_tensor(num_valid).to(torch.int64).reshape(-1)[:nb] if num_valid is not None else None
        acc = torch.as_tensor(accepted_counts).to(torch.int64).reshape(-1)[:nb] if accepted_counts is not None else None
        if slot_remap is not None and any(int(j) != i for i, j in enumerate(slot_remap)):
            self._pre_remap(slot_remap, start_pos, acc)
            acc = None  # resolved
        live = [s for s in range(nb) if int(start_pos[s, 0]) >= 0]
        # (0) slots whose history a steady (device-fed) plain stretch left behind: the plain stack's decode rows hold
        # the authoritative context (the head writes TOK / POS / CTX0 / CTX1), read once
        if self.res is None and any((int(start_pos[s, 0]) - 1) not in self.hist.get(s, {}) and s not in g.fresh
                                    for s in live):  # fmt: skip
            rows = g.state.decode.get(0).to(torch.int64) & 0xFFFFFFFF
            for s in live:
                p0 = int(start_pos[s, 0])
                if (p0 - 1) not in self.hist.get(s, {}) and s not in g.fresh and int(rows[s, HS.S_POS]) == p0:
                    self.hist[s] = {p0 - 2: int(rows[s, HS.S_CTX0]), p0 - 1: int(rows[s, HS.S_CTX1])}
                    self.timing["hist_from_dev"] = self.timing.get("hist_from_dev", 0) + 1
        # (1) the previous step's acceptance: committed GDN slot + committed tokens
        for s in live:
            p0 = int(start_pos[s, 0])
            if s in g.fresh and g.fresh[s][0] == p0:  # a fresh prefill (plain resident at its admission)
                self.hist[s] = {p0 - 2: int(g.fresh[s][1][0]), p0 - 1: int(g.fresh[s][1][1])}
                self.prev.pop(s, None)
                self.gcur[s] = s
            pv = self.prev.pop(s, None)
            if pv is not None:
                q0, toks, wsl = pv
                a = int(acc[s]) if acc is not None else p0 - q0
                assert 1 <= a <= len(toks), f"slot {s}: accepted count {a} for {len(toks) - 1} drafts"
                assert q0 + a == p0, f"slot {s}: verify at {q0} + accepted {a} != next start {p0}"
                self.gcur[s] = wsl[a - 1]
                for i in range(1, a):
                    self._commit(s, q0 + i, toks[i])
            self._commit(s, p0, int(tokens[s, 0]))
        if sampling is not None and (reload_sampling_params or reset_sampling_state):
            for i in range(nb):
                g.book.update(i, sampling.temperature[i], sampling.top_k[i], sampling.top_p[i], sampling.seed[i])
        out = torch.full((nb, W), -1, dtype=torch.int64)
        if self.mtp is not None:
            self.mtp.stash = {}  # only this step's spec-path rows can be drafted from
        drafts = nv is not None and int(nv[live].sum()) > 0 if live else False
        U = next((u for u in self.users if u >= nb), None)
        self.last_spec = False  # M4b: whether this verify ran on the chain stack (a chained successor builds from it)
        if not live:
            return out
        # switch hysteresis (a stack switch costs ~86 ms: served f3b 21:55Z, 2527 switches in 218 s): a draftless step
        # stays on the resident chain stack (rows without drafts), until QWEN4_SPEC_DRY consecutive draftless steps
        self.dry = 0 if drafts else self.dry + 1
        # with the MTP drafter every step with <= N users runs on the chain stack: its layer-39 rows are the drafter's
        # input (a plain step would leave the next step without drafts, and the drafter's KV without the positions)
        spec_step = U is not None and (
            drafts or self.mtp is not None or (self.res is not None and self.dry < self.dry_max)
        )
        if spec_step:
            # QSA batch-sum limit of the chain stack: every verify row counts its own context (K + 1 rows per user);
            # beyond it QSA outputs NaN, so such a step runs plain (long contexts)
            n_of = (lambda s: int(nv[s])) if nv is not None else (lambda s: 0)
            need = sum(-(-((int(start_pos[s, 0]) + i) // 4) // 32) for s in live for i in range(n_of(s) + 1))
            if need > self.tr_cap[U]:
                self.timing["qsa_cap_plain"] = self.timing.get("qsa_cap_plain", 0) + 1
                spec_step = False
        if _TRACE:  # QWEN4_SPEC_TRACE=1: one line per verify call (transition debugging)
            logger.info(f"[spec-trace] nb {nb} live {[(s, int(start_pos[s, 0]), int(tokens[s, 0])) for s in live]} "
                        f"nv {None if nv is None else nv.tolist()} acc {None if acc is None else acc.tolist()} "
                        f"res {self.res} U {U} spec {spec_step} remap {slot_remap} pending {list(self.pending)} "
                        f"gcur {[self.gcur[s] for s in live]} fresh {list(g.fresh)} dry {self.dry}")  # fmt: skip
        self.last_spec = bool(spec_step)
        if not spec_step:
            # ---- plain steps. Column j may be read by the plugin's walk whenever drafts 1..j matched, so a row whose
            # next draft equals the token just drawn decodes that draft too (sequential verify on the plain stack:
            # exact, one extra step per accepted draft). Rows past their acceptance go idle (position -1).
            nxt = {s: int(start_pos[s, 0]) for s in live}
            if self.res is not None:
                self.to_plain(nxt)
            ptab = torch.as_tensor(page_table)
            act = list(live)
            for j in range(W):
                if not act:
                    break
                tj = torch.zeros(nb, 1, dtype=torch.int64)
                pj = torch.full((nb,), -1, dtype=torch.int64)
                for s in act:
                    p = int(start_pos[s, 0]) + j
                    tj[s, 0], pj[s] = int(tokens[s, j]), p
                    if j > 0:
                        self._commit(s, p, int(tokens[s, j]))  # accepted (it equals the previous draw)
                    g.ctx_hint[s] = (p, self.ctx(s, p))
                h = g.decode(tj, pj, ptab, sampling, reload_inputs=True, reload_page_table=True,
                             reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
                t = g.read_tokens(h) if sampling is not None else h["logits"].argmax(-1)
                for s in act:
                    out[s, j] = int(t[s])
                n_ = {s: (int(nv[s]) if nv is not None else 0) for s in act}
                act = [s for s in act if j < n_[s] and int(tokens[s, j + 1]) == int(out[s, j])]
                self.timing["plain_steps"] += 1
            for s in live:  # the state is exactly the accepted prefix: nothing pending
                self.prev.pop(s, None)
                self.gcur[s] = s
            return out
        # ---- verify step on chain stack U
        if self.res != U:
            self.to_spec(U, {s: int(start_pos[s, 0]) for s in live})
        else:
            joined = {s: int(start_pos[s, 0]) for s in live if s in self.pending}
            if joined:  # admitted while resident: write their ring rows (read-modify-write of the chain ring)
                dev = self._spec_ring_read(U)
                keep = {s: (int(start_pos[s, 0]), self._hist_from_spec(dev, U, s, int(start_pos[s, 0])))
                        for s in live if s not in joined}  # fmt: skip
                for s, p in joined.items():
                    pp, conv = self.pending.pop(s)
                    assert pp == p, f"spec: slot {s} admitted at {pp}, verify at {p}"
                    keep[s] = (p, conv)
                self._spec_ring_write(U, keep)
        for s in live:  # their context now comes from self.hist
            g.fresh.pop(s, None)
        B = g.B
        tok, pos, ctx = [0] * 32, [-1] * 32, [(GC.EOS_CTX, GC.EOS_CTX)] * 32
        seed, temp, tk, tp = [0] * 32, [0.0] * 32, [1] * 32, [1.0] * 32
        self.sel_host.zero_()
        bt = {}
        for s in live:
            n = int(nv[s]) if nv is not None else 0
            p0 = int(start_pos[s, 0])
            seq = [int(tokens[s, i]) for i in range(n + 1)]
            wsl = [s] + [B + s * K + i for i in range(K)]
            for i in range(n + 1):
                r = s * CH + i
                p = p0 + i
                tok[r], pos[r] = seq[i], p
                c0 = self.ctx(s, p)
                prevs = [seq[q - p0] if q >= p0 else (c0[0] if q == p - 2 else c0[1]) for q in (p - 2, p - 1)]
                ctx[r] = (prevs[0], prevs[1])
                seed[r], temp[r], tk[r], tp[r] = g.book.seed[s], g.book.temp[s], g.book.top_k[s], g.book.top_p[s]
                self.sel_host[0, r] = (self.gcur[s] if i == 0 else 0) | (wsl[i] << 16)
                bt[r] = page_table[s]
            self.prev[s] = (p0, seq, wsl)
        tp0 = time.time()
        if _TRACE:
            logger.info(f"[spec-rows] {[(s, [(pos[s * CH + i], tok[s * CH + i], tuple(ctx[s * CH + i])) for i in range(CH) if pos[s * CH + i] >= 0], self.gcur[s], self.sel_host[0, s * CH].item()) for s in live]}")  # fmt: skip
        rows = HS.DecodeState.rows(tok, [q & 0xFFFFFFFF for q in pos], ctx, seed, temp, tk, tp)
        g.state.decode.set(rows)
        tq1 = time.time()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self.sel_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(g.mesh)), self.sel_t)  # fmt: skip
        tq2 = time.time()
        g._set_bt_rows(bt)
        if _CHAIN and _LEAD_BEFORE and self.mtp is not None and self.mtp.dev:
            # M4b: the prompt's last row (lead) into the drafter's KV BEFORE this verify (after its block-table rows;
            # its pass 1 then sees it): a chained successor's pre-phase reads the stream image this verify leaves, so
            # nothing may run between the two
            _lead_before(self, {s: (int(start_pos[s, 0]), int(tokens[s, 0])) for s in live})
        tq3 = time.time()
        ds = g.ds
        ds.set_input(tok[: ds.B], g.embed)
        tp1 = time.time()
        for k_, v_ in (
            ("u_rows_s", tq1 - tp0),
            ("u_sel_s", tq2 - tq1),
            ("u_bt_s", tq3 - tq2),
            ("u_input_s", tp1 - tq3),
        ):
            self.timing[k_] = self.timing.get(k_, 0.0) + v_
        if self.mtp is not None and self.mtp.dev:  # M4a: MTP pass 1 on device right after the head (no host data)
            F = self.mtp.fd[ds.B]
            dbg = self.mtp.dbg
            ds.replay_seg(0)
            dbg("v seg0")
            F.replay("save_h")  # h = the layer-39 rows
            dbg("v save_h")
            ds.replay_seg(1)  # the head: every row's draw, embed[draw] into r
            dbg("v seg1")
            F.replay("fuse_h")  # r = fusion(h, embed[x[t + 1]])
            dbg("v fuse_h")
            ds.replay_seg(3)  # layer 40 at the verify's positions (the target's pos program set them)
            dbg("v seg3")
            F.replay("save_s1")
            dbg("v save_s1")
            ds.replay_seg(4)  # the MTP head: greedy draft 1 of every row into mtp.dec
            dbg("v seg4")
            d1 = self.mtp.dec.get(0)[:, HS.S_TOK].to(torch.int64) & 0xFFFFFFFF
            for s in live:
                n = len(self.prev[s][1]) - 1
                self.mtp.stash[s] = (int(start_pos[s, 0]), None, tok[s * CH], d1[s * CH : s * CH + CH].clone(), n + 1)
        elif self.mtp is not None:  # segments: the layer-39 stream rows are the MTP drafter's input (propose)
            tq = time.time()
            ds.replay_seg(0)
            hs = ds.stream.get(0)
            tq1 = time.time()
            ds.replay_seg(1)
            self.timing["v_seg0_get_s"] = self.timing.get("v_seg0_get_s", 0.0) + tq1 - tq
            for s in live:
                n = len(self.prev[s][1]) - 1
                self.mtp.stash[s] = (int(start_pos[s, 0]), hs[s * CH : s * CH + n + 1].clone(), tok[s * CH], None,
                                     n + 1)  # fmt: skip
        else:
            ds.replay(blocking=False)
        dr = g.state.decode.get(0).to(torch.int64) & 0xFFFFFFFF
        tp2 = time.time()
        tm = self.timing
        tm["v_upload_s"] = tm.get("v_upload_s", 0.0) + tp1 - tp0  # rows, selector, block table, input stream
        tm["v_run_read_s"] = tm.get("v_run_read_s", 0.0) + tp2 - tp1  # replay + blocking read of the rows
        tm["v_total_s"] = tm.get("v_total_s", 0.0) + tp2 - tv0
        for s in live:
            n = len(self.prev[s][1]) - 1
            for i in range(n + 1):
                out[s, i] = int(dr[s * CH + i, HS.S_TOK])
        self.timing["verify_steps"] += 1
        return out


def _chain_call(self):
    """M4b: one chained verify on the resident chain stack (device fusion): the rows of every live chain built on
    device from the previous verify's unread result (its committed count c, MTP drafts d1 = pass 1 of its row c - 1,
    d2 = pass 2 here), then the verify itself (as verify(): pass 1 inside). The host writes nothing"""
    g = self.gen
    ds = g.ds
    F = self.mtp.fd[ds.B]
    t0 = time.time()
    F.replay("chain_pre")
    F.chain_perm = None  # isc_chain rewritten on device (_propose_dev's set_chain must upload)
    # the snapshot is read back right behind the pre-phase (in queue order), not behind the whole verify
    self._snap_rd = (self.mtp.cd[ds.B].snap.cpu(blocking=False), ttnn.record_event(g.mesh, 0))
    ds.replay_seg(0)
    F.replay("save_h")
    ds.replay_seg(1)
    F.replay("fuse_h")
    ds.replay_seg(3)
    F.replay("save_s1")
    ds.replay_seg(4)
    self.timing["chain_calls"] = self.timing.get("chain_calls", 0) + 1
    self.timing["chain_submit_s"] = self.timing.get("chain_submit_s", 0.0) + time.time() - t0


def _chain_read(self):
    """the snapshot of the last chained call's pre-phase (blocking): per user s (rows s CH ..): the previous verify's
    committed count c, its rows' draws and input tokens, and the drafts the chained verify ran ->
    {s: dict(c, draws [CH], inputs [CH], pos [CH] (row position + 1, or IDLE), drafts [d1, d2])}"""
    cd = self.mtp.cd[self.gen.ds.B]
    rd = getattr(self, "_snap_rd", None)
    if rd is not None:
        ttnn.event_synchronize(rd[1])
        sn = ttnn.to_torch(ttnn.get_device_tensors(rd[0])[0]).to(torch.int64) & 0xFFFFFFFF
        self._snap_rd = None
    else:
        sn = cd.read_snap()
    CH = self.CH
    out = {}
    for s in range(cd.B // CH):
        r0 = s * CH
        c = int(sn[r0, 2])
        if c == 0:
            continue
        r = r0 + c - 1
        out[s] = dict(c=c, draws=[int(sn[r0 + i, 0]) for i in range(CH)], inputs=[int(sn[r0 + i, 5]) for i in range(CH)],
                      pos=[int(sn[r0 + i, 4]) for i in range(CH)], drafts=[int(sn[r, 1]), int(sn[r0, 3])])  # fmt: skip
    return out


SpecGen.chain_call = _chain_call
SpecGen.chain_read = _chain_read


# ---------------------------------------------------------------------------------- M4b: the plugin's chained verify
# (plugin MODEL_INTERFACE "Chained speculative verification"). Every verify call gets a record {seq: rec}; a chained
# call either builds on device from its unread predecessor (kind "chain": nothing from the host but the block table) or,
# when the device cannot (the predecessor ran plain, rows moved or left, sampling changed, draft cap < K, QSA batch-sum
# limit), reads the predecessor itself and runs an ordinary verify of the same rows ("host"). The predecessor's ids,
# and the drafts its propose_draft_tokens must return, come from the successor's snapshot (device) or that drain.
IDLE = 0xFFFFFFFF


class ChainIds:
    """VerifyOutput.argmax_ids of a chained verify before the runner reads it (SpecGen.read_ids)"""

    def __init__(self, seq, nb, W):
        self.seq, self.nb, self.W = seq, nb, W


def _cs(self):
    if not hasattr(self, "vrec"):
        self.vseq = 0
        self.vrec = {}  # seq -> verify record
        self.succ = {}  # seq -> the seq of the device-chained call that continued it
        self.snaps = {}  # seq of a device-chained call -> its parsed snapshot (chain_read)
        self.link = None  # the drafts the last chained call ran, for the predecessor's propose_draft_tokens
    return self


def _new_rec(self, **kw):
    _cs(self)
    self.vseq += 1
    for q in [q for q in self.vrec if q < self.vseq - 3]:
        self.vrec.pop(q, None)
        self.succ.pop(q, None)
        self.snaps.pop(q, None)
    rec = dict(seq=self.vseq, **kw)
    self.vrec[self.vseq] = rec
    return rec


def _note_sync(self, tokens, start_pos, num_valid, ids):
    """an unchained verify returned host ids: its record (a chained successor may continue it)"""
    sp0 = torch.as_tensor(start_pos).to(torch.int64)
    live = [s for s in range(sp0.shape[0]) if int(sp0[s, 0]) >= 0]
    _new_rec(self, kind="sync", spec=bool(getattr(self, "last_spec", False)), U=self.res, live=live,
             tokens=torch.as_tensor(tokens).to(torch.int64).clone(), start_pos=sp0.clone(),
             nv=None if num_valid is None else torch.as_tensor(num_valid).to(torch.int64).reshape(-1).clone(),
             ids=ids)  # fmt: skip


def _snap(self, seq):
    if seq not in self.snaps:
        assert seq == self.vseq, f"snapshot of chained call {seq} read after call {self.vseq} overwrote it"
        self.snaps[seq] = self.chain_read()
    return self.snaps[seq]


def _pred_seq(self, rec, j):
    """(p0, tokens [nv + 1]) that verify rec ran for row j"""
    if rec["kind"] == "sync":
        p0 = int(rec["start_pos"][j, 0])
        n = int(rec["nv"][j]) if rec["nv"] is not None else 0
        return p0, [int(rec["tokens"][j, i]) for i in range(n + 1)]
    return rec["rows"][j]


def _rec_ids(self, rec):
    """host ids [nb, W] of verify rec (blocking): from its device-chained successor's snapshot, else the decode rows
    it left (then also the MTP stash of its rows, so an ordinary propose drafts from it)"""
    if rec.get("ids") is not None:
        return rec["ids"]
    if rec["rows"] is None and rec["seq"] not in self.succ:
        raise RuntimeError(f"Qwen4 chained verify {rec['seq']} read before its predecessor's propose resolved its rows")
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

    CH = self.CH
    out = torch.full((rec["nb"], rec["W"]), -1, dtype=torch.int64)
    nxt = self.succ.get(rec["seq"])
    if nxt is not None:
        for s, d in _snap(self, nxt).items():
            for i in range(CH):
                if d["pos"][i] != IDLE:
                    out[s, i] = d["draws"][i]
    else:
        dr = self.gen.state.decode.get(0).to(torch.int64) & 0xFFFFFFFF
        d1 = self.mtp.dec.get(0)[:, HS.S_TOK].to(torch.int64) & 0xFFFFFFFF
        self.mtp.stash = {}
        for s in rec["live"]:
            p0, toks = rec["rows"][s]
            for i in range(len(toks)):
                out[s, i] = int(dr[s * CH + i, HS.S_TOK])
            self.mtp.stash[s] = (p0, None, toks[0], d1[s * CH : s * CH + CH].clone(), len(toks))
    rec["ids"] = out
    return out


def _read_ids(self, h):
    """ChainIds -> host ids [nb, 1 + K] (process_decode_output_host)"""
    _cs(self)
    return _rec_ids(self, self.vrec[h.seq])


def _same_sampling(bk, s, sampling) -> bool:
    """row s's sampling parameters are those its device rows already carry (book: GC.SamplingBook)"""
    sd = sampling.seed[s]
    return (float(sampling.temperature[s]), int(sampling.top_k[s]), float(sampling.top_p[s])) == (
        bk.temp[s],
        bk.top_k[s],
        bk.top_p[s],
    ) and (not bk.explicit[s] if sd is None else (bk.explicit[s] and bk._seed(sd) == bk.seed[s]))


def _verify_chained(self, tokens, start_pos, page_table, sampling, num_valid, *, reload_sampling_params,
                    reset_sampling_state, slot_remap=None):  # fmt: skip
    """a chained verify (spec_predecessor given): -> ChainIds (device) or host ids (fallback)"""
    _cs(self)
    g, K, CH = self.gen, self.K, self.CH
    tv0 = time.time()
    tokens = torch.as_tensor(tokens).to(torch.int64)
    start_pos = torch.as_tensor(start_pos).to(torch.int64)
    nb, W = tokens.shape
    nv = torch.as_tensor(num_valid).to(torch.int64).reshape(-1)[:nb]
    live = [s for s in range(nb) if int(start_pos[s, 0]) >= 0]
    pv = self.vrec.get(self.vseq)
    if pv is None or self.vseq in self.succ or self.link is not None:
        raise RuntimeError(f"Qwen4 chained verify: no single unread predecessor (seq {self.vseq}, link {self.link})")
    if self.vseq not in self.snaps and getattr(self, "_snap_rd", None) is not None:
        self.snaps[self.vseq] = self.chain_read()  # the predecessor's own snapshot, before this call overwrites it
    remap = None if slot_remap is None else [int(j) for j in slot_remap]
    ident = remap is None or all(j == i for i, j in enumerate(remap))
    U = next((u for u in self.users if u >= nb), None)
    why = None
    if not (self.mtp is not None and self.mtp.dev and g.ds.B in self.mtp.cd):
        why = "no_dev"
    elif not pv["spec"] or self.res is None or U != self.res or pv["U"] != self.res:
        why = "plain_pred"
    elif not ident or live != pv["live"]:
        why = "rows"
    elif any(int(nv[s]) != K for s in live):
        why = "cap"
    elif any(s in self.pending for s in live):
        why = "pending"
    elif (
        sampling is not None
        and (reload_sampling_params or reset_sampling_state)
        and any(not _same_sampling(g.book, s, sampling) for s in live)
    ):
        why = "sampling"
    else:  # QSA batch-sum limit at the positions of a predecessor that accepted everything (an upper bound)
        need = sum(-(-((int(start_pos[s, 0]) + i) // 4) // 32) for s in live for i in range(K + 1))
        if need > self.tr_cap[U]:
            why = "qsa_cap"
    tm = self.timing
    if why is not None:
        tm["chain_fallback_" + why] = tm.get("chain_fallback_" + why, 0) + 1
        return _chain_fallback(self, pv, tokens, start_pos, page_table, sampling, nv, remap,
                               reload_sampling_params, reset_sampling_state)  # fmt: skip
    g._set_bt_rows({s * CH + i: page_table[s] for s in live for i in range(CH)})
    self.mtp.stash = {}
    self.chain_call()
    rec = _new_rec(self, kind="chain", spec=True, U=self.res, live=live, nb=nb, W=W, rows=None, ids=None)
    self.succ[pv["seq"]] = rec["seq"]
    self.link = dict(kind="dev", pred=pv["seq"], seq=rec["seq"], live=list(live))
    tm["chain_dev"] = tm.get("chain_dev", 0) + 1
    tm["chain_submit_s"] = tm.get("chain_submit_s", 0.0) + time.time() - tv0
    return ChainIds(rec["seq"], nb, W)


def _chain_fallback(self, pv, tokens, start_pos, page_table, sampling, nv, remap, reload_sampling_params,
                    reset_sampling_state):  # fmt: skip
    """the predecessor drained inside the model: its ids (blocking), each row's count by the id walk, its drafts by an
    ordinary propose, then an ordinary verify of the rows the chained call stands for"""
    K = self.K
    nb, W = tokens.shape
    if pv["kind"] == "chain" and pv["rows"] is None:
        raise RuntimeError("Qwen4 chained verify: a device-chained predecessor whose rows were never resolved")
    ids = _rec_ids(self, pv)
    npred = ids.shape[0]
    counts, p_next, col0 = {}, {}, {}
    ct = torch.zeros(npred, W, dtype=torch.int64)
    cp = torch.full((npred, W), -1, dtype=torch.int64)
    acc_p = torch.ones(npred, dtype=torch.int64)
    for j in pv["live"]:
        p0, toks = _pred_seq(self, pv, j)
        c = 1
        while c < len(toks) and toks[c] == int(ids[j, c - 1]):
            c += 1
        counts[j], p_next[j], col0[j] = c, p0 + c, int(ids[j, c - 1])
        ct[j, :c] = ids[j, :c]
        cp[j, :c] = p0 + 1 + torch.arange(c)
        acc_p[j] = c
    d, offered = self.propose(K, ct, cp, acc_p)
    # auto-off (as generator_vllm.propose_draft_tokens): more live rows than the largest chain stack get no drafts. This
    # path hands its drafts to the next propose_draft_tokens through the link, past that check: without this, a user
    # joining a chained single-user stream kept every later step verifying on the plain stack (served c2 with
    # QWEN4_SPEC_USERS=1, 01:58Z: 44 tok/s per user vs 117 plain)
    live_n = int((start_pos[:, 0] >= 0).sum())
    if live_n > self.N and bool(offered.any()):
        self.timing["fallback_over_n"] = self.timing.get("fallback_over_n", 0) + 1
        offered = torch.zeros_like(offered)
    tok_n = torch.zeros(nb, W, dtype=torch.int64)
    pos_n = torch.full((nb, W), -1, dtype=torch.int64)
    nv_n = torch.zeros(nb, dtype=torch.int64)
    acc_n = torch.ones(nb, dtype=torch.int64)
    for i in range(nb):
        if int(start_pos[i, 0]) < 0:
            continue
        j = i if remap is None else remap[i]
        if j not in counts:
            raise RuntimeError(f"Qwen4 chained verify: row {i} continues predecessor row {j}, not one of {pv['live']}")
        n = min(int(nv[i]), int(offered[j]))
        tok_n[i, 0] = col0[j]
        tok_n[i, 1 : n + 1] = d[j, :n].to(torch.int64)
        pos_n[i, : n + 1] = p_next[j] + torch.arange(n + 1)
        nv_n[i], acc_n[i] = n, counts[j]
    ids_n = self.verify(tok_n, pos_n, page_table, sampling, nv_n, acc_n, reload_sampling_params=reload_sampling_params,
                        reset_sampling_state=reset_sampling_state, slot_remap=remap)  # fmt: skip
    _note_sync(self, tok_n, pos_n, nv_n, ids_n)
    self.link = dict(kind="host", pred=pv["seq"], counts=counts, drafts=d, nv=offered)
    return ids_n


def _propose_linked(self, num_drafts, committed_tokens, committed_positions, accepted_counts):
    """propose_draft_tokens for a verify a chained call continued: the drafts that call ran; raises when the runner's
    commit differs from the count the chained call continued"""
    L, self.link = self.link, None
    acc = torch.as_tensor(accepted_counts).to(torch.int64).reshape(-1)
    nb = int(torch.as_tensor(committed_tokens).shape[0])
    K = self.K
    if L["kind"] == "host":
        for j, c in L["counts"].items():
            if j < nb and int(acc[j]) != c:
                raise RuntimeError(f"Qwen4 chained verify: row {j} committed {int(acc[j])}, the model continued {c}")
        return L["drafts"], L["nv"]
    sn = _snap(self, L["seq"])
    if sorted(sn) != sorted(L["live"]):
        raise RuntimeError(f"Qwen4 chained verify: device chains {sorted(sn)}, live rows {L['live']}")
    drafts = torch.zeros(nb, max(int(num_drafts), 1), dtype=torch.int32)
    nvalid = torch.zeros(nb, dtype=torch.int32)
    rec = self.vrec[L["seq"]]
    rec["rows"] = {}
    B = self.gen.B
    for s, d in sn.items():
        c = d["c"]
        if int(acc[s]) != c:
            raise RuntimeError(f"Qwen4 chained verify: row {s} committed {int(acc[s])}, the device continued {c}")
        q0, toks, wsl = self.prev.pop(s)
        if not (c <= len(toks) and all(toks[i] == d["draws"][i - 1] for i in range(1, c))):
            raise RuntimeError(f"Qwen4 chained verify: row {s} count {c} over tokens {toks}, draws {d['draws']}")
        self.gcur[s] = wsl[c - 1]
        for i in range(1, c):
            self._commit(s, q0 + i, toks[i])
        p0, t0 = q0 + c, d["draws"][c - 1]
        self._commit(s, p0, t0)
        dk = [int(v) for v in d["drafts"][:K]]
        seq = [t0] + dk
        self.prev[s] = (p0, seq, [s] + [B + s * K + i for i in range(K)])
        rec["rows"][s] = (p0, seq)
        drafts[s, :K] = torch.as_tensor(dk, dtype=torch.int32)
        nvalid[s] = K
    return drafts, nvalid


SpecGen.read_ids = _read_ids
SpecGen.verify_chained = _verify_chained
SpecGen.note_sync = _note_sync
SpecGen.propose_linked = _propose_linked


def _lead_before(self, first: dict):
    """first {slot: (P, token at P)} of a verify: every slot whose prompt ended at P - 1 gets its last row (h[P - 1],
    token P) through layer 40 (the drafter's KV at P - 1), its row s CH, every other row idle"""
    from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM  # noqa: F401  (same fusion as propose)

    g, CH, m = self.gen, self.CH, self.mtp
    tails = getattr(getattr(getattr(g, "pf", None), "after_layers", None), "tail", None)
    if not tails:
        return
    lead = {}
    for s, (p0, t0) in first.items():
        tl = tails.get(s)
        if tl is not None and tl[0] == p0 - 1:
            lead[s] = (tails.pop(s)[1], int(t0))
    if not lead:
        return
    ds = g.ds
    rows_in = torch.zeros(ds.B, 8192)
    pos = [-1] * 32
    for s, (hl, t0k) in lead.items():
        rows_in[s * CH] = m.fuse(g.embed, hl[None], [t0k])[0]
        pos[s * CH] = first[s][0] - 1
    ds.stream.set(rows_in)
    g.state.set_positions(pos)
    ds.replay_seg(3)
    m.timing["lead"] = m.timing.get("lead", 0) + len(lead)


class _Mtp:
    """host side of the MTP drafter (M3a, functional): the input fusion on the host (spec_mtp.mtp_stream_in) from the
    stashed layer-39 rows of the last verify; the layer and head on device (the chain stack's segments 2 / 3)"""

    def __init__(self, gen):
        from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
        from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM

        self.SM = SM
        self.head_dir = SM.head_dir()
        self.hw = SM.MtpHeadWeights.load(Checkpoint())
        self.eps = 1e-6
        self.stash = {}  # slot -> (verify column-0 position p0, layer-39 rows [n + 1, 8192] of that verify, its token)
        self.timing = dict(propose=0, propose_s=0.0, rows=0, drafted=0)
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

        # the drafter's decode rows (its head and pos program, tt/decode.py mtp_state): greedy (top_k 1), every row
        # active (an inactive row keeps its token); positions come from the host only on the host path
        self.dec = HS.DecodeState(gen.mesh)
        self.dec.set(self.greedy_rows())
        # QWEN4_MTP_DEV=1 (M4a): the fusion on device (spec_mtp.MtpFuseDev), pass 1 inside the verify
        self.dev = os.environ.get("QWEN4_MTP_DEV", "0") == "1"
        self.fd, self.wts = {}, None
        self.cd = {}  # M4b: chain stack B -> ChainDev (QWEN4_SPEC_CHAIN)
        self.sync_dbg = os.environ.get("QWEN4_MTP_DEV_SYNC", "0") == "1"
        self.mesh = gen.mesh
        self.ncall = 0

    def dbg(self, what):
        """QWEN4_MTP_DEV_SYNC=1: synchronize after each step of the device path and log it (hang localisation)"""
        if self.sync_dbg:
            ttnn.synchronize_device(self.mesh)
            logger.info(f"[mtp-dev] call {self.ncall}: {what} done")

    @staticmethod
    def greedy_rows():
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

        return HS.DecodeState.rows([0] * 32, [0] * 32, [(0, 0)] * 32, [0] * 32, [1.0] * 32, [1] * 32, [1.0] * 32)

    def prepare_dev(self, gen, ds):
        """M4a: chain stack ds's fusion (index maps, weights) allocated and its ops run eagerly once (compiled); ds
        resident. Called for EVERY stack before ANY trace capture: a buffer allocated after a capture is flagged by the
        trace-allocation tracker (and, in general, could overlap a freed intermediate of that trace)"""
        F = self.fd.get(ds.B)
        if F is None:
            F = self.SM.MtpFuseDev(gen.mesh, ds.stream, self.hw, eps=self.eps, wts=self.wts)
            self.wts = F.wts
            self.fd[ds.B] = F
            if os.environ.get("QWEN4_FUSE_MK", "0") == "1":  # M4c: r <-> rows as MK programs (tt/mk/gr_rows_stage.py)
                from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_rows_stage import install

                install(F, ds)
        F.release()
        for n in ("h", "s1"):
            F.save(n)
            F.fuse(n)
        if _CHAIN:  # M4b: the chain-build programs + the device input embedding, compiled by one eager run each
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk.chain_stage import ChainDev

            cd = self.cd.get(ds.B)
            if cd is None:
                cd = ChainDev(gen.mesh, ds, F, gen.state.decode.t, self.dec.t, gen.spec.sel_t, gen.spec.K,
                              ds.head.hd.emb, gen.B)  # fmt: skip
                self.cd[ds.B] = cd
            cd.run_a()
            cd.run_b()
            cd.embed()
            F.fuse("s1", chain=True)
            F.chain_perm = None  # isc_chain was rewritten on device: the next set_chain uploads
        ttnn.synchronize_device(gen.mesh)
        self.dec.set(self.greedy_rows())

    def capture_dev(self, gen, ds):
        """M4a: the fusion ops of chain stack ds traced (prepare_dev first); ds resident, after its warm-up"""
        from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

        F = self.fd[ds.B]
        F.release()
        for n in ("h", "s1"):
            F.capture(f"save_{n}", lambda n=n: F.save(n))
            F.capture(f"fuse_{n}", lambda n=n: F.fuse(n, chain=n == "s1"))
        cd = self.cd.get(ds.B)
        if cd is not None:  # M4b: the chained call's pre-phase (A -> MTP pass 2 -> B -> input embedding), one trace

            def pre():
                cd.run_a()
                ds.run_seg(2)  # the MTP pos program: positions from mdec (A wrote the drafting rows')
                F.fuse("s1", chain=True)
                ds.run_seg(3)
                ds.run_seg(4)  # MTP head: d2 into mdec row s CH
                cd.run_b()
                cd.embed()

            F.capture("chain_pre", pre)
        ttnn.synchronize_device(gen.mesh)
        # the buffers allocated inside these captures are the traces' own intermediates and outputs, held for the
        # process (F.hold / F.buf, never freed), so no later allocation can overlap them; the earlier traces (other
        # stacks' fusion traces: all intermediates held; the MK segment traces: preallocated buffers only) leave no freed
        # region behind. The tracker cannot know that: deregister them, as decode.restore_l1 does for its tensors
        seen = set()
        for t in list(F.hold) + list(F.buf.values()):
            if ttnn.is_tensor_storage_on_device(t) and t.is_allocated() and t.buffer_unique_id() not in seen:
                seen.add(t.buffer_unique_id())
                acknowledge_corruptible(t)
        self.dec.set(self.greedy_rows())

    def fuse(self, embed, h, toks):
        """h [n, 8192] (target or MTP stream rows), toks [n] (x[t + 1]) -> MTP input rows [n, 8192]"""
        e = embed[torch.as_tensor(toks, dtype=torch.long)].float()
        return self.SM.mtp_stream_in(self.hw, e, h.float(), 4, self.eps)


def _propose(self, num_drafts, committed_tokens, committed_positions, accepted_counts):
    """SpecGen.propose: drafts [nb, K] int32 + num_valid [nb] int32 for the rows of the last verify (plugin
    propose_draft_tokens). MTP rows of user s (chain rows s CH + i, position p0 + i, i < a): (h[p0 + i], x[p0 + i + 1])
    fill the drafter's KV, row a - 1 drafts x[p0 + a + 1]; chained draft j: (MTP stream of the previous draft row,
    draft j - 1) at position p0 + a + j - 1. Rows without a stash (plain path, not resident) offer nothing."""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

    g, K, CH, m = self.gen, self.K, self.CH, self.mtp
    ct = torch.as_tensor(committed_tokens).to(torch.int64)
    cp = torch.as_tensor(committed_positions).to(torch.int64)
    acc = torch.as_tensor(accepted_counts).to(torch.int64).reshape(-1)
    nb = ct.shape[0]
    Kd = min(int(num_drafts), K)
    drafts = torch.zeros(nb, max(int(num_drafts), 1), dtype=torch.int32)
    nvalid = torch.zeros(nb, dtype=torch.int32)
    if m is None or self.res is None or not m.stash:
        return drafts, nvalid
    t0 = time.time()
    ds = g.ds
    B = ds.B
    users = {}
    lead = {}  # slot -> the prefill's last row (h, token 0), fused ahead of row 0 at position p0 - 1
    d1s = {}
    for s, (p0, h, tok0, d1, nrows) in m.stash.items():
        if s >= nb:
            continue
        a = int(acc[s])
        if not (1 <= a <= nrows) or any(int(cp[s, i]) != p0 + 1 + i for i in range(a)):
            continue  # not the block this stash's verify produced
        tl = getattr(getattr(getattr(g, "pf", None), "after_layers", None), "tail", {}).pop(s, None)
        if tl is not None and tl[0] == p0 - 1 and a < CH:
            lead[s] = (tl[1], int(tok0))
        users[s] = (p0, h, a)
        d1s[s] = d1
    if not users:
        return drafts, nvalid

    tm = m.timing
    if m.dev:
        return _propose_dev(self, users, d1s, lead, Kd, drafts, nvalid, t0)

    def run(rows_in, pos):
        t = time.time()
        ds.stream.set(rows_in)
        m.dec.set(HS.DecodeState.rows([0] * 32, [q & 0xFFFFFFFF for q in pos], [(0, 0)] * 32, [0] * 32,
                                      [1.0] * 32, [1] * 32, [1.0] * 32))  # fmt: skip
        t1 = time.time()
        ds.replay_seg(2)
        ds.replay_seg(3)
        s1 = ds.stream.get(0)
        t2 = time.time()
        ds.replay_seg(4)
        out = m.dec.get(0).to(torch.int64) & 0xFFFFFFFF
        t3 = time.time()
        tm["set_s"] = tm.get("set_s", 0.0) + t1 - t
        tm["seg2_get_s"] = tm.get("seg2_get_s", 0.0) + t2 - t1
        tm["seg3_get_s"] = tm.get("seg3_get_s", 0.0) + t3 - t2
        return s1, out

    tf = time.time()
    rows_in = torch.zeros(B, 8192)
    pos = [-1] * 32
    last = {}
    for s, (p0, h, a) in users.items():
        o = s * CH
        if s in lead:  # row o: (h[p0 - 1], x[p0]) at p0 - 1, then the verify's rows one down
            hl, t0k = lead[s]
            rows_in[o] = m.fuse(g.embed, hl[None], [t0k])[0]
            pos[o] = p0 - 1
            o += 1
            tm["lead"] = tm.get("lead", 0) + 1
        rows_in[o : o + a] = m.fuse(g.embed, h[:a], ct[s, :a])
        for i in range(a):
            pos[o + i] = p0 + i
        last[s] = o + a - 1
    tm["fuse_s"] = tm.get("fuse_s", 0.0) + time.time() - tf
    s1, dr = run(rows_in, pos)
    for j in range(Kd):
        for s, r in last.items():
            drafts[s, j] = int(dr[r, HS.S_TOK])
        if j + 1 >= Kd:
            break
        rows_in = torch.zeros(B, 8192)
        pos = [-1] * 32
        for s, (p0, h, a) in users.items():
            rows_in[s * CH] = m.fuse(g.embed, s1[last[s] : last[s] + 1], [int(drafts[s, j])])[0]
            pos[s * CH] = p0 + a + j
        s1, dr = run(rows_in, pos)
        last = {s: s * CH for s in users}
    for s in users:
        nvalid[s] = Kd
    m.timing["propose"] += 1
    m.timing["rows"] += sum(a for _, _, a in users.values())
    m.timing["drafted"] += len(users)
    m.timing["propose_s"] += time.time() - t0
    return drafts, nvalid


SpecGen.propose = _propose


def _propose_dev(self, users, d1s, lead, Kd, drafts, nvalid, t0):
    """M4a propose: draft 1 came from the verify (pass 1 on device); chained draft j (j >= 1) for user s: row
    s CH + a - 1 in place, (MTP stream, embed[draft j]) at position p0 + a + j - 1, every other row idle. The prefill's
    last row (lead) is written last, by a host-fused row (its KV only)."""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

    g, CH, m = self.gen, self.CH, self.mtp
    ds = g.ds
    F = m.fd[ds.B]
    tm = m.timing
    last = {s: s * CH + a - 1 for s, (p0, h, a) in users.items()}
    for s, r in last.items():
        drafts[s, 0] = int(d1s[s][r - s * CH])
    m.ncall += 1
    for j in range(1, Kd):
        # the drafting row moves to its chain's row 0 (QSA chain mode: a chain's active rows start at row 0; an
        # active row behind idle ones hung layer 40, m4a_dbg 07:01Z); after the first chained step it is there
        perm = list(range(ds.B))
        for s, r in last.items():
            perm[s * CH] = r
        F.set_chain(perm)
        last = {s: s * CH for s in last}
        F.replay("fuse_s1")
        m.dbg(f"p{j} fuse_s1")
        pos = [-1] * 32
        for s, (p0, h, a) in users.items():
            pos[last[s]] = p0 + a + j - 1
        g.state.set_positions(pos)
        m.dbg(f"p{j} set_positions")
        ds.replay_seg(3)
        m.dbg(f"p{j} seg3")
        if j + 1 < Kd:
            F.replay("save_s1")
        ds.replay_seg(4)
        m.dbg(f"p{j} seg4")
        dj = m.dec.get(0)[:, HS.S_TOK].to(torch.int64) & 0xFFFFFFFF
        for s, r in last.items():
            drafts[s, j] = int(dj[r])
    if lead:  # the prompt's last position: (h[P - 1], token 0) at P - 1, layer 40 only (its KV)
        rows_in = torch.zeros(ds.B, 8192)
        pos = [-1] * 32
        for s, (hl, t0k) in lead.items():
            rows_in[s * CH] = m.fuse(g.embed, hl[None], [t0k])[0]
            pos[s * CH] = users[s][0] - 1
        ds.stream.set(rows_in)
        g.state.set_positions(pos)
        ds.replay_seg(3)
        tm["lead"] = tm.get("lead", 0) + len(lead)
    for s in users:
        nvalid[s] = Kd
    tm["propose"] += 1
    tm["rows"] += sum(a for _, _, a in users.values())
    tm["drafted"] += len(users)
    tm["propose_s"] += time.time() - t0
    return drafts, nvalid
