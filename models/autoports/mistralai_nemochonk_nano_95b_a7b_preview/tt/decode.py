"""Decode step: one fused program per sublayer (tt/fused), run back to back on the device; trace-capturable.

    embed (X <- table[tok], hub cores) -> per block: mixer program [-> FFN program] -> LM head (readout, norm, vocab
    slice) -> logits [32, V/TP] bf16 per chip.

Every sublayer program leaves its update (the four chips' partials) in the hub's z landing of its parity; the next
program's hub writes it into X at its head, fused with its own read (head write). Parities alternate along the
sequence. The first program after the embedding has no write at its head; the LM head writes the last sublayer.

All layouts share the hub cores (they hold X): decode_layout() picks a hub rectangle that leaves room for every
program's roles. Landings (resident.py) and the MoE / GDP resident tensors are allocated once, before any program.
"""
from __future__ import annotations

import os

import ttnn

from . import ckpt
from .fused.dense_ffn import FF, DenseFFN
from .fused.embed import Embed, SlotTable
from .fused.gdp_block import GdpMixer, gdp_placement
from .fused.ccl import second_ccl
from .fused.hub import HubPlan, ResidualState, hub_count, rows_for
from .fused.lm_head import LMHead
from .fused.moe_ffn import MoEFFN, MoEWeights, moe_bank_cores, moe_fixed_cores, moe_layout
from .fused.mqa_block import MQA_ROWS, MqaMixer, MqaMixerFused, mqa_const, mqa_placement
from .fused.program import FusedProgram
from .fused.resident import Landings
from .fused.streamer import dram_bank_cores


L1_RESERVE = 320 * 1024  # L1 contract: decode residents in the top 320 KB of each core (doc/DESIGN.md)


def _rects(grid, n):
    shapes = sorted(((w, n // w) for w in range(1, n + 1) if n % w == 0 and w <= grid.x and n // w <= grid.y),
                    key=lambda s: (abs(s[0] - s[1]), -s[0]))
    for w, h in shapes:
        for y0 in range(grid.y - h + 1):
            for x0 in range(grid.x - w + 1):
                yield [(x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + w)]


def decode_layout(mesh, B, *, upc, per_bank=4, moe_per_bank=3, hubs=None, mqa=False, _rows=None):
    """Hub cores and every program's layout: {"hub", "stream" (dense/GDP/LM head streamers), "ccl", "relay",
    "gdp_map", "moe", "mqa"}. mqa: also place the fused MQA role ("mqa": (rects per user, CCL core), mqa_placement)
    on the cores its program leaves free (streamers, hub, CCL, relay). B <= 8: whole rows MQA_ROWS, which hub, CCL,
    relay and GDP avoid (the checked layout, "mqa_rows": True), if they place; else free cores (64 / B per user,
    else 32 / B; "mqa_rows": False), GDP unrestricted (another program)."""
    if mqa and _rows is None and B <= 8:
        try:
            return decode_layout(mesh, B, upc=upc, per_bank=per_bank, moe_per_bank=moe_per_bank, hubs=hubs, mqa=True,
                                 _rows=MQA_ROWS)
        except RuntimeError:
            pass
    grid = mesh.compute_with_storage_grid_size()
    H = hubs or hub_count(B)
    stream = dram_bank_cores(mesh, per_bank)
    rows = tuple(_rows or ())
    st_cores = {(c.x, c.y) for _, c in stream}
    st_taken = st_cores | {(x, y) for y in rows for x in range(grid.x)}
    moe_taken = moe_fixed_cores(mesh, moe_per_bank, B=B)  # B=16 EPB=4: MoE streamers go around the hub
    cc = lambda p: ttnn.CoreCoord(*p)  # noqa: E731
    for run in _rects(grid, H):
        if any(p in st_taken or p in moe_taken for p in run):
            continue
        hub = [cc(p) for p in run]
        taken = st_taken | set(run)
        free = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
        ccl, relay = free[0], free[1]
        ccl2 = second_ccl(free[2:])  # NCF_CCL_LINKS=2: the second link's CCL core (SplitAllGather)
        cl = {ccl, relay} | ({ccl2} if ccl2 else set())
        try:
            gmap = gdp_placement(mesh, B, upc, taken | cl)
            moe = moe_layout(mesh, B, hub, moe_per_bank)
        except RuntimeError:
            continue
        if len(moe["combine"]) < 8:
            continue
        mq = None
        if mqa:
            try:
                mq = mqa_placement(grid, B, st_cores | set(run) | cl, rows=rows)
            except RuntimeError:
                continue
        return dict(hub=hub, stream=stream, ccl=[cc(ccl), cc(ccl2)] if ccl2 else cc(ccl), relay=cc(relay), gdp_map=gmap, moe=moe, mqa=mq,
                    mqa_rows=bool(rows))
    raise RuntimeError(f"no decode layout for B={B}")


def _conn(prefix, which):
    """(write logits, retention logits) of a sublayer's connection: which in {'attention', 'ffn'}."""
    c = f"{prefix}{which}_connection.writer."
    return ckpt.vec(c + "write_logit").tolist(), ckpt.vec(c + "discount.retention_logit").tolist()


class DecodeStep:
    def __init__(self, mesh, model, caches, batch, *, page_table_width=None, upc=None, mqa=None, prefetch=None):
        """model: tt/model.py NemoChonk (blocks, prefill weights: the routed experts are shared); caches: its
        allocate_caches() result (GDP states, MQA caches). Programs are built at the first call, against the
        persistent input / output tensors it receives.
        mqa: "fused" (one program per MQA mixer, the MQA role inside) or "interim" (3 programs + ttnn LayerNorms).
        prefetch: blocks per streamer core a program loads of the next program's weights (0 = off)."""
        self.mesh, self.model, self.caches, self.B = mesh, model, caches, batch
        self.W = page_table_width
        self.TP = int(mesh.shape[1])
        R, RT = rows_for(batch)
        self.upc = upc or (1 if batch <= 8 else 2)
        import os

        # defaults (env overrides for experiments: NEMO_DECODE_MQA=fused|interim, NEMO_DECODE_PREFETCH=blocks)
        # MQA mixer: fused (one program, MQA role) wherever decode_layout places its rows, else interim (3 programs);
        # NEMO_DECODE_MQA=fused|interim forces either
        forced = mqa or os.environ.get("NEMO_DECODE_MQA")
        if forced:
            self.mqa, why = forced, "forced"
        else:  # fused on the checked placements: whole rows MQA_ROWS, and the free-core placement at B=16; B=8's
            # free-core placement is opt-in (NEMO_DECODE_MQA=fused) until test_mqa_decode on its rects and a step pass
            try:
                rows_ok = decode_layout(mesh, batch, upc=upc or (1 if batch <= 8 else 2), mqa=True)["mqa_rows"]
            except RuntimeError:
                rows_ok = None
            if rows_ok:
                self.mqa, why = "fused", f"rows {MQA_ROWS} place at B={batch}"
            elif rows_ok is None:
                self.mqa, why = "interim", f"fused MQA does not place at B={batch}"
            elif batch == 16:  # free-core placement: passed decode_mqaf_b16g2d (16.35 vs interim 19.40 ms/step), l1ctx3
                # and mqaf16_e3 (00fd8d1a642: test_decode_step, buckets at 1M). The served hangs (rc_served fused, 08:38Z;
                # rc_served2 interim, 09:54Z) were a stuck NoC write on chip 1 core (8,0) under NEMO_MOE_EPB16=4 (2 again
                # since 9f798fb7e57), not this placement. With qlnx by default at B=16 (mqa/decode.mqa_exp: fused alone
                # had a teacher-forced KL max 0.563 vs interim, qlnx 0.018).
                # Back to interim by default for the release: fused + qlnx hung the device in serving after 157K decode
                # steps (rc_served5 at ab3f596efeb, 19:31Z, swe100: a traced B=16 step with 3 active rows after a slot
                # remap and re-capture; check_cb_inactive passed, no callstacks). Interim has the clean served record
                # (rc_served3: 251K B=16 steps). NEMO_DECODE_MQA=fused opts in (B=16 decode -15 %).
                self.mqa, why = "interim", "free-core fused placement at B=16 hung in serving (rc_served5); opt-in"
            else:
                self.mqa, why = "interim", (f"fused MQA rows {MQA_ROWS} do not place at B={batch}; free-core "
                                            "placement not yet validated (NEMO_DECODE_MQA=fused forces)")
        self.mqa_choice = f"{self.mqa} ({why})"
        print(f"[decode] decode MQA: {self.mqa_choice}", flush=True)
        self.prefetch = int(os.environ.get("NEMO_DECODE_PREFETCH", "0")) if prefetch is None else prefetch
        # MoE -> GDP prefetch (opt-in, shelved: job pf_moe placed 0 programs, the MoE expert workers and streamers
        # occupy every GDP streamer core): NEMO_DECODE_PF_MOE="pre:ring[:delay_cycles]" GDP blocks (12 tiles, 13 KB):
        # every GDP mixer streams from one resident ring of `ring` blocks; each MoE FFN program loads the next GDP's
        # first `pre` blocks per core into it on the GDP streamer cores it leaves free
        pf = os.environ.get("NEMO_DECODE_PF_MOE", "")
        self.pf_moe = tuple(int(v) for v in pf.split(":")) if pf else None
        assert not (self.pf_moe and self.prefetch), "NEMO_DECODE_PF_MOE and NEMO_DECODE_PREFETCH are exclusive"
        self.record_routes = bool(os.environ.get("NEMO_ROUTES_DUMP"))
        self.routes = []  # per recorded call: int array [MoE layers, B, 10] of expert ids
        self.lay = decode_layout(mesh, batch, upc=self.upc, mqa=self.mqa == "fused")
        self.state = ResidualState(HubPlan(mesh, batch, self.lay["hub"]))
        self.land = Landings(mesh, batch)
        self._built_for = None
        self.programs = []

    # ------------------------------------------------------------------ build
    def _build(self, tok, pos, page_table, logits):
        from .gdp import decode as gd
        from .gdp import role as gr
        from .moe import role as MR

        mesh, B, lay, st = self.mesh, self.B, self.lay, self.state
        # this step's hub-state shadow (decode buckets: the last ResidualState created is another bucket's, and
        # residents placed in its shadow would sit outside this step's L1 map: job moe_wringbk, 362 KB at B=16)
        from .fused.resident import use_shadow

        use_shadow(mesh, B)
        progs = []
        # embedding: its own small program on the hub cores
        # embedding + the step's GDP slot table (inactive rows -> the dummy slot): one small program
        dummy = self.model.dummy_slot
        slot_tab = gd.slot_table(mesh, [dummy] * 32)
        mqa_io = self._mqa_io(pos, page_table) if any(b.mixer == "mqa" for b in self.model.blocks) else None
        ep = FusedProgram(mesh, "embed")
        Embed(ep, st, self.model.embed.w, tok).role()
        pad = mqa_io is not None and mqa_io["pt"] is not page_table
        SlotTable(ep, lay["relay"], pos, slot_tab, B, dummy, pos32=mqa_io["pos"] if mqa_io else None,
                  pt=page_table if pad else None, pt16=mqa_io["pt"] if pad else None).role()
        progs.append(ep)
        gres = None
        # NEMO_ROUTES_DUMP: the MoE routes landing stays resident (MoEResident mode "routes", B x 128 B; the other
        # landings stay program landings) so each MoE program's route records can be read after it (record_routes;
        # for tools/roofline.py --routes)
        mres = MR.MoEResident(mesh, B, lay["moe"]["red"], mode="routes" if self.record_routes else None)
        self.mres = mres
        self._keep = [slot_tab]
        # cross-program prefetch: GDP and dense FFN programs (same streamer cores, 209 KB rings) take alternating
        # resident rings; each loads the next one's first blocks after its own (prefetch_into below)
        rings, nring = None, [0]
        if self.prefetch:
            from .fused.resident import Rings

            rings = Rings(mesh, [c for _, c in lay["stream"]], 8 * 24 * 1088)
            self._keep.append(rings)

        gring, gring_cores, gkw = None, None, {}
        if self.pf_moe:
            from .fused.resident import Rings

            try:  # stream cores + the GDP extra-reader candidates (a resident reserves its range on every core)
                gring_cores = [c for _, c in dram_bank_cores(mesh, 5)]
            except RuntimeError:
                gring_cores = [c for _, c in lay["stream"]]
            gring = Rings(mesh, gring_cores, self.pf_moe[1] * 12 * 1088, n=1)
            self._keep.append(gring)
            gkw = dict(ring_tensor=gring[0], ring_blocks=self.pf_moe[1], ring_cores=gring_cores)

        def ring():
            if rings is None:
                return None
            nring[0] += 1
            return rings[nring[0] - 1]
        parity = 0
        head = "first"
        for i, b in enumerate(self.model.blocks):
            mp = ckpt.sub(b, "mixer")
            # ---- mixer
            if b.mixer == "gdp":
                if gres is None:
                    gres = gr.GdpResident(mesh, B, users_per_core=self.upc, placement_map=lay["gdp_map"])
                w = gd.GdpWeights(b)
                consts = gd.GdpDecode(mesh, w, state=self.caches["gdp"][b.idx])
                prog = GdpMixer(mesh, st, self.land, gres, consts, slot_tab, w,
                                gamma=ckpt.vec(mp + "attention_norm.weight"),
                                read_logits=ckpt.vec(mp + "attention_connection.reader.read_logit").tolist(),
                                write_logits=None, retention_logits=None, placement=lay["stream"],
                                ccl_core=lay["ccl"], relay_core=lay["relay"], users_per_core=self.upc, parity=parity,
                                head=head, cache_name=f"b{b.idx}_gdp", trace=False,
                                **(gkw or dict(ring_tensor=ring())))
                self._keep.append(consts)
            elif self.mqa == "fused":
                from .mqa import golden as mg

                prog = MqaMixerFused(mesh, st, self.land, self.caches["mqa"][b.idx], mg.load_weights(b), mqa_io,
                                     max_ctx=(self.W + 15) // 16 * 16 * self.caches["mqa"][b.idx].block_size,
                                     gamma=ckpt.vec(mp + "attention_norm.weight"),
                                     read_logits=ckpt.vec(mp + "attention_connection.reader.read_logit").tolist(),
                                     placement=lay["stream"], ccl_core=lay["ccl"], relay_core=lay["relay"],
                                     parity=parity, head=head, cache_name=f"b{b.idx}_mqaf", trace=False,
                                     mqa=lay["mqa"])
            else:
                from .mqa import golden as mg

                prog = MqaMixer(mesh, st, self.land, self.caches["mqa"][b.idx], mg.load_weights(b),
                                self.model.mixer_w[i], mqa_io,
                                max_ctx=(self.W + 15) // 16 * 16 * self.caches["mqa"][b.idx].block_size,
                                gamma=ckpt.vec(mp + "attention_norm.weight"),
                                read_logits=ckpt.vec(mp + "attention_connection.reader.read_logit").tolist(),
                                placement=lay["stream"], ccl_core=lay["ccl"], relay_core=lay["relay"], parity=parity,
                                head=head, cache_name=f"b{b.idx}_mqa", trace=False)
            progs.append(prog)
            wl, rl = _conn(mp, "attention")
            head = (wl, rl, prog.zcount_out)
            parity ^= 1
            # ---- FFN
            if b.ffn == "dense":
                fp = ckpt.sub(b, "ffn")
                w1 = ckpt.linear(fp + "ffn.ffn.w1").float()
                w2 = ckpt.linear(fp + "ffn.ffn.w2").float()
                prog = DenseFFN(mesh, st, w1, w2, gamma=ckpt.vec(fp + "ffn_norm.weight"),
                                read_logits=ckpt.vec(fp + "ffn_connection.reader.read_logit").tolist(),
                                write_logits=None, retention_logits=None, placement=lay["stream"],
                                ccl_core=lay["ccl"], relay_core=lay["relay"], parity=parity, head=head,
                                cache_name=f"b{b.idx}_dense", trace=False, ring_tensor=ring())
            elif b.ffn == "moe":
                mw = MR.MoEDecodeWeights(mesh, b, experts=self.model.ffn_w[i].experts)
                prog = MoEFFN(mesh, st, self.land, mres, mw, MoEWeights(b), lay["moe"], prev_write_logits=head[0],
                              prev_retention_logits=head[1], zcount_prev=head[2], parity=parity, pos_addr=pos.buffer_address(),
                              cache_name=f"b{b.idx}_moe", trace=False)
            else:
                continue
            progs.append(prog)
            fp = ckpt.sub(b, "ffn")
            wl, rl = _conn(fp, "ffn")
            head = (wl, rl, prog.zcount_out)
            parity ^= 1
        # ---- LM head
        TP = self.TP
        V = ckpt.VOCAB // TP
        out_w = ckpt.raw("output.weight")
        slices = [out_w[c * V:(c + 1) * V].float() for c in range(TP)]
        lm = LMHead(mesh, st, slices, gamma=ckpt.vec("norm.weight"),
                    readout_logits=ckpt.vec("wide_residual_readout.read_logit").tolist(), placement=lay["stream"],
                    logits=logits, trace=False, head=head, parity=parity, cache_name="lm_head")
        progs.append(lm)
        self.programs = progs
        if rings is not None:
            for a, b in zip(progs, progs[1:]):
                sa, sb = getattr(a, "streamers", None), getattr(b, "streamers", None)
                if sa is not None and sb is not None and sa.ring_tensor is not None and sb.ring_tensor is not None:
                    sa.prefetch_into(sb, self.prefetch)
        if gring is not None:
            from .fused.streamer import prefetch_role

            delay = self.pf_moe[2] if len(self.pf_moe) > 2 else 0
            npf = 0
            for a, b in zip(progs, progs[1:]):
                if isinstance(a, MoEFFN) and isinstance(b, GdpMixer):
                    npf += prefetch_role(a.prog, b.streamers, self.pf_moe[0], delay=delay) is not None
            print(f"[decode] MoE -> GDP prefetch: {npf} programs, {self.pf_moe[0]} of {self.pf_moe[1]} ring blocks "
                  f"({self.pf_moe[1] * 12 * 1088 // 1024} KB resident ring), delay {delay} cycles", flush=True)
        self.step_trace = None
        if os.environ.get("NEMO_STEP_TRACE"):  # profiling: every program's Tracer marks into one shared tensor
            from .fused.program import StepTrace

            fps = []
            for q in progs:
                fps += [q.p1, q.p3] if isinstance(q, MqaMixer) else [getattr(q, "prog", q)]
            self.step_trace = StepTrace(mesh, len(fps))
            for k, fp in enumerate(fps):
                fp.enable_trace(shared=(self.step_trace, k))
            self._traced = fps
        self._check_l1(progs)
        self.steps = []
        for q in progs:
            if isinstance(q, (MqaMixer, MqaMixerFused)):
                self.steps.append(q.run)
            else:
                fp = q.prog if hasattr(q, "prog") else q
                d = fp.descriptor()
                self.steps.append(lambda fp=fp, d=d: fp.run(descriptor=d))

    def timeline(self, chip=0):
        """After a step ran with NEMO_STEP_TRACE=1: per program (name, first mark, last mark) in us from the step's
        first mark, on one chip (wall clock at 1.35 GHz)."""
        marks = []
        for fp in self._traced:
            tr = fp.read_trace()[chip]
            own = {(c.x, c.y) for r in fp.roles for c in r.cores}  # only a program's own cores write its slot
            marks.append([t for xy, core in tr.items() if xy in own for ev in core.values() for _, t in ev if t])
        # the last replay's marks cluster within one step; stale words (roles without Tracer.init, earlier runs) lie
        # far from them: keep marks within 100 ms of the median mark (signed, 32-bit wrap-safe), per program
        allm = sorted(t for m in marks for t in m)
        if not allm:
            return [(fp.name, None, None) for fp in self._traced]
        med = allm[len(allm) // 2]
        d = lambda t: ((((t - med) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)) / 1350.0  # noqa: E731
        rows = []
        for fp, m in zip(self._traced, marks):
            kept = [d(t) for t in m if abs(d(t)) < 100e3]
            rows.append((fp.name, min(kept) if kept else None, max(kept) if kept else None))
        # origin: the first sublayer program's first mark (else the earliest kept mark)
        t0 = rows[1][1] if len(rows) > 1 and rows[1][1] is not None else min(r[1] for r in rows if r[1] is not None)
        return [(n, a - t0 if a is not None else None, b - t0 if b is not None else None) for n, a, b in rows]

    def _check_l1(self, progs):
        """L1 contract (doc/DESIGN.md): every decode resident (hub state, landings, shared staging, prefetch rings,
        per-program L1 tensors, global semaphores) lies in the top L1_RESERVE bytes of each core; prefill programs'
        static CBs end below that."""
        from .fused import ccl as fccl

        from ttnn._ttnn import reports

        info = reports.get_device_info(self.mesh)
        # L1 banks start at the allocator base (address_at_first_l1_bank is bank 0's offset from it, 0) and end
        # below L1_SMALL: top = base + bank size (1548288 with the +64 KB kernel-config ring and 24 KB L1_SMALL)
        top = int(info.address_at_first_l1_cb_buffer) + int(info.address_at_first_l1_bank) + int(info.l1_bank_size)
        seen, lows, where = set(), [], {}

        def visit(o, depth, path):
            if id(o) in seen or depth > 4:
                return
            seen.add(id(o))
            if isinstance(o, ttnn.Tensor):
                try:
                    if o.is_allocated() and o.memory_config().buffer_type == ttnn.BufferType.L1:
                        a = int(o.buffer_address())
                        lows.append(a)
                        where.setdefault(a, path)
                except RuntimeError:
                    pass
                return
            if type(o).__name__ == "GlobalSemaphore":
                a = int(ttnn.get_global_semaphore_address(o))
                lows.append(a)
                where.setdefault(a, path)
                return
            if isinstance(o, dict):
                for k, v in o.items():
                    visit(v, depth + 1, f"{path}[{k}]")
            elif isinstance(o, (list, tuple)):
                for i, v in enumerate(o):
                    visit(v, depth + 1, f"{path}[{i}]")
            elif hasattr(o, "__dict__") and not isinstance(o, type) and type(o).__module__.startswith(
                    ("models.", "__main__")):
                for k, v in vars(o).items():
                    visit(v, depth + 1, f"{path}.{k}" if path else f"{type(o).__name__}.{k}")

        for name, o in [("state", self.state), ("land", self.land), ("keep", self._keep),
                        ("scratch", fccl._STAGING), ("progs", progs)]:
            visit(o, 0, name)
        # L1 map, top down: each resident's address and the gap to the next one above it (its size, roughly)
        addrs = sorted(where, reverse=True)
        prev = top
        for a in addrs:
            print(f"[decode] L1 {a:8d} ({(prev - a) / 1024:7.1f} KB) {where[a][:110]}", flush=True)
            prev = a
        low = min(lows)
        self.l1_reserved = top - low
        allb = [int(b.address) for b in reports.get_buffers(self.mesh) if "L1" in str(b.buffer_type)
                and "SMALL" not in str(b.buffer_type)]
        if allb:
            print(f"[decode] all L1 buffers in the process: lowest {min(allb)} ({(top - min(allb)) / 1024:.1f} KB "
                  f"below the top), highest {max(allb)}", flush=True)
            assert max(allb) < top, f"an L1 buffer at {max(allb)} lies above the computed L1 top {top}"
        fps = []
        for q in progs:
            fps += [getattr(q, n_) for n_ in ("p1", "p2", "p3", "prog") if hasattr(q, n_)] or [q]
            st_ = getattr(q, "stage", None)  # the interim MQA mixer's stage runs its own program
            if getattr(st_, "prog", None) is not None and all(st_.prog is not f for f in fps):
                fps.append(st_.prog)
        land = max((getattr(fp, "_land_end", 0), fp.name) for fp in fps if hasattr(fp, "name"))
        print(f"[decode] program landings (static CBs at the CB base): largest {land[0] / 1024:.1f} KB ({land[1]})",
              flush=True)
        print(f"[decode] L1 residents: lowest {low} (top {top}): {self.l1_reserved / 1024:.1f} KB of "
              f"{L1_RESERVE // 1024} KB", flush=True)
        assert low >= top - L1_RESERVE or self.step_trace is not None, (
            f"decode L1 residents take {self.l1_reserved} B below the L1 top, over the {L1_RESERVE} B contract")
        # every program's static CB region, per core, ends below the reserve (tt-metal checks it only at the first
        # enqueue, against the L1 buffers alive then: the served 1M-context clash with the other bucket's residents)
        limit = top - L1_RESERVE
        worst = []
        for fp in fps:
            if not hasattr(fp, "static_cb_end"):
                continue
            ends = fp.static_cb_end()
            if ends:
                xy, (end, cbn) = max(ends.items(), key=lambda kv: kv[1][0])
                worst.append((end, fp.name, xy, cbn))
        worst.sort(reverse=True)
        if worst:
            e, n, xy, cbn = worst[0]
            print(f"[decode] static CB regions: highest end {e} ({n}, core {xy}, last CB {cbn}); limit {limit} "
                  f"(top - {L1_RESERVE // 1024} KB): margin {(limit - e) / 1024:.1f} KB", flush=True)
        over = [w for w in worst if w[0] > limit]
        assert not over, "decode programs' static CBs cross into the L1 reserve (L1 contract): " + "; ".join(
            f"{n} core {xy} ends at {e} (+{(e - limit) / 1024:.1f} KB, last CB {cbn})" for e, n, xy, cbn in over[:8])

    def _mqa_io(self, pos, page_table):
        """The MQA stage's persistent io tensors (shared by the 8 MQA blocks): pos as [1, 32] (the slot role pads
        it each step), the page table as given when its width is a multiple of 16, else a padded copy (slot role)."""
        import torch

        mesh, B = self.mesh, self.B
        W16 = (self.W + 15) // 16 * 16  # the MQA stage reads rows of a multiple of 16 entries

        def rm(shape, dtype, shard=False):
            z = torch.zeros(shape, dtype=torch.int32 if dtype == ttnn.int32 else torch.bfloat16)
            return ttnn.from_torch(z, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1) if shard
                                   else ttnn.ReplicateTensorToMesh(mesh))
        TP = self.TP
        return dict(q=rm((B, 1024 * TP), ttnn.bfloat16, True), qi=rm((B, 512), ttnn.bfloat16),
                    wi=rm((B, 32), ttnn.bfloat16), kvnew=rm((B, 512), ttnn.bfloat16),
                    kinew=rm((B, 128), ttnn.bfloat16), pos=rm((1, 32), ttnn.int32),
                    pt=page_table if W16 == self.W else rm((B, W16), ttnn.int32),
                    out=rm((B, 1024 * TP), ttnn.bfloat16, True), const=mqa_const(mesh))

    # ------------------------------------------------------------------ run
    def __call__(self, tok, pos, page_table, logits):
        key = tuple(t.buffer_address() for t in (tok, pos, page_table, logits))
        if self._built_for is None:
            self._build(tok, pos, page_table, logits)
            self._built_for = key
        elif key != self._built_for:
            raise RuntimeError("DecodeStep inputs moved: the programs hold their addresses")
        if not self.record_routes:
            for f in self.steps:
                f()
            return logits
        import numpy as np
        import torch

        from .fused.moe_ffn import MoEFFN

        rec = []
        for q, f in zip(self.programs, self.steps):
            f()
            if isinstance(q, MoEFFN):  # route record [t] = {ids[16] int32, wts[16] fp32, ...} (moe/role.py ROUTE)
                ttnn.synchronize_device(self.mesh)
                r = self.mres.read("routes", q.moe.expert_cores[0])[0].view(torch.int32)[: self.B * 32]
                rec.append(r.reshape(self.B, 32)[:, :10].numpy().astype(np.int32))
        self.routes.append(np.stack(rec))
        return logits
