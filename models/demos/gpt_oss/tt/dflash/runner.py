# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Greedy batch-1 DFlash with the gpt-oss target (tt_transformers Generator) and the z-lab drafter.

Per round, all on device: the drafter's draft pass (dflash/fused_draft.py) writes [last token, 7 drafts] into the verify
pass's token input; the 8-row verify pass (dflash/verify.py) computes the target's argmax for every row, the acceptance,
and the next round's drafter / verify / context inputs; the context pass adds the accepted rows' target features to the
drafter's K / V cache. The host reads one [block, argmaxes] result per round. The three passes are captured as one
trace, replayed once per round, after one eager compile pass (capture_traces).
"""

import time

import torch
from loguru import logger

import ttnn

from .capture import TargetCapture

PROMPT_CHUNK = 256  # prompt-context rows per drafter call (the verify pass's persistent L1 buffers limit the matmul)


class DFlashRunner:
    def __init__(self, generator, model, page_table, kv_cache, draft, eos_ids=(200002, 200012)):
        from .fused_draft import FusedDraft
        from .verify import FusedVerify

        self.generator, self.model, self.page_table, self.kv_cache = generator, model, page_table, kv_cache
        self.draft = draft
        self.capture = TargetCapture(model, draft.target_layer_ids)
        self.eos_ids = set(eos_ids)
        self.V = model.vocab_size
        kv = kv_cache[0] if isinstance(kv_cache[0][0], list) else kv_cache
        look16 = "1" in (
            __import__("os").environ.get("DFLASH_B1_LOOK16", "0"),
            __import__("os").environ.get("DFLASH_B1_K15", "0"),
        )
        self._look16_kw = {}
        # (DFLASH_B2_R8: the two-user 16-row verify, dflash/two_user.py, shares them the same way)
        b2r8 = __import__("os").environ.get("DFLASH_B2_R8", "0") == "1"
        if look16:  # (the 16-row lookup verify shares the 8-row one's boundary receive slots and partial)
            from ..fused_decode.boundary import rowtile_pages, shared_helper_slots

            H = model.hf_config.hidden_size
            _split = __import__("os").environ.get("DFLASH_L16_SPLIT", "").split(",")  # (diagnosis)
            self._look16_kw = (
                {}
                if "noslots" in _split
                else dict(
                    # (the 8-row helpers (0..3, 2) and the 16-row ones (verify.py LOOK16_HELPERS): (0..8, 2))
                    boundary_slots=shared_helper_slots(
                        model.mesh_device, H, [(x, 2) for x in range(9)], model.mesh_device.shape[1], 6
                    )
                )
            )
            self.verify = FusedVerify(
                model,
                page_table,
                kv,
                rows=draft.block,
                capture_layers=draft.target_layer_ids,
                partial_pages=None if "nopart" in _split else rowtile_pages(H, 16),
                **self._look16_kw,
            )
        else:
            self.verify = FusedVerify(model, page_table, kv, rows=draft.block, capture_layers=draft.target_layer_ids)
        _dt = {"bfp4": ttnn.bfloat4_b}.get(__import__("os").environ.get("DFLASH_DRAFT_DTYPE", ""), ttnn.bfloat8_b)
        self.fused = FusedDraft(draft, self.verify, dtype=_dt)
        self.verify.set_context_buffer(self.fused.ctx_buf, self.fused.ctx_split)
        # the verify pass's argmax merge computes the acceptance and writes the next round's inputs
        self.verify.set_accept(
            draft.mask_token_id,
            [self.verify.pos, draft.t_toks, draft.t_pos, draft.t_rot, draft.t_bound, draft.t_cpos, draft.t_crot],
        )
        self.verify16 = None
        self.lookup16_trace = None
        self.verify4 = None  # (img_b1k DFLASH_B1_V4) the 4-row verify of drafter rounds: [last, d1 .. d3]
        self.look4_trace = self.round4_trace = None
        if __import__("os").environ.get("DFLASH_B1_V4", "0") == "1":
            self.verify4 = FusedVerify(
                model,
                page_table,
                kv,
                rows=4,
                capture_layers=draft.target_layer_ids,
                share=self.verify,
                alias=self.verify,
            )
            self.verify4.set_context_buffer(self.fused.ctx_buf, self.fused.ctx_split)
            self.verify4.set_accept(
                draft.mask_token_id,
                [self.verify.pos, draft.t_toks, draft.t_pos, draft.t_rot, draft.t_bound, draft.t_cpos, draft.t_crot],
                draft.block,
            )
        self.verify2 = None  # (DFLASH_B1_V2) the 2-row verify of drafter rounds: [last, d1]
        self.round2_trace = None
        if __import__("os").environ.get("DFLASH_B1_V2", "0") == "1":
            self.verify2 = FusedVerify(
                model,
                page_table,
                kv,
                rows=2,
                capture_layers=draft.target_layer_ids,
                share=self.verify,
                alias=self.verify,
            )
            self.verify2.set_context_buffer(self.fused.ctx_buf, self.fused.ctx_split)
            self.verify2.set_accept(
                draft.mask_token_id,
                [self.verify.pos, draft.t_toks, draft.t_pos, draft.t_rot, draft.t_bound, draft.t_cpos, draft.t_crot],
                draft.block,
            )
        if "1" in (
            __import__("os").environ.get("DFLASH_B1_LOOK16", "0"),
            __import__("os").environ.get("DFLASH_B1_K15", "0"),
        ) and "nobuild" not in __import__("os").environ.get("DFLASH_L16_SPLIT", "").split(","):
            self._init_look16(model, page_table, kv, draft)
        # the drafter's and verify pass's resident L1 buffers stay allocated across prefills: the prefill ops fit their
        # circular buffers below them (the routed-expert MoE and 2D projections otherwise claim nearly all of L1)
        model.set_prefill_l1_end(model.mesh_device.lowest_occupied_compute_l1_address() or 0)
        self.round_trace = None
        self.lookup_trace = None

    def _init_look16(self, model, page_table, kv, draft):
        """(DFLASH_B1_LOOK16) the 16-row lookup round: [anchor, 15 lookup tokens] through a 16-row verify pass (its own
        buffers, the 8-row verify's weight copies), the host's acceptance (no device accept: the next round's inputs
        are host writes), and the drafter context of all 16 rows at positions p .. p + 15 in two 8-row context passes
        (rows past the accepted length sit past every later drafter bound until accepted rows overwrite them)."""
        from .draft import ROWS
        from .verify import FusedVerify

        mesh = model.mesh_device
        self.verify16 = FusedVerify(
            model, page_table, kv, rows=16, capture_layers=draft.target_layer_ids, share=self.verify, **self._look16_kw
        )
        buf = self.fused.ctx_buf
        self.ctx_b = ttnn.from_torch(
            torch.zeros(list(buf.shape)),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=buf.memory_config(),
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.verify16.set_context_halves(buf, self.ctx_b, self.fused.ctx_split)

        def dev(t, dtype):
            return ttnn.from_torch(
                t,
                dtype=dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        # per half: the context positions (-1: no write) and RoPE rows of the drafter's context pass
        self.cpos16 = [dev(torch.full((ROWS,), -1, dtype=torch.int32), ttnn.int32) for _ in range(2)]
        self.crot16 = [dev(torch.zeros(1, ROWS, dtype=torch.int32), ttnn.uint32) for _ in range(2)]

    def _context_half(self, h):
        """(DFLASH_B1_LOOK16) the drafter's 8-row context pass on half h of a 16-row lookup round (context buffer,
        positions and RoPE rows of that half)."""
        d, f = self.draft, self.fused
        keep = (f.ctx_buf, d.t_cpos, d.t_crot)
        try:
            f.ctx_buf = self.ctx_b if h else keep[0]
            d.t_cpos, d.t_crot = self.cpos16[h], self.crot16[h]
            f.context()
        finally:
            f.ctx_buf, d.t_cpos, d.t_crot = keep

    def _zero_partial(self, device=False):
        """(DFLASH_B1_LOOK16) after a 16-row pass, zero the 8-row pad bytes of the shared partial: the 16-row row-tile
        data covers bytes the 8-row layout leaves as pad (the second half of page 22 at hidden 2880), and the 8-row
        boundary sends whole pages whose pad must stay zero (the RMSNorm statistic sums every received page).
        DFLASH_L16_ZPART=1 (default): device = True calls (lookup16_pass, traced) run kernels/l1_zero.cpp on the
        boundary core over the pad bytes only; 2: host write of the whole partial after the pass (device = False
        calls); 0: off (diagnosis)."""
        mode = __import__("os").environ.get("DFLASH_L16_ZPART", "1")
        if mode == "1" and device:
            from ..fused_decode.boundary import BOUNDARY_CORE, KERNEL_DIR, rowtile_pages

            v = self.verify
            H = self.model.hf_config.hidden_size
            data = -(-H // 32) * 8 * 2 * 32  # the 8-row row-tile bytes
            end = rowtile_pages(H, 8) * 2048  # the pages the 8-row boundary sends
            if end <= data:
                return
            c = ttnn.CoreCoord(*BOUNDARY_CORE)
            mesh_program = ttnn.MeshProgramDescriptor()
            for coord in v.boundary.coords:
                rt = ttnn.RuntimeArgs()
                rt[c.x][c.y] = [v.partial.buffer_address() + data, end - data]
                kernel = ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "l1_zero.cpp"),
                    core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]),
                    compile_time_args=[],
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                )
                mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                    kernels=[kernel], semaphores=[], cbs=[]
                )
            ttnn.generic_op([v.partial, v.partial], mesh_program)  # (generic_op wants >= 2 io tensors)
        elif mode == "2" and not device:
            if getattr(self, "_pz", None) is None:
                from ..fused_decode.boundary import flat_shape

                self._pz = ttnn.from_torch(
                    torch.zeros(flat_shape(0, self.verify.partial_pages)),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.model.mesh_device),
                )
            ttnn.copy_host_to_device_tensor(self._pz, self.verify.partial)

    def _zero_pad4(self, rows=4):
        """(DFLASH_B1_V4 / V2) before a 4- (2-) row pass: zero that layout's pad bytes of the shared partial (an 8-row
        pass leaves its data there; the boundary sends whole pages, whose pad must be zero for the RMSNorm sums)."""
        from ..fused_decode.boundary import BOUNDARY_CORE, KERNEL_DIR, rowtile_pages

        v = self.verify
        H = self.model.hf_config.hidden_size
        data = -(-H // 32) * rows * 2 * 32  # the rows' row-tile bytes
        end = rowtile_pages(H, rows) * 2048
        if end <= data:
            return
        c = ttnn.CoreCoord(*BOUNDARY_CORE)
        mesh_program = ttnn.MeshProgramDescriptor()
        for coord in v.boundary.coords:
            rt = ttnn.RuntimeArgs()
            rt[c.x][c.y] = [v.partial.buffer_address() + data, end - data]
            kernel = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "l1_zero.cpp"),
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]),
                compile_time_args=[],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=[kernel], semaphores=[], cbs=[]
            )
        ttnn.generic_op([v.partial, v.partial], mesh_program)

    def look4_pass(self):
        """(DFLASH_B1_V4) the 4-row verify + the drafter context pass."""
        self._zero_pad4()
        self.verify4.forward()
        self.fused.context()

    def look2_pass(self):
        """(DFLASH_B1_V2) the 2-row verify + the drafter context pass."""
        self._zero_pad4(2)
        self.verify2.forward()
        self.fused.context()

    def lookup16_pass(self):
        """(DFLASH_B1_LOOK16) the 16-row lookup round's passes: verify (16 rows) + the drafter context of both halves."""
        _split = __import__("os").environ.get("DFLASH_L16_SPLIT", "").split(",")  # (diagnosis)
        if "norun" in _split:
            return
        if "noverify" not in _split:
            self.verify16.forward()
            self._zero_partial(device=True)
        if "noctx" not in _split:
            self._context_half(0)
            self._context_half(1)

    def l16_diag(self):
        """(DFLASH_L16_DIAG, diagnosis, once) the 16-row verify vs the 8-row one over the first n layers (+ the LM tail):
        the same 8 random tokens at positions 0 .. 7 (16 rows: 8 more after them); logs per n how many of rows 0-7's
        argmaxes agree, the first n with disagreement localizes the broken op (eager; the null KV block)."""
        import os as _os

        if _os.environ.get("DFLASH_L16_DIAG", "0") != "1" or getattr(self, "_l16_diag_done", False):
            return
        self._l16_diag_done = True
        mesh = self.model.mesh_device
        rep = ttnn.ReplicateTensorToMesh(mesh)
        g = torch.Generator().manual_seed(1)
        toks = torch.randint(1000, 60000, (16,), generator=g, dtype=torch.int32)
        v8, v16 = self.verify, self.verify16
        full8, full16 = v8.layers, v16.layers
        res = {}
        for n in [int(x) for x in _os.environ.get("DFLASH_L16_DIAG_NS", "0,1,2,3,4,8,24").split(",")]:
            try:
                v8.layers, v16.layers = full8[:n], full16[:n]
                for v, k in ((v16, 16), (v8, 8)):
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(
                            toks[:k].reshape(1, k), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
                        ),
                        v.tokens,
                    )
                    v.set_positions(0)
                    v.forward()
                    if v is v16:
                        self._zero_partial(device=True)
                        self._zero_partial()  # (the 8-row pass after it needs the shared partial's pad zero)
                ttnn.synchronize_device(mesh)
                r16 = ttnn.to_torch(ttnn.get_device_tensors(v16.result)[0]).reshape(-1).long().tolist()
                r8 = ttnn.to_torch(ttnn.get_device_tensors(v8.result)[0]).reshape(-1).long().tolist()
                a16, a8 = r16[16:32], r8[8:16]
                res[n] = (sum(int(x == y) for x, y in zip(a16[:8], a8)), a16[:4], a8[:4], r16[:2], r8[:2])
            except Exception as e:
                res[n] = repr(e)[:200]
            finally:
                v8.layers, v16.layers = full8, full16
        logger.info(f"DFLASH_L16_DIAG rows 0-7 argmax agreement (16-row vs 8-row) over the first n layers: {res}")

    def compile(self):
        """One eager pass of each traced program (compiles them and allocates their cached buffers and CCL semaphores
        before any capture)."""
        self.fused.forward()
        self.verify.forward()
        self.fused.context()
        if self.verify4 is not None:
            self.look4_pass()
            if getattr(self.verify4, "tree", False):  # (DFLASH_TREE: the 4-row round's tree drafter merge)
                self.fused.tree_vpos = self.verify.pos
                try:
                    self.fused.forward()
                    self.look4_pass()
                finally:
                    self.fused.tree_vpos = None
        if self.verify2 is not None:
            self.look2_pass()
        if self.verify16 is not None:
            self.lookup16_pass()
            self._zero_partial()
            self.l16_diag()
            self._zero_partial()

    def capture_traces(self):
        """Capture the round trace: the draft, verify and context passes in one trace (one trace instead of one per
        pass: each pass's first program then dispatches while the previous pass runs). A replayed trace writes to its
        intermediates' addresses, which are free again once the capture ends: a buffer allocated after the capture and
        alive at a replay can be overwritten, so every program is compiled first, and prefill re-captures the trace
        when a prompt compiled new programs (see prefill). A trace captured before is released first."""
        mesh = self.model.mesh_device
        self.release_traces()
        self.compile()
        if __import__("os").environ.get("DFLASH_LAYER_TIMING", "0") == "1" and not getattr(self, "_layer_timed", False):
            # (diagnosis, once, before the real captures) the verify pass over its first n layers only: each layer's
            # programs hand over to the next consumer, so a prefix + the LM head is a valid sequence; T(n) per n
            import time as _t

            from loguru import logger

            self._layer_timed = True
            v = self.verify
            full = v.layers
            res = {}
            import os as _os

            import torch as _torch

            cases = []
            for case in _os.environ.get("DFLASH_LAYER_CASES", "same:16,rand:16,rand:90000,same:90000").split(","):
                kind, pos = case.split(":")
                for n in [int(x) for x in _os.environ.get("DFLASH_LAYER_NS", "0,12,24").split(",")]:
                    cases.append((kind, int(pos), n))
            for kind, pos, n in cases:
                g = _torch.Generator().manual_seed(n)
                toks = [1000] * 8 if kind == "same" else _torch.randint(1000, 60000, (8,), generator=g).tolist()
                tt_ = ttnn.from_torch(
                    _torch.tensor(toks, dtype=_torch.int32).reshape(1, -1),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                )
                ttnn.copy_host_to_device_tensor(tt_, v.tokens)
                v.set_positions(pos)
                n_key = f"{kind}@{pos}/{n}"
                v.layers = full[:n]
                try:
                    v.forward()  # compiles this prefix's programs (eagerly)
                    ttnn.synchronize_device(mesh)
                    t = ttnn.begin_trace_capture(mesh, cq_id=0)
                    v.forward()
                    ttnn.end_trace_capture(mesh, t, cq_id=0)
                    ttnn.execute_trace(mesh, t, cq_id=0, blocking=True)
                    ts = []
                    for _ in range(30):
                        t0 = _t.perf_counter()
                        ttnn.execute_trace(mesh, t, cq_id=0, blocking=False)
                        ttnn.synchronize_device(mesh)
                        ts.append((_t.perf_counter() - t0) * 1e3)
                    ttnn.release_trace(mesh, t)
                    ts.sort()
                    res[n_key] = round(ts[len(ts) // 2], 3)
                except Exception as e:
                    res[n_key] = repr(e)[:200]
                finally:
                    v.layers = full
            logger.info(f"DFLASH_LAYER_TIMING verify over first n layers (median, min ms): {res}")
            self.compile()
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        self.fused.forward()
        self.verify.forward()
        self.fused.context()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        self.round_trace = tid
        if __import__("os").environ.get("DFLASH_LOOKUP", "0") == "1":
            # a lookup round: the host writes [anchor, 7 lookup tokens] into the verify pass's token input; no draft pass
            tid2 = ttnn.begin_trace_capture(mesh, cq_id=0)
            self.verify.forward()
            self.fused.context()
            ttnn.end_trace_capture(mesh, tid2, cq_id=0)
            self.lookup_trace = tid2
        if self.verify4 is not None:
            tid4 = ttnn.begin_trace_capture(mesh, cq_id=0)
            self.look4_pass()
            ttnn.end_trace_capture(mesh, tid4, cq_id=0)
            self.look4_trace = tid4
            tid5 = ttnn.begin_trace_capture(mesh, cq_id=0)  # the 4-row drafter round: draft + 4-row verify + context
            if getattr(self.verify4, "tree", False):  # (DFLASH_TREE: the tree drafter merge in this round only)
                self.fused.tree_vpos = self.verify.pos
            try:
                self.fused.forward()
            finally:
                self.fused.tree_vpos = None
            self.look4_pass()
            ttnn.end_trace_capture(mesh, tid5, cq_id=0)
            self.round4_trace = tid5
        if self.verify2 is not None:
            tid6 = ttnn.begin_trace_capture(mesh, cq_id=0)  # the 2-row drafter round: draft + 2-row verify + context
            self.fused.forward()
            self.look2_pass()
            ttnn.end_trace_capture(mesh, tid6, cq_id=0)
            self.round2_trace = tid6
        if self.verify16 is not None:
            tid3 = ttnn.begin_trace_capture(mesh, cq_id=0)
            self.lookup16_pass()
            ttnn.end_trace_capture(mesh, tid3, cq_id=0)
            self.lookup16_trace = tid3
        self.pass_traces = None
        if __import__("os").environ.get("DFLASH_PASS_TIMING", "0") == "1":
            # (diagnosis) the three passes as separate traces, each replayed and synchronized on its own
            self.pass_traces = []
            for f in (self.fused.forward, self.verify.forward, self.fused.context):
                t = ttnn.begin_trace_capture(mesh, cq_id=0)
                f()
                ttnn.end_trace_capture(mesh, t, cq_id=0)
                self.pass_traces.append(t)
            self.pass_ms = [0.0, 0.0, 0.0]
            self.pass_n = 0

    def release_traces(self):
        """Release the round trace (after the device has finished every queued replay)."""
        if self.round_trace is not None:
            ttnn.synchronize_device(self.model.mesh_device)
            ttnn.release_trace(self.model.mesh_device, self.round_trace)
        self.round_trace = None
        if self.lookup_trace is not None:
            ttnn.release_trace(self.model.mesh_device, self.lookup_trace)
        self.lookup_trace = None
        if getattr(self, "lookup16_trace", None) is not None:
            ttnn.release_trace(self.model.mesh_device, self.lookup16_trace)
        self.lookup16_trace = None
        for k in ("look4_trace", "round4_trace", "round2_trace"):
            if getattr(self, k, None) is not None:
                ttnn.release_trace(self.model.mesh_device, getattr(self, k))
            setattr(self, k, None)
        for t in getattr(self, "pass_traces", None) or []:
            ttnn.release_trace(self.model.mesh_device, t)
        self.pass_traces = None

    def set_draft_window(self, w):
        """The drafter's attention window (0: none, the checkpoint's setting); call with no trace captured (a captured
        trace keeps the window it was captured with)."""
        assert self.round_trace is None, "set_draft_window: release_traces() first"
        self.draft.window = w or None
        self.fused.set_window(w)

    def prefill(self, prompt_ids):
        """The target's prefill + the drafter's prompt context; returns the target's next token. A prompt shape seen
        for the first time after capture_traces compiles new programs, whose persistent buffers (program-cache buffers,
        the all-reduce's global semaphores) can sit where the traces' intermediates were: a replay would overwrite
        them. The traces are then re-captured, now laid out around those buffers, and the prefill is repeated (the
        capture's eager passes write K / V rows)."""
        mesh = self.model.mesh_device
        n0 = mesh.num_program_cache_entries()
        first = self._prefill(prompt_ids)
        if self.round_trace is not None and mesh.num_program_cache_entries() != n0:
            logger.warning(
                f"DFlash: prompt length {len(prompt_ids)} compiled new prefill programs after the trace capture; "
                "re-capturing the round trace"
            )
            self.capture_traces()
            first = self._prefill(prompt_ids)
        return first

    def _prefill(self, prompt_ids):
        L = len(prompt_ids)
        logits = self.generator.prefill_forward_text(
            torch.tensor([prompt_ids]),
            page_table=self.page_table,
            kv_cache=self.kv_cache,
            prompt_lens=[L],
            enable_trace=False,
            warmup_prefill=False,
        )
        self.draft.add_prompt_context(self.capture.prefill_features(L), chunk=PROMPT_CHUNK)
        return int(logits.reshape(-1)[: self.V].float().argmax())

    def _bounded(self, toks, max_new_tokens):
        """The returned tokens: at most max_new_tokens, ending at the first EOS (a round appends its whole accepted
        block, which can pass either limit)."""
        toks = toks[: max(max_new_tokens, 0)]
        end = next((i + 1 for i, t in enumerate(toks) if t in self.eos_ids), len(toks))
        return toks[:end]

    def generate(self, prompt_ids, max_new_tokens, first=None):
        """Returns (new tokens, per-round accepted counts, timings): at most max_new_tokens tokens (the first one is the
        prefill's), up to and including the first EOS. first: the prefill's next token (prefill done). Eager until
        capture_traces, traced after."""
        L = len(prompt_ids)
        t0 = time.perf_counter()
        if first is None:
            first = self.prefill(prompt_ids)
        ids = list(prompt_ids) + [first]
        t_prefill = time.perf_counter() - t0
        if self.round_trace is not None:
            accept, rounds = self._generate_traced(ids, L, max_new_tokens)
            return self._bounded(ids[L:], max_new_tokens), accept, dict(prefill=t_prefill, rounds=rounds)
        accept, rounds = [], []
        B = self.draft.block
        while len(ids) - L < max_new_tokens and not (set(ids[L:]) & self.eos_ids):
            t = time.perf_counter()
            start = len(ids) - 1
            if not accept:  # later rounds: the previous verify pass wrote the inputs on device
                self.draft.set_draft_inputs(ids[-1], start)
                self.verify.set_positions(start)
            self.fused.forward()
            self.verify.forward()
            t1 = time.perf_counter()
            block, post = self.verify.read_result()
            d = block[1:]
            t2 = time.perf_counter()
            k = 0
            while k < B - 1 and d[k] == post[k]:
                k += 1
            ids += d[:k] + [post[k]]
            self.fused.context()  # the context positions are on device already
            t3 = time.perf_counter()
            accept.append(k + 1)
            rounds.append((t1 - t, t2 - t1, t3 - t2))
        return self._bounded(ids[L:], max_new_tokens), accept, dict(prefill=t_prefill, rounds=rounds)

    def _enqueue_round(self):
        """Queue one traced round (draft, verify, context) and a non-blocking read of its result. Returns (host result,
        event recorded after the read)."""
        mesh = self.model.mesh_device
        if getattr(self, "pass_traces", None):
            import time as _t

            ttnn.synchronize_device(mesh)
            for i, t in enumerate(self.pass_traces):
                t0 = _t.perf_counter()
                ttnn.execute_trace(mesh, t, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                self.pass_ms[i] += (_t.perf_counter() - t0) * 1e3
            self.pass_n += 1
            if self.pass_n % 200 == 0:
                from loguru import logger

                logger.info(
                    f"DFLASH_PASS_TIMING over {self.pass_n} rounds: draft {self.pass_ms[0] / self.pass_n:.3f} "
                    f"verify {self.pass_ms[1] / self.pass_n:.3f} context {self.pass_ms[2] / self.pass_n:.3f} ms"
                )
                self.pass_ms, self.pass_n = [0.0, 0.0, 0.0], 0
        else:
            ttnn.execute_trace(mesh, self.round_trace, cq_id=0, blocking=False)
        host = self._read_result()
        return host, ttnn.record_event(mesh, 0)

    def _enqueue_round4(self):
        """(DFLASH_B1_V4) queue one 4-row drafter round (inputs on the device as for _enqueue_round) and a
        non-blocking read of [4 block tokens, 4 target argmaxes]."""
        mesh = self.model.mesh_device
        ttnn.execute_trace(mesh, self.round4_trace, cq_id=0, blocking=False)
        return self.verify4.result.cpu(blocking=False), ttnn.record_event(mesh, 0)

    def _enqueue_round2(self):
        """(DFLASH_B1_V2) queue one 2-row drafter round and a non-blocking read of [2 block tokens, 2 target argmaxes]."""
        mesh = self.model.mesh_device
        ttnn.execute_trace(mesh, self.round2_trace, cq_id=0, blocking=False)
        return self.verify2.result.cpu(blocking=False), ttnn.record_event(mesh, 0)

    def _read_result(self):
        if __import__("os").environ.get("DFLASH_READ1", "0") == "1" and not getattr(self, "_read1_off", False):
            try:
                return ttnn.get_device_tensors(self.verify.result)[0].cpu(blocking=False)
            except Exception as e:  # (fall back to the whole mesh tensor)
                from loguru import logger

                logger.warning(f"DFLASH_READ1 off: {e!r}")
                self._read1_off = True
        if __import__("os").environ.get("DFLASH_HOSTBUF", "0") == "1":
            from .batched import _hostbuf_read

            return _hostbuf_read(self, "result", self.verify.result)
        return self.verify.result.cpu(blocking=False)

    def _enqueue_lookup(self, block):
        """Queue one lookup round: block = [anchor, 7 tokens] into the verify input, then verify + context."""
        import torch

        mesh = self.model.mesh_device
        t = ttnn.from_torch(
            torch.tensor(block, dtype=torch.int32).reshape(1, -1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        ttnn.copy_host_to_device_tensor(t, self.verify.tokens)
        ttnn.execute_trace(mesh, self.lookup_trace, cq_id=0, blocking=False)
        host = self._read_result()
        return host, ttnn.record_event(mesh, 0)

    def _enqueue_lookup16(self, block, start):
        """(DFLASH_B1_LOOK16) queue one 16-row lookup round: block = [anchor, 15 tokens] at positions start ..
        start + 15 (host writes: tokens, positions, the two context halves' positions / RoPE rows), then the traced
        verify + context passes (eager before the capture) and a non-blocking read of [block, 16 target argmaxes]."""
        from .draft import ROWS

        mesh = self.model.mesh_device
        v = self.verify16
        rep = ttnn.ReplicateTensorToMesh(mesh)

        def host(vals, dtype, shape=None):
            t = torch.tensor(vals, dtype=torch.int32)
            return ttnn.from_torch(
                t.reshape(shape) if shape else t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
            )

        ttnn.copy_host_to_device_tensor(host(block, ttnn.uint32, (1, 16)), v.tokens)
        v.set_positions(start)
        for h in (0, 1):
            p = [start + 8 * h + i for i in range(8)]
            ttnn.copy_host_to_device_tensor(host(p + [-1] * (ROWS - 8), ttnn.int32), self.cpos16[h])
            ttnn.copy_host_to_device_tensor(host(p + [0] * (ROWS - 8), ttnn.uint32, (1, ROWS)), self.crot16[h])
        if self.lookup16_trace is not None:
            ttnn.execute_trace(mesh, self.lookup16_trace, cq_id=0, blocking=False)
        else:
            self.lookup16_pass()
        self._zero_partial()
        host_r = v.result.cpu(blocking=False)
        return host_r, ttnn.record_event(mesh, 0)

    def _generate_traced(self, ids, L, max_new_tokens):
        """Traced rounds, extends ids in place; returns (per-round accepted counts, per-round wall times). Every round's
        inputs are written on device by the previous verify pass, so the next round is queued before this round's
        result is read whenever this round cannot reach max_new_tokens (it adds at most block tokens): the host's read
        round trip overlaps the next round instead of idling the device between rounds. If an EOS ends the generation
        instead, the round queued behind it is waited for and its result dropped."""
        B = self.draft.block
        accept, rounds = [], []
        if len(ids) - L >= max_new_tokens or set(ids[L:]) & self.eos_ids:
            return accept, rounds
        start = len(ids) - 1
        self.draft.set_draft_inputs(ids[-1], start)
        self.verify.set_positions(start)
        t = time.perf_counter()
        pending = [self._enqueue_round()]
        while pending:
            if len(pending) == 1 and len(ids) - L + B < max_new_tokens:
                pending.append(self._enqueue_round())
            host, event = pending.pop(0)
            ttnn.event_synchronize(event)
            r = ttnn.to_torch(ttnn.get_device_tensors(host)[0]).reshape(-1).long().tolist()
            d, post = r[1:B], r[B : 2 * B]  # [block tokens, target argmaxes]
            k = 0
            while k < B - 1 and d[k] == post[k]:
                k += 1
            ids += d[:k] + [post[k]]
            accept.append(k + 1)
            now = time.perf_counter()
            rounds.append((now - t, 0.0, 0.0))  # (the eager path's (passes, read, context) split; traced: all wall)
            t = now
            if len(ids) - L >= max_new_tokens or set(ids[L:]) & self.eos_ids:
                break
            if not pending:
                pending.append(self._enqueue_round())
        if pending:  # a queued round past the end (end of sequence): let it finish before returning
            ttnn.synchronize_device(self.model.mesh_device)
        return accept, rounds
