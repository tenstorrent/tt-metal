# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The model's construction and warmup: the 32-user runner and its lanes, the batch-1 / two-user runners and their
seeding, DFLASH_KVX / DFLASH_L1_FENCE / DFLASH_DEV_LOOK setup, round-trace capture and the prefill warmups."""

import os

import torch
from loguru import logger

import ttnn

from . import devlook as _dl
from .vllm import DRAFT_WINDOW, K
from .vllm_batched_config import (
    B1,
    B1STAGE,
    B1TAB,
    B2,
    DEV_LOOK,
    KQ,
    KVX,
    L1_FENCE,
    LANE4,
    LANE4_LOOK,
    LANE_LOOK,
    LANES,
    LOOKUP,
    LOOKUP_EXPLORE,
    LOOKUP_MIN,
    LOOKUP_N,
    LOOKUP_SURE,
    MAX_USERS,
    RING,
    SEL,
    SWR,
    USERS,
    _install_fastadd,
)


def _b2_l1_walk(v2, v1, share):
    """(r1x) the two-user verify's L1 tensors (attribute paths 3 deep) and the batch-1 verify's tensor at the same path;
    share: point v2 at v1's tensor (same shape, dtype, memory config) and free v2's, for scratch tensors only (both
    passes run on one queue, never at once). Per-round inputs / outputs / predictor state stay v2's own."""
    keep = ("tokens", "pos", "page_table", "swa_page_table", "result", "accept", "pred", "ctx")
    seen, rows, tot, shared = set(), [], 0, 0

    def walk(a, b, path, depth):
        nonlocal tot, shared
        if id(a) in seen or depth > 3:
            return
        seen.add(id(a))
        items = list(vars(a).items()) if hasattr(a, "__dict__") else []
        for k, x in items:
            pth = path + "." + k
            if isinstance(x, ttnn.Tensor):
                try:
                    if not x.is_allocated() or x.memory_config().buffer_type != ttnn.BufferType.L1:
                        continue
                    nb = int(x.volume()) * int(x.element_size())
                except Exception:
                    continue
                y = getattr(b, k, None) if b is not None else None
                ok = (
                    isinstance(y, ttnn.Tensor)
                    and y is not x
                    and tuple(y.shape) == tuple(x.shape)
                    and y.dtype == x.dtype
                    and y.memory_config() == x.memory_config()
                )
                tot += nb
                act = ""
                if False and share and ok and not any(w in k for w in keep):  # (sharing: not yet safe, see notes)
                    setattr(a, k, y)
                    ttnn.deallocate(x)
                    shared += nb
                    act = " shared"
                rows.append(f"{pth} {tuple(x.shape)} {nb}B{' twin' if ok else ''}{act}")
            elif isinstance(x, (list, tuple)) and any(isinstance(z, ttnn.Tensor) for z in x):
                rows.append(f"{pth} list of {len(x)} incl. tensors")
            elif hasattr(x, "__dict__") and type(x).__module__.startswith("models"):
                walk(x, getattr(b, k, None) if b is not None else None, pth, depth + 1)

    walk(v2, v1, "v2", 0)
    logger.info(
        f"gpt-oss batched DFlash: B2 L1 tensors {len(rows)}, {tot} B (device 0 buffer bytes), shared {shared} B"
    )
    for r_ in rows:
        logger.info(f"  B2 L1 {r_}")


class _BuildMixin:
    """GptOssBatchedDFlashForCausalLM (vllm_batched.py) methods: construction, warmup and trace capture."""

    # -- construction ------------------------------------------------------------------------------------------------
    def _build_dflash(self, kv_cache):
        from .batched import BatchedDFlashRunner, hold_prefill_l1

        model = self.model[0]
        args = self.model_args[0]
        kv = kv_cache[0] if isinstance(kv_cache[0][0], list) else kv_cache
        block_size = int(kv[0][0].shape[2])
        self._lv_kv = kv  # (lv RELSNAP) per layer [k cache, v cache]
        # (the + KQ: a round anchored at max_seq_len - 1 writes K / V KQ positions past it; those entries are the null
        # block, so the write reads no entry past the row)
        # (DFLASH_PT_PAD: spare page-table columns (null block 0): a verify block at the length limit writes up to 7
        # positions past max_seq_len; without them its block index runs past its row into the next row / buffer)
        self._kv_block_size = block_size  # vLLM's KV block (page table entries), not the drafter's block
        pad = int(os.environ.get("DFLASH_PT_PAD", "16"))
        self._dflash_pt_width = -(-(int(args.max_seq_len) + KQ) // block_size) + pad
        self._pt = torch.zeros(USERS, self._dflash_pt_width, dtype=torch.int32)
        # (block 0 is vLLM's null block: rows no request owns write their K / V there)
        r = BatchedDFlashRunner(self, model, self._pt.clone(), kv, users=USERS, window=DRAFT_WINDOW, ring=RING,
                                cache_users=USERS + 1)  # fmt: skip
        assert r.block == K + 1 and len(r.lanes) == 1, (r.block, len(r.lanes))
        self._dflash = r
        assert MAX_USERS <= USERS, f"DFLASH_LANES {LANES}: at most {USERS} users"
        # (the 32-user runner owns the drafter and its caches; it runs rounds only as a lane of its own)
        self._lanes = {USERS: r} if USERS in LANES else {}
        low = lambda: model.mesh_device.lowest_occupied_compute_l1_address() or 0
        logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the {USERS}-user runner: {low()}")
        for L in sorted(LANE4):
            if L in LANES and (L * 4) % 32 == 0:
                self._lanes[L] = BatchedDFlashRunner(self, model, self._pt[:L].clone(), kv, users=L,
                                                     window=DRAFT_WINDOW, block=4, share=r)  # fmt: skip
                logger.info(f"gpt-oss batched DFlash: {L}-user lane with 4-row blocks; lowest resident L1 {low()}")
        for L in sorted(set(LANES)):
            if 0 < L < USERS and L not in LANE4:
                assert (L * r.block) % 32 == 0, f"DFLASH_LANES: {L} users x {r.block} rows is not whole 32-row tiles"
                self._lanes[L] = BatchedDFlashRunner(self, model, self._pt[:L].clone(), kv, users=L,
                                                     window=DRAFT_WINDOW, block=r.block, share=r)  # fmt: skip
                logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the {L}-user lane: {low()}")
        if DEV_LOOK:
            self._dev_look_setup(model, args)
        if os.environ.get("DFLASH_FASTADD", "1") == "1":
            _install_fastadd()
        self._spare = USERS  # the spare drafter cache (rows that hold no request)
        # the runner's TargetCapture records every prefill: off; the taps run only around a request's prefill
        for L in r.draft.target_layer_ids:
            self._dflash_hooks[L + 1] = lambda t, rows_split=False, L=L: self._tap(L, t, rows_split)
            model.layers[L + 1].capture_input = None
        self._tap_layers = list(r.draft.target_layer_ids)
        self._tap_range = (0, 0)
        self._tap_rows = {}
        # every prompt-context shape before vLLM's warmup traces (dflash/vllm.py: a buffer allocated after a trace's
        # capture can be overwritten when it replays): with the ring, one chunk of ceil((n - first) / 64) blocks
        bs = int(r.draft.block_size)
        for n in [bs * k for k in range(1, DRAFT_WINDOW // bs + 1)] + [DRAFT_WINDOW + bs - 1]:
            f = ttnn.from_torch(torch.zeros(1, 1, n, r.draft.ctx_in), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=model.mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(model.mesh_device))  # fmt: skip
            r.draft.add_prompt_context(f, user=self._spare, n=n)
            f.deallocate(True)
        if SEL:  # (the long-prompt context: rows from a start past 0, 1024 or 1088 rows)
            r.draft.use_rope_gather()
            for n in (2 * DRAFT_WINDOW, 2 * DRAFT_WINDOW + 1):
                f = ttnn.from_torch(torch.zeros(1, 1, DRAFT_WINDOW + bs, r.draft.ctx_in), dtype=ttnn.bfloat16,
                                    layout=ttnn.TILE_LAYOUT, device=model.mesh_device,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(model.mesh_device))  # fmt: skip
                r.draft.add_prompt_context(f, user=self._spare, n=n, start=(n - DRAFT_WINDOW) // bs * bs)
                f.deallocate(True)
        self._seed_round_inputs()
        # one eager round per lane (compiles it, allocates its lazily built buffers) whose outputs stay as the
        # traced round's resident outputs: everything a lane keeps is allocated before any trace is captured
        for L, lane in self._lanes.items():
            lane.alloc_round_out()
            logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the {L}-user lane's first round: {low()}")
        if B1:
            self._build_b1(model, args, kv)
            logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the batch-1 runner: {low()}")
        ttnn.synchronize_device(model.mesh_device)
        self._l1_fence = None
        if L1_FENCE > 0:
            self._l1_fence_set(model.mesh_device)
        hold_prefill_l1(model)
        if B1:  # (ttnn.rms_norm's full-width circular buffers do not fit below the batch-1 runner's resident L1)
            r.draft.use_small_hidden_norm()
            for norm in [model.norm] + [
                n for l in model.layers for n in (l.input_layernorm, l.post_attention_layernorm)
            ]:
                norm.set_small(True)
        logger.info(
            f"gpt-oss batched DFlash: drafter loaded and compiled ({USERS} users, K={K}, window {DRAFT_WINDOW}, ring "
            f"{RING} blocks, page table width {self._dflash_pt_width}, lanes {sorted(self._lanes)})"
        )
        if KVX:
            self._kvx_retarget(model)

    def _kvx_retarget(self, model):
        """(DFLASH_KVX) every layer's routed prefill experts (dense TP mode) read the batch-1 model's gate|up stream and
        the batch-1 verify's balanced down copy (prefill_routed.py retarget_b1_kwargs)."""
        from ..experts.prefill_routed import decode_stream_kinds

        assert self._b1 is not None, "DFLASH_KVX needs the batch-1 runner (DFLASH_B1=1): prefill reads its weights"
        m1, v1 = self._b1_model, self._b1.verify
        mesh = model.mesh_device
        for li, L in enumerate(model.layers):
            rp = L.mlp.routed_prefill
            dw1 = m1.layers[li].mlp.experts.decode_weights
            kinds = decode_stream_kinds(li)
            assert rp is not None and rp.tp_dense and kinds is not None and dw1 is not None, li
            kw = rp.retarget_b1_kwargs(dw1.gate_up_stream, kinds[0], dw1.intermediate_padded, v1.down_bal[li],
                                       v1.w_split[li], v1._bal_plan)  # fmt: skip
            old_pages = rp._table_kwargs["weight_pages"]
            rp._table_kwargs = kw
            rp.weight_pages = kw["weight_pages"]
            rp._dense_sources = None
            ttnn.deallocate(old_pages)
        ttnn.synchronize_device(mesh)
        logger.info(f"gpt-oss batched DFlash: DFLASH_KVX: the batch-32 routed prefill reads the batch-1 weights "
                    f"({len(model.layers)} layers)")  # fmt: skip

    def _l1_fence_set(self, mesh):
        """(DFLASH_L1_FENCE=X) X bytes per bank of free L1 right under the resident buffers, kept apart from the free L1
        below by a pinned 64 B fence buffer, which becomes the lowest resident address (the prefill ops' l1_end).

        Each prefill shape's CCL ops allocate global semaphores (64 B per core) that stay with their cached programmes.
        An L1 allocation takes the highest free range it fits, so without the fence a semaphore built while a large
        prefill transient sits right under the resident buffers lands under that transient and stays there after it is
        freed, below l1_end (DFLASH_APC's resumed prefills with DFLASH_B1_DEAD: 4 semaphores 62 KB under it, and the
        routed-expert MoE's static circular buffers clash with them at boot). With the fence the semaphores fill the
        free range above it instead (the agent profile's boot uses ~15 KB of it) and l1_end stays put."""
        grid = mesh.compute_with_storage_grid_size()
        nb = int(grid.x) * int(grid.y)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        top = mesh.lowest_occupied_compute_l1_address() or 0

        def l1(nbytes):  # (one row-major page of nbytes per L1 bank)
            return ttnn.from_torch(
                torch.zeros(1, 1, nb, nbytes // 2, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                mesh_mapper=rep,
            )

        # (free ranges above the resident floor, holes left by freed or relocated buffers, are taken first: a piece
        # placed there stays allocated; it holds nothing and does not move l1_end)
        held = []
        arena = None
        for _ in range(256):
            t = l1(L1_FENCE)
            if t.buffer_address() + L1_FENCE == top:
                arena = t
                break
            held.append(t)
        assert arena is not None, f"DFLASH_L1_FENCE: no {L1_FENCE} B range right under the resident floor {top}"
        a0 = arena.buffer_address()
        fence = None
        for _ in range(8192):
            t = l1(64)
            if t.buffer_address() + 64 == a0:
                fence = t
                break
            held.append(t)
        assert fence is not None, f"DFLASH_L1_FENCE: no fence range right under {a0}"
        f0 = fence.buffer_address()
        arena.deallocate(True)
        ttnn.synchronize_device(mesh)
        self._l1_fence = fence
        self._l1_fence_held = held
        self._l1_fence_low = f0
        assert (mesh.lowest_occupied_compute_l1_address() or 0) == f0, (f0, a0, top)
        logger.info(f"gpt-oss batched DFlash: DFLASH_L1_FENCE {L1_FENCE}: free L1 [{a0}, {top}) above a fence at {f0}; "
                    f"{len(held)} pieces filled free ranges above the resident floor; lowest resident L1 {top} -> {f0}")  # fmt: skip

    def _l1_fence_check(self):
        """(DFLASH_L1_FENCE) before a prefill: resident L1 below the fence (its free range overflowed) lowers l1_end."""
        if getattr(self, "_l1_fence", None) is None:
            return
        m_ = self.model[0]
        lo_ = m_.mesh_device.lowest_occupied_compute_l1_address() or 0
        if lo_ and lo_ < self._l1_fence_low:
            from .batched import hold_prefill_l1

            logger.warning(f"gpt-oss batched DFlash: DFLASH_L1_FENCE range full: resident L1 at {lo_} below the fence "
                           f"{self._l1_fence_low}; prefill l1_end lowered to it (a larger DFLASH_L1_FENCE avoids this)")  # fmt: skip
            self._l1_fence_low = lo_
            hold_prefill_l1(m_)

    def _build_b1(self, model, args, kv):
        from ..common import create_tt_model
        from .draft import DFlashDraft
        from .runner import DFlashRunner

        # the batch-1 verify runs the fused decode layers (fused_decode/: streamed decode weights, the decode terminal),
        # which a model builds only for one token per device: a second, batch-1 model of the same weights (its own
        # decode-only weight copies; prefill and the KV cache stay with the 32-user model)
        low = lambda tag: logger.info(f"gpt-oss batched DFlash: lowest resident L1 after {tag}: "
                                      f"{model.mesh_device.lowest_occupied_compute_l1_address() or 0}")  # fmt: skip
        from .. import model as _model_mod

        share = os.environ.get("DFLASH_B1_SHARE", "1") == "1"  # one embedding table, no unused batch-1 copies
        _model_mod.SHARED_EMBEDDING = model.embedding_weight if share else None
        try:
            _, m1, _, _ = create_tt_model(mesh_device=model.mesh_device, max_batch_size=1,
                                          max_seq_len=int(args.max_seq_len), dtype=ttnn.bfloat8_b, state_dict=None,
                                          create_kv_cache=False)  # fmt: skip
        finally:
            _model_mod.SHARED_EMBEDDING = None
        assert m1.fused_decode, "the batch-1 model did not build the fused decode layers"
        self._b1_model = m1
        low("the batch-1 model")
        d = DFlashDraft(model.mesh_device, m1, max_positions=int(args.max_seq_len))
        low("the batch-1 drafter")
        bd = self._dflash.draft
        assert bd.ring == RING and d.block_size == bd.block_size, (bd.ring, d.block_size, bd.block_size)
        assert [tuple(c.shape)[1:] for c in d.caches[0]] == [tuple(c.shape)[1:] for c in bd.caches[0]]
        # the batch-1 drafter works in the batched drafter's caches (its page table: a request's ring), its own freed
        own, d.caches = d.caches, bd.caches
        for pair in own:
            for c in pair:
                c.deallocate(True)
        # (DFLASH_B1_DEAD, default off) the batch-1 runner's (and two-user runner's) L1-sharded buffers go to dead space
        # of the resident buffers before them (deadspace.py), so they do not lower the resident L1
        # floor that the prefill ops' circular buffers must end below (the routed experts' K-blocks, SDPA chunks).
        # Prefill then gets more L1 (wider expert K blocks): its numerics change.
        self._b1_dead = None
        if os.environ.get("DFLASH_B1_DEAD", "1") == "1":
            from .deadspace import DeadSpace

            self._b1_dead = DeadSpace(model.mesh_device)
            self._b1_dead_before = self._b1_dead.live()
            self._b1_dead_low0 = model.mesh_device.lowest_occupied_compute_l1_address() or 0
            self._b1_dead_cm = self._b1_dead.capture("b1 runner")
            self._b1_dead_cm.__enter__()
        self._b1 = DFlashRunner(self, m1, torch.zeros(1, self._dflash_pt_width, dtype=torch.int32), kv, d)
        low("the batch-1 runner (fused verify, fused draft)")
        if share:  # the fused verify reads its balanced down copy (down_bal); the batch-1 model never prefills
            freed = 0
            for L in m1.layers:
                dw = L.mlp.experts.decode_weights
                ts = [dw.down_stream] if dw is not None else []
                rp = L.mlp.routed_prefill
                if rp is not None:
                    for name in ("down_biases", "up_biases", "gate_biases"):
                        x = getattr(rp, name, None)
                        ts += (
                            list(x.values() if isinstance(x, dict) else x) if isinstance(x, (list, tuple, dict)) else []
                        )
                for t in ts:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated():
                        freed += 1
                        t.deallocate(True)
            ttnn.synchronize_device(model.mesh_device)
            logger.info(
                f"gpt-oss batched DFlash: freed {freed} unused batch-1 model tensors (down streams, prefill biases)"
            )
        self._b1.set_draft_window(DRAFT_WINDOW)
        if B1TAB:  # (before any capture: a later allocation could sit where a trace's intermediates replay)
            self._b1tab_alloc()
        self._b1stage = None
        if B1STAGE:
            assert B1TAB, "DFLASH_B1STAGE needs DFLASH_B1TAB"
            self._b1stage_alloc()
        for L in d.target_layer_ids:  # (its TargetCapture hooks: the batch-1 model never prefills)
            m1.layers[L + 1].capture_input = None
        self._seed_b1()
        self._b1.compile()
        ttnn.synchronize_device(model.mesh_device)
        low("the batch-1 compile pass")
        if B2:
            from .two_user import TwoUserRunner

            self._b2 = TwoUserRunner(self._b1)
            low("the two-user verify (constructed)")
            _b2_l1_walk(self._b2.v2, self._b1.verify, os.environ.get("DFLASH_B2_SHARE", "0") == "1")
            low("the two-user verify (after sharing)")
            self._seed_b2()
            self._b2.round_pass()  # (compiles it, allocates its lazily built buffers before any capture)
            ttnn.synchronize_device(model.mesh_device)
            low("the two-user runner")
        if self._b1_dead is not None:
            from .deadspace import leftover

            self._b1_dead_cm.__exit__(None, None, None)
            ttnn.synchronize_device(model.mesh_device)
            new = set(self._b1_dead.live()) - set(self._b1_dead_before)
            n_tree = self._b1_dead.relocate_tree([self], new, "b1 (tree)")
            ttnn.synchronize_device(model.mesh_device)
            logger.info(f"gpt-oss batched DFlash: DFLASH_B1_DEAD moved {self._b1_dead.moved} ({n_tree} by tree), "
                        f"kept {self._b1_dead.kept[:12]}, owners {self._b1_dead.check()}, lowest resident L1 "
                        f"{self._b1_dead_low0} -> {model.mesh_device.lowest_occupied_compute_l1_address() or 0}; "
                        f"left: {leftover(self._b1_dead, self._b1_dead_before)}")  # fmt: skip

    def _seed_b2(self):
        """Two-user round inputs at position 0 on vLLM's null KV block, both users on the spare drafter cache."""
        zero = torch.zeros(self._dflash_pt_width, dtype=torch.int32)
        self._b2_tables = None
        self._b2_dev = None
        self._b2.set_target_tables([zero, zero])
        self._b2.set_draft_tables([self._spare, self._spare])
        mask = int(self._b1.draft.mask_token_id)
        self._b2.set_round([mask, mask], [0, 0])
        self._b1_dev = None

    def _seed_b1(self):
        """Batch-1 round inputs at position 0 on vLLM's null KV block (an eager pass then writes nothing live)."""
        self._b1_dev = None
        self._b1_page_table(torch.zeros(self._dflash_pt_width, dtype=torch.int32))
        self._b1_draft_table(self._spare)
        self._b1.draft.set_draft_inputs(int(self._b1.draft.mask_token_id), 0)
        self._b1.verify.set_positions(0)
        if SWR:  # (the sliding layers too: an eager or capture pass otherwise writes into the last request's ring)
            v = self._b1.verify
            host = ttnn.from_torch(torch.zeros(v.M, self._dflash_pt_width, dtype=torch.int32), dtype=ttnn.int32,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
            ttnn.copy_host_to_device_tensor(host, v.swa_page_table)
            self._b1_swp = None

    def _dev_look_setup(self, model, args):
        """(DFLASH_DEV_LOOK) the device histories / gate state and each eligible lane's lookup tensors (before any lane
        round runs: the eager rounds and the traces include the lookup programs)."""
        from .batched import SAMPLE as _samp_

        why = [n for n, c in (("DFLASH_LOOKUP", LOOKUP), ("DFLASH_LANE_LOOK", LANE_LOOK),
                              ("DFLASH_LOOKUP_N 4", LOOKUP_N == 4)) if not c]  # fmt: skip
        lanes = {L: ln for L, ln in self._lanes.items()
                 if (ln.block == K + 1 and getattr(ln.lane, "tail_ok", False))
                 or (_samp_ and not getattr(ln.lane, "tail_ok", False) and 1 < ln.block <= K + 1
                     and (ln.block == K + 1 or LANE4_LOOK))}  # fmt: skip
        if why or not lanes:
            logger.warning(f"gpt-oss batched DFlash: DFLASH_DEV_LOOK off (needs {why or 'an eligible lane'})")
            return
        assert LOOKUP_MIN == _dl.LOOKUP_MIN and LOOKUP_SURE == _dl.LOOKUP_SURE and LOOKUP_EXPLORE == _dl.LOOKUP_EXPLORE
        shared = _dl.DevLookShared(model.mesh_device, USERS, int(args.max_seq_len) + 16)
        for ln in lanes.values():
            _dl.lane_enable(ln, shared)
        self._dlh = _dl.DevLookHost(shared)
        self._lstat["dlk"] = self._dlh.stats  # (printed with the lookup stats)
        logger.info(
            f"gpt-oss batched DFlash: DFLASH_DEV_LOOK on lanes {sorted(lanes)}: {USERS} histories of "
            f"{shared.hmax} positions, patch {_dl.PW} words/row, scan {_dl.SCAN or 'all'}"
        )

    def _seed_round_inputs(self):
        """Every row a padding row (position 0, the null KV block, the spare drafter cache), in every lane."""
        for L, lane in self._lanes.items():
            self._upload_tables([False] * L, lane)
            lane._set_inputs([0] * L, [int(lane.draft.mask_token_id)] * L)
        if self._b1 is not None:
            self._seed_b1()
        if self._b2 is not None:
            self._seed_b2()

    def _capture(self):
        for lane in self._lanes.values():
            lane.capture_traces()
        if self._b1 is not None:
            self._b1.capture_traces()
            self._b1_dev = None  # (the capture's eager passes moved the inputs)
        if self._b2 is not None:
            self._seed_b2()
            self._b2.capture()
            self._b1_dev = None

    def _warm_nopad(self, kv_cache):
        """DFLASH_PF_NOPAD: a fresh prompt runs its SDPA (full and sliding) and routed MoE on its real length rounded up
        to DFLASH_PF_NOPAD_GRID rows, shapes the bucket warmup never builds. Run one fresh prefill per such row count
        (a prompt ending just below it, in the bucket it pads to) inside the warmup, so no request pays the build."""
        from ..attention import prefill as _apf_nw

        if not _apf_nw.NOPAD or kv_cache is None or kv_cache[0] is None:
            return
        import time as _tw

        G = _apf_nw.NOPAD_GRID
        top = int(os.environ.get("DFLASH_PF_NOPAD_WARM_MAX", str(int(self.model_args[0].max_seq_len))))
        bs = self._paged_prefill_block_size(kv_cache[0])
        t0, n = _tw.perf_counter(), 0
        for lp in range(G, top + 1, G):
            L = lp - 16  # (get_last_token + 32 = lp)
            P = int(self.model_args[0].get_padded_prefill_len(L))
            if P <= lp or P > top:
                continue
            t1 = _tw.perf_counter()
            self.prefill_forward_text(
                tokens=torch.zeros(1, L, dtype=torch.long),
                prompt_lens=torch.tensor([L], dtype=torch.long),
                empty_slots=[0],
                page_table=torch.zeros(1, -(-L // bs), dtype=torch.int32),
                start_pos=[0],
                kv_cache=kv_cache,
                enable_trace=False,
                model_id_warmup=0,
                sampling_params=None,
            )
            n += 1
            logger.info(
                f"DFLASH_PF_NOPAD warm: {lp} rows (prompt {L}, bucket {P}) {(_tw.perf_counter() - t1) * 1e3:.0f} ms"
            )
        logger.info(f"DFLASH_PF_NOPAD warm: {n} shapes (grid {G}, up to {top}) in {_tw.perf_counter() - t0:.1f} s")

    def _warmup_prefill_resumed_sweep(self, kv_cache):
        """Prefix caching (DFLASH_APC): compile the eager resumed prefill of every suffix bucket a cache hit can take
        (2048 .. 65536: prefill_forward resumes at least DRAFT_WINDOW + 2 blocks before the end) inside the warmup's
        compile-before-record window, so no programme is first built after a trace is recorded."""
        self._warm_nopad(kv_cache)
        super()._warmup_prefill_resumed_sweep(kv_cache)
        if os.environ.get("DFLASH_APC", "1") != "1" or kv_cache is None or kv_cache[0] is None:
            return
        al = int(os.environ.get("DFLASH_APC_ALIGN", "256"))
        top = int(os.environ.get("DFLASH_APC_TOP", "131072"))
        bs = self._paged_prefill_block_size(kv_cache[0])
        for b in [
            int(x) for x in os.environ.get("DFLASH_APC_WARM", "1280,1792,2048,2560,3072,3584,4096,5120,6144,7168,8192,10240,12288,14336,16384,20480,24576,28672,32768,65536").split(",") if x
        ]:
            cached = al
            total = cached + b - 64
            if total > top - 64:
                continue
            nb = -(-total // bs)
            logger.info(f"gpt-oss batched DFlash: warming the resumed prefill, suffix bucket {b} (cached {cached})")
            self.prefill_forward_text(
                tokens=torch.zeros(1, total, dtype=torch.long),
                prompt_lens=torch.tensor([total], dtype=torch.long),
                empty_slots=[0],
                page_table=torch.zeros(1, nb, dtype=torch.int32),
                start_pos=[cached],
                kv_cache=kv_cache,
                enable_trace=False,
                model_id_warmup=0,
                sampling_params=None,
            )
        if os.environ.get("DFLASH_APC_WARM_RESET", "1") == "1":
            # (the persistent resumed-prefill tensors are rebuilt on the first cache hit: built here, the hits read wrong)
            for m in self.model:
                for name in ("_rope_rm", "_chunk_start_t"):
                    t = getattr(m, name, None)
                    if t is not None:
                        for x in t if isinstance(t, tuple) else (t,):
                            x.deallocate(True)
                        setattr(m, name, None)

    def _kvx_hold_dense(self):
        """(DFLASH_KVX) the plain batched decode (warmup only) reads the dense down (and gate / up without the grouped
        MoE's relaid gate|up): load them from the tensor cache for it. Returns [(weights, field, placeholder)]."""
        held = []
        for L in self.model[0].layers:
            e = L.mlp.experts
            dw = e.dense_decode_weights
            if dw is None:
                continue
            names = ("down",) if getattr(e, "gu_relaid", None) is not None else ("gate", "up", "down")
            for name in names:
                ph = getattr(dw, name)
                if hasattr(ph, "load"):
                    object.__setattr__(dw, name, ph.load())
                    held.append((dw, name, ph))
        return held
