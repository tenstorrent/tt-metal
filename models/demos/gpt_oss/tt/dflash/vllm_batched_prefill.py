# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefill helpers: DFLASH_PF_SPLIT, DFLASH_PRE_BOOT, the drafter's target-layer taps (the slice taps, the SEL window
gather, batched-prefill taps), the traced resumed prefill (DFLASH_PF_TRACE) and the drafter's prompt context."""

import os
import time

import torch
from loguru import logger

import ttnn

from . import pf_split as _pfs
from .vllm import DRAFT_WINDOW, TAP_DEFER, K, _gather_tap
from .vllm_batched_config import SAMPLE, SWR, SWR_R, SWR_SNAP, USERS
from .vllm_batched_swr import _SlidingRings


class _PrefillMixin:
    """GptOssBatchedDFlashForCausalLM (vllm_batched.py) methods: prefill taps, split / traced prefill, contexts."""

    def _pf_split_plan(self, kwargs):
        """DFLASH_PF_SPLIT (pf_split.py): (B, S0, modelled s unsplit, split) for a single fresh prompt that a fresh
        prefill of the exact bucket B plus a resumed prefill from S0 runs faster than its padded bucket, else None."""
        pl, sp, sl = kwargs.get("prompt_lens"), kwargs.get("start_pos"), kwargs.get("empty_slots")
        if pl is None or len(pl) != 1 or kwargs.get("tokens") is None or os.environ.get("DFLASH_APC", "1") != "1":
            return None
        if int(kwargs["tokens"].shape[0]) != 1 or not self._traced():  # (serving only: not vLLM's warmup sweep)
            return None
        if (sp is not None and any(int(x) for x in sp)) or (sl is not None and int(sl[0]) >= USERS):
            return None
        a_ = self.model_args[0]
        pad = getattr(a_, "get_padded_prefill_len", None)
        if not callable(pad):
            return None
        pad_r = (lambda n: pad(n, resumed=True)) if getattr(a_, "pads_resumed_suffix", False) else pad
        return _pfs.plan(
            int(pl[0]),
            pad,
            pad_r,
            DRAFT_WINDOW,
            int(self._dflash.draft.block_size),
            SWR,
            ring_rows=SWR_R * 64,
            snap=SWR_SNAP if SWR else 1,
        )

    def _pf_split_run(self, args, kwargs, page_tables_per_layer, plan):
        """The split prefill: a fresh prefill of the prompt's first B tokens (no padding rows; its lookup index and
        pre-boot are skipped, its drafter context and sliding-window snapshots are made as for any prompt), then this
        prompt as a prefix-cache hit of B tokens: prefill_forward's APC branch resumes it at the snapshot S0 <= B
        (plan() picks B so that S0 lands where the branch's checks put it) and prefills the rest in a resumed bucket."""
        B, S0, t_a, t_b = plan
        L = int(kwargs["prompt_lens"][0])

        def like(v, x):  # [x] in v's container type
            if isinstance(v, torch.Tensor):
                return torch.tensor([x], dtype=v.dtype)
            if hasattr(v, "dtype"):
                import numpy as _np

                return _np.array([x], dtype=v.dtype)
            return [x]

        k1 = dict(kwargs)
        k1["tokens"] = kwargs["tokens"][:, :B].clone()
        k1["prompt_lens"] = like(kwargs["prompt_lens"], B)
        if kwargs.get("start_pos") is not None:
            k1["start_pos"] = like(kwargs["start_pos"], 0)
        t_ = time.perf_counter()
        self._pf_split_in = True
        try:
            self.prefill_forward(*args, page_tables_per_layer=page_tables_per_layer, **k1)
        finally:
            self._pf_split_in = False
        t1_ = time.perf_counter()
        if SWR and not self._swr.has(_SlidingRings.chain(kwargs["tokens"][0], L), S0):
            logger.warning(f"DFLASH_PF_SPLIT prompt {L}: no sliding-window snapshot at {S0} after the fresh {B}; "
                           f"the resumed prefill backs off further")  # fmt: skip
        k2 = dict(kwargs)
        sp = kwargs.get("start_pos")
        k2["start_pos"] = like(sp if sp is not None else [], B)
        out = self.prefill_forward(*args, page_tables_per_layer=page_tables_per_layer, **k2)
        self._bstats["pf_split"] = self._bstats.get("pf_split", 0) + 1
        if self._bstats["pf_split"] <= 20 or self._bstats["pf_split"] % 50 == 0:
            logger.info(f"DFLASH_PF_SPLIT prompt {L} (bucket {self.model_args[0].get_padded_prefill_len(L)}): fresh {B} "
                        f"+ resumed from {S0}; modelled {t_a * 1e3:.0f} -> {t_b * 1e3:.0f} ms; host {(t1_ - t_) * 1e3:.0f} "
                        f"+ {(time.perf_counter() - t1_) * 1e3:.0f} ms (split #{self._bstats['pf_split']})")  # fmt: skip
        return out

    def _pre_boot(self, out, slots, prompt_lens, pt):
        if len(slots) != 1 or pt is None or self._b1 is None or self._b1.round_trace is None:
            return
        s_, n_ = int(slots[0]), int(prompt_lens[0])
        if s_ >= USERS:
            return
        if self._ahead is not None:
            if set(self._ahead["rows"]) <= {s_}:
                self._drop_ahead("preboot")  # (the previous request's rounds)
            else:
                return
        if any(self._props[x] is not None and not self._props[x].consumed for x in range(USERS) if x != s_):
            return
        t = out[0] if isinstance(out, (tuple, list)) else out
        if not isinstance(t, torch.Tensor):
            return
        if SAMPLE and t.is_floating_point():
            # (DFLASH_SAMPLE) vLLM's host sampler draws a sampled request's first token from these logits: its argmax
            # is no anchor for the pre-boot round
            sp_ = (getattr(self, "_samp", None) or [(0, 0.0, 1, 1.0)] * USERS)[s_]
            if not (sp_[1] <= 0.0 or sp_[2] == 1):
                self._bstats["pre_boot_samp_skip"] = self._bstats.get("pre_boot_samp_skip", 0) + 1
                return
        tok = int(t.reshape(-1)[0]) if not t.is_floating_point() else int(t.reshape(-1, t.shape[-1])[0].argmax())
        w = min(pt.shape[-1], self._dflash_pt_width)
        self._pt[s_].zero_()
        self._pt[s_, :w] = pt[0, :w].int()
        if self._allocated_drafts(s_, n_) < K:
            return
        pr = self._round({s_: (tok, n_)})[s_]
        self._props[s_] = pr
        self._withheld[s_] = True  # (the first decode step commits only the target's first argmax)
        self._queue_next({s_: pr}, int(self.model_args[0].max_seq_len))
        self._withheld[s_] = False
        self._fresh.discard(s_)
        self._bstats["pre_boot"] = self._bstats.get("pre_boot", 0) + 1
        if self._bstats["pre_boot"] <= 3:
            logger.info(
                f"gpt-oss batched DFlash: pre-boot slot {s_} prompt {n_} first token {tok} ({type(t).__name__} "
                f"{tuple(t.shape)} {t.dtype}), ahead {self._ahead is not None}"
            )

    def _traced(self):
        return any(lane.traces is not None for lane in self._lanes.values())

    def _tap_hook(self, tap, L, t, rows_split, batched):
        if tap is not None:
            tap(L, t, rows_split)
        if self._sel_users:
            self._tap_sel(L, t, rows_split, batched)

    def _tap_sel(self, L, t, rows_split, batched):
        """SEL: rows first .. first + DRAFT_WINDOW + a block of each long prompt from target layer L's output t, gathered
        by index on each device (rows a device does not hold are zeroed by a mask), then combined across the devices
        (rows_split: all-gather + adds of fixed slices; a TP-sharded hidden: all-gather of the hidden) into
        [1, 1, R, hidden] BF16, added into the prompt's accumulator (a chunked prefill calls this once per chunk)."""
        hidden = self._dflash.capture.hidden
        mesh = self._dflash.mesh
        ndev = len(ttnn.get_device_tensors(t))
        R = DRAFT_WINDOW + int(self._dflash.draft.block_size)
        S_d, W = int(t.shape[-2]), int(t.shape[-1])
        if batched:  # (one call: device d holds positions d * S / TP onward of each prompt, stacked by prompt)
            off, S_l = 0, (self._sel_S // ndev if rows_split else self._sel_S)
        else:
            off, S_l = self._sel_off[L], S_d
            self._sel_off[L] = off + S_d * (ndev if rows_split else 1)
        pft = getattr(self, "_sel_pft", None)
        for key, b, first in self._sel_users:
            if pft is not None:  # (traced prefill: persistent index / mask per call shape, written before each run)
                combo = (b, rows_split, S_d, S_l, ndev, R, off - self._pft_cur[0])
                if combo not in pft["sel"]:
                    assert not self._pft_capturing, f"traced prefill: a tap shape {combo} not seen in the compile pass"
                    idx, msk = self._sel_host(first, off, b, S_l, ndev, rows_split, R)
                    pft["sel"][combo] = (
                        ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                        ttnn.from_torch(msk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                    )  # fmt: skip
                it, mt = pft["sel"][combo]
            else:
                it = mt = None
            ck = (key, off, rows_split, S_d)
            if it is None and ck not in self._sel_idx:
                g = torch.arange(first, first + R)
                idx = torch.zeros(ndev, R, dtype=torch.int32)
                msk = torch.zeros(ndev, 1, R, 1)
                for d in range(ndev):
                    j = g - (off + (d * S_l if rows_split else 0))
                    ok = (j >= 0) & (j < S_l)
                    idx[d] = torch.where(ok, b * S_l + j, b * S_l).int()
                    msk[d, 0, :, 0] = ok.float()
                self._sel_idx[ck] = None if not msk.any() else (
                    ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                    ttnn.from_torch(msk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                )  # fmt: skip
            if it is None:
                got = self._sel_idx[ck]
                if got is None:
                    continue
                it, mt = got
            e = ttnn.embedding(it, t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            e2 = ttnn.reshape(e, [1, 1, R, W])
            y = ttnn.multiply(e2, mt)
            e2.deallocate(True)
            e.deallocate(True)
            if rows_split:
                g = ttnn.all_gather(y, dim=2, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
                y.deallocate(True)
                y = ttnn.slice(g, [0, 0, 0, 0], [1, 1, R, W])
                for d in range(1, ndev):
                    p = ttnn.slice(g, [0, 0, d * R, 0], [1, 1, (d + 1) * R, W])
                    y2 = ttnn.add(y, p)
                    p.deallocate(True)
                    y.deallocate(True)
                    y = y2
                g.deallocate(True)
            elif W != hidden:
                g = ttnn.all_gather(y, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
                y.deallocate(True)
                y = g
            acc = self._sel_acc[key]
            if L in acc:
                s2 = ttnn.add(acc[L], y)
                acc[L].deallocate(True)
                y.deallocate(True)
                y = s2
            acc[L] = y

    @staticmethod
    def _sel_host(first, off, b, S_l, ndev, rows_split, R):
        g = torch.arange(first, first + R)
        idx = torch.zeros(ndev, R, dtype=torch.int32)
        msk = torch.zeros(ndev, 1, R, 1)
        for d in range(ndev):
            j = g - (off + (d * S_l if rows_split else 0))
            ok = (j >= 0) & (j < S_l)
            idx[d] = torch.where(ok, b * S_l + j, b * S_l).int()
            msk[d, 0, :, 0] = ok.float()
        return idx, msk

    # -- traced resumed prefill (DFLASH_PF_TRACE) ---------------------------------------------------------------------
    def _pft_write(self, st, tokens, page_table, last_abs, n_cached, first):
        """Write one resumed prefill's inputs into bucket st's persistent device tensors (host -> device copies)."""
        m, mesh, S, bs, W = self.model[0], self._dflash.mesh, st["S"], self._swr.bs, st["W"]
        rep_ = ttnn.ReplicateTensorToMesh(mesh)

        def put(t, dev, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mapper=rep_):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper), dev)

        tok = tokens.reshape(1, -1)[:, :S].to(torch.int32)
        put(tok.reshape(1, 1, 1, S), st["tok"], ttnn.uint32)
        need = -(-(S + n_cached) // bs)
        pt = torch.full((1, W), -1, dtype=torch.int32)
        w = min(int(page_table.shape[-1]), need, W)
        pt[0, :w] = page_table.reshape(1, -1)[0, :w].to(torch.int32)
        put(pt, st["pt"], ttnn.int32)
        s0b = n_cached // bs
        put(pt[:, s0b : s0b + S // bs].contiguous(), st["cpt"], ttnn.int32)
        top = m.rope_setup.cos_matrix_prefill.shape[2]
        put(
            torch.clamp(torch.arange(n_cached, n_cached + S, dtype=torch.int32), max=top - 1)[None],
            st["idx"],
            ttnn.uint32,
        )
        put(torch.tensor([n_cached], dtype=torch.int32), st["start"], ttnn.int32)
        for k, t in self._swr.host_tables(self._swr.ctx, n_cached, S, W).items():
            put(t.reshape(1, -1), st["swr"][k], ttnn.int32)
        self._pft_cur = (n_cached,)
        for (b, rows_split, S_d, S_l, ndev, R, doff), (it, mt) in st["sel"].items():
            idx, msk = self._sel_host(first, n_cached + doff, b, S_l, ndev, rows_split, R)
            sh = ttnn.ShardTensorToMesh(mesh, dim=0)
            put(idx, it, ttnn.uint32, mapper=sh)
            put(msk, mt, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mapper=sh)
        m.set_prefill_trace_last_token(int(last_abs) - n_cached)
        m._trace_tile_select(S, 1)

    def _pft_alloc(self, S):
        """Bucket S's persistent inputs (allocated in the warmup, before any trace is recorded)."""
        m, mesh, bs = self.model[0], self._dflash.mesh, self._swr.bs
        W = int(os.environ.get("DFLASH_APC_PT_BLOCKS", "2048"))
        rep_ = ttnn.ReplicateTensorToMesh(mesh)

        def dev(shape, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
            return ttnn.from_torch(torch.zeros(shape, dtype=torch.float32 if dtype == ttnn.bfloat16 else torch.int32),
                                   dtype=dtype, layout=layout, device=mesh, mesh_mapper=rep_)  # fmt: skip

        nb = -(-S // bs)
        if getattr(self, "_pft_rg", None) is None:
            self._pft_rg = tuple(
                ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for t in (m.rope_setup.cos_matrix_prefill, m.rope_setup.sin_matrix_prefill)
            )
        st = dict(S=S, W=W, tid=None, out=None, acc=None, sel={},
                  tok=dev((1, 1, 1, S), ttnn.uint32), pt=dev((1, W), ttnn.int32), cpt=dev((1, S // bs), ttnn.int32),
                  idx=dev((1, S), ttnn.uint32), start=dev((1,), ttnn.int32),
                  swr=dict(fill1=dev((1, nb), ttnn.int32), sdpa=dev((1, W), ttnn.int32), fill2=dev((1, nb), ttnn.int32),
                           fill3=dev((1, nb), ttnn.int32)))  # fmt: skip
        st["swr"]["pt"] = st["pt"]
        return st

    def _pft_forward(self, st, kv_cache):
        """The resumed prefill on bucket st's persistent inputs: no host writes, so it can be recorded."""
        m = self.model[0]
        self._swr.pft = st["swr"]
        self._sel_pft = st
        m._pft_in = dict(idx=st["idx"], start=st["start"], rg=self._pft_rg)
        m._trace_tile_seq = st["S"]
        try:
            x = m.transform_and_embed_prefill_inputs_device(st["tok"], None, None)[0]
            return m.ttnn_prefill_forward(x, user_id=0, page_table=st["pt"], chunk_page_table=st["cpt"],
                                          chunk_start_idx=max(1, self._pft_cur[0]), get_last_token=-1,
                                          kv_cache=kv_cache, batch_size=1)  # fmt: skip
        finally:
            self._swr.pft = None
            self._sel_pft = None
            m._pft_in = None

    def _pft_call(self, tokens, page_table, last_abs, n_cached, first, kv_cache):
        """A resumed prefill of a traced bucket: replay (or, in the warmup, compile it and keep its inputs for the
        recording). Returns the logits tile; the gathered drafter window is in self._sel_acc[0]."""
        S = int(tokens.shape[-1])
        st = self._pft.get(S)
        if st is None:
            st = self._pft[S] = self._pft_alloc(S)
        self._pft_write(st, tokens, page_table, last_abs, n_cached, first)
        self._pft_on = True
        if st["tid"] is not None:
            ttnn.execute_trace(self._dflash.mesh, st["tid"], cq_id=0, blocking=False)
            self._sel_acc = {0: dict(st["acc"])}
            self._bstats["pft_replays"] = self._bstats.get("pft_replays", 0) + 1
            return st["out"]
        out = self._pft_forward(st, kv_cache)  # (the compile pass: eager)
        st["kv"] = kv_cache
        return out

    def _pft_record(self):
        """Record every compiled bucket's traced prefill (after the round traces, whose inputs exist by then)."""
        mesh = self._dflash.mesh
        for S, st in sorted(self._pft.items()):
            if st["tid"] is not None or st.get("kv") is None:
                continue
            n0 = mesh.num_program_cache_entries()
            self._sel_users = [(0, 0, 0)]
            self._sel_acc, self._sel_S = {0: {}}, S
            self._sel_off = dict.fromkeys(self._tap_layers, self._pft_cur[0] if hasattr(self, "_pft_cur") else 256)
            self._pft_cur = (self._sel_off[self._tap_layers[0]],)
            r = self._dflash
            hooks = {
                i: (lambda t, rows_split=False, L=i - 1: self._tap_hook(None, L, t, rows_split, False))
                for i in self._dflash_hooks
            }
            for i, h in hooks.items():
                r.model.layers[i].capture_input = h
            self._pft_capturing = True
            try:
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                out = self._pft_forward(st, st["kv"])
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
            finally:
                self._pft_capturing = False
                for i in hooks:
                    r.model.layers[i].capture_input = None
            st["tid"], st["out"], st["acc"] = tid, out, dict(self._sel_acc.get(0, {}))
            self._sel_acc, self._sel_users = {}, []
            assert mesh.num_program_cache_entries() == n0, f"traced prefill {S}: the recording compiled programs"
            logger.info(
                f"gpt-oss batched DFlash: resumed prefill of suffix bucket {S} traced "
                f"({len(st['sel'])} tap shapes, {len(st['acc'])} tap layers)"
            )

    def _sel_features(self, key):
        """[1, 1, R, len(layers) * hidden] BF16 of prompt `key`'s gathered window (SEL); None if a layer was missed."""
        acc = self._sel_acc.pop(key, {})
        if any(L not in acc for L in self._tap_layers):
            for x in acc.values():
                x.deallocate(True)
            return None
        parts = [acc[L] for L in self._tap_layers]
        if getattr(self, "_pft_on", False):  # (a traced prefill's outputs: the trace owns them)
            self._pft_on = False
            return ttnn.concat(parts, dim=-1) if len(parts) > 1 else ttnn.clone(parts[0])
        f = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=-1)
        if len(parts) > 1:
            for x in parts:
                x.deallocate(True)
        return f

    def _tap_multi(self, L, t, rows_split=False):
        """Target layer L's output in a batched prefill forward: each prompt's rows within its [lo, hi) positions, on
        the host (per prompt: dflash/vllm.py _tap on its rows). rows_split: device d holds positions d * S / TP onward
        of every prompt, stacked by device row ([B * S / TP] rows); else every device holds all B * S rows."""
        hidden = self._dflash.capture.hidden
        ndev = len(ttnn.get_device_tensors(t))
        for key, b, lo, hi, S in self._tap_users:
            pieces = self._tap_pieces[key].setdefault(L, [])
            if rows_split:
                S_l = S // ndev
                base = b * S_l
                ranges = {d: (max(lo - d * S_l, 0), min(hi - d * S_l, S_l)) for d in range(ndev)}
            else:
                S_l, base = S, b * S
                ranges = dict.fromkeys(range(ndev), (max(lo, 0), min(hi, S)))
            ranges = {d: x for d, x in ranges.items() if x[0] < x[1]}
            if not ranges:
                continue
            a32 = (min(a for a, _ in ranges.values()) // 32) * 32
            b32 = min(-(-max(e for _, e in ranges.values()) // 32) * 32, S_l)
            if TAP_DEFER:  # (gathered on the device; the features are built there too)
                pieces.extend(
                    _gather_tap(
                        t,
                        ranges,
                        a32,
                        b32,
                        rows_split,
                        hidden,
                        (lambda d, S_l=S_l: d * S_l) if rows_split else (lambda d: 0),
                        row_off=base,
                    )
                )
                continue
            whole = (base + a32, base + b32) == (0, t.shape[2])
            part = t if whole else ttnn.slice(t, [0, 0, base + a32, 0], [1, 1, base + b32, t.shape[-1]],
                                              memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            host = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(part)]
            if not whole:
                part.deallocate(True)
            if rows_split:
                for d, (x, y) in ranges.items():
                    pieces.append((d * S_l + x, host[d][0, 0, x - a32 : y - a32].float()))
            else:
                h = torch.cat(host, dim=-1) if t.shape[-1] != hidden else host[0]
                x, y = next(iter(ranges.values()))
                pieces.append((x, h[0, 0, x - a32 : y - a32].float()))

    def _add_context(self, slot, L, lo, feats):
        """The drafter's prompt context of the request at `slot` from its target features of positions [lo, L)."""
        r = self._dflash
        if isinstance(feats, torch.Tensor):  # (host-built: padded to whole blocks and uploaded)
            bs = int(r.draft.block_size)
            rows = -(-feats.shape[0] // bs) * bs
            f = torch.zeros(1, 1, rows, feats.shape[1])
            f[0, 0, : feats.shape[0]] = feats
            dev = ttnn.from_torch(f, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=r.mesh,
                                  mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
        else:
            dev = feats
        r.draft.add_prompt_context(dev, user=self._spare if slot is None else self._phys[slot], n=L, start=lo)
        dev.deallocate(True)
