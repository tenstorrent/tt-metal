# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Cohere Transcribe 2 on two Blackhole processors (1x2 SPMD mesh) with batched encoder
and continuous-batched traced decoder."""
import collections
import concurrent.futures
import heapq
import os
import queue
import threading
import time

import numpy as np
import torch
import ttnn

from ct2.config import ModelCfg
from ct2.frontend import FrontEnd
from ct2.weights import load_weights
from ct2.tt.consume import Consumer
from ct2.tt.ops import MeshCtx
from ct2.tt.encoder import BatchedEncoder
from ct2.tt.decoder import BatchedDecoder


class ChunkJob:
    __slots__ = ("mel", "L_mel", "prompt", "on_done", "on_token", "release")

    def __init__(self, mel, L_mel, prompt, on_done, on_token=None, release=None):
        self.mel = mel
        self.L_mel = L_mel
        self.prompt = prompt
        self.on_done = on_done
        self.on_token = on_token
        self.release = release


class _DecodeSlot:
    __slots__ = ("pool_slot", "T_valid", "job", "prompt", "pr_len", "ids", "pos")

    def __init__(self, pool_slot, T_valid, job):
        self.pool_slot = pool_slot
        self.T_valid = T_valid
        self.job = job
        self.prompt = job.prompt
        self.pr_len = len(job.prompt)
        self.ids = list(job.prompt)
        self.pos = 0


class Model:
    def __init__(self, model_dir, mesh, B_enc=55, B_enc_small=11, B_dec=550, N_pool=770, Tp=448, use_2cq=False, log=print):
        t0 = time.time()
        if isinstance(mesh, (list, tuple)):
            mesh = mesh[0]
        self.cfg = cfg = ModelCfg.load(model_dir)
        sd, self.weight_report = load_weights(model_dir, cfg, verbose=False)
        cons = Consumer(sd)
        self.ctx = MeshCtx(mesh)
        self.use_2cq = use_2cq
        self.enc = BatchedEncoder(self.ctx, cons, cfg, B_enc=B_enc, B_enc_small=B_enc_small, Tp=Tp, n_dev_slots=2 if use_2cq else 1)
        self.dec = BatchedDecoder(self.ctx, cons, cfg, B_dec=B_dec, N_pool=N_pool, Tp=Tp, enc_rot=self.enc.enc_rot)
        self.n_weights = cons.check_all_taken()
        self.fe = FrontEnd(model_dir)
        self.chunk_queue = queue.Queue()
        self._lock = threading.Lock()
        self._fe_lock = threading.Lock()
        self._inflight_fe = 0
        self.load_s = time.time() - t0
        log(f"model {cfg.name}: {self.n_weights} weight tensors on {self.ctx.num_devices}-chip SPMD mesh "
            f"in {self.load_s:.1f}s (B_enc={B_enc}/{B_enc_small}/chip, B_dec={B_dec}/chip, N_pool={N_pool}/chip, Tp={Tp}, 2cq={use_2cq})")

    def fe_enter(self):
        with self._fe_lock:
            self._inflight_fe += 1

    def fe_exit(self):
        with self._fe_lock:
            self._inflight_fe = max(0, self._inflight_fe - 1)

    def warmup(self, log=print):
        """Pre-compile all encoder/decoder kernels, then capture BOTH traces with zero live-trace allocs."""
        t0 = time.time()
        self.enc.warmup_eager(self.dec)
        self.dec.warmup_eager()
        self.enc.capture_trace_only(self.dec)
        self.dec.capture_trace_only()
        log(f"warmup + enc/dec trace capture finished in {time.time() - t0:.2f}s")

    def close(self):
        self.enc.release_trace()
        self.dec.release_trace()

    def _run_batch_jobs(self, jobs_list):
        """Synchronous helper: transcribe a list of ChunkJobs using the continuous-batching engine."""
        done_ev = threading.Event()
        rem = [len(jobs_list)]
        results = [None] * len(jobs_list)

        q = queue.Queue()
        for idx, job in enumerate(jobs_list):
            def _make_cb(i, orig_cb):
                def _cb(ids):
                    results[i] = ids
                    if orig_cb is not None:
                        orig_cb(ids)
                    rem[0] -= 1
                    if rem[0] == 0:
                        done_ev.set()
                return _cb
            q.put(ChunkJob(job.mel, job.L_mel, job.prompt, _make_cb(idx, job.on_done), job.on_token))

        self.run_scheduler(q, done_ev)
        return results

    def transcribe(self, audio, language, mode="verbatim", on_text=None):
        """Transcribe one audio waveform (compatible with original API)."""
        wav = torch.as_tensor(audio, dtype=torch.float32)
        prompt = self.fe.prompt_ids(language, mode)
        chunks = self.fe.split_chunks(wav)
        t0 = time.time()
        jobs_list = []
        chunk_meta = []
        for ch in chunks:
            mel, L = self.fe.features(ch)
            chunk_meta.append((int(ch.shape[0]), int(mel.shape[0]), self.cfg.enc.sub_len(L)))
            jobs_list.append(ChunkJob(mel, L, prompt, on_done=None))

        with self._lock:
            all_ids = self._run_batch_jobs(jobs_list)

        total_s = time.time() - t0
        texts = [self.fe.decode(ids) for ids in all_ids]
        info = {"chunks": [
            {"samples": s, "mel_frames": mf, "enc_frames": ef, "ids": ids,
             "new_tokens": len(ids) - len(prompt), "total_s": round(total_s, 3)}
            for (s, mf, ef), ids in zip(chunk_meta, all_ids)
        ]}
        return self.fe.join(texts, language), info

    def run_scheduler(self, chunk_queue, stop_event):
        """Main continuous-batching scheduler loop driving both chips in 1x2 SPMD with 2-CQ H2D overlap."""
        nd = self.ctx.num_devices
        B_enc = self.enc.B_enc
        B_enc_sm = self.enc.B_enc_small
        B_dec = self.dec.B_dec
        N_pool = self.dec.N_pool
        dummy_slot = self.dec.dummy_slot
        eos_id = self.cfg.eos_id
        max_len = self.cfg.max_length
        use_2cq = self.use_2cq
        dummy_mel = torch.zeros((16, self.cfg.enc.mel_bins), dtype=torch.bfloat16)

        free_pool = [collections.deque(range(N_pool - 1)) for _ in range(nd)]
        # Max-heaps by L_mel (LPT scheduling: longest chunks decode first, shortest chunks drain the tail!)
        ready_dec = [[] for _ in range(nd)]
        active = [[None] * B_dec for _ in range(nd)]
        buckets = self.enc.buckets
        buckets_desc = tuple(reversed(buckets))
        pending_bkt = {b: [] for b in buckets}
        pending_total = 0
        seq_id = 0
        sub_len_fn = self.cfg.enc.sub_len
        hin_max = self.enc.sub.Hin
        tp_max = self.enc.Tp

        tok_np = np.zeros((nd, B_dec), dtype=np.int32)
        pos_np = np.full((nd, B_dec), -1, dtype=np.int32)
        pr_len_np = np.zeros((nd, B_dec), dtype=np.int32)
        ids_mat = np.empty((nd, B_dec, max_len + 16), dtype=np.int32)
        tok_buf = torch.from_numpy(tok_np)
        pos_buf = torch.from_numpy(pos_np)
        cross_slot_np = np.full((nd * B_dec,), dummy_slot, dtype=np.int32)
        cross_valid_np = np.full((nd * B_dec,), -1, dtype=np.int32)
        cross_slot_buf = torch.from_numpy(cross_slot_np)
        cross_valid_buf = torch.from_numpy(cross_valid_np)
        cross_dirty = True
        n_active = 0
        n_stream_cb = 0
        act_cnt = [0] * nd

        # Pre-allocated host buffers for small decode tiers (110, 220) sharing self_k/v_pool!
        dec_tiers = self.dec.dec_tiers
        n_dec_cores_t = min(B_dec, self.ctx.grid.x * self.ctx.grid.y)
        tier_bufs = {}
        for B_t in dec_tiers:
            if B_t == B_dec:
                continue
            U_t = B_t // n_dec_cores_t
            t_ord = tuple(c * U_t + lu for lu in range(U_t) for c in range(n_dec_cores_t))
            t_tok = np.zeros((nd, B_t), dtype=np.int32)
            t_pos = np.full((nd, B_t), -1, dtype=np.int32)
            t_ss = np.zeros((nd * B_t,), dtype=np.int32)
            t_cs = np.full((nd * B_t,), dummy_slot, dtype=np.int32)
            t_cv = np.full((nd * B_t,), -1, dtype=np.int32)
            tier_bufs[B_t] = (
                t_ord,
                t_tok, torch.from_numpy(t_tok),
                t_pos, torch.from_numpy(t_pos),
                t_ss, torch.from_numpy(t_ss),
                t_cs, torch.from_numpy(t_cs),
                t_cv, torch.from_numpy(t_cv),
            )

        # Background thread for on_done callbacks (tokenizer.decode + join + HTTP reply) so NPU never stalls!
        done_q = queue.Queue()
        def _done_worker():
            while True:
                item = done_q.get()
                if item is None:
                    break
                cb, ids = item
                try:
                    cb(ids)
                except Exception:
                    pass
        done_thr = threading.Thread(target=_done_worker, daemon=True)
        done_thr.start()

        # Dual-worker mel host packer (6 staging buffers) + 2-CQ hardware H2D prefetch queue!
        pack_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        free_mel_bufs = collections.deque(range(self.enc.n_stage_bufs))
        prefetched_q = collections.deque()   # [(bidx, fut, chip_jobs), ...]
        h2d_inflight = collections.deque()   # [(dev_slot, bidx, prep, h2d_ev, real_entries), ...]
        pending_reclaim = []                 # [(bidx, prep, h2d_ev), ...] freed after CQ0 sync!
        slot_free_ev = [None, None]          # CQ0 event: dev_slot is safe for CQ1 to overwrite
        next_dev_slot = 0

        st_t0 = None
        st_enc_b = st_enc_sm_b = st_enc_ch = st_dec_s = st_dec_with_enc_s = st_sum_act = 0
        st_t_fe_wait = st_t_pack_wait = st_t_enc = st_t_h2d = st_t_dec_pure = st_t_dec_enc = 0.0
        st_dec_bins = [0, 0, 0, 0]  # <25%, 25-50%, 50-90%, >90% full
        st_bkt_cnt = {b: 0 for b in buckets}
        st_tier_cnt = {b: 0 for b in dec_tiers}
        enc_ran_since_sync = 0

        def _bucket_for(L_mel):
            tv = min(sub_len_fn(min(int(L_mel), hin_max)), tp_max)
            for b in buckets:
                if tv <= b:
                    return b
            return tp_max

        def _push_pending(item):
            nonlocal seq_id, pending_total
            seq_id += 1
            pending_total += 1
            heapq.heappush(pending_bkt[_bucket_for(item.L_mel)], (-item.L_mel, seq_id, item))

        def _pop_longest_any():
            nonlocal pending_total
            for b in buckets_desc:
                hb = pending_bkt[b]
                if hb:
                    pending_total -= 1
                    return heapq.heappop(hb)[2]
            raise IndexError("pop from empty pending_bkt")

        def drain_queue(block_timeout=0.0):
            if block_timeout > 0.0:
                try:
                    item = chunk_queue.get(timeout=block_timeout)
                    _push_pending(item)
                except queue.Empty:
                    return
            while True:
                try:
                    _push_pending(chunk_queue.get_nowait())
                except queue.Empty:
                    break

        def reclaim_stage_bufs(force_sync=False):
            if not pending_reclaim:
                return
            if force_sync:
                for bidx, _prep, h2d_ev in pending_reclaim:
                    if h2d_ev is not None:
                        ttnn.event_synchronize(h2d_ev)
                    free_mel_bufs.append(bidx)
            else:
                # Called right after synchronize_device(cq_id=0): CQ0 has already waited on every h2d_ev!
                for bidx, _prep, _ev in pending_reclaim:
                    free_mel_bufs.append(bidx)
            pending_reclaim.clear()

        def maybe_start_prefetch():
            nonlocal pending_total
            fe_idle_cur = (self._inflight_fe == 0) and chunk_queue.empty()
            n_ready_cur = sum(len(q) for q in ready_dec)
            allow_mix = fe_idle_cur or ((n_active + n_ready_cur) < nd * B_enc) or (pending_total >= 700)
            while len(prefetched_q) < 3 and free_mel_bufs and pending_total >= nd * B_enc:
                full_b = next((b for b in buckets_desc if len(pending_bkt[b]) >= nd * B_enc), None)
                if full_b is None and not allow_mix:
                    break
                bidx = free_mel_bufs.popleft()
                chip_jobs = [[] for _ in range(nd)]
                if full_b is not None:
                    hb = pending_bkt[full_b]
                    for _ in range(B_enc):
                        for d in range(nd):
                            chip_jobs[d].append(heapq.heappop(hb)[2])
                    pending_total -= nd * B_enc
                else:
                    for _ in range(B_enc):
                        for d in range(nd):
                            chip_jobs[d].append(_pop_longest_any())
                mels, Ls, rels = [], [], []
                for d in range(nd):
                    for jb in chip_jobs[d]:
                        mels.append(jb.mel)
                        Ls.append(jb.L_mel)
                        rels.append(jb.release)
                        jb.mel = None
                        jb.release = None
                fut = pack_pool.submit(self.enc.prepare_batch_host, bidx, mels, Ls, rels, full_b)
                prefetched_q.append((bidx, fut, chip_jobs))

        def maybe_start_h2d(allow_block=False):
            nonlocal next_dev_slot, st_t_pack_wait, st_t_h2d
            if not use_2cq:
                return
            while prefetched_q and len(h2d_inflight) < self.enc.n_dev_slots:
                min_avail = min(len(free_pool[d]) for d in range(nd))
                if min_avail < B_enc:
                    break
                if not prefetched_q[0][1].done() and not allow_block:
                    break
                bidx, fut, chip_jobs = prefetched_q.popleft()
                tpw = time.perf_counter()
                prep = fut.result()
                st_t_pack_wait += time.perf_counter() - tpw
                pool_slots = []
                real_entries = []
                for d in range(nd):
                    for li, jb in enumerate(chip_jobs[d]):
                        ps = free_pool[d].popleft()
                        pool_slots.append(ps)
                        real_entries.append((d, d * B_enc + li, ps, jb))
                dev_slot = next_dev_slot
                next_dev_slot ^= 1
                if slot_free_ev[dev_slot] is not None:
                    ttnn.wait_for_event(1, slot_free_ev[dev_slot])
                th0 = time.perf_counter()
                h_bidx = self.enc.start_h2d_big(prep, dev_slot, pool_slots, cq_id=1)
                h2d_ev = ttnn.record_event(self.ctx.mesh, 1)
                st_t_h2d += time.perf_counter() - th0
                h2d_inflight.append((dev_slot, bidx, (prep, h_bidx), h2d_ev, real_entries))
                allow_block = False

        # Core-balanced slot order: spread users across all cores before stacking U = B_dec // n_cores per core!
        n_dec_cores = min(B_dec, self.ctx.grid.x * self.ctx.grid.y)
        dec_U = B_dec // n_dec_cores
        slot_order = tuple(c * dec_U + lu for lu in range(dec_U) for c in range(n_dec_cores))

        def assign_ready_to_active():
            nonlocal cross_dirty, n_active, n_stream_cb
            for d in range(nd):
                rd_d = ready_dec[d]
                if not rd_d:
                    continue
                act_d = active[d]
                t_d = tok_np[d]
                p_d = pos_np[d]
                pl_d = pr_len_np[d]
                im_d = ids_mat[d]
                row_base = d * B_dec
                for s in slot_order:
                    if act_d[s] is None and rd_d:
                        _, _, ps, tv, jb = heapq.heappop(rd_d)
                        st = _DecodeSlot(ps, tv, jb)
                        act_d[s] = st
                        t_d[s] = st.prompt[0]
                        p_d[s] = 0
                        pl_d[s] = st.pr_len
                        im_d[s, :st.pr_len] = st.prompt
                        row = row_base + s
                        cross_slot_np[row] = ps
                        cross_valid_np[row] = tv - 1 if tv > 0 else 0
                        cross_dirty = True
                        n_active += 1
                        if jb.on_token is not None:
                            n_stream_cb += 1
                        act_cnt[d] += 1

        try:
            while not stop_event.is_set():
                n_ready = sum(len(q) for q in ready_dec)
                if n_active == 0 and n_ready == 0 and pending_total == 0 and not prefetched_q and not h2d_inflight:
                    if st_t0 is not None:
                        if st_enc_b > 10:
                            dt_all = time.perf_counter() - st_t0
                            print(f"SCHED_STATS: wall={dt_all:.2f}s enc_host={st_t_enc:.2f}s h2d={st_t_h2d:.2f}s ({st_enc_b}b/{st_enc_sm_b}sm/{st_enc_ch}ch bkt={st_bkt_cnt}) "
                                  f"dec_pure={st_t_dec_pure:.2f}s ({st_dec_s - st_dec_with_enc_s}s, avg={st_t_dec_pure*1000/max(st_dec_s - st_dec_with_enc_s,1):.2f}ms tiers={st_tier_cnt}) "
                                  f"dec+enc={st_t_dec_enc:.2f}s ({st_dec_with_enc_s}s) avg_act={st_sum_act/max(st_dec_s,1):.1f}/{nd*B_dec} bins={st_dec_bins} "
                                  f"pack_wait={st_t_pack_wait:.2f}s fe_wait={st_t_fe_wait:.2f}s", flush=True)
                        st_t0 = None
                        st_enc_b = st_enc_sm_b = st_enc_ch = st_dec_s = st_dec_with_enc_s = st_sum_act = 0
                        st_t_fe_wait = st_t_pack_wait = st_t_enc = st_t_h2d = st_t_dec_pure = st_t_dec_enc = 0.0
                        st_dec_bins = [0, 0, 0, 0]
                        st_bkt_cnt = {b: 0 for b in buckets}
                        st_tier_cnt = {b: 0 for b in dec_tiers}
                        enc_ran_since_sync = 0
                    reclaim_stage_bufs(force_sync=True)
                    drain_queue(block_timeout=0.01)
                    if pending_total == 0:
                        continue
                    st_t0 = time.perf_counter()
                else:
                    drain_queue(0.0)

                # Fast-start: wait only until 1 small batch (nd*B_enc_sm = 22 chunks, ~0.15s) arrives
                # instead of sitting idle waiting for 110 chunks!
                if (n_active == 0 and n_ready == 0 and not prefetched_q and not h2d_inflight
                        and pending_total < nd * B_enc_sm and self._inflight_fe > 0):
                    tw0 = time.perf_counter()
                    drain_queue(block_timeout=0.002)
                    st_t_fe_wait += time.perf_counter() - tw0
                    continue

                maybe_start_prefetch()
                maybe_start_h2d(allow_block=False)

                # Decide whether to launch encoder batch(es) on CQ0
                while pending_total > 0 or prefetched_q or h2d_inflight:
                    avail = [len(free_pool[d]) for d in range(nd)]
                    min_avail = min(avail)
                    n_ready = sum(len(q) for q in ready_dec)
                    need_more_for_dec = (n_active + n_ready) < (nd * B_dec)
                    fe_idle = (self._inflight_fe == 0) and chunk_queue.empty()
                    has_pure_bucket = any(len(pending_bkt[b]) >= nd * B_enc for b in buckets)
                    can_make_big = has_pure_bucket or (pending_total >= nd * B_enc and (fe_idle or (n_active + n_ready) < nd * B_enc or pending_total >= 700))
                    has_big_ready = bool(h2d_inflight) or ((bool(prefetched_q) or can_make_big) and min_avail >= B_enc)
                    fast_start_small = (n_active == 0 and n_ready == 0 and not has_big_ready
                                        and self._inflight_fe <= 1
                                        and pending_total >= nd * B_enc_sm and min_avail >= B_enc_sm)

                    if has_big_ready and (need_more_for_dec or n_ready < nd * B_enc):
                        pass
                    elif fast_start_small:
                        pass
                    elif not prefetched_q and not h2d_inflight and min_avail >= 1 and fe_idle and (n_active == 0 and n_ready == 0):
                        pass
                    elif not prefetched_q and not h2d_inflight and min_avail >= 1 and fe_idle and need_more_for_dec:
                        pass
                    else:
                        break

                    if h2d_inflight:
                        dev_slot, bidx, prep_pair, h2d_ev, real_entries = h2d_inflight.popleft()
                        prep = prep_pair[0]
                        te0 = time.perf_counter()
                        ttnn.wait_for_event(0, h2d_ev)
                        self.enc.execute_big_slot(dev_slot, self.dec, use_trace=True, Tp_b=prep[5])
                        slot_free_ev[dev_slot] = ttnn.record_event(self.ctx.mesh, 0)
                        st_t_enc += time.perf_counter() - te0
                        st_enc_b += 1
                        st_bkt_cnt[prep[5]] += 1
                        st_enc_ch += len(real_entries)
                        enc_ran_since_sync += 1
                        T_valids = prep[4]
                        pending_reclaim.append((bidx, prep_pair, h2d_ev))
                    elif prefetched_q and min_avail >= B_enc:
                        # Never stall NPU waiting for CPU packing while decode slots are active!
                        if not prefetched_q[0][1].done() and n_active > 0:
                            break
                        if use_2cq:
                            maybe_start_h2d(allow_block=True)
                            continue
                        bidx, fut, chip_jobs = prefetched_q.popleft()
                        tpw = time.perf_counter()
                        prep = fut.result()
                        st_t_pack_wait += time.perf_counter() - tpw
                        pool_slots = []
                        real_entries = []
                        for d in range(nd):
                            for li, jb in enumerate(chip_jobs[d]):
                                ps = free_pool[d].popleft()
                                pool_slots.append(ps)
                                real_entries.append((d, d * B_enc + li, ps, jb))
                        te0 = time.perf_counter()
                        T_valids = self.enc.launch_prepared_batch(prep, pool_slots, self.dec, use_trace=True, dev_slot=0, cq_id=0)
                        st_t_enc += time.perf_counter() - te0
                        st_enc_b += 1
                        st_bkt_cnt[prep[5]] += 1
                        st_enc_ch += len(real_entries)
                        enc_ran_since_sync += 1
                        free_mel_bufs.append(bidx)
                    elif can_make_big and min_avail >= B_enc:
                        if not free_mel_bufs:
                            reclaim_stage_bufs(force_sync=True)
                        maybe_start_prefetch()
                        continue
                    else:
                        # Partial / fast-start / tail batch: use small trace only for fast-start or final tail (<=3 small batches)
                        use_small = fast_start_small or (fe_idle and pending_total <= 3 * nd * B_enc_sm) or (min_avail < B_enc)
                        B_cur = B_enc_sm if use_small else B_enc
                        chip_jobs = [[] for _ in range(nd)]
                        added = True
                        while pending_total > 0 and added:
                            added = False
                            for d in range(nd):
                                if pending_total > 0 and len(chip_jobs[d]) < min(B_cur, avail[d]):
                                    jb = _pop_longest_any()
                                    chip_jobs[d].append(jb)
                                    added = True

                        mels, Ls, pool_slots, rels = [], [], [], []
                        real_entries = []
                        for d in range(nd):
                            for li in range(B_cur):
                                if li < len(chip_jobs[d]):
                                    jb = chip_jobs[d][li]
                                    ps = free_pool[d].popleft()
                                    mels.append(jb.mel)
                                    Ls.append(jb.L_mel)
                                    rels.append(jb.release)
                                    jb.mel = None
                                    jb.release = None
                                    pool_slots.append(ps)
                                    real_entries.append((d, d * B_cur + li, ps, jb))
                                else:
                                    mels.append(dummy_mel)
                                    Ls.append(16)
                                    rels.append(None)
                                    pool_slots.append(dummy_slot)

                        te0 = time.perf_counter()
                        if use_small:
                            T_valids = self.enc.encode_and_fill_small(mels, Ls, pool_slots, self.dec, use_trace=True, releases=rels)
                        else:
                            if not free_mel_bufs:
                                reclaim_stage_bufs(force_sync=True)
                            bidx = free_mel_bufs.popleft()
                            prep = self.enc.prepare_batch_host(bidx, mels, Ls, rels)
                            T_valids = self.enc.launch_prepared_batch(prep, pool_slots, self.dec, use_trace=True, dev_slot=0, cq_id=0)
                            st_bkt_cnt[prep[5]] += 1
                            free_mel_bufs.append(bidx)
                        st_t_enc += time.perf_counter() - te0
                        st_enc_b += 1
                        if use_small:
                            st_enc_sm_b += 1
                        st_enc_ch += len(real_entries)
                        enc_ran_since_sync += 1

                    for d, gidx, ps, jb in real_entries:
                        jb.mel = None
                        if jb.release is not None:
                            jb.release()
                            jb.release = None
                        seq_id += 1
                        heapq.heappush(ready_dec[d], (-jb.L_mel, seq_id, ps, T_valids[gidx], jb))

                    # Immediately promote ready_dec -> active so n_active > 0 right after batch 0 (zero startup stall!)
                    assign_ready_to_active()
                    drain_queue(0.0)
                    maybe_start_prefetch()
                    maybe_start_h2d(allow_block=False)
                    # After fast-start small batch, immediately jump to decode while batch 1 packs & uploads on CQ1!
                    if fast_start_small:
                        break

                assign_ready_to_active()
                if n_active == 0:
                    continue

                # Kick off any ready CQ1 mel H2D BEFORE launching decode on CQ0 so they run 100% in parallel!
                maybe_start_prefetch()
                maybe_start_h2d(allow_block=False)

                tail_drain = (
                    (self._inflight_fe == 0) and chunk_queue.empty() and pending_total == 0
                    and (not prefetched_q) and (not h2d_inflight) and all(not q for q in ready_dec)
                )
                max_act_d = max(act_cnt)
                B_tier = B_dec
                if tail_drain:
                    for bt in dec_tiers:
                        if max_act_d <= bt:
                            B_tier = bt
                            break

                td0 = time.perf_counter()
                tier_map = None
                if B_tier == B_dec:
                    next_toks = self.dec.step_batch(
                        tok_buf, pos_buf,
                        cross_slot_buf if cross_dirty else None,
                        cross_valid_buf if cross_dirty else None,
                        use_trace=True,
                    )
                    cross_dirty = False
                else:
                    t_ord, t_tok, t_tok_b, t_pos, t_pos_b, t_ss, t_ss_b, t_cs, t_cs_b, t_cv, t_cv_b = tier_bufs[B_tier]
                    t_tok.fill(0)
                    t_pos.fill(-1)
                    t_ss.fill(0)
                    t_cs.fill(dummy_slot)
                    t_cv.fill(-1)
                    tier_map = [[] for _ in range(nd)]
                    for d in range(nd):
                        act_d = active[d]
                        t_d = tok_np[d]
                        p_d = pos_np[d]
                        src_base = d * B_dec
                        dst_base = d * B_tier
                        tm_d = tier_map[d]
                        k = 0
                        for s in range(B_dec):
                            if act_d[s] is not None:
                                ti = t_ord[k]
                                k += 1
                                t_tok[d, ti] = t_d[s]
                                t_pos[d, ti] = p_d[s]
                                t_ss[dst_base + ti] = s
                                t_cs[dst_base + ti] = cross_slot_np[src_base + s]
                                t_cv[dst_base + ti] = cross_valid_np[src_base + s]
                                tm_d.append((s, ti))
                    next_toks = self.dec.step_batch_tier(
                        B_tier, t_tok_b, t_pos_b, t_ss_b, t_cs_b, t_cv_b, use_trace=True,
                    )
                dt_step = time.perf_counter() - td0
                if enc_ran_since_sync > 0:
                    st_t_dec_enc += dt_step
                    st_dec_with_enc_s += 1
                    enc_ran_since_sync = 0
                else:
                    st_t_dec_pure += dt_step
                st_dec_s += 1
                st_tier_cnt[B_tier] += 1
                st_sum_act += n_active
                frac = n_active / (nd * B_dec)
                st_dec_bins[0 if frac < 0.25 else (1 if frac < 0.5 else (2 if frac < 0.9 else 3))] += 1
                # CQ0 just synced: all previously-dispatched big batches' h2d_ev are guaranteed done!
                reclaim_stage_bufs(force_sync=False)

                # Single pass: process returned tokens AND immediately update tok_np/pos_np for the next step!
                if tier_map is None and n_stream_cb == 0:
                    # Fast vectorized NumPy path for full-tier non-streaming decode (100x faster than 1100-slot Python loop!)
                    for d in range(nd):
                        p_d = pos_np[d]
                        act_m = p_d >= 0
                        if not act_m.any():
                            continue
                        t_d = tok_np[d]
                        pl_d = pr_len_np[d]
                        im_d = ids_mat[d]
                        nt_d = next_toks[d]
                        np_pos = p_d + 1
                        in_pr = act_m & (p_d < (pl_d - 1))
                        gen_m = act_m & (~in_pr)
                        if in_pr.any():
                            ip_idx = np.flatnonzero(in_pr)
                            t_d[ip_idx] = im_d[ip_idx, np_pos[ip_idx]]
                        if gen_m.any():
                            g_idx = np.flatnonzero(gen_m)
                            g_pos = np_pos[g_idx]
                            g_tok = nt_d[g_idx]
                            im_d[g_idx, g_pos] = g_tok
                            t_d[g_idx] = g_tok
                        p_d[act_m] = np_pos[act_m]
                        if gen_m.any():
                            done_m = gen_m & ((nt_d == eos_id) | (np_pos >= (max_len - 1)))
                            if done_m.any():
                                act_d = active[d]
                                row_base = d * B_dec
                                fp_d = free_pool[d]
                                for s in np.flatnonzero(done_m):
                                    si = int(s)
                                    st = act_d[si]
                                    fp_d.append(st.pool_slot)
                                    act_d[si] = None
                                    t_d[si] = 0
                                    end_len = int(p_d[si]) + 1
                                    p_d[si] = -1
                                    n_active -= 1
                                    act_cnt[d] -= 1
                                    row = row_base + si
                                    cross_slot_np[row] = dummy_slot
                                    cross_valid_np[row] = -1
                                    cross_dirty = True
                                    jb = st.job
                                    if jb.on_done is not None:
                                        done_q.put((jb.on_done, im_d[si, :end_len].tolist()))
                else:
                    for d in range(nd):
                        act_d = active[d]
                        nt_d = next_toks[d]
                        t_d = tok_np[d]
                        p_d = pos_np[d]
                        im_d = ids_mat[d]
                        row_base = d * B_dec
                        pairs = tier_map[d] if tier_map is not None else ((s, s) for s in range(B_dec) if act_d[s] is not None)
                        for s, ti in pairs:
                            st = act_d[s]
                            p = int(p_d[s])
                            np_pos = p + 1
                            st.pos = np_pos
                            if p < st.pr_len - 1:
                                t_d[s] = st.prompt[np_pos]
                                p_d[s] = np_pos
                                continue
                            nxt = int(nt_d[ti])
                            im_d[s, np_pos] = nxt
                            jb = st.job
                            if jb.on_token is not None:
                                jb.on_token(im_d[s, :np_pos + 1].tolist())
                            if nxt == eos_id or (np_pos + 1) >= max_len:
                                free_pool[d].append(st.pool_slot)
                                act_d[s] = None
                                t_d[s] = 0
                                p_d[s] = -1
                                n_active -= 1
                                if jb.on_token is not None:
                                    n_stream_cb -= 1
                                act_cnt[d] -= 1
                                row = row_base + s
                                cross_slot_np[row] = dummy_slot
                                cross_valid_np[row] = -1
                                cross_dirty = True
                                if jb.on_done is not None:
                                    done_q.put((jb.on_done, im_d[s, :np_pos + 1].tolist()))
                            else:
                                t_d[s] = nxt
                                p_d[s] = np_pos
        finally:
            while prefetched_q:
                _, fut, chip_jobs = prefetched_q.popleft()
                try:
                    fut.result(timeout=2.0)
                except Exception:
                    pass
                for d in range(nd):
                    for jb in chip_jobs[d]:
                        if jb.release is not None:
                            jb.release()
                            jb.release = None
            reclaim_stage_bufs(force_sync=True)
            pack_pool.shutdown(wait=False)
            done_q.put(None)
            done_thr.join(timeout=5.0)
