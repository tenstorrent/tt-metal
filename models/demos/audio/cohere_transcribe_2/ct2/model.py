# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Cohere Transcribe 2 Nano on one Blackhole chip (1x1 mesh): traced batched FastConformer encoder
and continuous-batching traced Transformer decoder.
"""
from collections import deque
import time

import torch
import ttnn

from ct2.config import ModelCfg
from ct2.frontend import FrontEnd
from ct2.weights import load_weights
from ct2.tt.consume import Consumer
from ct2.tt.ops import Chip, BF16, BFP8, L1
from ct2.tt.encoder import Subsampler, Block, EncoderContextCache, DEFAULT_TP
from ct2.tt.kernels_op import DW1DOp
from ct2.tt.decoder import Decoder


class Model:
    def __init__(
        self,
        model_dir,
        subs,
        split_at=None,
        log=print,
        enc_batch=10,
        dec_batch=550,
        weight_dtype=BFP8,
        ff_lofi=True,
        use_cq1=False,
    ):
        t0 = time.time()
        self.cfg = cfg = ModelCfg.load(model_dir)
        sd, self.weight_report = load_weights(model_dir, cfg, verbose=False)
        cons = Consumer(sd)
        self.chips = [Chip(s, i, weight_dtype=weight_dtype) for i, s in enumerate(subs)]
        self.chip = c0 = self.chips[0]
        self.enc_batch = enc_batch
        self.dec_batch = dec_batch
        self.Tp = DEFAULT_TP
        self.Hin = self.Tp * (2 ** cfg.enc.n_sub_convs)
        self.mel_bins = cfg.enc.mel_bins

        self.sub = Subsampler(c0, cons, cfg)
        self.dw1d_op = DW1DOp(c0.mesh)
        ff_cc = c0.cc_lofi_bf16 if ff_lofi else c0.cc
        self.blocks = [Block(c0, cons, cfg, i, self.dw1d_op, enc_cc=c0.cc, ff_cc=ff_cc, bfp8_ff=ff_lofi) for i in range(cfg.enc.layers)]
        self.out_norm_rm = c0.put(
            cons("encoder.out_norm.weight", (cfg.enc.d,)).reshape(1, cfg.enc.d), BF16, ttnn.ROW_MAJOR_LAYOUT
        )
        self.enc_ctx_cache = EncoderContextCache(c0, cfg)

        # Pool has dec_batch + extra slots for encoded buffer + 1 scratch slot for padding
        self.max_pool_chunks = dec_batch + max(48, 6 * enc_batch) + 1
        self.scratch_pool_slot = self.max_pool_chunks - 1
        self.dec = Decoder(c0, cons, cfg, batch_size=dec_batch, max_pool_chunks=self.max_pool_chunks)

        self.use_cq1 = bool(use_cq1)
        self.enc_buckets = (384, 416, self.Tp)  # 3-bucket LPT traces: Tp=384 (17%), Tp=416 (50%), Tp=448 (33%)
        self._kb_luts = {}
        self._kb_luts_np = {}
        self._kb_row_bytes_map = {}
        for tp_b in self.enc_buckets:
            kb_all = torch.full((tp_b + 1, 1, 32, tp_b), -1e4, dtype=torch.bfloat16)
            for l2_val in range(1, tp_b + 1):
                kb_all[l2_val, 0, :, :l2_val] = 0.0
            ht_kb_all = ttnn.from_torch(kb_all, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
            sh_kb_all = ht_kb_all.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
            kb_bytes_all = torch.from_dlpack(sh_kb_all).clone()
            rb = kb_bytes_all.numel() // (tp_b + 1)
            self._kb_row_bytes_map[tp_b] = rb
            lut_t = kb_bytes_all.reshape(tp_b + 1, rb)
            self._kb_luts[tp_b] = lut_t
            self._kb_luts_np[tp_b] = lut_t.numpy()
            del kb_all, ht_kb_all, sh_kb_all, kb_bytes_all
        self._kb_lut = self._kb_luts[self.Tp]
        self._kb_row_bytes = self._kb_row_bytes_map[self.Tp]

        # Pre-allocate persistent host staging and device input tensors for each encoder bucket
        def _mk_enc_zc(shape, tt_dtype, torch_dtype):
            ht = ttnn.from_torch(torch.zeros(shape, dtype=torch_dtype), dtype=tt_dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
            shard = ht.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
            tv = torch.from_dlpack(shard).view(torch_dtype).reshape(shape)
            return ht, shard, tv

        def _mk_kb_zc(tp_b):
            ht = ttnn.from_torch(
                torch.full((enc_batch, 1, 32, tp_b), -1e4, dtype=torch.bfloat16),
                dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
            )
            shard = ht.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
            tv = torch.from_dlpack(shard).reshape(enc_batch, self._kb_row_bytes_map[tp_b])
            return ht, shard, tv

        self._n_stage_bufs = 16
        self._enc_zc_shards = []
        self._stage_bufs_by_tp = {}
        self._stage_np_by_tp = {}
        self._stage_idx_by_tp = {}
        self._enc_in_sets_by_tp = {}
        self._enc_trace_ids_by_tp = {}
        self._enc_buf_idx_by_tp = {}
        self._enc_buf_ready_ev_by_tp = {}
        n_dev_sets = 2 if self.use_cq1 else 1
        self._h_L0 = torch.zeros((16,), dtype=torch.int32)
        self.enc_in_L0 = ttnn.from_torch(
            self._h_L0, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=c0.mesh
        )
        for tp_b in self.enc_buckets:
            hin_b = tp_b * (2 ** cfg.enc.n_sub_convs)
            sbufs = []
            snp = []
            for _ in range(self._n_stage_bufs):
                ht_mel, s0, tv_mel = _mk_enc_zc((enc_batch, hin_b, self.mel_bins), BF16, torch.bfloat16)
                ht_L1, s1, tv_L1 = _mk_enc_zc((32,), ttnn.int32, torch.int32)
                ht_L2, s2, tv_L2 = _mk_enc_zc((32,), ttnn.int32, torch.int32)
                ht_kb, skb, tv_kb = _mk_kb_zc(tp_b)
                ht_ps, s3, tv_ps = _mk_enc_zc((enc_batch,), ttnn.int32, torch.int32)
                self._enc_zc_shards.extend([s0, s1, s2, skb, s3])
                sbufs.append((tv_mel, tv_L1, tv_L2, tv_kb, tv_ps, ht_mel, ht_L1, ht_L2, ht_kb, ht_ps))
                snp.append((tv_mel.view(torch.uint16).numpy(), tv_L1.numpy(), tv_L2.numpy(), tv_kb.numpy(), tv_ps.numpy()))
            self._stage_bufs_by_tp[tp_b] = sbufs
            self._stage_np_by_tp[tp_b] = snp
            self._stage_idx_by_tp[tp_b] = 0
            in_sets = []
            h_mel0, h_L10, h_L20, _h_kb0, h_ps0 = sbufs[0][:5]
            for _ in range(n_dev_sets):
                d_mel = ttnn.from_torch(h_mel0, dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=c0.mesh)
                d_L1 = ttnn.from_torch(h_L10, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=c0.mesh)
                d_L2 = ttnn.from_torch(h_L20, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=c0.mesh)
                d_kb = ttnn.from_torch(
                    torch.full((enc_batch, 1, 32, tp_b), -1e4, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=c0.mesh,
                )
                d_ps = ttnn.from_torch(h_ps0, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=c0.mesh)
                in_sets.append((d_mel, d_L1, d_L2, d_kb, d_ps))
            self._enc_in_sets_by_tp[tp_b] = in_sets
            self._enc_trace_ids_by_tp[tp_b] = []
            self._enc_buf_idx_by_tp[tp_b] = 0
            self._enc_buf_ready_ev_by_tp[tp_b] = [None] * n_dev_sets
            self.enc_ctx_cache.get_pcfgs(enc_batch, tp_b)
            self.enc_ctx_cache._get_rope(tp_b)

        self._stage_bufs = self._stage_bufs_by_tp[self.Tp]
        self._enc_in_sets = self._enc_in_sets_by_tp[self.Tp]
        self._h_mel, self._h_L1_pair, self._h_L2_pair, self._h_key_bias, self._h_pool_slots = self._stage_bufs[0][:5]
        self.enc_in_mel, self.enc_in_L1_pair, self.enc_in_L2_pair, self.enc_in_key_bias, self.enc_in_pool_slots = self._enc_in_sets[0]
        self._enc_trace_ids = []
        self._enc_trace_id = None
        self._enc_compiled = False

        self.n_weights = cons.check_all_taken()
        self.fe = FrontEnd(model_dir)
        self.load_s = time.time() - t0
        log(f"model {cfg.name}: {self.n_weights} weight tensors on 1 chip in {self.load_s:.1f}s "
            f"(enc_batch={enc_batch}, dec_batch={dec_batch}, weight_dtype={weight_dtype}, ff_lofi={ff_lofi}, buckets={self.enc_buckets})")

    def _encode_and_fill_body(self, buf_idx=0, tp_b=None):
        """Pure device-only encoder + cross-KV fill operating on persistent enc_in_* tensors."""
        Tp = self.Tp if tp_b is None else tp_b
        B = self.enc_batch
        d_mel, d_L1, d_L2, d_kb, d_ps = self._enc_in_sets_by_tp[Tp][buf_idx]
        pcfgs = self.enc_ctx_cache.get_pcfgs(B, Tp)
        x = self.sub.forward_device(
            d_mel, self.enc_in_L0, d_L1, d_L2,
            B, Tp, pcfgs=pcfgs,
        )
        attn_mask = ttnn.to_memory_config(d_kb, L1)
        ctx = self.enc_ctx_cache.make_ctx(B, Tp, None, attn_mask, d_L2)
        nx = self.chip.rmsnorm(x, self.blocks[0].norm_ff1_tile, self.cfg.enc.eps, memory_config=L1)
        n_blks = len(self.blocks)
        for bi, blk in enumerate(self.blocks):
            next_w = self.blocks[bi + 1].norms_rm["norm_feed_forward1"] if bi + 1 < n_blks else self.out_norm_rm
            x, nx = blk.forward_fused(x, nx, next_w, bi + 1 < n_blks, ctx)
        ttnn.deallocate(x)
        ttnn.deallocate(attn_mask)
        out_2d = nx

        self.dec.fill_cross_kv(
            out_2d, d_ps, B, Tp,
            pcfg_bridge=pcfgs["pcfg_bridge"],
            pcfg_cross_kv=pcfgs["pcfg_cross_kv"],
        )

    def compile_enc(self):
        """Run one untraced encoder + cross-KV fill per bucket to populate the program cache."""
        if not self._enc_compiled:
            for tp_b in self.enc_buckets:
                self._encode_and_fill_body(0, tp_b)
            ttnn.synchronize_device(self.chip.mesh)
            self._enc_compiled = True

    def ensure_enc_trace(self):
        """Compile encoder + cross-KV fill once and capture into TT-NN trace(s) for all buckets."""
        if self._enc_trace_id is not None:
            return
        mesh = self.chip.mesh
        self.compile_enc()
        for tp_b in self.enc_buckets:
            tids = []
            for buf_idx in range(len(self._enc_in_sets_by_tp[tp_b])):
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                self._encode_and_fill_body(buf_idx, tp_b)
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                tids.append(tid)
            self._enc_trace_ids_by_tp[tp_b] = tids
        ttnn.synchronize_device(mesh)
        self._enc_trace_ids = self._enc_trace_ids_by_tp[self.Tp]
        self._enc_trace_id = self._enc_trace_ids[0]

    def warmup(self):
        """Compile & capture all encoder+cross-KV bucket traces and decoder trace."""
        t0 = time.time()
        self._h_L0.zero_()
        for tp_b in self.enc_buckets:
            h_mel, h_L1, h_L2, h_kb, h_ps = self._stage_bufs_by_tp[tp_b][0][:5]
            h_mel.zero_()
            h_L1.zero_()
            h_L2.zero_()
            kb_lut = self._kb_luts[tp_b]
            for b in range(self.enc_batch):
                h_L1[b] = 40
                h_L1[16 + b] = 80
                h_L2[b] = 20
                h_L2[16 + b] = 40
                h_kb[b].copy_(kb_lut[20])
                h_ps[b] = self.scratch_pool_slot
        self._upload_enc_inputs()

        self.compile_enc()
        self.dec.compile()
        self.ensure_enc_trace()
        self.dec.ensure_trace()
        for tp_b in self.enc_buckets:
            for tid in self._enc_trace_ids_by_tp[tp_b]:
                ttnn.execute_trace(self.chip.mesh, tid, cq_id=0, blocking=False)
        ttnn.execute_trace(self.chip.mesh, self.dec._trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.chip.mesh)
        return time.time() - t0

    def release(self):
        try:
            ttnn.synchronize_device(self.chip.mesh)
        except Exception:
            pass
        for tp_b, tids in getattr(self, "_enc_trace_ids_by_tp", {}).items():
            for tid in tids:
                ttnn.release_trace(self.chip.mesh, tid)
            tids.clear()
            self._enc_buf_ready_ev_by_tp[tp_b] = [None] * len(self._enc_in_sets_by_tp[tp_b])
        self._enc_trace_ids = []
        self._enc_trace_id = None
        self.dec.release_trace()
        self._h_mel = self._h_L1_pair = self._h_L2_pair = self._h_key_bias = self._h_pool_slots = None
        if hasattr(self, "_stage_np_by_tp"):
            for sn in self._stage_np_by_tp.values():
                sn.clear()
            self._stage_np_by_tp.clear()
        if hasattr(self, "_stage_bufs_by_tp"):
            for sb in self._stage_bufs_by_tp.values():
                sb.clear()
            self._stage_bufs_by_tp.clear()
        if hasattr(self, "_enc_zc_shards"):
            self._enc_zc_shards.clear()

    # ---------------------------------------------------------------- encoder + cross-KV
    def _upload_enc_inputs(self):
        for tp_b in self.enc_buckets:
            ht_mel, ht_L1, ht_L2, ht_kb, ht_ps = self._stage_bufs_by_tp[tp_b][0][5:]
            for d_mel, d_L1, d_L2, d_kb, d_ps in self._enc_in_sets_by_tp[tp_b]:
                ttnn.copy_host_to_device_tensor(ht_mel, d_mel)
                ttnn.copy_host_to_device_tensor(ht_L1, d_L1)
                ttnn.copy_host_to_device_tensor(ht_L2, d_L2)
                ttnn.copy_host_to_device_tensor(ht_kb, d_kb)
                ttnn.copy_host_to_device_tensor(ht_ps, d_ps)

    def pad_mel_bf16(self, mel):
        """Convert & pad a single chunk mel [L, 128] into [Hin, 128] bf16 (safe to run on CPU workers)."""
        out = torch.zeros((self.Hin, self.mel_bins), dtype=torch.bfloat16)
        L_copy = min(int(mel.shape[0]), self.Hin)
        out[:L_copy].copy_(mel[:L_copy])
        return out

    def select_bucket(self, Ls):
        """Pick smallest encoder bucket Tp that fits all lengths in Ls."""
        max_l2 = 0
        for L in Ls:
            l2 = Subsampler.out_len(int(L), 3)
            if l2 > max_l2:
                max_l2 = l2
        for tp_b in self.enc_buckets:
            if max_l2 <= tp_b:
                return tp_b
        return self.Tp

    def stage_enc_batch(self, mels, Ls, pool_slots, Tp=None):
        """Pure CPU staging into the next ping-pong zero-copy host buffer for bucket `Tp`.
        Uses pre-packed BFP4_B key_bias LUT. Returns ((Tp, host_tensors), T_valids).
        """
        n_real = len(mels)
        B = self.enc_batch
        tp_b = self.select_bucket(Ls) if Tp is None else Tp
        Hin = tp_b * (2 ** self.cfg.enc.n_sub_convs)
        assert 1 <= n_real <= B
        assert len(Ls) == n_real and len(pool_slots) == n_real

        sbufs = self._stage_bufs_by_tp[tp_b]
        sidx = self._stage_idx_by_tp[tp_b]
        self._stage_idx_by_tp[tp_b] = (sidx + 1) % self._n_stage_bufs
        h_mel, h_L1_pair, h_L2_pair, h_key_bias, h_pool_slots, ht_mel, ht_L1, ht_L2, ht_kb, ht_ps = sbufs[sidx]
        h_mel_np, h_L1_np, h_L2_np, h_kb_np, h_ps_np = self._stage_np_by_tp[tp_b][sidx]

        kb_lut_np = self._kb_luts_np[tp_b]
        T_valids = []
        import numpy as _np
        _copyto = _np.copyto

        for b in range(B):
            if b < n_real:
                m = mels[b]
                L = int(Ls[b])
                if isinstance(m, _np.ndarray):
                    L_need = L + 2 if L + 2 < Hin else Hin
                    _copyto(h_mel_np[b, :L_need], m[:L_need])
                else:
                    L_copy = min(int(m.shape[0]), Hin)
                    L_need = min(L + 2, Hin) if (m.dtype == torch.bfloat16 and m.shape[1] == self.mel_bins and m.shape[0] >= Hin) else L_copy
                    if m.dtype == torch.bfloat16 and m.is_contiguous():
                        _copyto(h_mel_np[b, :L_need], m[:L_need].view(torch.uint16).numpy())
                    else:
                        h_mel[b, :L_need].copy_(m[:L_need])
                    if L_need < Hin and not (m.dtype == torch.bfloat16 and m.shape[0] >= Hin):
                        h_mel_np[b, L_need : min(L_need + 2, Hin)] = 0
                slot = int(pool_slots[b])
            else:
                h_mel_np[b, :16] = 0
                L = 16
                slot = self.scratch_pool_slot

            l0 = (L + 1) >> 1
            l1 = (l0 + 1) >> 1
            l2 = (l1 + 1) >> 1
            if l2 > tp_b:
                l2 = tp_b
            h_L1_np[b] = l1
            h_L1_np[16 + b] = l0
            h_L2_np[b] = l2
            h_L2_np[16 + b] = l1
            _copyto(h_kb_np[b], kb_lut_np[l2])
            h_ps_np[b] = slot
            if b < n_real:
                T_valids.append(l2)

        return (tp_b, (ht_mel, ht_L1, ht_L2, ht_kb, ht_ps)), T_valids

    def upload_staged_enc_async(self, staged_pkg):
        """Enqueue encoder H2D copies on CQ1 into the next ping-pong device buffer set for bucket `tp_b`.
        Returns (tp_b, buf_idx, ev_uploaded).
        """
        tp_b, host_tensors = staged_pkg
        mesh = self.chip.mesh
        buf = self._enc_buf_idx_by_tp[tp_b]
        self._enc_buf_idx_by_tp[tp_b] = buf ^ 1
        ev_ready = self._enc_buf_ready_ev_by_tp[tp_b][buf]
        if ev_ready is not None:
            ttnn.wait_for_event(1, ev_ready)
            self._enc_buf_ready_ev_by_tp[tp_b][buf] = None
        ht_mel, ht_L1, ht_L2, ht_kb, ht_ps = host_tensors
        d_mel, d_L1, d_L2, d_kb, d_ps = self._enc_in_sets_by_tp[tp_b][buf]
        ttnn.copy_host_to_device_tensor(ht_mel, d_mel, cq_id=1)
        ttnn.copy_host_to_device_tensor(ht_L1, d_L1, cq_id=1)
        ttnn.copy_host_to_device_tensor(ht_L2, d_L2, cq_id=1)
        ttnn.copy_host_to_device_tensor(ht_kb, d_kb, cq_id=1)
        ttnn.copy_host_to_device_tensor(ht_ps, d_ps, cq_id=1)
        ev_up = ttnn.record_event(mesh, 1)
        return tp_b, buf, ev_up

    def exec_uploaded_enc(self, tp_b, buf, ev_up):
        """Execute encoder trace for `(tp_b, buf)` on CQ0 after waiting for CQ1 upload event."""
        self.ensure_enc_trace()
        mesh = self.chip.mesh
        ttnn.wait_for_event(0, ev_up)
        ttnn.execute_trace(mesh, self._enc_trace_ids_by_tp[tp_b][buf], cq_id=0, blocking=False)
        self._enc_buf_ready_ev_by_tp[tp_b][buf] = ttnn.record_event(mesh, 0)

    def launch_staged_enc(self, staged_pkg, use_trace=True):
        """Upload pre-staged host tensors over PCIe and queue the traced encoder run."""
        if use_trace:
            self.ensure_enc_trace()
            if self.use_cq1:
                tp_b, buf, ev_up = self.upload_staged_enc_async(staged_pkg)
                self.exec_uploaded_enc(tp_b, buf, ev_up)
                return
        tp_b, host_tensors = staged_pkg
        ht_mel, ht_L1, ht_L2, ht_kb, ht_ps = host_tensors
        d_mel, d_L1, d_L2, d_kb, d_ps = self._enc_in_sets_by_tp[tp_b][0]
        ttnn.copy_host_to_device_tensor(ht_mel, d_mel)
        ttnn.copy_host_to_device_tensor(ht_L1, d_L1)
        ttnn.copy_host_to_device_tensor(ht_L2, d_L2)
        ttnn.copy_host_to_device_tensor(ht_kb, d_kb)
        ttnn.copy_host_to_device_tensor(ht_ps, d_ps)
        if use_trace:
            ttnn.execute_trace(self.chip.mesh, self._enc_trace_ids_by_tp[tp_b][0], cq_id=0, blocking=False)
        else:
            self._encode_and_fill_body(0, tp_b)

    def encode_batch_to_pool(self, mels, Ls, pool_slots, use_trace=True, Tp=None):
        """Encode up to enc_batch chunks (padded to enc_batch) and fill their cross-attention K/V
        into `pool_slots` via the traced encoder. Returns T_valids for the real chunks.
        """
        staged_pkg, T_valids = self.stage_enc_batch(mels, Ls, pool_slots, Tp=Tp)
        self.launch_staged_enc(staged_pkg, use_trace=use_trace)
        return T_valids

    # ---------------------------------------------------------------- continuous batching helper
    def transcribe_chunks(self, mels, Ls, prompt, on_chunk_done=None):
        """Encode and decode a list of chunks using traced encoder + continuous-batching traced decoder.
        Returns list of token-id lists (including prompt), one per chunk in input order.
        """
        n_chunks = len(mels)
        if n_chunks == 0:
            return []

        B = self.dec_batch
        n_blk = self.dec.n_cross_blocks
        eos_id = self.cfg.eos_id
        max_len = self.cfg.max_length
        prompt_len = len(prompt)

        free_pool = deque(range(self.scratch_pool_slot))
        pending_enc = deque(range(n_chunks))
        ready_for_dec = deque()  # (chunk_idx, pool_slot, T_valid)

        # Active decoder slot state
        slot_chunk = [None] * B
        slot_pool = [self.scratch_pool_slot] * B
        slot_ids = [[] for _ in range(B)]
        tokens_h = torch.full((B,), int(prompt[0]), dtype=torch.int32)
        self_pos_h = torch.zeros((B,), dtype=torch.int32)
        enc_pos_h = torch.zeros((B,), dtype=torch.int32)
        cross_pt_h = torch.zeros((B, n_blk), dtype=torch.int32)
        scratch_row = torch.arange(
            self.scratch_pool_slot * n_blk, (self.scratch_pool_slot + 1) * n_blk, dtype=torch.int32
        )
        for s in range(B):
            cross_pt_h[s] = scratch_row

        results = [None] * n_chunks
        n_done = 0
        n_active = 0

        def bind_ready_slots():
            nonlocal n_active
            for s in range(B):
                if slot_chunk[s] is None and ready_for_dec:
                    cidx, pslot, tv = ready_for_dec.popleft()
                    slot_chunk[s] = cidx
                    slot_pool[s] = pslot
                    slot_ids[s] = list(prompt)
                    tokens_h[s] = int(prompt[0])
                    self_pos_h[s] = 0
                    enc_pos_h[s] = max(0, int(tv) - 1)
                    base = pslot * n_blk
                    for k in range(n_blk):
                        cross_pt_h[s, k] = base + k
                    n_active += 1

        while n_done < n_chunks:
            while pending_enc and len(free_pool) >= self.enc_batch and (
                n_active < B or len(ready_for_dec) < self.enc_batch
            ):
                k = min(self.enc_batch, len(pending_enc))
                idxs = [pending_enc.popleft() for _ in range(k)]
                pslots = [free_pool.popleft() for _ in range(k)]
                tvs = self.encode_batch_to_pool([mels[i] for i in idxs], [Ls[i] for i in idxs], pslots)
                for i, ps, tv in zip(idxs, pslots, tvs):
                    ready_for_dec.append((i, ps, tv))
                bind_ready_slots()
                if n_active == B and len(ready_for_dec) >= self.enc_batch:
                    break

            bind_ready_slots()
            if n_active == 0:
                break

            next_toks = self.dec.step_batch(tokens_h, self_pos_h, enc_pos_h, cross_pt_h, use_trace=True)

            for s in range(B):
                cidx = slot_chunk[s]
                if cidx is None:
                    continue
                p = int(self_pos_h[s])
                if p < prompt_len - 1:
                    self_pos_h[s] = p + 1
                    tokens_h[s] = int(prompt[p + 1])
                else:
                    nxt = int(next_toks[s])
                    slot_ids[s].append(nxt)
                    if nxt == eos_id or len(slot_ids[s]) >= max_len:
                        results[cidx] = slot_ids[s]
                        if on_chunk_done is not None:
                            on_chunk_done(cidx, results[cidx])
                        free_pool.append(slot_pool[s])
                        slot_chunk[s] = None
                        slot_pool[s] = self.scratch_pool_slot
                        cross_pt_h[s] = scratch_row
                        self_pos_h[s] = 0
                        enc_pos_h[s] = 0
                        tokens_h[s] = int(prompt[0])
                        n_active -= 1
                        n_done += 1
                    else:
                        self_pos_h[s] = p + 1
                        tokens_h[s] = nxt

            bind_ready_slots()

        return results

    # ---------------------------------------------------------------- end to end (single request)
    def transcribe(self, audio, language, mode="verbatim", on_text=None):
        """audio: float32 numpy/torch [n] at 16 kHz. Returns (text, info)."""
        wav = torch.as_tensor(audio, dtype=torch.float32)
        prompt = self.fe.prompt_ids(language, mode)
        chunks = self.fe.split_chunks(wav)
        mels, Ls = [], []
        for ch in chunks:
            mel, L = self.fe.features(ch)
            mels.append(mel)
            Ls.append(L)

        t0 = time.time()
        all_ids = self.transcribe_chunks(mels, Ls, prompt)
        dt = time.time() - t0

        texts = [self.fe.decode(ids) for ids in all_ids]
        final_text = self.fe.join(texts, language)
        if on_text is not None:
            on_text(final_text)
        info = {
            "chunks": [
                {"samples": int(ch.shape[0]), "mel_frames": int(m.shape[0]),
                 "ids": ids, "new_tokens": len(ids) - len(prompt)}
                for ch, m, ids in zip(chunks, mels, all_ids)
            ],
            "device_s": round(dt, 3),
        }
        return final_text, info
