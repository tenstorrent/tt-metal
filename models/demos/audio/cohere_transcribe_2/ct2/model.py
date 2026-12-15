# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Data-parallel multi-chip Cohere Transcribe 2.0 model on Blackhole (1x2 mesh -> 2 full replicas).

Each chip holds a complete bfloat8_b/bfloat16 replica (Subsampler + Conformer Encoder + Bridge + Decoder +
LM head) and the decoder caches of its B_dec slots.
Both chips run completely concurrently via static trace replay for encoder, prompt prefill, and decode.
"""
import time

import torch
import ttnn

from ct2.config import ModelCfg
from ct2.frontend import FrontEnd
from ct2.weights import load_weights
from ct2.tt.consume import Consumer
from ct2.tt.ops import Chip
from ct2.tt.encoder import ENC_BATCH, FastEncoder
from ct2.tt.decoder import FastDecoder


class ChipReplica:
    """One complete model replica on one 1x1 Blackhole submesh."""

    def __init__(self, chip, sd, cfg, B_dec=96, B_enc=ENC_BATCH):
        self.chip = chip
        self.B_dec = B_dec
        self.B_enc = B_enc
        cons = Consumer(sd)
        self.enc = FastEncoder(chip, cons, cfg, B_enc=B_enc)
        self.dec = FastDecoder(chip, cons, cfg, B_dec=B_dec, B_enc=B_enc)
        self.n_weights = cons.check_all_taken()
        self._enc_pf_tids_by_tp = {}
        self._enc_pf_tid = None

    def warmup_compile(self):
        # Phase 1: compile all programs & allocate ALL persistent buffers BEFORE any trace capture
        for idx, tp in enumerate(self.enc.tp_buckets):
            cross_kv = self.enc._forward_body(
                self.dec.pf_slots_devs[0], self.dec.cross_k, self.dec.cross_v, buf_idx=0, tp=tp
            )
            if idx == 0:
                self.dec.warmup_compile(cross_kv, self.enc.attn_mask_small_by_tp[tp], cross_already_scattered=True)
            else:
                self.dec._prefill_forward_body(cross_kv, self.enc.attn_mask_small_by_tp[tp], cross_already_scattered=True, buf_idx=0)
                ttnn.synchronize_device(self.chip.mesh)

    def capture_traces(self):
        # Phase 2: capture double-buffered (buf_idx=0, 1) static enc+prefill traces per bucket tp + decode traces.
        dev = self.chip.mesh
        tids_by_tp = {}
        n_bufs = getattr(self.enc, "_n_in_bufs", 1)
        for tp in self.enc.tp_buckets:
            buf_tids = []
            for bi in range(n_bufs):
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                try:
                    cross_kv = self.enc._forward_body(
                        self.dec.pf_slots_devs[bi], self.dec.cross_k, self.dec.cross_v, buf_idx=bi, tp=tp
                    )
                    self.dec._prefill_forward_body(cross_kv, self.enc.attn_mask_small_by_tp[tp], cross_already_scattered=True, buf_idx=bi)
                finally:
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
                buf_tids.append(tid)
            tids_by_tp[tp] = buf_tids
        ttnn.synchronize_device(dev)
        self._enc_pf_tids_by_tp = tids_by_tp
        self._enc_pf_tid = tids_by_tp[self.enc.tp_buckets[-1]][0]
        self.dec.capture_decode_trace()

    def warmup_and_capture(self):
        self.warmup_compile()
        self.capture_traces()

    def submit_enc_prefill(self, mels, Ls, prompts, slots, buf_idx=0, use_pcie=True):
        """Overlapped direct-PCIe H2D upload into buf_idx + static enc+prefill+scatter trace on CQ0."""
        dev = self.chip.mesh
        tp = self.enc.select_tp(Ls)
        T_valids = self.enc.upload_inputs(mels, Ls, buf_idx=buf_idx, cq_id=0, tp=tp, use_pcie=use_pcie)
        self.dec.upload_prefill_inputs(prompts, slots, T_valids, buf_idx=buf_idx, cq_id=0, use_pcie=use_pcie)
        ttnn.execute_trace(dev, self._enc_pf_tids_by_tp[tp][buf_idx], cq_id=0, blocking=False)

    def release_traces(self):
        for buf_tids in getattr(self, "_enc_pf_tids_by_tp", {}).values():
            for tid in (buf_tids if isinstance(buf_tids, (list, tuple)) else (buf_tids,)):
                try:
                    ttnn.release_trace(self.chip.mesh, tid)
                except Exception:
                    pass
        self._enc_pf_tids_by_tp = {}
        self._enc_pf_tid = None
        self.dec.release_traces()
        self.enc.release_traces()


class Model:
    """DP=N (N=2 on a 1x2 mesh) Cohere Transcribe 2.0 model manager."""

    def __init__(self, model_dir, subs, B_dec_per_chip=96, B_enc=ENC_BATCH, log=print):
        t0 = time.time()
        self.cfg = cfg = ModelCfg.load(model_dir)
        sd, self.weight_report = load_weights(model_dir, cfg, verbose=False)
        self.chips = [Chip(s, i) for i, s in enumerate(subs)]
        self.replicas = [
            ChipReplica(c, sd, cfg, B_dec=B_dec_per_chip, B_enc=B_enc)
            for c in self.chips
        ]
        self.fe = FrontEnd(model_dir)
        self.dec = self.replicas[0].dec  # exposes Lmax for generator_vllm checks
        self.n_weights = self.replicas[0].n_weights
        self.load_s = time.time() - t0
        log(
            f"model {cfg.name}: DP={len(self.replicas)} full replicas ({self.n_weights} weights/chip, "
            f"B_dec={B_dec_per_chip}/chip, B_enc={B_enc} traced) loaded in {self.load_s:.1f}s"
        )

    def warmup_and_capture(self, log=print):
        t0 = time.time()
        for r in self.replicas:
            r.warmup_compile()
        for r in self.replicas:
            r.capture_traces()
        log(f"model {self.cfg.name}: enc+prefill+decode traces captured on {len(self.replicas)} chip(s) in {time.time() - t0:.1f}s")

    def prefill_chips_parallel(self, per_chip_items):
        """Run traced encoder + traced decoder prompt prefill across all chips concurrently.

        per_chip_items: list of length len(replicas); each element is a list of
            (orig_idx, phys_slot, mel_tensor, L_mel, prompt_ids).
        Returns dict[orig_idx -> first_token_id].
        """
        B_enc = self.replicas[0].B_enc
        chip_rounds = []
        max_rounds = 0
        for items in per_chip_items:
            # Sort descending by mel length so shorter chunks pack cleanly into Tp=384 / Tp=416 buckets!
            sorted_items = sorted(items, key=lambda it: int(it[3]), reverse=True) if len(items) > B_enc else items
            rounds = [sorted_items[i : i + B_enc] for i in range(0, len(sorted_items), B_enc)]
            chip_rounds.append(rounds)
            if len(rounds) > max_rounds:
                max_rounds = len(rounds)

        results = {}
        # Submit multi-round prefill batches in chunks of up to ring_cap rounds with ZERO mid-loop PCIe D2H stalls:
        # intermediate rounds save _pf_topk_idx via 0.005ms on-device copy into _pf_topk_ring; final round stays in _pf_topk_idx.
        # Submit higher-index chip (chip 1, slower H2D) BEFORE chip 0 so chip 0's fast upload hides behind chip 1's trace!
        ring_cap = len(self.replicas[0].dec._pf_topk_ring)
        n_chips = len(chip_rounds)
        n_bufs = getattr(self.replicas[0].enc, "_n_in_bufs", 1)
        cid_order = list(reversed(range(n_chips)))
        for base_r in range(0, max_rounds, ring_cap + 1):
            end_r = min(max_rounds, base_r + ring_cap + 1)
            pending_reads = []
            buf_events = [[None] * n_bufs for _ in range(n_chips)]
            for r_idx in range(base_r, end_r):
                local_r = r_idx - base_r
                buf_idx = local_r % n_bufs
                for cid in cid_order:
                    rounds = chip_rounds[cid]
                    if r_idx >= len(rounds):
                        continue
                    batch = rounds[r_idx]
                    rep = self.replicas[cid]
                    ev = buf_events[cid][buf_idx]
                    if ev is not None:
                        ttnn.event_synchronize(ev)
                        buf_events[cid][buf_idx] = None
                    mels = [it[2] for it in batch]
                    Ls = [it[3] for it in batch]
                    slots = [it[1] for it in batch]
                    prompts = [it[4] for it in batch]
                    plens = [len(p) for p in prompts]
                    rep.submit_enc_prefill(mels, Ls, prompts, slots, buf_idx=buf_idx, use_pcie=(n_bufs >= 2))
                    chip_end = min(len(rounds), end_r)
                    is_last_for_chip = (r_idx == chip_end - 1)
                    if is_last_for_chip:
                        dev_t = rep.dec._pf_topk_idx
                    else:
                        dev_t = rep.dec.save_prefill_to_ring(local_r)
                    if n_bufs >= 2 and (r_idx + n_bufs < chip_end):
                        buf_events[cid][buf_idx] = ttnn.record_event(rep.chip.mesh, 0)
                    pending_reads.append((cid, batch, plens, dev_t))

            # Single sync per active chip + direct PCIe u32 readback (zero CQ0 D2H / torch allocs!)
            synced_chips = set()
            read_direct = ttnn._ttnn.operations.experimental.ct2_read_u32_direct
            for cid, batch, plens, dev_t in pending_reads:
                if cid not in synced_chips:
                    ttnn.synchronize_device(self.replicas[cid].chip.mesh)
                    synced_chips.add(cid)
                toks = read_direct(dev_t)
                for it, tok in zip(batch, toks):
                    results[it[0]] = int(tok)
        return results

    def decode_submit_chips(self, chip_tokens=None, chip_pos=None, active_chips=None, reload_inputs=True):
        """Non-blocking submit of traced B_dec decode steps to all active chips."""
        cids = list(range(len(self.replicas))) if active_chips is None else list(active_chips)
        for cid in cids:
            if reload_inputs:
                self.replicas[cid].dec.decode_submit(chip_tokens[cid], chip_pos[cid], reload_inputs=True)
            else:
                self.replicas[cid].dec.decode_submit(reload_inputs=False)

    def decode_chips_parallel(self, chip_tokens, chip_pos, active_chips=None):
        """Submit traced B_dec decode steps to all active chips concurrently, then read back."""
        cids = list(range(len(self.replicas))) if active_chips is None else list(active_chips)
        self.decode_submit_chips(chip_tokens, chip_pos, active_chips=cids, reload_inputs=True)
        out = {}
        for cid in cids:
            out[cid] = self.replicas[cid].dec.decode_read()
        return out

    def release_traces(self):
        for r in self.replicas:
            r.release_traces()

    def transcribe(self, audio, language, mode="verbatim"):
        wav = torch.as_tensor(audio, dtype=torch.float32)
        prompt = self.fe.prompt_ids(language, mode)
        chunks = self.fe.split_chunks(wav)
        mels_and_lens = [self.fe.features(ch) for ch in chunks]
        n_chunks = len(chunks)
        n_chips = len(self.replicas)
        B_chip = self.replicas[0].B_dec
        cap = n_chips * B_chip

        all_ids = [None] * n_chunks
        for base in range(0, n_chunks, cap):
            sub_chunks = list(range(base, min(base + cap, n_chunks)))
            per_chip = [[] for _ in range(n_chips)]
            slot_map = {}
            for local_i, ci in enumerate(sub_chunks):
                cid = local_i % n_chips
                slot = local_i // n_chips
                mel, L = mels_and_lens[ci]
                per_chip[cid].append((ci, slot, mel, L, prompt))
                slot_map[ci] = (cid, slot)

            first_toks = self.prefill_chips_parallel(per_chip)
            active = {}
            for ci in sub_chunks:
                ids = list(prompt) + [first_toks[ci]]
                if first_toks[ci] == self.cfg.eos_id or len(ids) >= self.cfg.max_length:
                    all_ids[ci] = ids
                else:
                    active[ci] = ids

            while active:
                c_toks = [torch.zeros(B_chip, dtype=torch.int32) for _ in range(n_chips)]
                c_pos = [torch.full((B_chip,), -1, dtype=torch.int32) for _ in range(n_chips)]
                used_chips = set()
                for ci, ids in active.items():
                    cid, slot = slot_map[ci]
                    c_toks[cid][slot] = ids[-1]
                    c_pos[cid][slot] = len(ids) - 1
                    used_chips.add(cid)
                res = self.decode_chips_parallel(c_toks, c_pos, active_chips=sorted(used_chips))
                done = []
                for ci, ids in active.items():
                    cid, slot = slot_map[ci]
                    nxt = int(res[cid][slot])
                    ids.append(nxt)
                    if nxt == self.cfg.eos_id or len(ids) >= self.cfg.max_length:
                        all_ids[ci] = ids
                        done.append(ci)
                for ci in done:
                    del active[ci]

            for ci in sub_chunks:
                cid, slot = slot_map[ci]
                self.replicas[cid].dec.clear_slot(slot)

        texts = [self.fe.decode(ids) for ids in all_ids]
        return self.fe.join(texts, language), {"chunks": len(chunks)}
