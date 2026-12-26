# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The model as the vLLM adapter sees it (tt/MODEL_API.md): fused prefill (tt/prefill.py), the persistent decode program
(tt/decode.py) at 1 and 16 rows, the device sampler (tt/sampler.py), all traced.

A sampled decode step is one trace: decode program, then sampler. The sampler leaves the token ids in L1 where the next
decode launch reads them; positions advance on the device. Every output is copied to the host by a read queued right after
its step, so later steps may be submitted before it is looked at."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from loguru import logger

import ttnn

from . import decode as D
from . import kv as KV
from . import layout as L
from .device import FABRIC
from .prefill import Prefill
from .sampler import Sampler
from .sampling_ref import RowParams

SAMPLER_HUB = (5, 9)
DTYPE = "bfp8"


def cache_dir() -> str:
    return os.environ.get("MUSE_TT_CACHE", os.path.expanduser("~/.cache/muse_glimmer_1_5_30b_tt"))


def load_weights(mesh, ck, layers=L.LAYERS) -> dict:
    """the DRAM tensors decode and prefill share"""
    c = cache_dir()
    w = [{t: L.upload(mesh, lambda: L.layer_tensors(ck, l)[t], DTYPE, f"{c}/l{l:02d}.{t}") for t in "AM"} for l in range(layers)]
    norms = ("post_attention_layernorm", "post_feedforward_layernorm")
    return dict(weights=w, post_w=torch.stack([ck.layer(l, n) for l in range(layers) for n in norms]),
                head=L.upload(mesh, lambda: L.head_tensor(ck), DTYPE, f"{c}/head"), embed=D.embed_tensors(mesh, ck))  # fmt: skip


def make_sampler(mesh, rows: int, share=None) -> Sampler:
    st = D.place()["streams"]
    return Sampler(mesh, logits_cores=[st[s] for s in range(L.STREAMS)], tiles=[L.head_cols(s) for s in range(L.STREAMS)],
                   first_id=[32 * L.head_first_col(s) for s in range(L.STREAMS)], vocab_chip=L.VOCAB_CHIP, vocab=L.VOCAB,
                   owners=D.PREP[:rows], hub=SAMPLER_HUB, face_rows=rows, share=share)  # fmt: skip


@dataclass
class Output:
    host: object  # host tensor being filled
    event: object
    logits: bool
    rows: int
    live: list | None = None  # rows that hold a request


class Lane:
    """a decode program (or the bare head, for prefill's last token) with its sampler and traces"""

    def __init__(self, mesh, rows: int, share=None, **kw):
        self.mesh, self.rows = mesh, rows
        self.sampler = make_sampler(mesh, rows, share)
        hub = (SAMPLER_HUB, self.sampler.tokens.buffer_address())
        self.dec = D.Decode(mesh, rows=rows, valid=rows, tokens=hub, **kw)
        self.table = None  # host copy of the device's page table
        self.trace = {}

    def load(self, tokens, positions, leaders=None):
        t = np.zeros((1, 1, 1, 16), np.int32)
        t[..., : self.rows] = tokens
        t = ttnn.from_torch(torch.from_numpy(t), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(t, self.sampler.tokens)
        self.dec.set_pos([int(p) for p in positions], leaders)
        self.sampler.set_positions(np.asarray(positions, np.int32))

    def set_table(self, table):
        if self.table is None or not np.array_equal(self.table, table[: self.rows]):
            self.table = table[: self.rows].copy()
            self.dec.set_table(torch.from_numpy(self.table))

    def queue(self, sampled: bool):
        """the step's programs; -> the tensor holding its output"""
        self.dec.run()
        if sampled:
            return self.sampler.run(self.program)
        self.dec.export_logits()
        return self.dec.out

    def warmup(self):
        """compile everything (untraced)"""
        self.load([0] * self.rows, [-1] * self.rows)
        self.sampler.set_params([RowParams.make()] * self.rows)
        self.dec.run()
        self.program = self.sampler.program(self.dec.logits_address())
        self.queue(True)
        self.queue(False)
        ttnn.synchronize_device(self.mesh)

    def capture(self):
        logger.info("Muse decode lane {} rows: {} KB for buffers, weight ring {} KB", self.rows, self.dec.room >> 10, self.dec.ring >> 10)
        self.load([0] * self.rows, [-1] * self.rows)
        for sampled in (True, False):
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                out = self.queue(sampled)
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            self.trace[sampled] = (tid, out)

    def step(self, sampled: bool) -> Output:
        if sampled in self.trace:
            tid, out = self.trace[sampled]
            ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        else:
            out = self.queue(sampled)
        host = out.cpu(blocking=False)
        return Output(host, ttnn.record_event(self.mesh, 0), not sampled, self.rows)

    def release(self):
        for tid, _ in self.trace.values():
            ttnn.release_trace(self.mesh, tid)
        self.trace = {}


class Generator:
    decode_batch_sizes = (1, 4, 8, 16)
    prefill_align = L.BLOCK
    fabric_config = FABRIC

    @classmethod
    def build(cls, hf_config, mesh_device, *, max_batch, max_seq_len):
        self = cls()
        t0 = time.monotonic()
        self.mesh, self.max_batch, self.max_seq_len = mesh_device, max_batch, max_seq_len
        self.ck = L.Checkpoint()
        self.w = load_weights(mesh_device, self.ck)
        ttnn.synchronize_device(mesh_device)
        logger.info("Muse weights loaded in {:.0f} s", time.monotonic() - t0)
        return self

    def allocate_kv(self, num_blocks: int, block: int, table_width: int) -> None:
        assert block == L.BLOCK
        t0 = time.monotonic()
        mesh = self.mesh
        self.kv = [KV.allocate(mesh, -(-num_blocks // L.BANKS) * L.BANKS) for _ in range(L.LAYERS)]
        self.last = ttnn.from_torch(torch.zeros(1, 1, 1, L.H), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        kw = dict(**self.w, kv=self.kv, max_blocks=table_width)
        self.lanes = {}
        for r in sorted(self.decode_batch_sizes, reverse=True):  # the largest one's sampler buffers serve them all
            if r <= self.max_batch:
                self.lanes[r] = Lane(mesh, r, self.lanes[self.max_batch].sampler if self.lanes else None, **kw)
        self.head = Lane(mesh, 1, self.lanes[self.max_batch].sampler, weights=[], post_w=None, head=self.w["head"], x_from=self.last)
        self.pf = Prefill(mesh, self.ck, self.w["weights"], self.kv, embed=self.w["embed"][0], last=self.last, max_pos=self.max_seq_len)
        self.current = None  # the lane that holds the live rows
        ttnn.synchronize_device(mesh)
        logger.info("Muse KV and programs ready in {:.0f} s", time.monotonic() - t0)

    def warmup_prefill(self, trace: bool) -> None:
        if trace:
            self.pf.warmup(True)
            self.head.capture()
        else:
            self.head.warmup()
            self.pf.warmup(False)

    def warmup_decode(self, trace: bool) -> None:
        for lane in self.lanes.values():
            lane.capture() if trace else lane.warmup()

    # ---------------------------------------------------------------- prefill
    def prefill(self, rows, device_sampling: bool) -> list:
        pending = []
        for r in rows:  # one row at a time: a chunk's cost is set by its tokens, not by how many rows share it
            p = r.start
            while p < r.end:
                q = min(r.end, p + self.pf.max_tokens)
                last = r.sample and q == r.end
                self.pf.submit([(r.tokens[p:q], p, r.blocks)], 0 if last else None)
                p = q
            if not r.sample:
                pending.append(None)
                continue
            if device_sampling:
                self.head.sampler.set_params([RowParams.make(*r.params, r.seed)])
                self.head.sampler.set_positions(np.array([r.end - 1], np.int32))
            pending.append(self.head.step(device_sampling))
        out = [None if o is None else self.read_finish(o)[0] for o in pending]
        return [o if o is None or not device_sampling else int(o) for o in out]

    # ---------------------------------------------------------------- decode
    def decode(self, step) -> Output:
        lane = self.lanes[step.batch]
        if step.inputs is not None:
            lane.load(*step.inputs)
        else:
            assert lane is self.current, "a steady step at another batch size"
        if step.dirty or lane is not self.current:
            lane.set_table(step.table)
        self.current = lane
        if step.sampling is not None:
            s = step.sampling
            lane.sampler.set_params([RowParams.make(float(t), int(k), float(p), int(d))
                                     for t, k, p, d in zip(s.temperature, s.top_k, s.top_p, s.seed)])  # fmt: skip
        out = lane.step(step.device_sampling)
        out.live = np.flatnonzero(np.asarray(step.inputs[1]) >= 0).tolist() if step.inputs is not None else None
        return out

    def read_start(self, out: Output):
        return out, [out.event]

    def read_finish(self, out: Output) -> np.ndarray:
        ttnn.event_synchronize(out.event)
        if out.logits:
            dec = self.head.dec if out.live is None else self.lanes[out.rows].dec
            return dec.host_logits(out.host, out.live).numpy()
        t = ttnn.to_torch(ttnn.get_device_tensors(out.host)[0]).reshape(-1)[: out.rows]
        return t.numpy().astype(np.int64)

    def close(self) -> None:
        for lane in (*self.lanes.values(), self.head):
            lane.release()
        for tid in self.pf.traces.values():
            ttnn.release_trace(self.mesh, tid)
        self.pf.traces.clear()
