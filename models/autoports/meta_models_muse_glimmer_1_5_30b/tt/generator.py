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
from . import draft as DR
from . import kv as KV
from . import layout as L
from .device import FABRIC
from .packing import chunks
from .prefill import Prefill, draft_weights
from .sampler import Pair, Sampler
from .sampling_ref import RowParams
from .spec import MASK_TOKEN, Accept

SAMPLER_HUB = (5, 9)
DTYPE = "bfp8"


def cache_dir() -> str:
    return os.environ.get("MUSE_TT_CACHE", os.path.expanduser("~/.cache/muse_glimmer_1_5_30b_tt"))


def load_weights(mesh, ck, layers=L.LAYERS) -> dict:
    """the DRAM tensors decode and prefill share"""
    c = cache_dir()
    # MUSE_ROUNDED: the folder reference/gptq.py wrote. Its weights have cache files of their own (".ef"); the folder is read only to make them
    r = os.environ.get("MUSE_ROUNDED", "")
    e = ".ef" if r else ""
    w = [{t: L.upload(mesh, lambda: L.layer_tensors(ck, l, r)[t], DTYPE, f"{c}/l{l:02d}.{t}{e}") for t in "AM"} for l in range(layers)]
    norms = ("post_attention_layernorm", "post_feedforward_layernorm")
    return dict(weights=w, post_w=torch.stack([ck.layer(l, n) for l in range(layers) for n in norms]),
                head=L.upload(mesh, lambda: L.head_tensor(ck, r), DTYPE, f"{c}/head{e}"), embed=D.embed_tensors(mesh, ck))  # fmt: skip


def make_sampler(mesh, rows: int, share=None) -> Sampler:
    st = D.place()["streams"]
    kw = dict(logits_cores=[st[s] for s in range(L.STREAMS)], tiles=[L.head_cols(s) for s in range(L.STREAMS)],
              first_id=[32 * L.head_first_col(s) for s in range(L.STREAMS)], vocab_chip=L.VOCAB_CHIP, vocab=L.VOCAB,
              owners=D.PREP[:rows], hub=SAMPLER_HUB, share=share)  # fmt: skip
    return Pair(**kw) if rows > 16 else Sampler(mesh, face_rows=rows, **kw)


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
        t = np.zeros((1, 1, 1, self.dec.places), np.int32)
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


class SpecLane(Lane):
    """32, 16 or 8 rows in groups: one trace verifies a block of tokens per request, draws, accepts and drafts the next block (DESIGN.md,
    Speculative decoding). Its host side is tt/speculator.py."""

    def __init__(self, mesh, rows, share, make_drafter=None, taps=True, **kw):
        super().__init__(mesh, rows, share, groups=True, taps=taps if make_drafter else False, **kw)
        self.accept = Accept(mesh, self.dec, self.sampler, SAMPLER_HUB)
        self.drafter = make_drafter(self) if make_drafter else None

    def queue_start(self):
        """the drafts for the first cycle, from the positions and tokens the host has loaded"""
        if self.drafter:
            self.drafter.run_block()
        return self.accept.record

    def queue_cycle(self):
        self.queue(True)
        self.accept.run()
        if self.drafter:
            self.drafter.run()
        return self.accept.record

    def warmup(self):
        self.load([0] * self.rows, [-1] * self.rows)
        self.sampler.set_params([RowParams.make()] * self.rows)
        self.dec.run()
        self.program = self.sampler.program(self.dec.logits_address())
        self.queue_cycle()
        self.queue_start()
        ttnn.synchronize_device(self.mesh)

    def capture(self):
        logger.info("Muse speculation lane {} rows: {} KB for buffers, weight ring {} KB", self.rows, self.dec.room >> 10, self.dec.ring >> 10)
        self.load([0] * self.rows, [-1] * self.rows)
        for name, queue in (("start", self.queue_start), ("cycle", self.queue_cycle)):
            if name == "start" and not self.drafter:
                continue
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                out = queue()
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            self.trace[name] = (tid, out)

    def start(self, tokens, positions, leaders, starts, table, params):
        self.set_table(table)
        self.sampler.set_params([RowParams.make(*(p or (0.0, 1, 1.0, 0))) for p in params])
        n, p = self.rows, self.dec.places  # of the record's fields (tt/spec.py)
        rec = torch.zeros(1, 1, 1, 8 * p, dtype=torch.int32)
        rec[..., 2 * p : 3 * p], rec[..., 2 * p : 2 * p + n], rec[..., 3 * p : 4 * p] = -1, torch.from_numpy(positions), MASK_TOKEN
        at = torch.from_numpy(np.flatnonzero((leaders == np.arange(n)) & (positions >= 0)))
        rec[..., 3 * p + at] = torch.from_numpy(tokens)[at]
        self.load(rec[0, 0, 0, 3 * p : 3 * p + n].numpy(), positions, leaders)
        D.l1_sharded(self.mesh, [SAMPLER_HUB], rec, ttnn.uint32, into=self.accept.record)
        if self.drafter:
            self.drafter.set_starts(starts)
            ttnn.execute_trace(self.mesh, self.trace["start"][0], cq_id=0, blocking=False)

    def cycle(self) -> Output:
        tid, out = self.trace["cycle"]
        ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        host = out.cpu(blocking=False)
        return Output(host, ttnn.record_event(self.mesh, 0), False, 4 * self.dec.places)


class Generator:
    decode_batch_sizes = (1, 4, 8, 16)
    prefill_align = L.BLOCK
    first_rows = 4  # prompts that can end in one prefill chunk: its 512 tokens in rows of at least 128
    fabric_config = FABRIC
    # speculation: rows of a lane -> request groups it can hold -> ms per cycle with the longest one at a position (tests/test_lanes.py)
    at = lambda *ms: tuple(zip((4096, 32768, 131072, 1044480), ms))  # noqa: E731
    spec_lanes = {32: {8: at(23.3, 25.2, 32.2, 94.5), 16: at(23.8, 27.6, 40.2, 154.3)},
                  16: dict.fromkeys((1, 2), at(18.5, 19.2, 21.1, 37.7)) | {4: at(18.5, 19.6, 22.7, 51.6), 8: at(19.0, 20.8, 27.1, 83.2)},
                  8: {1: at(16.8, 17.0, 18.1, 26.4), 2: at(16.8, 17.3, 19.0, 33.6)}}  # fmt: skip
    del at

    @classmethod
    def build(cls, hf_config, mesh_device, *, max_batch, max_seq_len):
        self = cls()
        t0 = time.monotonic()
        self.mesh, self.max_batch, self.max_seq_len = mesh_device, max_batch, max_seq_len
        self.spec_lanes = {r: cls.spec_lanes[r] for r in map(int, os.environ.get("MUSE_SPEC_LANES", "32,16,8").split(","))}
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
        self.last = ttnn.from_torch(torch.zeros(1, 1, self.first_rows, L.H), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        kw = dict(**self.w, kv=self.kv, max_blocks=table_width)
        self.lanes = {}
        for r in sorted(self.decode_batch_sizes, reverse=True):  # the largest one's sampler buffers serve them all
            if r <= self.max_batch:
                self.lanes[r] = Lane(mesh, r, self.lanes[self.max_batch].sampler if self.lanes else None, **kw)
        self.spec, self.spec_by_rows, context = None, {}, None  # spec: the lane whose cycles run
        if os.environ.get("MUSE_SPECULATE") == "1":
            drafter = None
            if os.environ.get("MUSE_DRAFTER", "1") == "1":  # 0: cycles of one token (tests)
                c = cache_dir()
                dw = DR.load_weights(mesh, self.ck.get("norm.weight").float(), c, dtypes=("bfp8", "bfp4"))
                # drafts may be less exact than the target: a bfp4 copy of the head, LoFi (DRAFT.md: 4 % more tokens per second)
                head = L.upload(mesh, lambda: L.head_tensor(self.ck), "bfp4", f"{c}/head")
                cache = [[KV.allocate(mesh, -(-num_blocks // L.BANKS) * L.BANKS) for _ in range(2)] for _ in range(DR.LAYERS)]
                context = draft_weights(mesh, f"{c}/draft_ctx") | {"cache": cache}
                shared = DR.Shared(mesh)
                drafter = lambda lane: DR.Drafter(mesh, dw, shared=shared, rows=lane.rows, taps=lane.dec.taps, pos=lane.dec.pos, state=lane.dec.state, table=lane.dec.table,  # noqa: E731
                                                table_width=lane.dec.pt_w, kv=cache, record=lane.accept.record, tokens=lane.sampler.tokens, sums=lane.dec.sums,
                                                embed_rows=self.w["embed"][0], head=head,
                                                dtypes=("bfp8", "bfp4", "bfp4"), fidelity="LoFi")  # fmt: skip
            for r in self.spec_lanes:
                like = dict(like=self.lanes[16].dec) if r > 16 else dict(taps=self.spec_by_rows[16].dec.taps) if r < 16 and 16 in self.spec_by_rows else {}
                self.spec_by_rows[r] = SpecLane(mesh, r, self.lanes[self.max_batch].sampler, drafter, **like, **kw)
            self.spec = self.spec_by_rows[max(self.spec_by_rows)]
        self.head = Lane(mesh, self.first_rows, self.lanes[self.max_batch].sampler, weights=[], post_w=None, head=self.w["head"], x_from=self.last)
        self.pf = Prefill(mesh, self.ck, self.w["weights"], self.kv, embed=self.w["embed"][0], last=self.last, max_pos=self.max_seq_len, draft=context)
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
        for lane in (*self.lanes.values(), *self.spec_by_rows.values()):
            lane.capture() if trace else lane.warmup()

    # ---------------------------------------------------------------- prefill
    def prefill(self, rows, device_sampling: bool) -> list:
        """rows by ascending start: a row may read what the rows before it write"""
        assert self.pf.max_tokens <= self.first_rows * self.prefill_align
        pending, out = [], [None] * len(rows)
        for parts in chunks([(r.start, r.end, r.blocks) for r in rows], self.pf.max_tokens, self.prefill_align):
            ends = [g for g, p in enumerate(parts) if rows[p.row].sample and p.end == rows[p.row].end]  # their logits: rows 0, 1, .. of the head
            self.pf.submit([(rows[p.row].tokens[p.start : p.end], p.start, rows[p.row].blocks) for p in parts], {g: k for k, g in enumerate(ends)})
            if not ends:
                continue
            done = [parts[g].row for g in ends]
            if device_sampling:
                idle = self.first_rows - len(done)
                self.head.sampler.set_params([RowParams.make(*rows[i].params, rows[i].seed) for i in done] + [RowParams.make()] * idle)
                self.head.sampler.set_positions(np.array([rows[i].end - 1 for i in done] + [-1] * idle, np.int32))
            o = self.head.step(device_sampling)
            o.live = list(range(len(done)))
            pending.append((done, o))
        for done, o in pending:
            for k, x in zip(done, self.read_finish(o)):
                out[k] = int(x) if device_sampling else x
        return out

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

    def one_token(self, token: int, position: int, blocks, params) -> int:
        """one row's next token on the 1-row lane, waited for. The lanes' state is the host's to load again afterwards"""
        lane, self.current = self.lanes[1], None
        lane.load([token], [position])
        lane.set_table(np.asarray(blocks, np.int32)[None])
        lane.sampler.set_params([RowParams.make(*params)])
        return int(self.read_finish(lane.step(True))[0])

    # ---------------------------------------------------------------- speculation
    def spec_start(self, size, tokens, positions, leaders, starts, table, params) -> None:
        self.current, self.spec = None, self.spec_by_rows[len(tokens)]
        self.spec.start(tokens, positions, leaders, starts, table, params)

    def spec_table(self, table) -> None:
        self.spec.set_table(table)

    def spec_cycle(self) -> Output:
        return self.spec.cycle()

    def read_start(self, out: Output):
        return out, [out.event]

    def read_finish(self, out: Output) -> np.ndarray:
        ttnn.event_synchronize(out.event)
        if out.logits:
            lane = self.lanes.get(out.rows, self.head)  # the head's output has the layout of a lane of as many rows
            return lane.dec.host_logits(out.host, out.live).numpy()
        t = ttnn.to_torch(ttnn.get_device_tensors(out.host)[0]).reshape(-1)[: out.rows]
        return t.numpy().astype(np.int64) if out.rows <= 16 else t.to(torch.int64).numpy().astype(np.int32)

    def close(self) -> None:
        for lane in (*self.lanes.values(), self.head, *self.spec_by_rows.values()):
            lane.release()
        for tid in self.pf.traces.values():
            ttnn.release_trace(self.mesh, tid)
        self.pf.traces.clear()
