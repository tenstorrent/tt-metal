# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview decode on the 8x4 mesh that generates from an EMPTY context (PLAN.md section 54):

    model = DecodeModel(mesh_device, layers=78)
    model.reset_row(r)                                # row r's conversation starts empty: its next position is 0
    ids = model.step(tokens, positions)               # 8 entries each; None = an idle row

A step is ONE pass of the fused programs over the 8 token rows (program.py Stack with set_indexer, ends_fused.py):

    IN | per layer: P1 [| scan | merge | cut] | P2 | MLP | HEAD

The host gives token ids and positions and reads token ids. Nothing of the selection, the index query or the cache
comes from the host: every layer's P1 appends the row's latent row at the row's own position (its own
round-to-nearest pack: AttnLayer(append="nearest"), so NO latent_scale), a full-indexer layer's P1 also appends the
index key and writes the scan's query, the scan / merge / cut make the selection on the chips, and a shared layer
reads the selection the full layer before it left. There is no prefill stack in this form: a prompt is fed through
``step`` token by token (the caller ignores the outputs until the last prompt token).

Storage: two slot-major DRAM tensors per chip in the model's striping (position p on chip (p // 128) % 32 at stripe row
(p // 4096) * 128 + p % 128; fused/kv_store frames.py), zeroed on the device at start (the prefill stack's
DRAMZeroFill): the latent rows [8 x layers, 1, R, 656] and the index keys [8 x full layers, 1, R, 128], R = 256 x
(max_positions / 8,192) stripe rows a slot. ``reset_row`` writes nothing: a row only ever reads positions below its
own next position, and each of those was appended by one of its steps since the reset.

Per step from the host (in place, DRAM or L1 tensors the programs name): the 8 token ids, the rows' positions
(0xFFFFFFFF for an idle row: no append writes), the RoPE tiles of the positions, the scan's context lengths
(position + 1; 0 for an idle row: nothing is selected, its attention is the sink alone). An idle row still runs
through every program on token 0 and its output is dropped.

The RoPE pairing is the process's (HY4_ROPE_PAIRING, reference/attention.py rope_pairing): this checkpoint's is
"interleaved", and the constructor refuses any other (the weight streams, the tables and the stored rows' order all
follow it).
"""

from __future__ import annotations

import time

import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.kv_store import device as kv_device
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.program import ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections import prepare as PP
from models.experimental.hy4_preview.fused.sparse_mla import layout as SL
from models.experimental.hy4_preview.reference.attention import AttentionConfig, rope_cos_sin, rope_pairing
from models.experimental.hy4_preview.tt import frames

IDLE = 0xFFFFFFFF  # an idle row's position (AttnLayer.set_positions)
MERGE_TIMEOUT = 2  # fused/merges topk_merge FLAG_TIMEOUT


def zero_fill(tensor):
    """Zeros in every page of a DRAM tensor, written by the chips (models/demos/deepseek_v3_b1 DRAMZeroFill: what
    the prefill stack zeroes its caches with). On the mock the program is compiled and not run."""
    from models.demos.deepseek_v3_b1.micro_ops.dram_zero_fill.op import DRAMZeroFill

    if not is_mock():
        return DRAMZeroFill.op(tensor)
    run = ttnn.generic_op
    ttnn.generic_op = ttnn.experimental.prepare_generic_op
    try:
        DRAMZeroFill.op(tensor)
    finally:
        ttnn.generic_op = run


class DecodeModel:
    rows: int = ROWS  # rows per pass
    max_positions: int  # tokens one row can hold

    def __init__(
        self, mesh_device, layers=78, max_positions=65_536, trace=False, keep_logits=False, fidelity="recommended",
        moe_fidelity="p02", wait_limit=30_000_000, append="nearest", zero=True,
    ):
        """layers: the checkpoint's first ``layers`` layers with the model's head (78: the model; fewer: the cut
        models the reference's goldens are recorded for). max_positions: rounded up to frames of 8,192.
        trace: the step's programs as ONE trace (the device must be opened with a trace region):
        the first step runs program by program (it compiles), at the second the programs are captured and the step
        is the capture's first replay, every later step is a replay.
        keep_logits: HEAD also writes the step's logits to a DRAM tensor (read_logits; tests)."""
        assert rope_pairing() == "interleaved", "this checkpoint's RoPE pairing is interleaved: HY4_ROPE_PAIRING=interleaved"
        assert append in ("nearest", "truncate")
        t0 = time.perf_counter()
        self.mesh, self.layers, self.traced = mesh_device, int(layers), bool(trace)
        self.full = [n for n in range(self.layers) if PP.is_full(n)]
        self.frames = -(-int(max_positions) // kv_frames.FRAME_TOKENS)
        assert 1 <= self.frames <= kv_frames.TABLE_FRAMES
        self.max_positions = self.frames * kv_frames.FRAME_TOKENS
        self.acfg = AttentionConfig()
        self.st = st = Stack(
            mesh_device, fidelity=fidelity, moe_fidelity=moe_fidelity, wait_limit=wait_limit, attn_kwargs=dict(append=append)
        )
        # the two stores (allocated here, zeroed after every L1 tensor of the step exists)
        lat = kv_frames.Kind("latent", self.layers, kv_frames.LATENT.width, kv_frames.LATENT.shard_bytes, kv_frames.LATENT.row_stride)
        idx = kv_frames.Kind("index", len(self.full), kv_frames.INDEX.width, kv_frames.INDEX.shard_bytes, 0)
        self.kv = kv_device.allocate(mesh_device, kv_frames.Geometry.contiguous(lat, self.frames), ROWS)
        self.keys = kv_device.allocate(mesh_device, kv_frames.Geometry.contiguous(idx, self.frames), ROWS)
        st.set_indexer(self.keys, len(self.full))
        self._load()
        self.cfg = SL.SparseMlaConfig(rows_per_slot=self.frames * kv_frames.FRAME_ROWS, num_layers=self.layers)
        st.set_cache(self.cfg, self.kv)
        # the ends: the embedding table, the LM head's streams
        table, head_w = PP.checkpoint_tensors(["model.embed_tokens.weight", "lm_head.weight"])
        self.vocab = int(table.shape[0])
        assert self.vocab == EF.VOCAB_PER_CHIP * mesh_device.get_num_devices(), self.vocab
        self.ein = EF.EndsIn(st, table)
        stream = EF.head_stream(mesh_device, lambda c: head_w[c * EF.VOCAB_PER_CHIP : (c + 1) * EF.VOCAB_PER_CHIP])
        self.head = EF.EndsHead(st, 2 * self.layers, stream, K=1)
        self.ids_in, self.ids_out = EF.id_tensor(mesh_device), EF.id_tensor(mesh_device)
        self.kept = EF.logits_tensor(mesh_device) if keep_logits else None
        ttnn.synchronize_device(mesh_device)
        if zero:
            zero_fill(self.kv)
            zero_fill(self.keys)
            ttnn.synchronize_device(mesh_device)
        self.root = st.topo.chip(st.topo.root)
        self.programs = None  # the layers' programs, built at the first step
        self.trace_id = None
        self.steps = 0
        self._next = [0] * ROWS
        self._last = None
        logger.info(
            f"HY4_MF DecodeModel: {self.layers} layers ({len(self.full)} full-indexer: {self.full[:6]}{'...' if len(self.full) > 6 else ''}), "
            f"{self.max_positions} positions a row ({self.frames} frames), append {append}, built in {time.perf_counter() - t0:.0f} s; "
            f"L1 tensors {st.l1_bytes()} B per core"
        )

    # ------------------------------------------------------------------------------------------ weights
    def _load(self):
        st, n_layers = self.st, self.layers
        prefix = "model.layers.{}."
        site = lambda n, name: tuple(
            PP.checkpoint_tensors([f"model.layers.{n}.{name}.hc_pre.{part}" for part in ("hc_fn", "hc_base", "hc_scale")])
        )
        gammas = PP.checkpoint_tensors(
            [prefix.format(n) + name for n in range(n_layers) for name in ("input_layernorm.weight", "post_attention_layernorm.weight")]
        )
        sites = [s for n in range(n_layers) for s in (site(n, "hc_attn_layer"), site(n, "hc_mlp_layer"))]
        fn, base, scale, norm_w = PP.checkpoint_tensors(
            ["model.hc_head.hc_head_fn", "model.hc_head.hc_head_base", "model.hc_head.hc_head_scale", "model.norm.weight"]
        )
        st.set_sites(sites + [EF.head_site(fn, base, scale)], list(gammas) + [norm_w])  # (the head's site: index 2 N)
        t0 = time.perf_counter()
        for n in range(n_layers):
            attention, _, indexer = PP.checkpoint_layer(n)  # (indexer: None on a shared-indexer layer)
            assert (indexer is not None) == (n in self.full)
            lw = L.layer_weights(attention, None, indexer)
            sink = attention["learnable_sink_param"].float().flatten()
            dense = n == 0
            rw = rb = None
            if not dense:
                rw, rb = PP.checkpoint_tensors([prefix.format(n) + "mlp.gate.weight", prefix.format(n) + "mlp.gate.e_score_correction_bias"])
            st.add_layer(n, lw, sink, 2 * n, 2 * n + 1, cache_layer=n, dense=dense, router_weight=rw, router_bias=rb)
            if n < 6 or n % 12 == 5 or n == n_layers - 1:
                logger.info(f"HY4_MF DecodeModel: layer {n} loaded ({time.perf_counter() - t0:.0f} s), L1 tensors {st.l1_bytes()} B per core")

    # ------------------------------------------------------------------------------------------ the interface
    def reset_row(self, row: int) -> None:
        """Row ``row``'s conversation starts empty; its next position is 0. Nothing is written: positions below a
        row's next one are the only ones it reads, and its own steps append them."""
        assert 0 <= row < ROWS
        self._next[row] = 0

    def step(self, tokens, positions) -> list:
        """One pass. tokens[r] None: row r is idle. An active row r runs token tokens[r] at position positions[r]
        (0 after reset_row, then one more each call), appends its latent row and index key in every layer, and gets
        the greedy next-token id back. Returns a list of 8: ids, None for idle rows."""
        return self._step(tokens, positions)

    # ------------------------------------------------------------------------------------------ the pass
    def _inputs(self, tokens, positions):
        assert len(tokens) == len(positions) == ROWS, (len(tokens), len(positions))
        active = [t is not None for t in tokens]
        for r in range(ROWS):
            if active[r]:
                p = int(positions[r])
                assert p == self._next[r], f"row {r}: position {p}, its next one is {self._next[r]} (reset_row starts a row at 0)"
                assert p < self.max_positions, f"row {r}: position {p} is beyond the {self.max_positions} a row holds"
                assert 0 <= int(tokens[r]) < self.vocab, f"row {r}: token id {tokens[r]}"
        pos = [int(positions[r]) if active[r] else None for r in range(ROWS)]
        st = self.st
        self.ein.write_ids(self.ids_in, [int(tokens[r]) if active[r] else 0 for r in range(ROWS)])
        st.set_positions([IDLE if p is None else p for p in pos])
        cos, sin = rope_cos_sin(torch.tensor([0 if p is None else p for p in pos]), self.acfg)
        st.set_rope(*frames.rope_tables(cos, sin))
        st.set_contexts([0 if p is None else p + 1 for p in pos])
        return active

    def _launch(self, after=None):
        """IN, the layers' programs, HEAD. after(name): called after each program has ended on every chip (the
        host may read between programs: an untraced step only)."""
        st, mesh = self.st, self.mesh
        if self.programs is None:
            self.programs = st.step_programs(first_post=True, last_post=False)
        if after is None:
            self.ein.launch(self.ids_in)
            Stack.launch(self.programs)
            self.head.launch(self.ids_out, self.kept)
            return
        self.ein.launch(self.ids_in)
        ttnn.synchronize_device(mesh)
        after("in")
        for name, io, desc in self.programs:
            Stack.launch([(name, io, desc)])
            ttnn.synchronize_device(mesh)
            after(name)
        self.head.launch(self.ids_out, self.kept)
        ttnn.synchronize_device(mesh)
        after("head")

    def _step(self, tokens, positions, after=None):
        active = self._inputs(tokens, positions)
        if after is not None or not self.traced or self.steps == 0 or is_mock():
            self._launch(after)  # (the first step compiles every program)
        elif self.trace_id is None:
            # (a capture RECORDS the step's programs and runs none of them: on the board the ids, the logits and the
            # stores were those of the step before after it, log mf_dm_L6_P31_tr; this step is the first replay)
            self.trace_id = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                self._launch()
            finally:
                ttnn.end_trace_capture(self.mesh, self.trace_id, cq_id=0)
            ttnn.execute_trace(self.mesh, self.trace_id, cq_id=0, blocking=False)
        else:
            ttnn.execute_trace(self.mesh, self.trace_id, cq_id=0, blocking=False)
        self.steps += 1
        if is_mock():
            out = [0] * ROWS
        else:
            ttnn.synchronize_device(self.mesh)
            out = EF.read_ids(self.ids_out, chip=self.root)
        for r in range(ROWS):
            if active[r]:
                self._next[r] += 1
        self._last = [out[r] if active[r] else None for r in range(ROWS)]
        return list(self._last)

    def step_probed(self, tokens, positions, after):
        """A step launched program by program with ``after(name)`` between programs (names: "in", "p1[n]",
        "scan[n]", "merge[n]", "cut[n]", "p2[n]", "mlp[n]", "head"): tests read the device between programs."""
        return self._step(tokens, positions, after=after)

    # ------------------------------------------------------------------------------------------ host views
    def next_position(self, row: int) -> int:
        return self._next[row]

    def read_logits(self) -> torch.Tensor:
        """[8, vocab] fp32: the last step's logits (keep_logits=True)."""
        assert self.kept is not None, "DecodeModel(keep_logits=True)"
        ttnn.synchronize_device(self.mesh)
        return EF.read_logits(self.kept).permute(1, 0, 2).reshape(ROWS, -1)

    def read_selection(self) -> list:
        """The selection table as the last cut left it: per row the sorted positions picked (int64)."""
        ttnn.synchronize_device(self.mesh)
        picked = [[] for _ in range(ROWS)]
        for d in range(self.mesh.get_num_devices()):
            counts, rows = self.st.cut.read(d)
            for u in range(ROWS):
                r = rows[u, : int(counts[u])]
                picked[u].append((r // kv_frames.STRIPE_BLOCK * kv_frames.CHIPS + d) * kv_frames.STRIPE_BLOCK + r % kv_frames.STRIPE_BLOCK)
        return [torch.cat(p).sort().values for p in picked]

    def status(self) -> dict:
        """Everything that is not at rest after a step (empty when the step completed): both halves' words, the
        merge's time-out flag, the HEAD's canary."""
        out = dict(self.st.status())
        flags = self.st.merge.read()["flags"]
        if bool((flags & MERGE_TIMEOUT).any()):
            out[("merge", "timeout")] = sorted(set(flags.flatten().tolist()))
        canary = self.head.canary_summary()
        if canary["failed"]:
            out[("head", "canary")] = canary
        return out

    def release_trace(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.mesh, self.trace_id)
            self.trace_id = None
