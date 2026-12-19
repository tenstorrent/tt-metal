# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Speculative-decoding verify step on the device: one traced step over ``T = U * n`` token rows per mesh row (n = 1 + k, k = 1..5 at runtime).

``SpecVerifier`` = the existing decode step (embedding -> 40 layers with Engram -> head -> greedy sampling of EVERY row) over virtual-user rows,
with the paged spec attention, plus the ratio-2 compressor state commit at the end of the step.
"""

import os
import time

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import hostopt
from models.demos.blackhole.deepseek_v41_flash.tt.decoder import DSV41Decoder


def _ctrl_split(ctrl, T):
    """The round's tokens (uint32 [T,1]) and positions (int32 [T]) from the packed control rows. DSV41_CTRL_SPLIT=1 (default off,
    bit-identical): one program (draft_fused.ctrl_split) instead of slice + typecast and slice + reshape."""
    if os.environ.get("DSV41_CTRL_SPLIT", "0") == "1":
        from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

        if _DF.ctrl_split_ok(ctrl, T):
            return _DF.ctrl_split(ctrl, T)
    return ttnn.typecast(ttnn.slice(ctrl, [0, 0], [T, 1]), ttnn.uint32), ttnn.reshape(
        ttnn.slice(ctrl, [0, 1], [T, 2]), [T]
    )


class SpecVerifier(DSV41Decoder):
    def _engram_rows(self, T):
        """Engram rows of every token row from the packed host upload (same layout as ``DSV41Decoder.forward``: v2 = one [T,Kin] tile block)."""
        self.rows, off = {}, 0
        dev = getattr(self, "dev_rows", None)
        if dev is not None:  # DSV41_DEV_ENGRAM=1: hash + gather + combine in the trace (tt/engram_dev.py)
            self.engram_order = sorted(self.engram)
            kin = {l: e.kin for l, e in self.engram.items()}
            rc = dev.rows(self.ctrl)
            for l in self.engram_order:
                self.rows[l] = ttnn.to_layout(ttnn.slice(rc, [0, 0, 0, off], [1, 1, T, off + kin[l]]), ttnn.TILE_LAYOUT)
                off += kin[l]
            return
        if not self.engram or self.rows_cat is None:
            return
        kin = {l: e.kin for l, e in self.engram.items()}
        v2 = os.environ.get("DSV41_ENGRAM_V2") != "0"
        rc = ttnn.reshape(self.rows_cat, [1, 1, T, self.rows_cat.shape[-1]]) if v2 else self.rows_cat
        for l in self.engram_order:
            sl = (
                ttnn.slice(rc, [0, 0, 0, off], [1, 1, T, off + kin[l]])
                if v2
                else ttnn.slice(rc, [0, 0, 0, off], [T, 1, 1, off + kin[l]])
            )
            self.rows[l] = ttnn.to_layout(sl, ttnn.TILE_LAYOUT)
            off += kin[l]

    def _engram_fwd(self, lid, x):
        eng = self.engram[lid]
        return (
            eng.forward(x, self.rows[lid])
            if os.environ.get("DSV41_ENGRAM_V2") == "0"
            else eng.forward_v2(x, self.rows[lid])
        )

    def forward(self):
        """-> logits shard [1,1,T,vocab/cols] fp32 for every token row; ``self.sampled`` = per-row greedy (max, idx) pairs (see DSV41DeviceHead.sample)."""
        T = self.ctrl.shape[0]
        tokens, self.pos = _ctrl_split(self.ctrl, T)
        self._engram_rows(T)
        x, pre = self.embedding.forward(tokens)
        states = {k: ss.build(self.pos) for k, ss in self.step_states.items()}
        dbg = getattr(self, "dbg_store", None) is not None or (
            os.environ.get("DSV41_DEBUG_LAYERS") == "1" and not getattr(self, "_dbg_done", False)
        )
        for lid, layer, st in self.layers:
            if lid in self.engram:
                x = self._engram_fwd(lid, x)
                if dbg:
                    self._dbg(f"engram {lid}", x)
            x, pre = layer.forward(x, pre, states[st], profile=getattr(self, "profile", None))
            if dbg:
                self._dbg(f"layer {lid}", x)
        self._dbg_done = True
        logits = self.head.forward(x, pre)
        if self.mesh_config is not None:
            self.sampled = self.head.sample(logits, self.mesh_config, self.ccl)
            t2 = ttnn.topk(logits, k=2, dim=-1, largest=True, sorted=True)[0]
            self.top2 = self.mesh_config.allgather(
                t2, self.ccl, axis=1, dim=3
            )  # near-tie evidence (see SpecDecoder.forward)
        self.commit()
        self.logits = logits
        return logits

    # ---- per-layer gate (tests/tt_opt/test_tt_opt_decode_perlayer.py): gate_mode None | "write" | "inject"; gate_store / gate_golden: {("in", lid): (x rows, pre rows), ("route", lid): rows}
    def _gate_rows(self, t):
        cols = self.md.shape[1]
        return [ttnn.to_torch(ttnn.get_device_tensors(t)[r * cols]) for r in range(self.md.shape[0])]

    def _gate_up(self, rows, like):
        t = ttnn.from_torch(
            torch.cat(rows, dim=0),
            device=self.md,
            dtype=like.dtype,
            layout=like.layout,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=tuple(self.md.shape)),
        )
        mc = like.memory_config()
        if mc != ttnn.DRAM_MEMORY_CONFIG:
            t = ttnn.to_memory_config(t, mc)
        return t

    def _gate_in(self, lid, x, pre):
        """write: record (x, pre) at the top of every layer; inject: replace them by the golden's (the layer then runs on the golden's input)."""
        if self.gate_mode == "write":
            ttnn.synchronize_device(self.md)
            cols = self.md.shape[1]
            rep = all(
                torch.equal(
                    ttnn.to_torch(ttnn.get_device_tensors(t)[r * cols]),
                    ttnn.to_torch(ttnn.get_device_tensors(t)[r * cols + 1]),
                )
                for t in (x, pre)
                for r in range(self.md.shape[0])
            )
            self.gate_store[("in", lid)] = (self._gate_rows(x), self._gate_rows(pre), rep)
            return x, pre
        g = self.gate_golden[("in", lid)]
        return self._gate_up(g[0], x), self._gate_up(g[1], pre)

    def _gate_out(self, lid, layer):
        moe = getattr(layer, "moe", None)
        lr = getattr(moe, "last_routing", None)
        if lr is not None:
            ttnn.synchronize_device(self.md)
            self.gate_store[("route", lid)] = self._gate_rows(lr[1])

    def _dbg(self, tag, x):
        ttnn.synchronize_device(self.md)
        if (
            getattr(self, "dbg_store", None) is not None
        ):  # A/B comparison (generator_vllm DSV41_VLLM_SPEC_ABCOMPARE): keep the stream rows of every mesh row's first device
            cols = self.md.shape[1]
            self.dbg_store.append(
                (
                    tag,
                    [
                        ttnn.to_torch(ttnn.get_device_tensors(x)[r * cols]).float().reshape(x.shape[0], -1)
                        for r in range(self.md.shape[0])
                    ],
                )
            )
            return
        t = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float()
        print(
            f"LAYERDBG {tag:12s} absmax {float(t.abs().max()):.4g} mean|x| {float(t.abs().mean()):.4g} rows absmax {[round(float(t[i].abs().max()), 1) for i in range(min(t.shape[0], 4))]}",
            flush=True,
        )

    def commit(self, m=None):
        for _, layer, _ in self.layers:
            layer.attention.commit(m)

    def snapshot_states(self):
        return [
            (layer.attention, layer.attention.snapshot_state())
            for _, layer, _ in self.layers
            if getattr(layer.attention, "prev_cs", None) is not None
        ]


def struct_mask_on():
    """Structured-output grammar masks in the verify round (MODEL_MASK_NOTES.md): ``DSV41_STRUCTURED_SPEC=1`` (the plugin interface's name) or its alias ``DSV41_STRUCT_MASK=1``; default OFF."""
    return os.environ.get("DSV41_STRUCTURED_SPEC", "0") == "1" or os.environ.get("DSV41_STRUCT_MASK", "0") == "1"


MASK_VOCAB = 129280
MASK_NEG = (
    -1.0e30
)  # bias of a disallowed token (finite: the shared sampler's bf16 top-32 / exp() see 0 weight, no inf - inf NaN); allowed tokens get exactly +0.0


TAP_LAYERS = (37, 38, 39)  # dspark_target_layer_ids


def _tapcat_on():
    return os.environ.get("DSV41_SPEC_TAPCAT", "0") == "1"


class _TapHidden:
    """DSV41_SPEC_TAPMEAN: a tap already written into its columns of the bf16 hidden (``draft_fused.tap_hidden``)."""

    def __init__(self, hidden):
        self.hidden = hidden


def _drain(gen):
    """Runs a staged forward to its end with no trace cut (eager passes): -> its return value."""
    while True:
        try:
            next(gen)
        except StopIteration as e:
            return e.value


TOP2 = (
    os.environ.get("DSV41_SPEC_TOP2", "0") == "1"
)  # per-round top-2 logits for the demo's near-tie diagnostics (off: the round does not compute them)

# DSV41_SPEC2_DUMP=<dir> (default off; measurement only, tokens unchanged): per-column top-32 of the verify logits (trace A) and of the drafter's
# markov-biased logits, read by SpecRunner after each round (tt/spec2_dump.py) to size block verification with sampled drafts offline.
SPEC2_DUMP = os.environ.get("DSV41_SPEC2_DUMP", "")
SPEC2_K = 32  # the served law is the top-32 truncation (tt/shared_sampler.py): each column's top-32 holds every global top-32 member


def _spec2_topk(logits):
    """[1,1,R,V/cols] fp32 (tile or row-major) -> (values bf16, column-local indices), each [1,1,R,32] per device."""
    x = logits if logits.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(logits, ttnn.TILE_LAYOUT)
    v, i = ttnn.topk(ttnn.typecast(x, ttnn.bfloat16), k=SPEC2_K, dim=-1, largest=True, sorted=True)
    return v, i


class SpecDecoder(SpecVerifier):
    """One whole speculative ROUND as a single traced step (verify block -> greedy argmax of every row -> accept -> drafter), n = 1 + k rows per user.

    Host inputs per round (``set_packed_inputs``): block tokens ``[t, d_1..d_k]`` per user (user-major rows), positions ``base + j``, Engram rows.
    Device: verify with hidden taps, ``a_j = argmax`` per row, m = #leading drafts with ``x_{j+1} == a_j``, ``prev_cs`` commit (m), write of ``main_kv`` of all
    n rows into the drafter rings, draft of 5 tokens from (``a_m``, frontier ``base + m``). ``self.pack`` = uint32 [1, T + U + 5U] per mesh row:
    ``a`` (T), ``m`` (U), drafts d_1..d_5 block-index-major (5U); the confidence probabilities (65535 * sigmoid, 5U, same order as the drafts) are appended.
    """

    def __init__(self, md, layers, embedding, head, drafter, engram=None, step_states=None, n=2):
        super().__init__(md, layers, embedding, head, engram, step_states=step_states)
        self.drafter, self.n = drafter, n
        self.draft_on = True
        self.U = drafter.U
        rep = ttnn.ReplicateTensorToMesh(md)
        c = lambda t, dt, lay: ttnn.from_torch(
            t, device=md, dtype=dt, layout=lay, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )
        U = self.U
        self.noise = c(torch.full((4 * U, 1), 128799, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.arange_n = c(torch.arange(n, dtype=torch.float32).reshape(1, n), ttnn.float32, ttnn.TILE_LAYOUT)
        self.zero_tok = None
        self.keff = (
            int(os.environ.get("DSV41_KEFF", "0")) or None
        )  # valid drafts per block when the block is padded (n = 1 + k rows, k > keff)
        self.stop_after = None  # None | 'verify' | 'accept': truncate the traced round (timing breakdown)
        # runtime override of the accept count (prompt feeding / teacher forcing): m = force if force >= 0 else the computed one
        rows, cols = tuple(md.shape)
        self._row_map = ttnn.ShardTensor2dMesh(
            md, dims=(0, None), mesh_shape=(rows, cols)
        )  # users sharded over the mesh rows
        self.force = ttnn.from_torch(
            torch.full((rows * U, 1), -1.0),
            device=md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self._row_map,
        )
        self._force_key = (
            torch.full((rows * U,), -1.0).numpy().tobytes()
        )  # (DSV41_HOSTOPT_FORCE) what the device buffer holds
        # per-row cap of the accept count (grammar masks, M2: a row whose offer the plugin cut at the first grammar-illegal draft must not accept the filler beyond it): only with DSV41_STRUCTURED_SPEC=1
        self.cap = None
        if struct_mask_on():
            self._cap_big = 99.0
            self.cap = ttnn.from_torch(
                torch.full((rows * U, 1), self._cap_big),
                device=md,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self._row_map,
            )
            self._cap_key = None

    def set_force(self, value):
        """Host: force m (accepted drafts) for the next replays; ``value`` a scalar (all users) or a [B] tensor (one per user, global order). value < 0 = normal operation."""
        rows = self.md.shape[0]
        v = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
        v = v.expand(rows * self.U) if v.numel() == 1 else v
        if hostopt.on("FORCE"):
            # DSV41_HOSTOPT_FORCE=1: the device buffer is only READ by the trace, so an unchanged value needs no host->device copy (the value is -1 in nearly every round)
            key = v.numpy().tobytes()
            if key == self._force_key:
                return
            self._force_key = key
        else:
            self._force_key = None  # (a copy the switch does not track: the next tracked call must upload)
        host = ttnn.from_torch(
            v.reshape(rows * self.U, 1).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self._row_map,
        )
        ttnn.copy_host_to_device_tensor(host, self.force)

    def set_cap(self, value=None):
        """Host: cap of the accept count per runner row ([B] list / tensor, global order; None = no cap), uploaded only when it changes."""
        if self.cap is None:
            return
        rows = self.md.shape[0]
        v = (
            torch.full((rows * self.U,), self._cap_big)
            if value is None
            else torch.as_tensor(value, dtype=torch.float32).reshape(-1)
        )
        key = v.numpy().tobytes()
        if key == self._cap_key:
            return
        self._cap_key = key
        host = ttnn.from_torch(
            v.reshape(rows * self.U, 1).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self._row_map,
        )
        ttnn.copy_host_to_device_tensor(host, self.cap)

    def _tap_append(self, taps, x):
        """Appends the hidden tap of the streams x (the unchunked verify loops). DSV41_SPEC_TAPMEAN: written straight into the bf16 hidden
        (every tap of a round takes the same path: the taps share x's shape and layout)."""
        if os.environ.get("DSV41_SPEC_TAPMEAN", "0") == "1":
            from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

            prev = taps[0].hidden if taps and isinstance(taps[0], _TapHidden) else None
            if (not taps or prev is not None) and _DF.tap_hidden_ok(x, prev, len(TAP_LAYERS)):
                taps.append(_TapHidden(_DF.tap_hidden(x, len(taps), prev, len(TAP_LAYERS))))
                return
            assert prev is None, "DSV41_SPEC_TAPMEAN: a later tap of the round fell back to the stock mean"
        taps.append(self._tap(x, raw=_tapcat_on()))

    def _tap(self, x, raw=False):
        """raw: the mean before its reshape (DSV41_SPEC_TAPCAT: ``_hidden`` reshapes, concatenates and casts the taps in one program)."""
        m = ttnn.mean(x, dim=2, keepdim=True)  # [T,1,1,D] fp32 mean over the 4 streams
        if raw:
            return m
        return ttnn.reshape(m, [1, 1, x.shape[0], x.shape[3]])

    def _chunk_sizes(self, T):
        """Row chunks (<= 32 rows: the mHC kernels / router / shared expert limit); only with DSV41_SPEC_ROWS=1 and T > 32."""
        if T <= 32 or os.environ.get("DSV41_SPEC_ROWS") != "1":
            return None
        assert T % 32 == 0, f"T={T} rows per mesh row: row-chunked verify needs a multiple of 32"
        return [32] * (T // 32)

    def _forward_chunked(self, T, tokens, sizes):
        """Verify body for T > 32 rows: streams as a list of 32-row chunks (see DSV41Layer.forward_chunks)."""
        offs = [32 * i for i in range(len(sizes))]
        xs, pres, taps = [], [], []
        for o in offs:
            x, pre = self.embedding.forward(ttnn.slice(tokens, [o, 0], [o + 32, 1]))
            xs.append(x)
            pres.append(ttnn.slice(self.embedding.pre, [o, 0, 0, 0], [o + 32, 1, 1, 4]))
        for lid, layer, st in self.layers:
            if lid in self.engram:
                xs = [
                    self.engram[lid].forward_v2(
                        xs[c], ttnn.slice(self.rows[lid], [0, 0, o, 0], [1, 1, o + 32, self.rows[lid].shape[3]])
                    )
                    for c, o in enumerate(offs)
                ]
            if lid in TAP_LAYERS:
                taps.append(ttnn.concat([self._tap(x) for x in xs], dim=2))
            xs, pres = layer.forward_chunks(xs, pres, self._states[st])
        logits = ttnn.concat([self.head.forward(xs[c], pres[c]) for c in range(len(xs))], dim=2)
        return logits, taps, xs

    # ---- sampled verify (adapter, tt/generator_vllm): the round split in three traces around the sampler -----------------------------------------------------------------------
    # Lossless speculative SAMPLING for point-mass drafts: the target's own sample s_j at every block position is drawn by the in-trace sampler (tt/device_sampler.py, every block row with its own
    # uniform), the device accept rule is unchanged (draft d_{j+1} accepted iff it EQUALS s_j: probability p_target(d_{j+1}), and the committed tokens are always the target's own samples).
    # ``forward_verify`` (trace A) = everything up to the head, ``forward_sampler`` (trace S) = the draw into ``a_in``, ``forward_tail`` (trace B) = accept / commit / draft over ``a_in``. A round
    # without sampled rows replays the single trace ``forward`` (greedy: no sampler cost).
    def alloc_sampled(self):
        """Persistent buffers of the split round, allocated BEFORE any trace capture: the sampled ids ``a_in`` (uint32 [rows*T,1], written by trace S, read by trace B) and the hand-off ``hidden`` taps
        [1,1,rows*T,15360] bf16 from trace A to trace B."""
        rows, cols = tuple(self.md.shape)
        T = self.U * self.n
        mp = ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(rows, cols))
        self.a_in = ttnn.from_torch(
            torch.zeros(rows * T, 1, dtype=torch.int32),
            device=self.md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mp,
        )
        self.hidden_buf = ttnn.from_torch(
            torch.zeros(1, 1, rows * T, 15360),
            device=self.md,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(2, None), mesh_shape=(rows, cols)),
        )
        self.mask_buf = None
        if struct_mask_on():
            self.alloc_mask()

    # ---- grammar mask (MODEL_MASK_NOTES.md) --------------------------------------------------------------------------------------------------------------------------------
    def alloc_mask(self):
        """Persistent packed grammar mask int32 [rows*T, 4040] (row = block row ``u * n + j`` of mesh row r at ``r * T + u * n + j``; bit b of word w = token 32 w + b allowed), sharded
        ``dims=(0, 1)``: every device holds its mesh row's T rows x the 505 words of its 16160-token vocab column. All ones (= no restriction) until the first upload. Allocated before any trace;
        updated in place (``set_mask``). Only the masked sampler trace (``forward_sampler(masked=True)``) reads it."""
        rows, cols = tuple(self.md.shape)
        T = self.U * self.n
        words = (MASK_VOCAB + 31) // 32
        assert words % cols == 0, f"{words} mask words do not split over {cols} columns"
        self._mask_map = ttnn.ShardTensor2dMesh(self.md, dims=(0, 1), mesh_shape=(rows, cols))
        self.mask_words = words
        self.mask_buf = ttnn.from_torch(
            torch.full((rows * T, words), -1, dtype=torch.int32),
            device=self.md,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self._mask_map,
        )
        self._mask_devs = ttnn.get_device_tensors(
            self.mask_buf
        )  # per-device views of the persistent buffer (row-major mesh order r * cols + c)
        self._mask_last = torch.full((rows * T, words), -1, dtype=torch.int32)  # what the device holds
        self.mask_stats = dict(calls=0, skipped=0, partial=0, full=0, shards=0, ms=0.0)
        self.mask_shifts = ttnn.from_torch(
            torch.arange(32, dtype=torch.int32),
            device=self.md,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )

    def _mask_upload_mode(self):
        """``diff`` (default): nothing is uploaded when the whole mask equals the one the device holds; ``full``: always the whole-buffer upload (legacy); ``part``: experimental per-device shard writes of the changed shards only (measured slower than the whole-buffer upload once more than ~15 of 32 shards change).
        ``DSV41_MASK_UPLOAD`` sets it; the file named by ``DSV41_MASK_UPLOAD_FILE`` (one word) overrides it live (A/B in one server, read every 0.5 s).
        """
        path = os.environ.get("DSV41_MASK_UPLOAD_FILE")
        if path:
            now = time.monotonic()
            c = self.__dict__.get("_mask_mode_cache")
            if c is None or now - c[0] > 0.5:
                try:
                    with open(path) as f:
                        w = f.read().strip().lower()
                except OSError:
                    w = ""
                c = self._mask_mode_cache = (now, w if w in ("diff", "full", "part") else None)
            if c[1]:
                return c[1]
        w = os.environ.get("DSV41_MASK_UPLOAD", "diff")
        return w if w in ("full", "part") else "diff"

    def _maskup_mode(self):
        """DSV41_SPECSO_MASKUP (default off): ``cq1`` writes the grammar mask on command queue 1 and records an event there; the round makes CQ 0 wait
        for it right before the masked sampler (trace S), so the write overlaps trace A instead of queuing behind it on CQ 0 (trace A never reads the
        mask buffer; the previous round's S finished before its B1 event returned). Anything else = the stock CQ 0 write. The file named by
        ``DSV41_SPECSO_MASKUP_SWITCH`` (one word) overrides it live (in-boot A/B, read every 0.5 s). Needs a second command queue, else off.
        """
        w = os.environ.get("DSV41_SPECSO_MASKUP", "0").strip().lower()
        path = os.environ.get("DSV41_SPECSO_MASKUP_SWITCH")
        if path:
            now = time.monotonic()
            c = self.__dict__.get("_maskup_cache")
            if c is None or now - c[0] > 0.5:
                try:
                    with open(path) as f:
                        v = f.read().strip().lower()
                except OSError:
                    v = ""
                c = self._maskup_cache = (now, v if v in ("cq1", "0", "off") else None)
            if c[1]:
                w = c[1]
        if w != "cq1":
            return None
        if self.__dict__.get("_maskup_cqs") is None:
            # ttnn has no Python query for the mesh's command-queue count: probe once with an event on CQ 1 (raises on a one-queue device; on a
            # two-queue device the extra event is a no-op marker)
            try:
                ttnn.record_event(self.md, 1)
                self._maskup_cqs = 2
            except Exception:  # noqa: BLE001  (one queue: stay on CQ 0)
                self._maskup_cqs = 1
        return 1 if self._maskup_cqs >= 2 else None

    def take_mask_event(self):
        """The CQ 1 event of the last mask write (DSV41_SPECSO_MASKUP=cq1), once; None when the write went to CQ 0 or nothing was written."""
        ev, self._mask_ev = self.__dict__.get("_mask_ev"), None
        return ev

    def set_mask(self, packed):
        """Host: upload ``packed`` int32 [rows*T, 4040] (``tt/grammar_mask.permute_to_runner`` layout) into the persistent buffer, in place (before the round that reads it).
        ``diff`` mode (``_mask_upload_mode``): the host keeps a copy of what the device holds; an identical mask uploads nothing, otherwise only the (mesh row, mesh column) shards that changed are
        written, each to its own device (a mask changes in the structured rows' mesh rows only, and only in the vocab columns whose allowed set moved); more than 3/4 of the shards changed = one
        whole-buffer upload."""
        rows, cols = tuple(self.md.shape)
        T = self.U * self.n
        packed = torch.as_tensor(packed)
        assert packed.dtype == torch.int32 and tuple(packed.shape) == (rows * T, self.mask_words), (
            packed.dtype,
            tuple(packed.shape),
        )
        packed = packed.contiguous()
        st = self.mask_stats
        t0 = time.perf_counter()
        st["calls"] += 1
        last = self._mask_last
        mode = self._mask_upload_mode()
        cq = self._maskup_mode()  # None = CQ 0 (stock)
        self._mask_ev = None
        if mode != "full" and last is not None and last.shape == packed.shape:
            if torch.equal(packed, last):
                st["skipped"] += 1
                st["ms"] += 1e3 * (time.perf_counter() - t0)
                return
            wc = self.mask_words // cols
            chg = (packed != last).reshape(rows, T, cols, wc).any(dim=3).any(dim=1)  # [rows, cols]
            sel = chg.nonzero().tolist()
            if mode == "part" and len(sel) * 4 <= rows * cols * 3:
                new = packed.reshape(rows, T, cols, wc)
                devs = self._mask_devs
                for r, c in sel:
                    h = ttnn.from_torch(new[r, :, c, :].contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
                    if cq is None:
                        ttnn.copy_host_to_device_tensor(h, devs[r * cols + c])
                    else:
                        ttnn.copy_host_to_device_tensor(h, devs[r * cols + c], cq_id=cq)
                if cq is not None:
                    self._mask_ev = ttnn.record_event(self.md, cq)
                    st["cq1"] = st.get("cq1", 0) + 1
                self._mask_last = packed.clone()
                st["partial"] += 1
                st["shards"] += len(sel)
                st["ms"] += 1e3 * (time.perf_counter() - t0)
                return
        host = ttnn.from_torch(
            packed,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=self._mask_map,
        )
        if cq is None:
            ttnn.copy_host_to_device_tensor(host, self.mask_buf)
        else:
            ttnn.copy_host_to_device_tensor(host, self.mask_buf, cq_id=cq)
            self._mask_ev = ttnn.record_event(self.md, cq)
            st["cq1"] = st.get("cq1", 0) + 1
        self._mask_last = packed.clone()
        st["full"] += 1
        st["shards"] += rows * cols
        st["ms"] += 1e3 * (time.perf_counter() - t0)

    def mask_bias(self):
        """Device: packed words -> fp32 bias [1,1,T,16160] (0.0 allowed, MASK_NEG disallowed) of this device's vocab column. Same unpack as the upstream sampler's grammar path (shift by arange(32), and 1)."""
        T = self.U * self.n
        w = self.mask_buf.shape[-1]
        packed = ttnn.reshape(self.mask_buf, (T, w, 1))
        bits = ttnn.bitwise_and(ttnn.bitwise_right_shift(packed, self.mask_shifts), 1)
        bits = ttnn.reshape(bits, (1, 1, T, w * 32))
        allowed = ttnn.typecast(ttnn.to_layout(bits, ttnn.TILE_LAYOUT), ttnn.float32)
        return ttnn.add(
            ttnn.multiply(allowed, -MASK_NEG), MASK_NEG
        )  # 1 * 1e30 - 1e30 == 0.0 exactly; 0 * 1e30 - 1e30 = -1e30

    # ---- DSV41_HOST1_SPLIT_A: trace A / the mono round in parts cut before each Engram layer ------------------------------------------------
    split_a = False  # set by SpecRunner while it compiles / captures / replays parted traces

    def split_ok(self):
        """The parted verify body covers the unchunked v2 Engram path with host rows only."""
        return (
            bool(self.engram)
            and getattr(self, "dev_rows", None) is None
            and not self.rows_shard
            and os.environ.get("DSV41_ENGRAM_V2") != "0"
            and self._chunk_sizes(self.U * self.n) is None
        )

    def _layer_rows(self, lid, T):
        """Rows of Engram layer ``lid`` from its own buffer: the ops ``_engram_rows`` runs on that layer's columns of the packed buffer."""
        r = self.rows_l[lid]
        rc = ttnn.reshape(r, [1, 1, T, r.shape[-1]])
        return ttnn.to_layout(ttnn.slice(rc, [0, 0, 0, 0], [1, 1, T, self.engram[lid].kin]), ttnn.TILE_LAYOUT)

    def _verify_body_staged(self):
        """``_verify_body`` as a generator that yields the layer id before each Engram layer (the caller ends one trace part there and uploads that
        layer's rows); a layer's rows are sliced right before it instead of at the top. Returns the body's (logits, taps, x, xs, tokens).
        """
        U, n = self.U, self.n
        T = U * n
        tokens, self.pos = _ctrl_split(self.ctrl, T)
        self.rows = {}
        states = {k: ss.build(self.pos) for k, ss in self.step_states.items()}
        taps = []
        x, pre = self.embedding.forward(tokens)
        dbg = getattr(self, "dbg_store", None) is not None or (
            os.environ.get("DSV41_DEBUG_LAYERS") == "1" and not getattr(self, "_dbg_done", False)
        )
        for lid, layer, st in self.layers:
            if getattr(self, "gate_mode", None):
                x, pre = self._gate_in(lid, x, pre)
            if lid in self.engram:
                yield lid
                self.rows[lid] = self._layer_rows(lid, T)
                x = self._engram_fwd(lid, x)
                if dbg:
                    self._dbg(f"engram {lid}", x)
            if lid in TAP_LAYERS:
                self._tap_append(taps, x)
            x, pre = layer.forward(x, pre, states[st], profile=getattr(self, "profile", None))
            if getattr(self, "gate_mode", None):
                self._gate_out(lid, layer)
            if dbg:
                self._dbg(f"layer {lid}", x)
        self._dbg_done = True
        logits = self.head.forward(x, pre)
        return logits, taps, x, None, tokens

    def verify_staged(self):
        """``forward_verify`` in parts (generator, see ``_verify_body_staged``)."""
        logits, taps, x, xs, tokens = yield from self._verify_body_staged()
        ttnn.copy(self._hidden(taps, x, xs), self.hidden_buf)
        self.logits = logits
        if SPEC2_DUMP:
            self.spec2_t = _spec2_topk(logits)
        return logits

    def forward_staged(self):
        """``forward`` (the mono round) in parts (generator, see ``_verify_body_staged``)."""
        logits, taps, x, xs, tokens = yield from self._verify_body_staged()
        return self._mono_tail(logits, taps, x, None, tokens)

    def forward_verify(self):
        """Trace A of the split round: verify block -> logits (kept for trace S) + hidden taps into ``hidden_buf``."""
        if self.split_a:
            return _drain(self.verify_staged())
        logits, taps, x, xs, tokens = self._verify_body()
        ttnn.copy(self._hidden(taps, x, xs), self.hidden_buf)
        self.logits = logits  # (kept alive: the input of the sampler trace)
        if SPEC2_DUMP:
            self.spec2_t = _spec2_topk(logits)
        return logits

    def forward_sampler(self, fast=False, masked=False):
        """``masked``: the grammar bias of ``mask_buf`` is added to the fp32 logits once, BEFORE the sampler (the shared top-32 / greedy argmax only see allowed tokens).
        Trace S of the sampled round: every block row draws its own token over the logits of trace A (tt/device_sampler.py, per-row parameters uploaded before the round; greedy rows = exact argmax)
        into ``a_in``, the ids of the accept rule of trace B."""
        logits = ttnn.add(self.logits, self.mask_bias()) if masked else self.logits
        if getattr(self.samp, "shared", False):  # (SharedSamplerAdapter: DSV41_SAMP_FIN writes a_in in place)
            tok = self.samp.run(logits, self.samp.params, fast, out=self.a_in)
        else:
            tok = self.samp.run(logits, self.samp.params, fast)
        if tok is not self.a_in:
            ttnn.copy(tok, self.a_in)

    # ---- spec2 Stage B (DSV41_SPEC2_SAMPLED; tt/spec2_stageb.py) ------------------------------------------------------------------------------------
    def forward_sampler_spec2(self):
        """Trace S of a flag-on sampled round: greedy rows get the exact argmax (as the stock trace S), sampled rows the token / block verification
        of their drafts against the drafter laws in the store (or target draws), written into ``a_in`` by one program (draft_kernels/s2_verify.cpp).
        """
        from models.demos.blackhole.deepseek_v41_flash.tt import spec2_dev as S2D

        logits = self.logits
        base = self._s2_greedy(logits)
        kw = {"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {}
        cv, ci = S2D.gather_cands(self.mesh_config, self.ccl, *S2D.local_cands(logits), **kw)
        S2D.verify(cv, ci, base, self.ctrl, self.s2, self.a_in, self.U, self.n)

    def _s2_greedy(self, logits):
        """Exact fp32 argmax of every row, uint32 RM [T,1]: the greedy tokens the stock trace S keeps for greedy rows."""
        T = self.U * self.n
        smp = self.samp
        if getattr(smp, "shared", False):
            b = smp._greedy_argpack(logits)
            if b is not None:
                return b
            smp = smp._greedy_helper
        g = ttnn.reshape(smp._greedy(logits, with_min=False)[2], [T, 1])
        return ttnn.to_layout(ttnn.typecast(g, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)

    def _s2_draft_ctx(self, fn):
        """Runs a drafting tail with the drafter's Stage B hook on (sampled-draft users draw from q, their laws go to the store) when this
        capture is a flag-on one."""
        if not getattr(self, "s2_live", False):
            return fn()
        self.drafter._s2 = self.s2
        try:
            return fn()
        finally:
            self.drafter._s2 = None

    def forward_tail1(self):
        """DSV41_SPLIT_TAIL=1, trace B1: accept + commit + the drafter's main-row write; ends with ``pack1`` = [a (T), m (U)] (uint32, one row per mesh row) so the host can read the accepted
        tokens while the drafter of trace B2 still runs. The bonus token / frontier the drafter continues from are kept in persistent buffers for B2.
        """
        T = self.U * self.n
        if self._b1fuse_ok():
            return self._tail1_fused()
        tokens, self.pos = _ctrl_split(self.ctrl, T)
        return self._accept_commit_draft(self.a_in, tokens, self.hidden_buf, None, phase=1)

    def _b1fuse_ok(self):
        """DSV41_SPLIT_B1FUSE=1 (default off, bit-identical; needs DSV41_SPEC_ACCEPT_FUSE + DSV41_SPEC_COMMIT_GATHER, a drafting round): trace B1 = ONE
        glue program (draft_fused.b1_glue) + the commit (+ the drafter's main-row write unless DSV41_SPLIT_TAIL_WM2 moved it to B2).
        """
        from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

        return (
            os.environ.get("DSV41_SPLIT_B1FUSE", "0") == "1"
            and os.environ.get("DSV41_SPEC_ACCEPT_FUSE", "0") == "1"
            and os.environ.get("DSV41_SPEC_COMMIT_GATHER", "0") == "1"
            and self.stop_after is None
            and self.draft_on
            and _DF.b1_ok(
                self.a_in,
                self.ctrl,
                self.force,
                self.cap,
                self.U,
                self.n,
                getattr(self, "t_keep", None),
                getattr(self, "f_keep", None),
            )
        )

    def _tail1_fused(self):
        """forward_tail1 with DSV41_SPLIT_B1FUSE: the stock phase-1 chain (slice / typecast / slice / reshape of ctrl, accept_glue, the t_keep / f_keep
        copies, reshape / reshape / concat of pack1) as one program; same commit index, same kept bonus token / frontier, same pack1 bytes.
        """
        from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

        U, n = self.U, self.n
        T = U * n
        if (
            getattr(self, "t_keep", None) is None
        ):  # (first call = the eager compile pass, before any trace exists: persistent buffers)
            self.t_keep, self.f_keep = _DF.b1_keep_alloc(self.md, U)
        i3, pack1 = _DF.b1_glue(self.a_in, self.ctrl, self.force, self.cap, U, n, self.keff, self.t_keep, self.f_keep)
        for _, layer, _ in self.layers:
            layer.attention._commit_idx = i3
        self.commit(i3)
        if self._wm2() not in ("1", "2"):
            self.pos = ttnn.reshape(ttnn.slice(self.ctrl, [0, 1], [T, 2]), [T])
            self.drafter.write_main_full(self.hidden_buf, self.pos, None)
        self.pack1 = pack1
        return pack1

    @staticmethod
    def _wm2():
        """DSV41_SPLIT_TAIL_WM2 (default 0): the drafter's main-row write moves from trace B1 to trace B2, so the host gets pack1 earlier and the write runs
        while the host loop does. 1 = the same ops in B2 (separate RoPE lookups); 2 = batched with the draft's lookup (``build_both``, the ops of the mono round).
        B2 reads ``hidden_buf`` and the ctrl positions: both are written only by the next round's trace A / upload, queued behind B2 on CQ 0.
        """
        return os.environ.get("DSV41_SPLIT_TAIL_WM2", "0")

    def forward_tail2(self):
        """DSV41_SPLIT_TAIL=1, trace B2: the draft of 5 tokens from the kept bonus token / frontier; ``pack2`` = [drafts (5U), confidence (5U)] (the host concatenates pack1 | pack2 = the layout of ``pack``)."""
        U = self.U
        wm2 = self._wm2()
        if wm2 in ("1", "2"):
            T = U * self.n
            pos = ttnn.reshape(ttnn.slice(self.ctrl, [0, 1], [T, 2]), [T])
            if hasattr(self.drafter, "pre_stream"):
                self.drafter.pre_stream(self.t_keep)  # (DSV41_FZD_EMBG)
            self.drafter.write_main_full(self.hidden_buf, pos, self.f_keep if wm2 == "2" else None)
        d, drafts = self._s2_draft_ctx(lambda: self.drafter.draft_full(self.t_keep, self.f_keep))
        self.draft_out = d
        self._spec2_draft(d)
        cq = getattr(self.drafter, "conf_q", None)
        from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF
        from models.demos.blackhole.deepseek_v41_flash.tt import fzd as _FZD

        if cq is not None and _FZD.on("PACK") and _DF.pack2_ok(drafts, cq):
            self.pack2 = _DF.pack2(drafts, cq)  # (DSV41_FZD_PACK: reshape + concat as one program)
            return self.pack2
        parts = [ttnn.reshape(drafts, [1, 5 * U])]
        if cq is not None:
            parts.append(cq)
        self.pack2 = ttnn.concat(parts, dim=1)
        return self.pack2

    def forward_tail(self):
        """Trace B of the split round: accept (rule of ``forward``) over the host-chosen ids ``a_in``, commit, drafter. Same ``pack`` as ``forward``."""
        T = self.U * self.n
        tokens, self.pos = _ctrl_split(self.ctrl, T)
        return self._s2_draft_ctx(lambda: self._accept_commit_draft(self.a_in, tokens, self.hidden_buf, None))

    def _hidden(self, taps, x, xs):
        if taps and isinstance(taps[0], _TapHidden):
            assert len(taps) == len(TAP_LAYERS) and all(
                isinstance(m, _TapHidden) and m.hidden is taps[0].hidden for m in taps
            )
            return taps[0].hidden
        if taps and _tapcat_on() and all(int(m.shape[1]) == 1 and int(m.shape[2]) == 1 for m in taps):
            # raw [T,1,1,D] taps of the unchunked verify loops (the chunked loop's taps are [1,1,T,D])
            from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

            if _DF.tap_concat_ok(taps):
                return _DF.tap_concat(taps)
            taps = [ttnn.reshape(m, [1, 1, int(m.shape[0]), int(m.shape[3])]) for m in taps]
        return ttnn.typecast(
            ttnn.concat(
                taps or [self._tap(x) if x is not None else ttnn.concat([self._tap(c) for c in xs], dim=2)] * 3, dim=3
            ),
            ttnn.bfloat16,
        )  # [1,1,T,15360]; partial-layer debug runs have no tap layers

    def _verify_body(self):
        U, n = self.U, self.n
        T = U * n
        tokens, self.pos = _ctrl_split(self.ctrl, T)
        self._engram_rows(T)
        states = {k: ss.build(self.pos) for k, ss in self.step_states.items()}
        taps = []
        sizes = self._chunk_sizes(T)
        if sizes is not None:
            self._states = states
            logits, taps, xs = self._forward_chunked(T, tokens, sizes)
            x = None
        else:
            xs = None
            x, pre = self.embedding.forward(tokens)
            dbg = getattr(self, "dbg_store", None) is not None or (
                os.environ.get("DSV41_DEBUG_LAYERS") == "1" and not getattr(self, "_dbg_done", False)
            )
            for lid, layer, st in self.layers:
                if getattr(self, "gate_mode", None):
                    x, pre = self._gate_in(lid, x, pre)
                if lid in self.engram:
                    x = self._engram_fwd(lid, x)
                    if dbg:
                        self._dbg(f"engram {lid}", x)
                if lid in TAP_LAYERS:
                    self._tap_append(taps, x)
                x, pre = layer.forward(x, pre, states[st], profile=getattr(self, "profile", None))
                if getattr(self, "gate_mode", None):
                    self._gate_out(lid, layer)
                if dbg:
                    self._dbg(f"layer {lid}", x)
            self._dbg_done = True
            logits = self.head.forward(x, pre)
        return logits, taps, x, xs, tokens

    def forward(self):
        if self.split_a:
            return _drain(self.forward_staged())
        U, n = self.U, self.n
        T = U * n
        tokens, self.pos = _ctrl_split(self.ctrl, T)
        self._engram_rows(T)
        states = {k: ss.build(self.pos) for k, ss in self.step_states.items()}
        taps = []
        sizes = self._chunk_sizes(T)
        if sizes is not None:
            self._states = states
            logits, taps, xs = self._forward_chunked(T, tokens, sizes)
            x = None
        else:
            x, pre = self.embedding.forward(tokens)
            dbg = getattr(self, "dbg_store", None) is not None or (
                os.environ.get("DSV41_DEBUG_LAYERS") == "1" and not getattr(self, "_dbg_done", False)
            )
            for lid, layer, st in self.layers:
                if getattr(self, "gate_mode", None):
                    x, pre = self._gate_in(lid, x, pre)
                if lid in self.engram:
                    x = self._engram_fwd(lid, x)
                    if dbg:
                        self._dbg(f"engram {lid}", x)
                if lid in TAP_LAYERS:
                    self._tap_append(taps, x)
                x, pre = layer.forward(x, pre, states[st], profile=getattr(self, "profile", None))
                if getattr(self, "gate_mode", None):
                    self._gate_out(lid, layer)
                if dbg:
                    self._dbg(f"layer {lid}", x)
            self._dbg_done = True
            logits = self.head.forward(x, pre)
        return self._mono_tail(logits, taps, x, (xs if sizes is not None else None), tokens)

    def _mono_tail(self, logits, taps, x, xs, tokens):
        """The mono round after the verify body: greedy argmax of every row, accept, commit, draft."""
        if getattr(self, "dbg_store", None) is not None:
            self.dbg_logits = logits  # (A/B comparison: kept for the host argmax cross-check)
        a = self.head.sample_global(
            logits, self.mesh_config, self.ccl
        )  # [T,1] uint32 RM: argmax of every row (a round with sampled rows runs trace A / S / B instead)
        # top-2 logits of every row (per column shard, all-gathered): near-tie evidence for exactness analysis, read only on request
        # (DSV41_SPEC_TOP2=1 only: a top-k over the 129,280-wide logits on ONE core + an all-gather, ~2.4 ms of a ~62 ms round, read only by the demo's near-tie diagnostics)
        if TOP2:
            t2 = ttnn.topk(logits, k=2, dim=-1, largest=True, sorted=True)[0]  # [1,1,T,2] fp32 per column shard
            self.top2 = self.mesh_config.allgather(t2, self.ccl, axis=1, dim=3)  # [1,1,T,2*cols]
        else:
            self.top2 = None
        if self.stop_after == "verify":  # timing breakdown only
            return a
        return self._accept_commit_draft(a, tokens, None, logits, taps=taps, x=x, xs=xs)

    def _accept_commit_draft(self, a, tokens, hidden, logits, taps=None, x=None, xs=None, phase=None):
        U, n = self.U, self.n
        T = U * n
        # ---- accept ----
        rm = ttnn.ROW_MAJOR_LAYOUT
        fused = None
        if (
            os.environ.get("DSV41_SPEC_ACCEPT_FUSE", "0") == "1"
            and self.stop_after is None
            and os.environ.get("DSV41_SPEC_COMMIT_GATHER", "0") == "1"
        ):
            from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF

            if _DF.accept_ok(a, tokens, self.pos, self.force, self.cap, U, n):
                # (idx3, m, t, f) of the chain below in one program
                fused = _DF.accept_glue(a, tokens, self.pos, self.force, self.cap, U, n, self.keff)
        if fused is not None:
            idx3, m_u32, t_u32, f_i32 = fused
            return self._commit_draft(
                a, hidden, logits, taps, x, xs, phase, lambda: idx3, lambda: m_u32, lambda: t_u32, lambda: f_i32
            )
        f32 = lambda t, shape: ttnn.to_layout(ttnn.typecast(ttnn.reshape(t, shape), ttnn.float32), ttnn.TILE_LAYOUT)
        a2 = ttnn.typecast(ttnn.reshape(a, [U, n]), ttnn.float32)  # RM [U,n]
        x2 = ttnn.typecast(ttnn.reshape(tokens, [U, n]), ttnn.float32)
        col = lambda t, j: ttnn.to_layout(ttnn.slice(t, [0, j], [U, j + 1]), ttnn.TILE_LAYOUT)  # [U,1] tile
        c, mcount = None, None
        if n > 1 and os.environ.get("DSV41_SPEC_ACCEPT_VEC", "0") == "1":
            # all n - 1 comparisons at once: eq of the shifted columns, cumulative product (leading run of matches), sum = accept count (same 0/1 fp32 values as the per-column chain)
            e = ttnn.eq(
                ttnn.to_layout(ttnn.slice(a2, [0, 0], [U, n - 1]), ttnn.TILE_LAYOUT),
                ttnn.to_layout(ttnn.slice(x2, [0, 1], [U, n]), ttnn.TILE_LAYOUT),
            )
            mcount = ttnn.sum(ttnn.cumprod(e, dim=1), dim=1, keepdim=True)
        for j in range(n - 1 if mcount is None else 0):
            e = ttnn.eq(col(a2, j), col(x2, j + 1))  # draft d_{j+1} (input of row j+1) == argmax of row j
            c = e if c is None else ttnn.multiply(c, e)
            mcount = c if mcount is None else ttnn.add(mcount, c)
        if mcount is None:
            mcount = ttnn.multiply(col(a2, 0), 0.0)
        if (
            self.keff is not None
        ):  # padded verify block (rows beyond keff are filler on the T=16/32 fast paths): never accept more than keff drafts
            mcount = ttnn.minimum(mcount, float(self.keff))
        if self.cap is not None:
            mcount = ttnn.minimum(mcount, self.cap)
        mcount = ttnn.where(ttnn.ge(self.force, 0.0), self.force, mcount)
        onehot = ttnn.eq(
            ttnn.repeat(mcount, [1, n]), ttnn.repeat(self.arange_n, [U, 1])
        )  # [U,n] fp32 tile: 1 at j == m
        t_next = ttnn.sum(
            ttnn.multiply(onehot, ttnn.to_layout(a2, ttnn.TILE_LAYOUT)), dim=1, keepdim=True
        )  # [U,1] = a_m
        pos2 = ttnn.typecast(ttnn.reshape(self.pos, [U, n]), ttnn.float32)
        base = col(pos2, 0)
        f_next = ttnn.add(base, mcount)  # frontier = position of the input row whose argmax is the new bonus token
        if self.stop_after == "accept":
            return t_next
        # ---- commit compressor state, write main_kv of the n rows, draft ----
        u32 = lambda t: ttnn.typecast(
            ttnn.to_layout(t, rm), ttnn.uint32
        )  # noqa: E731  [U,1] fp32 tile -> uint32 row-major
        return self._commit_draft(
            a,
            hidden,
            logits,
            taps,
            x,
            xs,
            phase,
            idx3=lambda: ttnn.repeat(
                ttnn.reshape(u32(mcount), [U, 1, 1]), [1, 1, 1024]
            ),  # block index m[u] on every lane
            m_u32=lambda: u32(mcount),
            t_u32=lambda: u32(t_next),
            f_i32=lambda: ttnn.reshape(ttnn.typecast(ttnn.to_layout(f_next, rm), ttnn.int32), [U, 1]),
            oh3=lambda: ttnn.reshape(ttnn.to_layout(onehot, rm), [U, n, 1]),
        )

    def _commit_draft(self, a, hidden, logits, taps, x, xs, phase, idx3, m_u32, t_u32, f_i32, oh3=None):
        """Commit, write_main and draft of a spec round from the accept step's outputs, each a thunk (the stock chain builds every one where it
        is used; the fused accept step hands back finished tensors)."""
        U, n = self.U, self.n
        T = U * n
        if os.environ.get("DSV41_SPEC_COMMIT_GATHER", "0") == "1":
            i3 = idx3()  # [U,1,1024] uint32
            for _, layer, _ in self.layers:
                layer.attention._commit_idx = i3
            self.commit(i3)
        else:
            self.commit(oh3())
        if hidden is None:
            hidden = self._hidden(taps, x, xs)
        dr = self.drafter
        f = f_i32()
        if not (
            phase == 1 and self.draft_on and self._wm2() in ("1", "2")
        ):  # (DSV41_SPLIT_TAIL_WM2: written in trace B2)
            dr.write_main_full(
                hidden, self.pos, f if (self.draft_on and phase is None) else None
            )  # the drafter's RoPE lookups of the verify rows and the draft rows are batched (phase 1 of the split tail: separate, the batched draft state would not survive the trace boundary)
        if (
            not self.draft_on
        ):  # k = 0 'plain' round without drafting (adaptive scheduler's no-spec mode): rings stay current, pack = [a (T), m (U)]
            m = m_u32()
            self.pack = ttnn.concat([ttnn.reshape(a, [1, T]), ttnn.reshape(m, [1, U])], dim=1)
            if logits is not None:
                self.logits = logits
            return self.pack
        t = t_u32()  # [U,1]
        if phase == 1:
            if (
                getattr(self, "t_keep", None) is None
            ):  # (first call = the eager compile pass, before any trace exists: persistent buffers)
                self.t_keep, self.f_keep = ttnn.clone(t), ttnn.clone(f)
            else:
                ttnn.copy(t, self.t_keep)
                ttnn.copy(f, self.f_keep)
            m = m_u32()
            self.pack1 = ttnn.concat([ttnn.reshape(a, [1, T]), ttnn.reshape(m, [1, U])], dim=1)
            return self.pack1
        d, drafts = dr.draft_full(t, f)  # drafts [5U,1] uint32 block-index-major
        self.draft_out = d
        self._spec2_draft(d)
        m = m_u32()  # [U,1]
        parts = [ttnn.reshape(a, [1, T]), ttnn.reshape(m, [1, U]), ttnn.reshape(drafts, [1, 5 * U])]
        cq = getattr(dr, "conf_q", None)
        if cq is not None:  # + confidence head: 65535 * sigmoid(logit) of the 5 drafts per user (drafts' row order)
            parts.append(cq)
        self.pack = ttnn.concat(parts, dim=1)
        if logits is not None:
            self.logits = logits
        return self.pack

    def _spec2_draft(self, d):
        """DSV41_SPEC2_DUMP: top-32 of the 5 markov steps' biased logits, rows block-index-major like the drafts."""
        if not SPEC2_DUMP:
            return
        lgs = d.get("logits") or []
        if len(lgs) != 5 or int(lgs[0].shape[2]) != self.U:
            raise RuntimeError(
                "DSV41_SPEC2_DUMP needs the drafter's per-step logits of all users: DSV41_DRAFT_MCHAIN=0 and DSV41_DRAFT_MADD=0 (both bit-identical"
                " toggles), and at most 6 users per mesh row (no ChunkedDrafter)"
            )
        self.spec2_d = _spec2_topk(ttnn.concat(lgs, dim=2))

    def commit(self, onehot=None):
        for _, layer, _ in self.layers:
            layer.attention.commit(onehot)
