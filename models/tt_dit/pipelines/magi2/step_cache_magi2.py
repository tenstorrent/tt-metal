# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Step caching (DBCache, cache-dit style) for the MAGI-2 preview DiT.

Each denoising step runs the first `Fn_compute_blocks` layers and measures how much the change they make to the hidden
state (the Fn residual) moved since the last computed step (relative mean L1). Below the threshold the middle layers
are skipped and the change they made on the last computed step is added instead (TaylorSeer: extrapolated from the
last computed steps); the last `Bn_compute_blocks` layers always run. Decisions are `utils.dbcache.DBCacheContext`'s.

The preview runs the CFG pair (conditional and unconditional) and the video and audio tokens in one forward, so a step
skips the middle layers for all of them or for none. The difference is measured separately for the conditional and
unconditional video and audio rows, and a step caches only when each is below its threshold (audio has its own,
`audio_residual_diff_threshold`): the 250 audio rows would not register in one mean over 58k video rows.

The buffers (the last Fn residual and the residual forecaster: 1 + (2 * TaylorSeer order + 1) hidden-state copies, each
88 MB per chip at the production size) are made at the start of a preview run and freed at its end. With a traced
preview (`Magi2PreviewTransformer.trace`) each layer range runs untraced once, then as its own captured trace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import torch
from loguru import logger

import ttnn

from ...utils.dbcache import DBCacheConfig, DBCacheContext
from ...utils.tracing import Tracer

# The rows a difference is measured over, per CFG sequence (the pair's first sequence is the conditional one).
CATEGORIES = ("cond_video", "cond_audio", "uncond_video", "uncond_audio")


@dataclass(frozen=True)
class PreviewCacheConfig:
    """The preview's step caching: `dbcache` (Fn / Bn layers, video threshold, warmup, caps, TaylorSeer order) and
    `audio_residual_diff_threshold` for the audio rows (None: the video threshold)."""

    dbcache: DBCacheConfig = field(default_factory=DBCacheConfig)
    audio_residual_diff_threshold: float | None = None

    def __post_init__(self) -> None:
        a = self.audio_residual_diff_threshold
        if a is not None and a <= 0:
            raise ValueError(f"audio_residual_diff_threshold must be > 0 or None, got {a}")

    def replace(self, **changes) -> PreviewCacheConfig:
        """A copy with `changes`: fields of this class or of `dbcache`."""
        own = {k: changes.pop(k) for k in list(changes) if k in ("dbcache", "audio_residual_diff_threshold")}
        cfg = replace(self, **own)
        return replace(cfg, dbcache=cfg.dbcache.replace(**changes)) if changes else cfg

    @property
    def audio_threshold(self) -> float:
        a = self.audio_residual_diff_threshold
        return self.dbcache.residual_diff_threshold if a is None else a

    def strify(self) -> str:
        s = self.dbcache.strify()
        return s if self.audio_residual_diff_threshold is None else f"{s}_A{self.audio_residual_diff_threshold}"


class _Forecaster:
    """The middle layers' residual of the computed steps and its forecast on cached steps (TaylorSeer of `order`
    finite-difference derivatives; order 0 reuses the last residual). Keeps 2 * order + 1 buffers: the current
    derivatives 0..order and the previous step's 0..order - 1 (the next derivative needs only those)."""

    def __init__(self, order: int, alloc):
        self.order = order
        self.cur = [alloc() for _ in range(order + 1)]
        self.prev = [alloc() for _ in range(order)]
        self.reset()

    def reset(self) -> None:
        self.valid_cur = self.valid_prev = 0
        self.last_step: int | None = None

    @property
    def buffers(self) -> list[ttnn.Tensor]:
        return [*self.cur, *self.prev]

    def begin(self, hidden: ttnn.Tensor) -> None:
        """Before a computed step's middle layers: keeps their input (in the buffer its residual goes to)."""
        k = self.order
        free = [*self.prev, *self.cur[k:]]
        self.prev, self.cur = self.cur[:k], free
        self.valid_prev = min(self.valid_cur, k)
        ttnn.copy(hidden, self.cur[0])

    def end(self, out: ttnn.Tensor, step: int) -> None:
        """After them: residual = out - input, then the derivatives over the steps since the last computed one."""
        ttnn.subtract(out, self.cur[0], output_tensor=self.cur[0])
        valid = 1
        window = step - self.last_step if self.last_step is not None else 0
        for i in range(self.order):
            if self.valid_prev <= i or window <= 0:
                break
            ttnn.subtract(self.cur[i], self.prev[i], output_tensor=self.cur[i + 1])
            ttnn.multiply_(self.cur[i + 1], 1.0 / window)
            valid = i + 2
        self.valid_cur, self.last_step = valid, step

    def apply(self, hidden: ttnn.Tensor, step: int) -> ttnn.Tensor:
        """hidden + the forecast residual at `step`."""
        assert self.valid_cur > 0 and self.last_step is not None
        out = ttnn.add(hidden, self.cur[0])
        elapsed = step - self.last_step
        for i in range(1, self.valid_cur):
            term = ttnn.multiply(self.cur[i], float(elapsed**i) / math.factorial(i))
            ttnn.add_(out, term)
            ttnn.deallocate(term)
        return out


class PreviewStepCache:
    """DBCache for one preview run (`Magi2PreviewTransformer.forward_cfg` / `forward` with `step_cache`): `begin`
    makes the buffers for a sequence (pair), each forward calls `run` in place of the layer stack, `release` frees
    them. `summary()` reports the cached steps and the measured differences."""

    def __init__(self, config: PreviewCacheConfig, num_layers: int):
        db = config.dbcache
        if db.Fn_compute_blocks + db.Bn_compute_blocks >= num_layers:
            raise ValueError(f"Fn + Bn ({db.Fn_compute_blocks} + {db.Bn_compute_blocks}) must be below the "
                             f"{num_layers} layers")  # fmt: skip
        self.config, self.num_layers = config, num_layers
        self.context = DBCacheContext(db, name="magi2_preview", num_branches=1)
        self._seq = None
        self._prev_fn: ttnn.Tensor | None = None
        self._forecaster: _Forecaster | None = None
        self._cats: ttnn.Tensor | None = None
        self._reduce = None
        self._mesh = None
        self._trace = False
        self._tracers: dict[tuple[int, int], Tracer] = {}  # a traced preview: per layer range, for the sequence run
        self._captured: set[tuple[int, int]] = set()
        self.step_diffs: dict[int, dict[str, float]] = {}
        self.cached: list[bool] = []

    # ------------------------------------------------------------------ lifecycle
    def begin(self, model, seq) -> None:
        """Start a run of `model` on `seq` (a PreviewSequence or PreviewSequencePair): the buffers, made now (before
        the run's transient buffers)."""
        self.release()
        self._trace = model.trace
        lay = model.layout
        seqs = seq.seqs if hasattr(seq, "seqs") else (seq,)
        rows = sum(q.padded for q in seqs) // lay.sp
        local = model.row_split(seq)
        if local:
            rows //= lay.tp
        width = model.keep_cols.shape[-1]
        shape = ttnn.Shape([1, 1, rows, width])

        def alloc():
            return ttnn.empty(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, lay.mesh_device, ttnn.DRAM_MEMORY_CONFIG)

        self._prev_fn = alloc()
        self._forecaster = _Forecaster(self.config.dbcache.taylorseer_order, alloc)
        self._cats = self._categories(lay, seq, local)
        self._reduce = ttnn.init_device_compute_kernel_config(
            lay.mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        )
        self._seq, self._mesh = seq, lay.mesh_device
        self.context.reset()
        self.step_diffs, self.cached = {}, []
        n = 2 + 2 * self.config.dbcache.taylorseer_order
        logger.info(f"preview step cache {self.config.strify()}: {n} buffers [{rows}, {width}] bf16 per chip "
                    f"({n * rows * width * 2 / 2**20:.0f} MiB)")  # fmt: skip

    def release(self) -> None:
        for tracer in self._tracers.values():
            tracer.release_trace()
        self._tracers, self._captured = {}, set()
        tensors = [self._prev_fn, self._cats, *(self._forecaster.buffers if self._forecaster else [])]
        for t in tensors:
            if t is not None:
                ttnn.deallocate(t)
        self._prev_fn = self._forecaster = self._cats = self._seq = None

    @staticmethod
    def _categories(lay, seq, local: bool) -> ttnn.Tensor:
        """[1, 1, rows, 4] fp32, the 0/1 masks of CATEGORIES on each device's rows of the layers' hidden state: the
        noisy video and audio rows of each sequence (not the text or reference-image rows)."""
        sp = lay.sp
        seqs = seq.seqs if hasattr(seq, "seqs") else (seq,)
        parts = []  # per sequence [sp, rows per device, 4], in the pair's device order
        for q, half in zip(seqs, ("cond", "uncond")):
            pos = torch.arange(q.padded).view(sp, -1)
            part = torch.zeros(*pos.shape, len(CATEGORIES))
            for j, name in enumerate(CATEGORIES):
                h, m = name.split("_")
                lo, hi = (0, q.n_video) if m == "video" else (q.n_video, q.n_video + q.n_audio)
                if h == half:
                    part[..., j] = ((pos >= lo) & (pos < hi)).float()
            parts.append(part)
        cats = torch.cat(parts, dim=1).reshape(1, 1, -1, len(CATEGORIES))
        t = lay.rows(cats, dtype=ttnn.float32)
        if not local:
            return t
        out = lay.rows_local(t)
        ttnn.deallocate(t)
        return out

    # ------------------------------------------------------------------ step
    def run(self, model, h: ttnn.Tensor, seq, logical_n, *, local: bool) -> ttnn.Tensor:
        """The layers of one step on the first layer's input h (freed here): the leading layers, then the middle
        ones or the forecast of their residual, then the trailing ones."""
        assert seq is self._seq, "begin(model, seq) first"
        db, block = self.config.dbcache, model.block
        fn, end = db.Fn_compute_blocks, self.num_layers - db.Bn_compute_blocks
        ctx = self.context
        ctx.mark_step_begin()
        step = ctx.current_step

        kept: set[int] = set()  # tensors a capture kept as its input buffer (not to be freed)

        def layers(x, a, b) -> tuple[ttnn.Tensor, bool]:
            """Layers [a, b) on x -> (output, whether a trace owns it). Traced preview: each range runs untraced
            once (its programs and per-shape constants), then as a captured trace, which keeps the input it was
            captured with as its input buffer."""
            def run(t):
                return block(t, seq.rope, seq.masks, logical_n, local=local, keep_local=local, start=a, end=b)

            if not self._trace:
                return run(x), False
            tracer = self._tracers.get((a, b))
            if tracer is None:
                self._tracers[(a, b)] = Tracer(run, device=self._mesh, prep_run=False)
                return run(x), False
            if (a, b) not in self._captured:  # this call captures
                self._captured.add((a, b))
                kept.add(id(x))
            return tracer(x, tracer_blocking_execution=False), True

        def head_input(x: ttnn.Tensor) -> ttnn.Tensor:
            """The head's input as the layers read it: a trace's input buffer (x itself, allocated after a capture,
            may be overwritten by the replay)."""
            tracer = self._tracers.get((0, fn)) if self._trace else None
            return tracer.inputs[0] if tracer is not None and (0, fn) in self._captured else x

        def free(t: ttnn.Tensor, traced: bool) -> None:
            if not traced and id(t) not in kept:
                ttnn.deallocate(t)

        gate = ctx.gate(0)
        hidden, hidden_traced = layers(h, 0, fn)
        if self._trace:
            # the statistics the head left for layer Fn are its trace's scratch: the body computes its own
            block.drop_pending_stats(fn)
        fn_res = ttnn.subtract(hidden, head_input(h)) if gate != "cache" else None
        free(h, False)

        if gate == "dynamic":
            diffs = self._diffs(fn_res)
            self.step_diffs[step] = diffs
            thr, athr = db.residual_diff_threshold, self.config.audio_threshold
            # every category against its threshold, as one number against the video threshold
            audio_scale = thr / athr
            scaled = [d * (audio_scale if k.endswith("audio") else 1.0) for k, d in diffs.items() if d is not None]
            worst = max(scaled, default=math.inf)
            cache = ctx.decide(0, worst)
        else:
            cache = gate == "cache"
        self.cached.append(cache)

        if cache:
            ctx.add_cached_step(0)
            block.drop_pending_stats(fn)  # layer 0's statistics for layer Fn (they hold its input)
            block.drop_pending_stats(end)  # the last computed step's for the first trailing layer
            out, out_traced = self._forecaster.apply(hidden, step), False
            free(hidden, hidden_traced)
            if fn_res is not None:
                ttnn.deallocate(fn_res)
        else:
            ttnn.copy(fn_res, self._prev_fn)
            ttnn.deallocate(fn_res)
            self._forecaster.begin(hidden)
            out, out_traced = layers(hidden, fn, end)
            free(hidden, hidden_traced)
            self._forecaster.end(out, step)
            ctx.add_computed_step(0)
        if end < self.num_layers:
            if self._trace:
                block.drop_pending_stats(end)
            tail, tail_traced = layers(out, end, self.num_layers)
            free(out, out_traced)
            out, out_traced = tail, tail_traced
        if out_traced:  # the caller frees the output; a trace's output buffer is the trace's
            out = ttnn.clone(out)
        if self._trace:
            block.drop_pending_stats(fn)  # statistics a capture left (a replay does not consume them)
            block.drop_pending_stats(end)
        logger.debug(f"preview step {step}: {'cached' if cache else 'computed'} (gate {gate}, "
                     f"diffs {self.step_diffs.get(step)})")  # fmt: skip
        return out

    def _diffs(self, fn_res: ttnn.Tensor) -> dict[str, float | None]:
        """Per category: sum |fn_res - prev| / sum |prev| over its rows (None for a category without rows)."""
        cfg = self._reduce
        d = ttnn.subtract(fn_res, self._prev_fn)
        ad = ttnn.abs(d)
        ttnn.deallocate(d)
        change = ttnn.sum(ad, dim=3, keepdim=True, compute_kernel_config=cfg)
        ttnn.deallocate(ad)
        ap = ttnn.abs(self._prev_fn)
        size = ttnn.sum(ap, dim=3, keepdim=True, compute_kernel_config=cfg)
        ttnn.deallocate(ap)
        totals = []  # change, size: per category, summed over the mesh
        for rs in (change, size):
            rs32 = ttnn.typecast(rs, ttnn.float32)
            ttnn.deallocate(rs)
            per = ttnn.multiply(rs32, self._cats)
            ttnn.deallocate(rs32)
            col = ttnn.sum(per, dim=2, keepdim=True, compute_kernel_config=cfg)  # [1, 1, 1, 4]
            ttnn.deallocate(per)
            host = ttnn.to_torch(col, mesh_composer=ttnn.ConcatMeshToTensor(self._mesh, dim=0)).double()
            ttnn.deallocate(col)
            # devices holding replicas of rows count them alike in both sums: the ratio holds
            totals.append(host.reshape(-1, host.shape[-1])[:, : len(CATEGORIES)].sum(dim=0))
        change, size = totals
        return {k: (float(change[j] / size[j]) if size[j] > 0 else None) for j, k in enumerate(CATEGORIES)}

    # ------------------------------------------------------------------ reporting
    def summary(self) -> dict:
        cached = [i for i, c in enumerate(self.cached) if c]
        return {
            "config": self.config.strify(),
            "steps": len(self.cached),
            "computed": len(self.cached) - len(cached),
            "cached_steps": cached,
            "diffs": {s: {k: (round(v, 4) if v is not None else None) for k, v in d.items()}
                      for s, d in self.step_diffs.items()},
        }  # fmt: skip
