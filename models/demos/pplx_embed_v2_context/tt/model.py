# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Full pplx-embed-v2-context-0.6b model on TTNN (HF `PplxContextualModel` forward + `_pool` + int8).

    token embedding --(image features merged at the image-token rows)--> 12-layer text stack
    (3D MRoPE positions) -> final norm -> span pooling -> contextual projection -> round(tanh * 127)

Usage
  model = PplxContextualModelTT.from_pretrained(device)
  feats = <HF prepare_inputs(documents, task) or prepare_images(images)>   (host, HF code)
  inputs = model.prepare(feats, task)            # host: pad, positions, pooling masks, upload
  out = model(inputs, normalize=False)           # device only
  vectors = model.to_torch(out, inputs)          # list of [chunks, 1024] per row (the only readback)

Host boundary (`prepare`): input ids, attention mask, 3D positions, chunk spans and image patches
come from HF's own input prep (`PplxContextualModel.prepare_inputs` / `prepare_images`, see
demo/embedding_model.py). `prepare` only pads and uploads them and builds index tables:
  positions   text: arange on all three axes (HF passes no position_ids, so Qwen3_5TextModel uses
              arange); images: the [3, B, L] position_ids from ImageEncodingConfig.prepare (native
              MRoPE grid positions; separators between bands sit at half-integer row/column centres).
              Every position is a multiple of 0.5, so the rotary tables are built at half-step
              resolution and gathered at index 2 * position (exact, see `half_step_rope`).
  pool plan   0/1 span masks + 1 / span length (tt/pooling.py); a query row is the span [0, n).
  merge plan  which packed rows take the token embedding and which take image features (HF
              `masked_scatter`: the k-th image token in row-major order gets the k-th merged
              vision token).

Device forward (`forward`), no host op or torch call inside:
  vision tower (tt/vision) -> image features [1, 1, n_pad / 4, 1024] fp32
  embedding [1, 1, B*S_pad, 1024] fp32; image rows replaced by slicing + concatenation (exact)
  cos/sin gathered from the half-step tables; TextModel layers + final norm -> hidden fp32
  text: pool(hidden) -> project; image: project(hidden) -> pool (HF order); then quantize
  output [1, B, C_pad, 1024] fp32 (int8 values; L2-normalized when normalize=True)
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, replace

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import TILE, PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.pooling import EmbeddingHead, PoolPlan, build_pool_plan
from models.demos.pplx_embed_v2_context.tt.rope import (
    RotaryEmbedding,
    RotaryEmbeddingConfig,
    inv_freq,
    mrope_axis_of_frequency,
)
from models.demos.pplx_embed_v2_context.tt.text_model import TextInputs, TextModel, build_text_inputs
from models.demos.pplx_embed_v2_context.tt.vision.config import (
    VisionPrecisionConfig,
    load_vision_config,
    load_vision_state_dict,
)
from models.demos.pplx_embed_v2_context.tt.vision.inputs import VisionInputs
from models.demos.pplx_embed_v2_context.tt.vision.vision_model import VisionModel
from models.demos.pplx_embed_v2_context.tt.weights import load_text_config, load_text_state_dict, resolve_snapshot

TASKS = ("query", "document", "image")
# Metal trace for text forwards. PPLX_TRACE=0 disables it (eager forward, e.g. for per-op profiling).
TRACE_DEFAULT = os.environ.get("PPLX_TRACE", "1") != "0"
# split / twin batches run inside ONE trace of this model (fast rows + twin rows + concat); 0 = the twin runs
# eagerly beside the fast trace
TWIN_TRACE = os.environ.get("PPLX_TWIN_TRACE", "1") == "1"


HP_SDPA = os.environ.get("PPLX_HP_SDPA", "1") == "1"  # SDPA HiFi2 on short-span batches (tt/attention.py)


def _walk_inputs(obj, prefix=""):
    """(path, ttnn.Tensor) pairs and the hashable host-side signature of a per-call inputs dataclass tree."""
    tensors, sig = [], []
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        path = prefix + f.name
        if isinstance(v, ttnn.Tensor):
            tensors.append((path, v))
            sig.append((path, "T", tuple(v.shape), str(v.dtype), str(v.layout)))
        elif isinstance(v, (list, tuple)) and v and all(isinstance(t, ttnn.Tensor) for t in v):
            for i, t in enumerate(v):
                tensors.append((f"{path}[{i}]", t))
                sig.append((f"{path}[{i}]", "T", tuple(t.shape), str(t.dtype), str(t.layout)))
        elif dataclasses.is_dataclass(v) and not isinstance(v, type):
            t2, s2 = _walk_inputs(v, path + ".")
            tensors += t2
            sig += s2
        elif isinstance(v, torch.Tensor):
            #: host tensors (chunk_mask) by CONTENT; torch hashes tensors by id, so any
            # caller preparing fresh features per call (every real use; queries' torch.ones chunk_mask) never matched a
            # trace and paid eager + capture on every call (robust q:8x512 'traces 2' after 2 reps).
            sig.append((path, "H", tuple(v.shape), str(v.dtype), hash(v.detach().cpu().contiguous().numpy().tobytes())))
        else:
            try:
                hash(v)
                sig.append((path, v))
            except TypeError:
                sig.append((path, repr(v)))
    return tensors, tuple(sig)


def _rebuild(obj, new, prefix=""):
    """Copy of the dataclass tree with every device tensor replaced by new[path]."""
    kw = {}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        path = prefix + f.name
        if isinstance(v, ttnn.Tensor):
            kw[f.name] = new[path]
        elif isinstance(v, (list, tuple)) and v and all(isinstance(t, ttnn.Tensor) for t in v):
            kw[f.name] = type(v)(new[f"{path}[{i}]"] for i in range(len(v)))
        elif dataclasses.is_dataclass(v) and not isinstance(v, type):
            kw[f.name] = _rebuild(v, new, path + ".")
    return replace(obj, **kw)


@dataclass
class _Trace:
    trace_id: int
    shape_key: tuple
    inputs: "ModelInputs"  # persistent device inputs the trace reads
    tensors: list  # their (path, tensor) list, in _walk_inputs order
    outputs: tuple  # persistent device outputs the trace writes

POSITION_STEPS = 2  # rotary table rows per position unit (half-step resolution)


def half_step_rope(cfg: TextConfig, device, max_positions: int) -> RotaryEmbedding:
    """RotaryEmbedding whose table row r holds position r / 2 (r < 2 * max_positions); the fp32
    angles are position * inv_freq exactly as HF computes them (inv_freq @ position_ids)."""
    rows = POSITION_STEPS * max_positions
    pos = torch.arange(rows, dtype=torch.float32) / POSITION_STEPS
    freqs = pos[:, None] * inv_freq(cfg)[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    axis = mrope_axis_of_frequency(cfg)
    axis64 = torch.cat((axis, axis))
    masks = torch.stack([(axis64 == a).float() for a in range(3)]).reshape(3, 1, cfg.rotary_dim)

    def table(t):
        return LazyWeight(
            source=t.reshape(1, 1, rows, cfg.rotary_dim),
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    return RotaryEmbedding(
        RotaryEmbeddingConfig(
            cos_table=table(emb.cos()),
            sin_table=table(emb.sin()),
            axis_masks=LazyWeight(
                source=masks,
                dtype=ttnn.bfloat16,
                device=device,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            rotary_dim=cfg.rotary_dim,
            max_positions=rows,
            # attn (minimal edit, owner lead): head_dim-wide permuted cos / signed sin built once per
            # forward for the fused attention path (tt/rope.py widen_cos_sin, tt/qk_norm_rope.py).
            wide_head_dim=cfg.head_dim,
        )
    )


@dataclass(frozen=True)
class MergePiece:
    """Packed rows [dst, dst + length) come from the token embedding (source "text", same rows) or
    from merged vision rows [src, src + length) (source "image")."""

    source: str
    src: int
    dst: int
    length: int


def plan_image_merge(
    input_ids: torch.Tensor, lengths, s_pad: int, image_token_id: int, image_rows
) -> tuple[MergePiece, ...]:
    """input_ids [B, L]; image_rows: per image (first merged row, valid merged rows) in image order.
    Pieces tile [0, B * S_pad) in order (HF masked_scatter order: row-major over image tokens)."""
    stream = []  # merged vision rows in feature order
    for start, n in image_rows:
        stream.extend(range(start, start + n))
    pieces, used = [], 0
    batch = input_ids.shape[0]
    for b in range(batch):
        is_img = torch.zeros(s_pad, dtype=torch.bool)
        is_img[: lengths[b]] = input_ids[b, : lengths[b]] == image_token_id
        t = 0
        while t < s_pad:
            kind = bool(is_img[t])
            e = t
            while e < s_pad and bool(is_img[e]) == kind:
                e += 1
            dst = b * s_pad + t
            if not kind:
                pieces.append(MergePiece("text", dst, dst, e - t))
            else:
                k = 0
                while k < e - t:  # split where the feature stream jumps (next image)
                    src0 = stream[used + k]
                    m = 1
                    while k + m < e - t and stream[used + k + m] == src0 + m:
                        m += 1
                    pieces.append(MergePiece("image", src0, dst + k, m))
                    k += m
                used += e - t
            t = e
    if used != len(stream):
        raise ValueError(f"Image features and image tokens do not match, tokens: {used}, features: {len(stream)}")
    return tuple(pieces)


@dataclass
class ModelInputs:
    task: str
    text: TextInputs
    pool: PoolPlan
    chunk_mask: torch.Tensor  # [B, C] bool, host: which pooled rows are returned
    vision: VisionInputs | None = None
    merge: tuple[MergePiece, ...] | None = None
    precise: bool = False  # run on the precise twin (tt/precise.py: a chunk span < PRECISE_SPAN tokens)
    hp_down: bool = False  # a chunk span < HP_DOWN_SPAN tokens -> bf16 down_proj in MLP_DOWN_BF16_LAYERS

    def deallocate(self) -> None:
        self.text.deallocate()
        self.pool.deallocate()
        if self.vision is not None:
            self.vision.deallocate()


@dataclass
class SplitInputs:
    """ a batch split by rows (tt/precise.py precise_rows): `fast` rows on the fast model, `precise` rows
    (shorter than PRECISE_V2_ROW tokens) on the precise twin with the bring-up GDN, `precise_v2` rows (longer) on the
    precise twin with the v2 GDN. Any part may be None. Outputs concatenate in that order: output row k is input row
    order[k]; to_torch maps them back."""

    task: str
    fast: ModelInputs | None
    precise: ModelInputs | None
    precise_v2: ModelInputs | None
    order: tuple[int, ...]
    chunk_mask: torch.Tensor  # [B, C] of the original batch
    vision = None

    def parts(self):
        return [(r, x) for r, x in (("fast", self.fast), ("twin", self.precise), ("twinv2", self.precise_v2)) if x is not None]

    def deallocate(self) -> None:
        for _, x in self.parts():
            x.deallocate()


class PplxContextualModelTT(LightweightModule):
    def __init__(self, cfg, text_model, vision_model, rope, head, image_token_id, precision, device):
        super().__init__()
        self.cfg = cfg
        self.text_model = text_model
        self.vision_model = vision_model
        self.rope = rope
        self.head = head
        self.image_token_id = image_token_id
        self.precision = precision
        self.device = device
        self.use_trace = TRACE_DEFAULT
        self._traces: dict = {}
        self._untraceable: set = set()
        self._twin = None  #: precise twin for short-span batches (tt/precise.py)
        self.is_precise_twin = False  # set on the twin itself (it never routes again)

    def precise_twin(self):
        if self._twin is None:
            from models.demos.pplx_embed_v2_context.tt.precise import build_precise_twin

            self._twin = build_precise_twin(self.device)
        return self._twin

    @classmethod
    def from_pretrained(
        cls,
        device,
        snapshot=None,
        precision: PrecisionConfig | None = None,
        vision_precision: VisionPrecisionConfig | None = None,
        with_vision: bool = True,
        max_positions: int | None = None,
        cache_dir=None,
    ) -> "PplxContextualModelTT":
        """Real weights from the pinned HF snapshot (setup only; device weights load lazily).
        with_vision=False skips the vision tower (text-only use). max_positions defaults to the
        config's max_position_embeddings (262144)."""
        import json

        from safetensors.torch import load_file

        snapshot = snapshot or resolve_snapshot()
        precision = precision or PrecisionConfig()
        cfg = load_text_config(snapshot)
        with open(snapshot / "config.json") as f:
            full_cfg = json.load(f)
        # The text stack's own rotary table is unused (cos/sin come from the half-step table): keep it tiny.
        text_model = TextModel.from_state_dict(
            load_text_state_dict(snapshot), cfg, device, precision, max_positions=TILE, cache_dir=cache_dir
        )
        vision_model = None
        if with_vision:
            vision_model = VisionModel.from_state_dict(
                load_vision_state_dict(snapshot),
                load_vision_config(snapshot),
                device,
                vision_precision,
                cache_dir=cache_dir,
            )
        head_w = load_file(str(snapshot / "contextual_head.safetensors"))["contextual_projection.weight"]
        if tuple(head_w.shape) != (full_cfg["embedding_dim"], cfg.hidden_size):
            raise ValueError(f"unexpected contextual_projection.weight shape {tuple(head_w.shape)}")
        return cls(
            cfg=cfg,
            text_model=text_model,
            vision_model=vision_model,
            rope=half_step_rope(cfg, device, max_positions or cfg.max_position_embeddings),
            head=EmbeddingHead.from_weight(head_w, device, cache_dir),
            image_token_id=int(full_cfg["image_token_id"]),
            precision=precision,
            device=device,
        )

    def load_device_weights(self) -> None:
        self.text_model.load_device_weights()
        self.rope.load_device_weights()
        self.head.load_device_weights()
        if self.vision_model is not None:
            self.vision_model.load_device_weights()

    # ---- host boundary -------------------------------------------------------------------------
    def prepare(self, features: dict, task: str) -> ModelInputs:
        """features: the dict HF `prepare_inputs(documents, task)` (task "query" / "document") or
        `prepare_images(images)` (task "image") returns."""
        if task not in TASKS:
            raise ValueError(f"unsupported task {task}")
        if task != "image" and not self.is_precise_twin:  # short spans -> the precise twin (decided on span lengths only)
            from models.demos.pplx_embed_v2_context.tt.precise import PRECISE_V2_ROW, precise_env, precise_rows, sub_features

            m_ = features["attention_mask"].long()
            if task == "query":
                sp_ = torch.stack((torch.zeros(m_.shape[0], dtype=torch.long), m_.sum(-1)), dim=-1)[:, None, :]
                cm_ = torch.ones(m_.shape[0], 1, dtype=torch.bool)
            else:
                sp_, cm_ = features["chunk_token_spans"].long(), features["chunk_mask"].bool()
            rows_p = precise_rows(sp_, cm_, m_)  # per row ( was per batch)
            if rows_p:
                twin = self.precise_twin()
                sel = set(rows_p)
                lens = m_.sum(-1).tolist()
                rows_f = [b for b in range(m_.shape[0]) if b not in sel]
                rows_s = [b for b in rows_p if PRECISE_V2_ROW <= 0 or lens[b] < PRECISE_V2_ROW]
                rows_l = [b for b in rows_p if not (PRECISE_V2_ROW <= 0 or lens[b] < PRECISE_V2_ROW)]
                parts = []
                for rows, on_twin in ((rows_f, False), (rows_s, True), (rows_l, True)):
                    if not rows:
                        parts.append(None)
                    elif on_twin:
                        with precise_env():
                            parts.append(twin.prepare(sub_features(features, rows), task))
                    else:  # no short-span row left: the plain fast path
                        parts.append(self.prepare(sub_features(features, rows), task))
                return SplitInputs(task, *parts, tuple(rows_f + rows_s + rows_l), cm_.clone())
        if task != "image" and not self.is_precise_twin:  # fast rows only, > 16384 rows -> row groups (tt/batch_split.py)
            from models.demos.pplx_embed_v2_context.tt.batch_split import split_prepare

            if (bs := split_prepare(self, features, task)) is not None:
                return bs
        input_ids = features["input_ids"].long()
        mask = features["attention_mask"].long()
        batch, seq_len = input_ids.shape
        pos = features.get("position_ids")
        if pos is None:
            pos = torch.arange(seq_len, dtype=torch.float32).view(1, 1, -1).expand(3, batch, -1)
        pos = pos.float()
        if pos.dim() == 2:
            pos = pos[None].expand(3, -1, -1)
        if pos.shape != (3, batch, seq_len):
            raise ValueError(f"position_ids must be [3, {batch}, {seq_len}], got {tuple(pos.shape)}")
        rows = pos * POSITION_STEPS
        if not torch.equal(rows, rows.round()) or float(rows.min()) < 0:
            raise ValueError("positions must be non-negative multiples of 1 / POSITION_STEPS")
        if float(rows.max()) >= self.rope.config.max_positions:
            raise ValueError(f"position {float(pos.max())} exceeds the rotary table")
        text = build_text_inputs(self.device, batch, seq_len, mask, input_ids, rows.round().long())
        text = replace(text, token_chunk=self.precision.token_chunk)

        if task == "query":
            spans = torch.stack((torch.zeros(batch, dtype=torch.long), mask.sum(-1)), dim=-1)[:, None, :]
            chunk_mask = torch.ones(batch, 1, dtype=torch.bool)
        else:
            spans = features["chunk_token_spans"].long()
            chunk_mask = features["chunk_mask"].bool()
        pool = build_pool_plan(self.device, spans, text.s_pad, text.token_chunk)

        vision = merge = None
        if task == "image":
            if self.vision_model is None:
                raise ValueError("model built with with_vision=False")
            grid = features["image_grid_thw"].long()
            vision = self.vision_model.prepare_inputs(features["pixel_values"].float(), grid)
            image_rows = [(s.offset // 4, s.n // 4) for s in vision.segments]
            merge = plan_image_merge(input_ids, text.seq_lens, text.s_pad, self.image_token_id, image_rows)
        elif bool((input_ids == self.image_token_id).any()):
            raise ValueError("image tokens in a text input")
        hp_down = False
        if task != "image":  # span length only (tt/precise.py needs_hp_down)
            from models.demos.pplx_embed_v2_context.tt.precise import needs_hp_down

            hp_down = needs_hp_down(spans, chunk_mask)
        return ModelInputs(task, text, pool, chunk_mask, vision, merge, hp_down=hp_down)

    @staticmethod
    def to_torch(out: ttnn.Tensor, inputs: ModelInputs) -> list[torch.Tensor]:
        """[1, B, C_pad, D] -> one [chunks, D] float32 tensor per row (HF's returned rows)."""
        x = ttnn.to_torch(out).float()[0]
        if isinstance(inputs, SplitInputs):  # output row k is input row order[k]
            cm = inputs.chunk_mask
            rows = [None] * len(inputs.order)
            for k, b in enumerate(inputs.order):
                rows[b] = x[k, : cm.shape[1]][cm[b]]
            return rows
        return [x[b, : inputs.chunk_mask.shape[1]][inputs.chunk_mask[b]] for b in range(x.shape[0])]

    # ---- device forward ------------------------------------------------------------------------
    def merge_image_features(self, embeds: ttnn.Tensor, image: ttnn.Tensor, pieces) -> ttnn.Tensor:
        """Rows of embeds [1, 1, N, H] replaced by image feature rows per the merge plan (exact copy)."""
        width = embeds.shape[-1]
        e = ttnn.to_layout(embeds, ttnn.ROW_MAJOR_LAYOUT)
        #: image rows in the text stream's dtype (residual bf16 vs the vision output dtype: concat needs one
        # dtype; 'All Tensors should have same dtypes' in tests/pcc/test_model.py::test_model_images,)
        img = image if image.dtype == embeds.dtype else ttnn.typecast(image, embeds.dtype)
        v = ttnn.to_layout(img, ttnn.ROW_MAJOR_LAYOUT)
        if img is not image:
            ttnn.deallocate(img)
        parts = []
        for p in pieces:
            src = e if p.source == "text" else v
            parts.append(ttnn.slice(src, (0, 0, p.src, 0), (1, 1, p.src + p.length, width)))
        merged = ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0]
        for t in parts:
            if t is not merged:
                ttnn.deallocate(t)
        ttnn.deallocate(e)
        ttnn.deallocate(v)
        out = ttnn.to_layout(merged, ttnn.TILE_LAYOUT)
        ttnn.deallocate(merged)
        return out

    # ---- trace ---------------------------------------------------------------------------------
    def release_traces(self) -> None:
        for tr in self._traces.values():
            ttnn.release_trace(self.device, tr.trace_id)
            for _, t in tr.tensors:
                ttnn.deallocate(t)
            for t in tr.outputs:
                ttnn.deallocate(t)
        self._traces = {}

    def _capture(self, key, shape_key, inputs: ModelInputs, normalize: bool, return_projected: bool) -> None:
        """Capture the forward on persistent copies of this call's inputs. Traces whose tensor shapes differ from
        this one are released first: anything allocated after a capture (lazily created per-shape constants)
        could sit in an older trace's freed intermediates and be overwritten by its replay. Traces of the same
        shapes (e.g. the same batch with other chunk counts / lengths) share all such constants and coexist."""
        if any(tr.shape_key != shape_key for tr in self._traces.values()):
            self.release_traces()
        tensors, _ = _walk_inputs(inputs)
        pinned = {path: ttnn.clone(t, memory_config=t.memory_config()) for path, t in tensors}
        pin_inputs = _rebuild(inputs, pinned)
        pin_tensors, _ = _walk_inputs(pin_inputs)
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        try:
            out = self._impl(pin_inputs, normalize, return_projected)  # split / twin routes trace too
        except Exception:
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.release_trace(self.device, tid)
            for _, t in pin_tensors:
                ttnn.deallocate(t)
            raise
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        outs = out if isinstance(out, tuple) else (out,)
        self._traces[key] = _Trace(tid, shape_key, pin_inputs, pin_tensors, outs)

    def forward(
        self, inputs: ModelInputs, normalize: bool = False, return_projected: bool = False
    ) -> ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]:
        """-> embeddings [1, B, C_pad, D] fp32 (int8 values, L2-normalized if normalize); with
        return_projected also the unquantized projected vectors [1, B, C_pad, D] fp32.

        Text tasks run as a metal trace (self.use_trace): the first call with a new input signature (shapes and
        host-side fields of ModelInputs) runs eagerly (compile + lazily created constants) and then captures a
        trace on persistent copies of its inputs; later calls with that signature copy their inputs into those
        buffers on device, replay the trace and return fresh copies of its outputs (nothing is reused across
        calls: every replay recomputes everything from the copied inputs)."""
        route = self._route(inputs)  # "fast" | "split" (fast rows + twin rows) | "twin" (all rows precise)
        if route in ("split", "twin") and not (self.use_trace and TWIN_TRACE):
            if route == "split":
                return self._forward_split(inputs, normalize, return_projected)
            return self._run_twin(inputs, normalize, return_projected)
        if not self.use_trace or inputs.task == "image" or inputs.vision is not None:
            return self._impl(inputs, normalize, return_projected)  # _impl (= _forward_impl for "fast")
        tensors, sig = _walk_inputs(inputs)
        key = (sig, normalize, return_projected)
        # the route is part of the shape key, so capturing a split / twin trace releases every plain fast
        # trace (and vice versa): the twin's lazily allocated tensors (weights, per-shape constants) are created in the
        # eager first call of that signature and must not sit in a live trace's freed intermediates.
        shape_key = tuple(x for x in sig if len(x) > 2 and x[1] == "T") + ((("route", route),) if route != "fast" else ())
        tr = self._traces.get(key)
        if tr is None and self._traces and os.environ.get("PPLX_TRACE_DEBUG") == "1":  # why a new key?
            for k in self._traces:
                diff = ([(repr(a)[:150], repr(b)[:150]) for a, b in zip(k[0], sig) if not (a is b or repr(a) == repr(b))]
                        if len(k[0]) == len(sig) else [("len", len(k[0]), len(sig))])
                print(f"[pplx-trace-debug] hash eq {hash(k[0]) == hash(sig)}", flush=True)
                print(f"[pplx-trace-debug] route {route} new key vs old: {len(diff)} diffs: {repr(diff[:3])[:400]}", flush=True)
        if tr is None:
            out = self._impl(inputs, normalize, return_projected)
            if key not in self._untraceable:
                try:
                    self._capture(key, shape_key, inputs, normalize, return_projected)
                except Exception as e:  # noqa: BLE001  (an op that cannot be traced: stay eager for this key)
                    import traceback

                    where = [
                        f"{fs.filename.rsplit('/', 1)[-1]}:{fs.lineno} {fs.name}"
                        for fs in traceback.extract_tb(e.__traceback__)
                    ]
                    print(f"[pplx] trace capture failed, eager for this signature: {type(e).__name__}: "
                          f"{str(e).splitlines()[0][:160]} | at {where[-8:]}")
                    self._untraceable.add(key)
            return out
        for (_, src), (_, dst) in zip(tensors, tr.tensors):
            ttnn.copy(src, dst)
        ttnn.execute_trace(self.device, tr.trace_id, cq_id=0, blocking=False)
        outs = tuple(ttnn.clone(t, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in tr.outputs)
        return outs if return_projected else outs[0]

    def _route(self, inputs) -> str:
        if getattr(inputs, "is_batch_split", False):  # row groups of <= 16384 rows (tt/batch_split.py)
            return "bsplit"
        if isinstance(inputs, SplitInputs):
            return "split"
        if getattr(inputs, "precise", False) and not self.is_precise_twin:
            return "twin"
        return "fast"

    def _twin_impl(self, inputs, normalize: bool, return_projected: bool, v2: bool = False):
        """The twin's forward body (no trace logic of its own), under the precise env; traceable inside our trace.
        v2: the twin's GDN runs the v2 path (gdn_impl() is read per call) at the twin's precise GDN settings."""
        from models.demos.pplx_embed_v2_context.tt.precise import precise_env

        twin = self.precise_twin()
        with precise_env({"PPLX_GDN_IMPL": "v2"} if v2 else None):
            return twin._forward_impl(inputs, normalize, return_projected)

    def _impl(self, inputs, normalize: bool, return_projected: bool):
        """ forward body for every route (what the trace captures)."""
        route = self._route(inputs)
        if route == "fast":
            return self._forward_impl(inputs, normalize, return_projected)
        if route == "twin":
            return self._twin_impl(inputs, normalize, return_projected)
        if route == "bsplit":
            from models.demos.pplx_embed_v2_context.tt.batch_split import forward_groups

            return forward_groups(self, inputs, normalize, return_projected)
        out = None
        for r, x in inputs.parts():
            o = (self._impl(x, normalize, return_projected) if r == "fast"  # _impl (fast part may be bsplit)
                 else self._twin_impl(x, normalize, return_projected, v2=(r == "twinv2")))
            out = o if out is None else self._concat_outs(out, o, return_projected)
        return out

    @staticmethod
    def _concat_outs(a, b, return_projected: bool):
        a = a if isinstance(a, tuple) else (a,)
        b = b if isinstance(b, tuple) else (b,)
        outs = []
        for x, y in zip(a, b):
            if y.dtype != x.dtype:
                y2 = ttnn.typecast(y, x.dtype)
                ttnn.deallocate(y)
                y = y2
            outs.append(ttnn.concat([x, y], dim=1))
            ttnn.deallocate(x)
            ttnn.deallocate(y)
        return tuple(outs) if return_projected else outs[0]

    def _run_twin(self, inputs, normalize: bool, return_projected: bool, v2: bool = False):
        """ the precise twin runs EAGERLY (no twin traces), and the first time it sees an input shape the
        fast model's traces are released first: the twin allocates persistent tensors lazily (weights on first use,
        per-shape constants), and a tensor allocated after a fast-model capture could sit in that trace's freed
        intermediates and be overwritten by its next replay (see _capture). Re-capturing the fast trace afterwards is
        safe: the twin's tensors then exist before the capture."""
        from models.demos.pplx_embed_v2_context.tt.precise import precise_env

        twin = self.precise_twin()
        twin.use_trace = False
        _, sig = _walk_inputs(inputs)
        shape_key = tuple(x for x in sig if len(x) > 2 and x[1] == "T")
        seen = self.__dict__.setdefault("_twin_shapes", set())
        if shape_key not in seen:
            self.release_traces()
            seen.add(shape_key)
        with precise_env({"PPLX_GDN_IMPL": "v2"} if v2 else None):
            return twin(inputs, normalize=normalize, return_projected=return_projected)

    def _forward_split(self, inputs: "SplitInputs", normalize: bool, return_projected: bool):
        out = None
        for r, x in inputs.parts():
            o = (self.forward(x, normalize=normalize, return_projected=return_projected) if r == "fast"
                 else self._run_twin(x, normalize, return_projected, v2=(r == "twinv2")))
            out = o if out is None else self._concat_outs(out, o, return_projected)
        return out

    def _forward_impl(
        self, inputs: ModelInputs, normalize: bool = False, return_projected: bool = False
    ) -> ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]:
        self.load_device_weights()
        text = inputs.text
        h0 = None
        if inputs.task == "image":
            image = self.vision_model(inputs.vision)
            embeds = self.text_model.embedding(text.input_ids, out_dtype=self.precision.residual_dtype)
            h0 = self.merge_image_features(embeds, image, inputs.merge)
            ttnn.deallocate(embeds)
            ttnn.deallocate(image)
        # (iter 2): text rows with k * arange positions take the precomputed-table rope (TextModel.with_rope)
        self.text_model.build_arange_rope(self.rope)
        roped = self.text_model.with_rope(text, self.rope)
        cos, sin = roped.cos, roped.sin
        from models.demos.pplx_embed_v2_context.tt import mlp as _mlp  # short-span bf16 down (per trace key)

        from models.demos.pplx_embed_v2_context.tt import attention as _attn

        _mlp.DOWN_HP[0] = bool(getattr(inputs, "hp_down", False))
        _attn.SDPA_HP[0] = _mlp.DOWN_HP[0] and HP_SDPA  # short-span batches keep SDPA HiFi2
        try:
            hidden = self.text_model(roped, hidden_states=h0)
        finally:
            _mlp.DOWN_HP[0] = False
            _attn.SDPA_HP[0] = False
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        if h0 is not None:
            ttnn.deallocate(h0)
        if inputs.task == "image":
            tokens = self.head.project(hidden)
            ttnn.deallocate(hidden)
            projected = self.head.pool(tokens, inputs.pool)
            ttnn.deallocate(tokens)
        else:
            pooled = self.head.pool(hidden, inputs.pool)
            ttnn.deallocate(hidden)
            projected = self.head.project(pooled)
            ttnn.deallocate(pooled)
        out = self.head.quantize(projected)
        if normalize:
            q = out
            out = self.head.normalize(q)
            ttnn.deallocate(q)
        if return_projected:
            return out, projected
        ttnn.deallocate(projected)
        return out
