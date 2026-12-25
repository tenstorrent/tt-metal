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
from models.demos.pplx_embed_v2_context.tt.vision.fast import (
    BYTE_PIXELS,
    FastVisionInputs,
    FastVisionTower,
)
from models.demos.pplx_embed_v2_context.tt.vision.inputs import VisionInputs, plan_segments
from models.demos.pplx_embed_v2_context.tt.vision.vision_model import VisionModel
from models.demos.pplx_embed_v2_context.tt.weights import load_text_config, load_text_state_dict, resolve_snapshot

TASKS = ("query", "document", "image")
# Metal trace for text forwards. PPLX_TRACE=0 disables it (eager forward, e.g. for per-op profiling).
TRACE_DEFAULT = os.environ.get("PPLX_TRACE", "1") != "0"
# split / twin batches run inside ONE trace of this model (fast rows + twin rows + concat); 0 = the twin runs
# eagerly beside the fast trace
TWIN_TRACE = os.environ.get("PPLX_TWIN_TRACE", "1") == "1"


# image calls run the fast vision tower (tt/vision/fast.py); 0 = the functional tower, eager
FAST_VISION = os.environ.get("PPLX_FAST_VISION", "1") == "1"
# image calls: batched SDPA core in the text stack (TextInputs.few_rows)
FEW_ROWS_SDPA = os.environ.get("PPLX_FEW_ROWS_SDPA", "1") == "1"
IMAGE_HP_DOWN = os.environ.get("PPLX_IMAGE_HP_DOWN", "1") == "1"  # image calls: bf16 down_proj (ModelInputs.hp_down)
IMAGE_CQ = os.environ.get("PPLX_IMAGE_CQ", "1") == "1"  # pixel uploads on the second command queue if there is one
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
            # host tensors (chunk_mask) by CONTENT; torch hashes tensors by id, so any
            # caller preparing fresh features per call (every real use; queries' torch.ones chunk_mask) never matched a
            # trace and paid eager + capture on every call.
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
    trace_ids: list  # run in this order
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
            # head_dim-wide permuted cos / signed sin built once per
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
    vision: VisionInputs | FastVisionInputs | None = None
    merge: tuple[MergePiece, ...] | None = None
    precise: bool = False  # run on the precise twin (tt/precise.py: a chunk span < PRECISE_SPAN tokens)
    hp_down: bool = False  # a chunk span < HP_DOWN_SPAN tokens -> bf16 down_proj in MLP_DOWN_BF16_LAYERS

    def deallocate(self) -> None:
        self.text.deallocate()
        self.pool.deallocate()
        if self.vision is not None:
            self.vision.deallocate()


@dataclass
class ImageCall:
    """An image call whose grid tables are the persistent inputs of a live trace: only the pixels are per call.
    `features` rebuilds the full ModelInputs if that trace is gone by the time of the forward.
    seen: set while the plan is only assumed (one live plan with as many patches): the features to compare with, which
    the forward does while the device already runs; if they differ, that run is discarded."""

    task: str
    plan: tuple  # content of every feature except the pixels
    features: dict
    seen: dict | None = None

    @property
    def chunk_mask(self) -> torch.Tensor:
        return self.features["chunk_mask"].bool()

    def deallocate(self) -> None:
        pass


def image_plan_key(features: dict) -> tuple:
    """Everything the image inputs other than the pixels are built from, by content."""
    return tuple(
        (k, tuple(v.shape), str(v.dtype), v.contiguous().numpy().tobytes())
        for k, v in sorted(features.items())
        if k != "pixel_values" and isinstance(v, torch.Tensor)
    )


def same_plan(features: dict, seen: dict) -> bool:
    """Whether every tensor of `features` except the pixels equals the one in `seen`."""
    keys = [k for k, v in features.items() if k != "pixel_values" and isinstance(v, torch.Tensor)]
    return len(keys) == len(seen) and all(
        k in seen and features[k].dtype == seen[k].dtype and torch.equal(features[k], seen[k]) for k in keys
    )


@dataclass
class SplitInputs:
    """A batch split by rows (tt/precise.py precise_rows): `fast` rows on the fast model, `precise` rows
    (shorter than PRECISE_V2_ROW tokens) on the precise twin with the bring-up GDN, `precise_v2` rows (longer) on the
    precise twin with the v2 GDN (_forward_v2 in tt/gated_deltanet.py). Any part may be None. Outputs concatenate in that order: output row k is input row
    order[k]; to_torch maps them back."""

    task: str
    fast: ModelInputs | None
    precise: ModelInputs | None
    precise_v2: ModelInputs | None
    order: tuple[int, ...]
    chunk_mask: torch.Tensor  # [B, C] of the original batch
    vision = None

    def parts(self):
        return [
            (r, x)
            for r, x in (("fast", self.fast), ("twin", self.precise), ("twinv2", self.precise_v2))
            if x is not None
        ]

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
        self.fast_vision = None  # FastVisionTower (from_pretrained)
        self._cq = None  # see _upload_cq
        self._before_pass = None  # set during a trace capture (see _capture)
        self._image_plans: list = []  # (image plan, its features without the pixels, pixel shape) of the live traces
        self._image_traces: dict = {}  # (image plan, normalize, return_projected) -> key of a live trace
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
        model = cls(
            cfg=cfg,
            text_model=text_model,
            vision_model=vision_model,
            rope=half_step_rope(cfg, device, max_positions or cfg.max_position_embeddings),
            head=EmbeddingHead.from_weight(head_w, device, cache_dir),
            image_token_id=int(full_cfg["image_token_id"]),
            precision=precision,
            device=device,
        )
        if vision_model is not None and FAST_VISION and vision_precision is None:
            model.fast_vision = FastVisionTower(
                load_vision_state_dict(snapshot), vision_model.cfg, device, vision_model
            )
        return model

    def load_device_weights(self) -> None:
        self.text_model.load_device_weights()
        self.rope.load_device_weights()
        self.head.load_device_weights()
        if self.fast_vision is not None:
            self.fast_vision.load_device_weights()
        elif self.vision_model is not None:
            self.vision_model.load_device_weights()

    # ---- host boundary -------------------------------------------------------------------------
    def prepare(self, features: dict, task: str) -> ModelInputs:
        """features: the dict HF `prepare_inputs(documents, task)` (task "query" / "document") or
        `prepare_images(images)` (task "image") returns."""
        if task not in TASKS:
            raise ValueError(f"unsupported task {task}")
        if (
            task != "image" and not self.is_precise_twin
        ):  # short spans -> the precise twin (decided on span lengths only)
            from models.demos.pplx_embed_v2_context.tt.precise import (
                PRECISE_V2_ROW,
                precise_env,
                precise_rows,
                sub_features,
            )

            m_ = features["attention_mask"].long()
            if task == "query":
                sp_ = torch.stack((torch.zeros(m_.shape[0], dtype=torch.long), m_.sum(-1)), dim=-1)[:, None, :]
                cm_ = torch.ones(m_.shape[0], 1, dtype=torch.bool)
            else:
                sp_, cm_ = features["chunk_token_spans"].long(), features["chunk_mask"].bool()
            rows_p = precise_rows(sp_, cm_, m_)  # per row (not per batch)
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
        if (
            task != "image" and not self.is_precise_twin
        ):  # fast rows only, > 16384 rows -> row groups (tt/batch_split.py)
            from models.demos.pplx_embed_v2_context.tt.batch_split import split_prepare

            if (bs := split_prepare(self, features, task)) is not None:
                return bs
        plan = None
        if task == "image" and self.fast_vision is not None:
            if len(self._image_plans) == 1 and self._image_plans[0][2] == features["pixel_values"].shape:
                return ImageCall(task, self._image_plans[0][0], features, self._image_plans[0][1])
            for plan, seen, _ in self._image_plans:  # the plan of a live trace, found without building the key
                if same_plan(features, seen):
                    return ImageCall(task, plan, features)
            plan = image_plan_key(features)
            if any(k[0] == plan for k in self._image_traces):
                return ImageCall(task, plan, features)
        return self._prepare_full(features, task, plan)

    def _prepare_full(self, features: dict, task: str, plan=None) -> ModelInputs:
        """Upload of every input (`prepare` without the live-trace shortcut)."""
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
        text = replace(text, token_chunk=self.precision.token_chunk, few_rows=task == "image" and FEW_ROWS_SDPA)

        if task == "query":
            spans = torch.stack((torch.zeros(batch, dtype=torch.long), mask.sum(-1)), dim=-1)[:, None, :]
            chunk_mask = torch.ones(batch, 1, dtype=torch.bool)
        else:
            spans = features["chunk_token_spans"].long()
            chunk_mask = features["chunk_mask"].bool()
        pool = build_pool_plan(self.device, spans, text.s_pad, text.token_chunk, joint=task == "image")

        vision = merge = None
        if task == "image":
            if self.vision_model is None:
                raise ValueError("model built with with_vision=False")
            grid = features["image_grid_thw"].long()
            segs = plan_segments(grid, self.vision_model.cfg, self.vision_model.max_patches)
            image_rows = [(s.offset // 4, s.n // 4) for s in segs]
            merge = plan_image_merge(input_ids, text.seq_lens, text.s_pad, self.image_token_id, image_rows)
            if self.fast_vision is not None:
                # tables of the grid, made here once instead of in every forward: rotary cos / sin, key mask
                self.load_device_weights()
                self.text_model.build_arange_rope(self.rope)
                text = self.text_model.with_rope(text, self.rope)
                mixer = next(l.mixer for l in self.text_model.layers if hasattr(l.mixer, "shared_key_mask"))
                text = replace(text, attn_key_mask=mixer.shared_key_mask(text))
                t_rows = batch * text.s_pad
                merge_rows = torch.cat(
                    [torch.arange(p.src, p.src + p.length) + (0 if p.source == "text" else t_rows) for p in merge]
                )
                vision = self.fast_vision.prepare_inputs(features["pixel_values"].float(), grid, merge_rows)
                if vision.small is not None:
                    plan = None  # an ImageCall replaces the fast tower's pixels only
            else:
                vision = self.vision_model.prepare_inputs(features["pixel_values"].float(), grid)
        elif bool((input_ids == self.image_token_id).any()):
            raise ValueError("image tokens in a text input")
        hp_down = IMAGE_HP_DOWN and task == "image"
        if task != "image":  # span length only (tt/precise.py needs_hp_down)
            from models.demos.pplx_embed_v2_context.tt.precise import needs_hp_down

            hp_down = needs_hp_down(spans, chunk_mask)
        out = ModelInputs(task, text, pool, chunk_mask, vision, merge, hp_down=hp_down)
        out.image_plan = plan  # not a field: not part of the trace signature
        out.image_seen = (
            None
            if plan is None
            else (
                {k: v.clone() for k, v in features.items() if k != "pixel_values" and isinstance(v, torch.Tensor)},
                features["pixel_values"].shape,
            )
        )
        return out

    @staticmethod
    def to_torch(out: ttnn.Tensor, inputs: ModelInputs) -> list[torch.Tensor]:
        """[1, B, C_pad, D] -> one [chunks, D] float32 tensor per row (HF's returned rows)."""
        if (
            isinstance(inputs, (ModelInputs, ImageCall))
            and out.layout == ttnn.ROW_MAJOR_LAYOUT
            and (out.dtype == ttnn.float32)
        ):
            # everything the host has to do happens before the read, while the device still computes: the device
            # writes straight into the memory of the returned tensors
            cm, shape = inputs.chunk_mask, tuple(out.shape)
            x = torch.zeros(shape[1:], dtype=torch.float32)
            spec = ttnn.TensorSpec(ttnn.Shape(shape), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
            host = ttnn.host_tensor_from_bytes(x.view(torch.uint8).view(-1).numpy(), spec)
            rows = [x[b, : cm.shape[1]] for b in range(shape[1])]
            full = bool(cm.all())
            ttnn.copy_device_to_host_tensor(out, host, blocking=True)
            return rows if full else [r[cm[b]] for b, r in enumerate(rows)]
        x = ttnn.to_torch(out).float()[0]
        if isinstance(inputs, SplitInputs):  # output row k is input row order[k]
            cm = inputs.chunk_mask
            rows = [None] * len(inputs.order)
            for k, b in enumerate(inputs.order):
                rows[b] = x[k, : cm.shape[1]][cm[b]]
            return rows
        cm = inputs.chunk_mask
        return [x[b, : cm.shape[1]][cm[b]] for b in range(x.shape[0])]

    # ---- device forward ------------------------------------------------------------------------
    def merge_image_features(self, embeds: ttnn.Tensor, image: ttnn.Tensor, pieces) -> ttnn.Tensor:
        """Rows of embeds [1, 1, N, H] replaced by image feature rows per the merge plan (exact copy)."""
        width = embeds.shape[-1]
        e = ttnn.to_layout(embeds, ttnn.ROW_MAJOR_LAYOUT)
        # image rows in the text stream's dtype (residual bf16 vs the vision output dtype: concat needs one
        # dtype, else 'All Tensors should have same dtypes' in tests/pcc/test_model.py::test_model_images)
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
            for tid in tr.trace_ids:
                ttnn.release_trace(self.device, tid)
            for _, t in tr.tensors:
                ttnn.deallocate(t)
            for t in tr.outputs:
                ttnn.deallocate(t)
        self._traces = {}
        self._image_traces = {}
        self._image_plans = []

    def _capture(self, key, shape_key, inputs: ModelInputs, normalize: bool, return_projected: bool) -> None:
        """Capture the forward on persistent copies of this call's inputs. Traces whose tensor shapes differ from
        this one are released first: anything allocated after a capture (lazily created per-shape constants)
        could sit in an older trace's freed intermediates and be overwritten by its replay. Traces of the same
        shapes (e.g. the same batch with other chunk counts / lengths) share all such constants and coexist. An image
        trace is always alone: its tables are written once, not by every call, so the replay of an older trace, whose
        intermediates may have been where they are now, would destroy them."""
        if self._traces and (
            isinstance(getattr(inputs, "vision", None), FastVisionInputs)
            or any(tr.shape_key != shape_key for tr in self._traces.values())
        ):
            self.release_traces()
        tensors, _ = _walk_inputs(inputs)
        pinned = {path: ttnn.clone(t, memory_config=t.memory_config()) for path, t in tensors}
        pin_inputs = _rebuild(inputs, pinned)
        pin_tensors, _ = _walk_inputs(pin_inputs)
        tids = [ttnn.begin_trace_capture(self.device, cq_id=0)]

        def cut():
            ttnn.end_trace_capture(self.device, tids[-1], cq_id=0)
            tids.append(ttnn.begin_trace_capture(self.device, cq_id=0))

        self._before_pass = cut
        try:
            out = self._impl(pin_inputs, normalize, return_projected)  # split / twin routes trace too
        except Exception:
            ttnn.end_trace_capture(self.device, tids[-1], cq_id=0)
            for tid in tids:
                ttnn.release_trace(self.device, tid)
            for _, t in pin_tensors:
                ttnn.deallocate(t)
            raise
        finally:
            self._before_pass = None
        ttnn.end_trace_capture(self.device, tids[-1], cq_id=0)
        outs = out if isinstance(out, tuple) else (out,)
        self._traces[key] = _Trace(tids, shape_key, pin_inputs, pin_tensors, outs)

    def forward(
        self, inputs: ModelInputs, normalize: bool = False, return_projected: bool = False, borrow: bool = False
    ) -> ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]:
        """borrow: the result may be a buffer of a live trace, valid until the next forward: read it at once and free
        it with `free_output`.
        -> embeddings [1, B, C_pad, D] fp32 (int8 values, L2-normalized if normalize); with
        return_projected also the unquantized projected vectors [1, B, C_pad, D] fp32.

        Text tasks run as a metal trace (self.use_trace): the first call with a new input signature (shapes and
        host-side fields of ModelInputs) runs eagerly (compile + lazily created constants) and then captures a
        trace on persistent copies of its inputs; later calls with that signature copy their inputs into those
        buffers on device, replay the trace and return fresh copies of its outputs (nothing is reused across
        calls: every replay recomputes everything from the copied inputs)."""
        if isinstance(inputs, ImageCall):
            tr = self._traces.get(self._image_traces.get((inputs.plan, normalize, return_projected)))
            if tr is not None:
                # trace 0 is the token embedding, then one trace per pass of the tower: the pixels are converted and
                # uploaded piece by piece, those of the next pass while the device runs this one
                v, host, px = tr.inputs.vision, self.fast_vision.host_pixels, inputs.features["pixel_values"]
                passes = v.fast_passes
                if len(passes) + 1 != len(tr.trace_ids):
                    raise RuntimeError(f"{len(tr.trace_ids)} traces for {len(passes)} passes")
                as_bytes = v.as_bytes
                cq = self._upload_cq()  # 1: uploads overlap the previous pass
                if cq:  # the last call may still be reading its pixels
                    ttnn.wait_for_event(cq, ttnn.record_event(self.device, 0))
                for k, p in enumerate(passes):
                    for i, t in enumerate(host.pieces(px, v.segments, p, as_bytes, serial=k > 0)):
                        ttnn.copy_host_to_device_tensor(t, v.pixels[v.pieces[k][0] + i], cq_id=cq)
                        if k == i == 0:
                            ttnn.execute_trace(self.device, tr.trace_ids[0], cq_id=0, blocking=False)
                    if cq:
                        ttnn.wait_for_event(0, ttnn.record_event(self.device, cq))
                    ttnn.execute_trace(self.device, tr.trace_ids[k + 1], cq_id=0, blocking=False)
                if inputs.seen is None or same_plan(inputs.features, inputs.seen):
                    kinds = [host.check(px, v.segments, p) for p in passes]
                    if as_bytes == (BYTE_PIXELS and all(kinds)):
                        return self._trace_outputs(tr, return_projected, borrow)
                    # pixels of the other kind: this run is discarded, the call starts over with its own upload format
                else:
                    inputs.plan = image_plan_key(inputs.features)
                    if any(k[0] == inputs.plan for k in self._image_traces):  # not the assumed plan, but a live one
                        inputs.seen = None
                        return self.forward(inputs, normalize, return_projected, borrow)
            full = self._prepare_full(inputs.features, inputs.task, inputs.plan)
            out = self.forward(full, normalize, return_projected, borrow)
            full.deallocate()
            return out
        route = self._route(inputs)  # "fast" | "split" (fast rows + twin rows) | "twin" (all rows precise)
        if route in ("split", "twin") and not (self.use_trace and TWIN_TRACE):
            if route == "split":
                return self._forward_split(inputs, normalize, return_projected)
            return self._run_twin(inputs, normalize, return_projected)
        if not self.use_trace or (inputs.vision is not None and self.fast_vision is None):
            return self._impl(inputs, normalize, return_projected)  # _impl (= _forward_impl for "fast")
        tensors, sig = _walk_inputs(inputs)
        key = (sig, normalize, return_projected)
        # the route is part of the shape key, so capturing a split / twin trace releases every plain fast
        # trace (and vice versa): the twin's lazily allocated tensors (weights, per-shape constants) are created in the
        # eager first call of that signature and must not sit in a live trace's freed intermediates.
        shape_key = tuple(x for x in sig if len(x) > 2 and x[1] == "T") + (
            (("route", route),) if route != "fast" else ()
        )
        tr = self._traces.get(key)
        if tr is None and self._traces and os.environ.get("PPLX_TRACE_DEBUG") == "1":  # why a new key?
            for k in self._traces:
                diff = (
                    [(repr(a)[:150], repr(b)[:150]) for a, b in zip(k[0], sig) if not (a is b or repr(a) == repr(b))]
                    if len(k[0]) == len(sig)
                    else [("len", len(k[0]), len(sig))]
                )
                print(f"[pplx-trace-debug] hash eq {hash(k[0]) == hash(sig)}", flush=True)
                print(
                    f"[pplx-trace-debug] route {route} new key vs old: {len(diff)} diffs: {repr(diff[:3])[:400]}",
                    flush=True,
                )
        if tr is None:
            out = self._impl(inputs, normalize, return_projected)
            if key not in self._untraceable:
                try:
                    self._capture(key, shape_key, inputs, normalize, return_projected)
                    self._set_image_plan(key, inputs, normalize, return_projected)
                except Exception as e:  # noqa: BLE001  (an op that cannot be traced: stay eager for this key)
                    import traceback

                    where = [
                        f"{fs.filename.rsplit('/', 1)[-1]}:{fs.lineno} {fs.name}"
                        for fs in traceback.extract_tb(e.__traceback__)
                    ]
                    print(
                        f"[pplx] trace capture failed, eager for this signature: {type(e).__name__}: "
                        f"{str(e).splitlines()[0][:160]} | at {where[-8:]}"
                    )
                    self._untraceable.add(key)
            return out
        for (_, src), (_, dst) in zip(tensors, tr.tensors):
            ttnn.copy(src, dst)
        self._set_image_plan(key, inputs, normalize, return_projected)
        return self._replay(tr, return_projected, borrow)

    def _set_image_plan(self, key, inputs, normalize: bool, return_projected: bool) -> None:
        """The inputs of trace `key` now hold the tables of this call. Another grid can have the same signature
        (1024 x 1024 and 2048 x 512 pixels), so the plan that owned the trace before must not find it any more."""
        self._image_traces = {k: v for k, v in self._image_traces.items() if v != key}
        if getattr(inputs, "image_plan", None) is not None:
            self._image_traces[(inputs.image_plan, normalize, return_projected)] = key
            self._image_plans.append((inputs.image_plan, *inputs.image_seen))
        live, seen = {k[0] for k in self._image_traces}, set()
        self._image_plans = [p for p in self._image_plans if p[0] in live and not (p[0] in seen or seen.add(p[0]))]

    def _replay(self, tr: _Trace, return_projected: bool, borrow: bool = False):
        for tid in tr.trace_ids:
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
        return self._trace_outputs(tr, return_projected, borrow)

    def free_output(self, out: ttnn.Tensor) -> None:
        """Deallocates a result of `forward`, unless it is a buffer of a live trace (see borrow)."""
        if not any(out is t for tr in self._traces.values() for t in tr.outputs):
            ttnn.deallocate(out)

    @staticmethod
    def _trace_outputs(tr: _Trace, return_projected: bool, borrow: bool = False):
        outs = tr.outputs if borrow else tuple(ttnn.clone(t, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in tr.outputs)
        return outs if return_projected else outs[0]

    def _upload_cq(self) -> int:
        """1 if the device was opened with a second command queue, else 0 (found once by using it)."""
        if self._cq is None:
            self._cq = 0
            if IMAGE_CQ:
                try:
                    ttnn.record_event(self.device, 1)
                    self._cq = 1
                except Exception:  # noqa: BLE001
                    pass
        return self._cq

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
        """Forward body for every route (what the trace captures)."""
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
            o = (
                self._impl(x, normalize, return_projected)
                if r == "fast"  # _impl (fast part may be bsplit)
                else self._twin_impl(x, normalize, return_projected, v2=(r == "twinv2"))
            )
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
        """The precise twin runs EAGERLY (no twin traces), and the first time it sees an input shape the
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
            o = (
                self.forward(x, normalize=normalize, return_projected=return_projected)
                if r == "fast"
                else self._run_twin(x, normalize, return_projected, v2=(r == "twinv2"))
            )
            out = o if out is None else self._concat_outs(out, o, return_projected)
        return out

    def _forward_impl(
        self, inputs: ModelInputs, normalize: bool = False, return_projected: bool = False
    ) -> ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]:
        self.load_device_weights()
        text = inputs.text
        h0, own = None, isinstance(inputs.vision, FastVisionInputs)
        if inputs.task == "image":
            dt = self.precision.residual_dtype
            embeds = self.text_model.embedding(
                text.input_ids,
                out_dtype=dt,
                layout=ttnn.ROW_MAJOR_LAYOUT if own and dt == ttnn.bfloat16 else ttnn.TILE_LAYOUT,
            )
            if isinstance(inputs.vision, FastVisionInputs):
                if self._before_pass is not None:  # a trace of its own: it runs while the pixels are uploaded
                    self._before_pass()
                image = self.fast_vision.forward(inputs.vision, self._before_pass)
                h0 = self.fast_vision.merge(embeds, image, inputs.vision, self.text_model.hidden_memory_config(text))
            else:
                image = self.vision_model(inputs.vision)
                h0 = self.merge_image_features(embeds, image, inputs.merge)
                ttnn.deallocate(embeds)
                ttnn.deallocate(image)
        # text rows with k * arange positions take the precomputed-table rope (TextModel.with_rope)
        self.text_model.build_arange_rope(self.rope)
        roped = self.text_model.with_rope(text, self.rope)
        cos, sin = roped.cos, roped.sin
        from models.demos.pplx_embed_v2_context.tt import mlp as _mlp  # short-span bf16 down (per trace key)

        from models.demos.pplx_embed_v2_context.tt import attention as _attn

        _mlp.DOWN_HP[0] = bool(getattr(inputs, "hp_down", False))
        _attn.SDPA_HP[0] = _mlp.DOWN_HP[0] and HP_SDPA  # short-span batches keep SDPA HiFi2
        try:
            hidden = self.text_model(roped, hidden_states=h0, own_hidden=own)
        finally:
            _mlp.DOWN_HP[0] = False
            _attn.SDPA_HP[0] = False
        if cos is not text.cos:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        if h0 is not None and not own:
            ttnn.deallocate(h0)
        # images: HF projects every token, then averages; the projection is linear, so the order does not matter
        pooled = self.head.pool(hidden, inputs.pool)
        ttnn.deallocate(hidden)
        projected = self.head.project(pooled, spread=inputs.task == "image")
        ttnn.deallocate(pooled)
        out = self.head.quantize(projected)
        if normalize:
            q = out
            out = self.head.normalize(q)
            ttnn.deallocate(q)
        if inputs.task == "image":  # untilized here, not on the host after the readback
            t, end = out, [d - 1 for d in out.shape]
            end[2] = inputs.pool.num_chunks - 1
            out = ttnn.untilize_with_unpadding(t, output_tensor_end=end, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(t)
        if return_projected:
            return out, projected
        ttnn.deallocate(projected)
        return out
