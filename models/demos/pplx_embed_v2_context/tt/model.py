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

    def deallocate(self) -> None:
        self.text.deallocate()
        self.pool.deallocate()
        if self.vision is not None:
            self.vision.deallocate()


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
        return ModelInputs(task, text, pool, chunk_mask, vision, merge)

    @staticmethod
    def to_torch(out: ttnn.Tensor, inputs: ModelInputs) -> list[torch.Tensor]:
        """[1, B, C_pad, D] -> one [chunks, D] float32 tensor per row (HF's returned rows)."""
        x = ttnn.to_torch(out).float()[0]
        return [x[b, : inputs.chunk_mask.shape[1]][inputs.chunk_mask[b]] for b in range(x.shape[0])]

    # ---- device forward ------------------------------------------------------------------------
    def merge_image_features(self, embeds: ttnn.Tensor, image: ttnn.Tensor, pieces) -> ttnn.Tensor:
        """Rows of embeds [1, 1, N, H] replaced by image feature rows per the merge plan (exact copy)."""
        width = embeds.shape[-1]
        e = ttnn.to_layout(embeds, ttnn.ROW_MAJOR_LAYOUT)
        v = ttnn.to_layout(image, ttnn.ROW_MAJOR_LAYOUT)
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

    def forward(
        self, inputs: ModelInputs, normalize: bool = False, return_projected: bool = False
    ) -> ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]:
        """-> embeddings [1, B, C_pad, D] fp32 (int8 values, L2-normalized if normalize); with
        return_projected also the unquantized projected vectors [1, B, C_pad, D] fp32."""
        self.load_device_weights()
        text = inputs.text
        h0 = None
        if inputs.task == "image":
            image = self.vision_model(inputs.vision)
            embeds = self.text_model.embedding(text.input_ids, out_dtype=self.precision.residual_dtype)
            h0 = self.merge_image_features(embeds, image, inputs.merge)
            ttnn.deallocate(embeds)
            ttnn.deallocate(image)
        cos, sin = self.rope(text.position_ids)
        hidden = self.text_model(replace(text, cos=cos, sin=sin), hidden_states=h0)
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
