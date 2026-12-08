# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Single-user prefill of Qwen3-VL (text and images) into the paged KV cache, for a disaggregated server.

``Qwen3VLPrefill`` builds the text model (and, on first use, the vision tower) once on a mesh and then prefills one
request at a time: positions ``[0, len(prompt_ids) - 1)`` go into the KV cache; the last prompt token is left for the
decoder, which computes it at position ``len(prompt_ids) - 1 + rope_delta``.

Per request:
  1. Images (optional) run through the vision tower one image at a time (``DropInVisionTransformer.forward_to_host``).
  2. Host embeddings of the prompt, the image-token rows replaced by the image embeddings (HF ``masked_scatter``),
     padded with the pad-token embedding to a power of two (at least 128).
  3. M-RoPE positions from HF ``Qwen3VLModel.get_rope_index`` (only the config is used); cos/sin from HF
     ``Qwen3VLTextRotaryEmbedding`` in the meta (interleaved) layout the tt attention rotates.
  4. ``Generator.prefill_forward_single_user_text`` with the deepstack features, which the text model adds after
     decoder layers 0, 1, 2.

KV layout on device: each layer's ``attention.layer_past`` is ``[K, V]``, per device ``[max_num_blocks,
n_kv_heads / num_devices, block_size, head_dim]``; device ``j`` of the 1xN mesh holds KV heads ``[j * h, (j + 1) * h)``.
K is stored after k_norm and RoPE in the meta interleaved head_dim order ``[k0, k64, k1, k65, ...]``
(``load_checkpoints.permute_1d`` gives HF's rotate-half order); V is not permuted. ``read_kv`` returns both in HF
order.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

import ttnn

IMAGE_PAD_TOKEN_FALLBACK = 151643  # Qwen <|endoftext|>, the pad token when the tokenizer gives none


@dataclass
class PrefillResult:
    n: int  # positions prefilled: len(prompt_ids) - 1
    rope_delta: int  # decode position = cache position + rope_delta (0 for text)
    logits_last: torch.Tensor  # [vocab] float32 logits at position n - 1
    n_image_tokens: int = 0
    vision_info: Optional[list] = None
    timings: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------
# Pure torch helpers
# ---------------------------------------------------------------------------------------------------------
_ROPE_INDEX_MODELS = {}


def mm_token_type_ids(hf_config, ids):
    """HF processor's mm_token_type_ids: 1 at image tokens, 2 at video tokens, else 0."""
    mm = torch.zeros_like(ids)
    mm[ids == hf_config.image_token_id] = 1
    if getattr(hf_config, "video_token_id", None) is not None:
        mm[ids == hf_config.video_token_id] = 2
    return mm


def get_rope_index(hf_config, ids, image_grid_thw=None, attention_mask=None):
    """HF Qwen3VLModel.get_rope_index on a meta-device model (it only reads the config).
    ids [L] -> M-RoPE positions [3, L] and the rope delta (int)."""
    import inspect

    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    key = id(hf_config)
    if key not in _ROPE_INDEX_MODELS:
        with torch.device("meta"):
            _ROPE_INDEX_MODELS[key] = Qwen3VLModel(hf_config)
    fn = _ROPE_INDEX_MODELS[key].get_rope_index
    if attention_mask is None:
        attention_mask = torch.ones(1, len(ids), dtype=torch.long)
    kw = dict(image_grid_thw=image_grid_thw, video_grid_thw=None, attention_mask=attention_mask)
    if "mm_token_type_ids" in inspect.signature(fn).parameters:  # transformers >= 5
        kw["mm_token_type_ids"] = mm_token_type_ids(hf_config, ids)[None]
    pos, delta = fn(ids[None], **kw)
    return pos[:, 0], int(delta.reshape(-1)[0])


def rope_cos_sin(text_config, positions):
    """M-RoPE positions [3, P] -> cos, sin [1, 1, P, head_dim] float32 in the meta (interleaved) layout."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

    from models.tt_transformers.tt.load_checkpoints import convert_rope_style_hf_to_meta

    rot = Qwen3VLTextRotaryEmbedding(text_config)
    cos_hf, sin_hf = rot(torch.zeros(1, dtype=torch.float32), positions[:, None, :])  # [1, P, D], HF layout
    hd = cos_hf.shape[-1]
    assert torch.equal(cos_hf[..., : hd // 2], cos_hf[..., hd // 2 :]), "HF cos halves differ"
    cos, sin = convert_rope_style_hf_to_meta(cos_hf.unsqueeze(1), sin_hf.unsqueeze(1))
    return cos.float(), sin.float()


def splice_image_embeds(x, ids, image_token_id, image_embeds, deepstack):
    """HF masked_scatter on host: x [P, H] -> x with the image-token rows replaced, plus the deepstack features as
    [P, H] tensors that are zero outside the image rows (the text model adds feature i after decoder layer i)."""
    rows = (ids == image_token_id).nonzero().flatten()
    assert len(rows) == image_embeds.shape[0], f"{len(rows)} image tokens vs {image_embeds.shape[0]} embeddings"
    x = x.clone()
    x[rows] = image_embeds.to(x.dtype)
    features = []
    for d in deepstack:
        assert d.shape == image_embeds.shape, f"deepstack {tuple(d.shape)} vs embeds {tuple(image_embeds.shape)}"
        z = torch.zeros_like(x)
        z[rows] = d.to(x.dtype)
        features.append(z)
    return x, features


def prefill_length(n, max_seq_len):
    """Padded prefill length: the next power of two, at least 128 (as the qwen3_vl demo)."""
    return min(max_seq_len, max(2 ** math.ceil(math.log2(max(n, 1))), 128))


def load_hf_visual(hf_model_dir, hf_config, dtype=torch.float32):
    """HF Qwen3VLVisionModel alone (no LM load) from a checkpoint's model.visual.* tensors."""
    from safetensors import safe_open
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    vis = Qwen3VLVisionModel(hf_config.vision_config)
    index = os.path.join(hf_model_dir, "model.safetensors.index.json")
    files = (
        sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
    )
    prefix, sd = "model.visual.", {}
    for f in files:
        with safe_open(os.path.join(hf_model_dir, f), framework="pt") as h:
            for k in h.keys():
                if k.startswith(prefix):
                    sd[k[len(prefix) :]] = h.get_tensor(k).to(dtype)
    vis.load_state_dict(sd, strict=True)
    return vis.to(dtype).eval()


def build_vision(mesh, hf_model_dir, hf_config, max_seq_len, vision_precision="full", log=print):
    """The vision tower alone (``DropInVisionTransformer``, weights replicated on every device of ``mesh``)."""
    from models.demos.qwen3_vl.tt.model import DropInVisionTransformer
    from models.demos.qwen3_vl.tt.model_config import VisionModelArgs, vision_optimizations

    t0 = time.time()
    hf_visual = load_hf_visual(hf_model_dir, hf_config)
    opt, wdtype = vision_optimizations(vision_precision, hf_config.vision_config.depth, hf_model_dir)
    vargs = VisionModelArgs(
        mesh, max_batch_size=1, max_seq_len=max_seq_len, optimizations=opt, vision_precision=vision_precision
    )
    vision = DropInVisionTransformer(hf_visual, vargs, dtype=wdtype, debug=False)
    log(f"Qwen3-VL vision tower ({vision_precision}) built in {time.time() - t0:.0f}s")
    return vision


def encode_images(vision, pixel_values, image_grid_thw):
    """-> image embeddings [N, H] and the deepstack features [N, H] each, on host (float32)."""
    assert bool((image_grid_thw[:, 0] == 1).all()), "video / multi-frame grids are not supported"
    return vision.forward_to_host(pixel_values, image_grid_thw)


# ---------------------------------------------------------------------------------------------------------
# Device prefill
# ---------------------------------------------------------------------------------------------------------
class Qwen3VLPrefill:
    """Qwen3-VL text model (and vision tower) on a 1xN mesh, prefilling one user into a paged KV cache.

    Args:
        mesh: an open 1xN mesh device (TP over the N devices).
        max_seq_len: KV cache length (positions).
        block_size: KV cache page size; the page table is the identity, so a prompt's KV is in blocks
            [0, ceil(n / block_size)).
        precision: "accuracy" (BF16 wqkv/wo/KV cache, HiFi4 attention) or "performance" (demo default).
        weights_dtype: text-model weight dtype.
        vision_precision: "full" (BF16 / fp32-accumulating vision tower) or "demo"; see VisionModelArgs.
    The HF checkpoint comes from $HF_MODEL (as ModelArgs reads it); its weight cache from $TT_CACHE_PATH.
    """

    def __init__(
        self,
        mesh,
        max_seq_len=4096,
        block_size=32,
        precision="accuracy",
        weights_dtype=ttnn.bfloat8_b,
        vision_precision="full",
        log=print,
    ):
        from transformers import AutoConfig

        from models.demos.qwen3_vl.tt.common import PagedAttentionConfig
        from models.demos.qwen3_vl.tt.generator import Generator
        from models.demos.qwen3_vl.tt.model import Transformer
        from models.tt_transformers.tt.model_config import DecodersPrecision, ModelArgs

        self.mesh, self.max_seq_len, self.block_size = mesh, max_seq_len, block_size
        self.vision_precision, self.log = vision_precision, log
        self.hf_model_dir = os.environ["HF_MODEL"]
        self.hf_config = AutoConfig.from_pretrained(self.hf_model_dir)

        t0 = time.time()
        preset = DecodersPrecision.accuracy if precision == "accuracy" else DecodersPrecision.performance
        args = ModelArgs(
            mesh,
            instruct=True,
            max_batch_size=1,
            optimizations=lambda ma: preset(ma.n_layers, ma.model_name),
            max_seq_len=max_seq_len,
        )
        assert args.cluster_shape[0] == 1, "tt_transformers TP expects a 1xN mesh"
        assert not args.use_hf_rope, "read_kv's K un-permutation assumes meta-style RoPE"
        self.model_args = args
        self.n_kv_heads, self.head_dim = args.n_kv_heads, args.head_dim

        state_dict = args.load_state_dict()
        emb_key = next(k for k in state_dict if k.endswith("tok_embeddings.weight"))
        self.embedding = state_dict[emb_key]
        tok = args.tokenizer
        self.pad_id = tok.pad_token_id if tok is not None and tok.pad_token_id is not None else IMAGE_PAD_TOKEN_FALLBACK

        self.paged_config = PagedAttentionConfig(
            block_size=block_size, max_num_blocks=math.ceil(max_seq_len / block_size)
        )
        self.model = Transformer(
            args=args,
            mesh_device=mesh,
            dtype=weights_dtype,
            state_dict=state_dict,
            weight_cache_path=args.weight_cache_path(weights_dtype),
            paged_attention_config=self.paged_config,
        )
        del state_dict
        args.use_qk_fused = False  # as demo.py
        self.kv_cache = [layer.attention.layer_past for layer in self.model.layers]
        self.generator = Generator(self.model, args, mesh, processor=None, tokenizer=tok)
        self.page_table = torch.arange(self.paged_config.max_num_blocks, dtype=torch.int32).reshape(1, -1)
        self._vision = None
        log(
            f"Qwen3VLPrefill: {args.model_name} on {args.device_name} {list(args.cluster_shape)}, {args.n_layers} layers, "
            f"KV cache {self.kv_cache[0][0].dtype}, built in {time.time() - t0:.0f}s"
        )

    # --- vision ---
    @property
    def vision(self):
        """DropInVisionTransformer on the same mesh (weights replicated on every device), built on first use."""
        if self._vision is None:
            self._vision = build_vision(
                self.mesh, self.hf_model_dir, self.hf_config, self.max_seq_len, self.vision_precision, self.log
            )
        return self._vision

    def encode_images(self, pixel_values, image_grid_thw):
        """-> image embeddings [N, H] and the deepstack features [N, H] each, on host (float32)."""
        return encode_images(self.vision, pixel_values, image_grid_thw)

    # --- prefill ---
    def prefill(self, prompt_ids, pixel_values=None, image_grid_thw=None, image_embeds=None, n_prefill=None):
        """Prefill positions [0, n_prefill) of one user into the KV cache (default: all but the last prompt token).

        prompt_ids: the full prompt (list or 1D tensor), as the HF processor gives it (images expanded to
        image-pad tokens). pixel_values / image_grid_thw: the processor's image inputs, if the prompt has images.
        image_embeds: optional (embeds, deepstack) computed elsewhere, used instead of the vision tower.
        n_prefill: positions to prefill, at most len(prompt_ids) (a disaggregated engine stops at a block
        boundary and the decoder feeds the rest); the M-RoPE delta is still the full prompt's."""
        t_req = time.time()
        timings = {}
        full = torch.as_tensor(prompt_ids, dtype=torch.long).reshape(-1)
        n = len(full) - 1 if n_prefill is None else int(n_prefill)
        assert 0 < n <= len(full), f"n_prefill {n} outside (0, {len(full)}]"
        ids = full[:n]
        P = prefill_length(n, self.max_seq_len)
        assert (
            0 < n <= P <= self.max_seq_len
        ), f"prompt of {len(full)} tokens does not fit max_seq_len {self.max_seq_len}"
        cfg = self.hf_config
        image_rows = ids == cfg.image_token_id
        if n < len(full):
            assert int(full[n]) != cfg.image_token_id, "the first decoded prompt token must be text"
        n_image_tokens = int(image_rows.sum())

        # 1. images
        vision_info = None
        if n_image_tokens:
            assert image_grid_thw is not None, "prompt has image tokens but no image_grid_thw"
            grid = torch.as_tensor(image_grid_thw).reshape(-1, 3).long()
            sms = cfg.vision_config.spatial_merge_size
            assert n_image_tokens == int((grid.prod(-1) // sms**2).sum()), "image tokens != sum(grid) / merge^2"
            if image_embeds is None:
                t0 = time.time()
                image_embeds = self.encode_images(pixel_values, grid)
                vision_info = {"seconds": time.time() - t0, "grids": grid.tolist()}
                timings["vision_s"] = vision_info["seconds"]
        else:
            grid = None

        # 2. embeddings, padded with the pad-token embedding
        t0 = time.time()
        x = torch.nn.functional.embedding(ids, self.embedding).to(torch.bfloat16)
        x = torch.cat([x, self.embedding[self.pad_id].to(torch.bfloat16)[None].expand(P - n, -1)], 0)  # [P, H]
        deepstack_tt = None
        if n_image_tokens:
            embeds, deepstack = image_embeds
            x, features = splice_image_embeds(
                x,
                torch.nn.functional.pad(ids, (0, P - n), value=self.pad_id),
                cfg.image_token_id,
                embeds.float(),
                [d.float() for d in deepstack],
            )
            deepstack_tt = [
                ttnn.from_torch(
                    f,
                    device=self.mesh,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ShardTensor2dMesh(
                        self.mesh, dims=(None, 1), mesh_shape=self.model_args.cluster_shape
                    ),
                )
                for f in features
            ]
        x_tt = ttnn.from_torch(
            x[None],
            device=self.mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, dims=(None, 2), mesh_shape=self.model_args.cluster_shape),
        )

        # 3. M-RoPE: positions of the padded prefill input, and the delta of the full prompt (as HF caches it)
        padded_ids = torch.nn.functional.pad(ids, (0, P - n), value=self.pad_id)
        positions, _ = get_rope_index(cfg, padded_ids, grid)
        _, rope_delta = get_rope_index(cfg, full, grid)
        cos, sin = rope_cos_sin(cfg.text_config, positions)
        timings["host_inputs_s"] = time.time() - t0

        # 4. prefill
        t0 = time.time()
        page_table_user = self.generator._ttt_generator._get_prefill_user_page_table(self.page_table, self.kv_cache, n)
        kw = {} if deepstack_tt is None else {"deepstack_visual_embeds": deepstack_tt}
        logits = self.generator.prefill_forward_single_user_text(
            x_tt,
            page_table=page_table_user,
            user_id=0,
            last_token_idx=n - 1,
            rot_mats=(cos, sin),
            kv_cache=self.kv_cache,
            **kw,
        )
        ttnn.synchronize_device(self.mesh)
        for t in deepstack_tt or []:
            ttnn.deallocate(t)
        timings["prefill_s"] = time.time() - t0
        timings["total_s"] = time.time() - t_req
        return PrefillResult(
            n=n,
            rope_delta=rope_delta,
            logits_last=logits.reshape(-1).float().clone(),
            n_image_tokens=n_image_tokens,
            vision_info=vision_info,
            timings=timings,
        )

    # --- KV readback ---
    def _read_cache(self, t, n_blocks):
        """First n_blocks of one paged cache tensor -> torch [n_blocks, n_kv_heads, block_size, head_dim] in the
        cache dtype. Per-device reads + torch.cat (ttnn's 2D mesh composer costs ~20x the reads)."""
        sh = list(t.shape)
        part = ttnn.slice(t, [0, 0, 0, 0], [n_blocks, sh[1], sh[2], sh[3]])
        rm = ttnn.to_layout(part, ttnn.ROW_MAJOR_LAYOUT)  # untilize on device
        ttnn.deallocate(part)
        out = torch.cat([ttnn.to_torch(x) for x in ttnn.get_device_tensors(rm)], dim=1)
        ttnn.deallocate(rm)
        return out

    def read_kv(self, n):
        """KV of positions [0, n) of every layer -> k, v torch bfloat16 [layers, n, n_kv_heads, head_dim] in HF order
        (K after k_norm and RoPE, rotate-half head_dim order, as HF past_key_values)."""
        from models.tt_transformers.tt.load_checkpoints import permute_1d

        n_blocks = math.ceil(n / self.block_size)
        rows = self.page_table[0, :n_blocks].long()
        ks, vs = [], []
        for k_cache, v_cache in self.kv_cache:
            out = []
            for t in (k_cache, v_cache):
                c = self._read_cache(t, n_blocks)[rows]  # identity page table: blocks in order
                c = c.permute(1, 0, 2, 3).reshape(c.shape[1], n_blocks * self.block_size, c.shape[3])[:, :n]
                out.append(c)
            ks.append(permute_1d(out[0]).transpose(0, 1).to(torch.bfloat16))
            vs.append(out[1].transpose(0, 1).to(torch.bfloat16))
        return torch.stack(ks), torch.stack(vs)
