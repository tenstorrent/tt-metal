# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Standalone fp32 reference for Hy4's image input: preprocessing, the ViT (``vit.*``), the ``perceive`` adapter, the
placement of the visual rows in the prompt, and the 3-axis M-RoPE positions the backbone gets for them.

Follows transformers 5.24.0 ``models/hy_v4_vl`` (``HYV4VLImageProcessor``/``...Pil``, ``HYV4VLProcessor``,
``HYV4VLVisionModel``, ``HYV4VLModel.get_rope_index`` / ``forward``, ``HYV4VLRotaryEmbedding``); vLLM main
``vllm/models/hy_v4/common/vision.py`` computes the same tower (``use_2d_rope`` absent from config.json -> False in
vLLM and SGLang; transformers has no 2D RoPE at all).

* **Preprocess** (``preprocess``): RGB uint8 ``[H, W, 3]`` -> resize to ``smart_resize(H, W, factor=32,
  min_pixels=4,096, max_pixels=4,194,304)`` (both sides multiples of 32, aspect kept; bicubic; identity when the
  size is already such a size), ``x / 255``, ``(x - 0.5) / 0.5`` -> 16 x 16 patches in RASTER order (row-major over
  the ``gh x gw`` patch grid), each flattened channel-major ``[3, 16, 16]`` -> ``pixel_values [gh * gw, 768]``,
  ``grid_thw = [1, gh, gw]``.
* **ViT** (``vit_forward``): patch conv 16 x 16 stride 16 with bias (= a ``[768] -> [1536]`` matmul) + a learned
  position table ``[1 + 128 * 128, 1536]`` (row 0 unused) bilinearly resampled from 128 x 128 to ``gh x gw`` with
  ``scale_factor = (g + 0.1) / 128`` (``interpolate_pos``: the source coordinate is ``(i + 0.5) * 128 / (g + 0.1) -
  0.5``, NOT ``(i + 0.5) * 128 / g - 0.5``; a side of exactly 128 patches is taken unchanged); then 40 pre-LayerNorm blocks (eps 1e-5, with bias): full
  bidirectional attention within the image (16 heads x 96, q/k/v/o with bias, scale 96 ** -0.5, no RoPE), GELU
  (erf) MLP 1536 -> 6144 -> 1536 with bias.
* **Adapter** (``perceive``): RMSNorm(1536, eps 1e-5) -> 2 x 2 conv stride 2 (1536 -> 6144, bias) -> GELU -> 1 x 1
  conv (6144 -> 6144, bias) -> append the learned ``image_newline`` [6144] after every merged row -> rows in raster
  order: ``(gh / 2) * (gw / 2 + 1)`` embeddings of 6144.
* **Prompt** (chat template + processor): ``<image_start> <image_pad> x M <image_end>`` with M = the count above;
  the pads' embedding rows are replaced by the adapter's rows (``masked_scatter``), start/end stay text tokens.
* **Positions** (``mrope_positions``): text runs ``arange`` on all 3 axes from the running position; an image of merged
  grid ``h x w`` starting at ``s`` gets T = s, H = s + row, W = s + col (col 0..w, the newline column included);
  the next text token starts at ``max + 1 = s + max(h, w + 1)``. ``rope_delta = max_pos + 1 - S`` is added to the
  sequence index of every later (decode) token. The backbone's RoPE (MLA and indexer) takes frequency ``j`` (of 32)
  from axis H if ``j % 3 == 1 and j < 30``, W if ``j % 3 == 2 and j < 30``, else T (``mrope_cos_sin``); a text-only
  prompt is the one-axis RoPE.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

F32 = torch.float32

PATCH, MERGE, CHANNELS = 16, 2, 3
POS_EDGE = 128  # max_image_size 2048 / patch 16
MIN_PIXELS, MAX_PIXELS = 4096, 4194304  # processor_config.json
IMAGE_MEAN = IMAGE_STD = 0.5
MROPE_SECTION = (12, 10, 10)


# ------------------------------------------------------------------------------------------------ preprocess
def smart_resize(
    height: int, width: int, factor: int = PATCH * MERGE, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
):
    """transformers' hy_v4_vl ``smart_resize`` (the size the processor resizes to)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio above 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def preprocess(image_u8: torch.Tensor):
    """``[H, W, 3]`` uint8 RGB -> (pixel_values ``[gh * gw, 768]`` fp32, grid_thw ``[1, gh, gw]``). Only images whose
    size ``smart_resize`` keeps are accepted (the resize itself is the processor's PIL/torchvision bicubic, which
    the host runs; the goldens use such sizes)."""
    H, W, C = image_u8.shape
    assert C == CHANNELS and image_u8.dtype == torch.uint8
    if smart_resize(H, W) != (H, W):
        raise ValueError(f"{H} x {W} would be resized to {smart_resize(H, W)}: resize on the host first")
    x = image_u8.permute(2, 0, 1).to(F32) * (1.0 / 255.0)
    x = (x - IMAGE_MEAN) / IMAGE_STD
    gh, gw = H // PATCH, W // PATCH
    patches = x.reshape(C, gh, PATCH, gw, PATCH).permute(1, 3, 0, 2, 4).reshape(gh * gw, C * PATCH * PATCH)
    return patches.contiguous(), (1, gh, gw)


def num_image_tokens(gh: int, gw: int) -> int:
    return (gh // MERGE) * (gw // MERGE + 1)


# ------------------------------------------------------------------------------------------------ ViT
def vit_weights(ckpt, num_layers: int = 40) -> dict:
    """``vit.*`` in fp32 under their checkpoint names (without ``vit.``)."""
    names = [
        "embeddings.patch_embedding.weight",
        "embeddings.patch_embedding.bias",
        "embeddings.position_embedding.weight",
        "perceive.norm.weight",
        "perceive.proj.0.weight",
        "perceive.proj.0.bias",
        "perceive.proj.2.weight",
        "perceive.proj.2.bias",
        "perceive.image_newline",
    ]
    per_layer = [
        "input_layernorm.weight",
        "input_layernorm.bias",
        "post_attention_layernorm.weight",
        "post_attention_layernorm.bias",
        "self_attn.q_proj.weight",
        "self_attn.q_proj.bias",
        "self_attn.k_proj.weight",
        "self_attn.k_proj.bias",
        "self_attn.v_proj.weight",
        "self_attn.v_proj.bias",
        "self_attn.o_proj.weight",
        "self_attn.o_proj.bias",
        "mlp.dense_h_to_4h.weight",
        "mlp.dense_h_to_4h.bias",
        "mlp.dense_4h_to_h.weight",
        "mlp.dense_4h_to_h.bias",
    ]
    names += [f"layers.{i}.{n}" for i in range(num_layers) for n in per_layer]
    return {n: ckpt.get("vit." + n, F32) for n in names}


def _bilinear_src(out_size: int, scale: float, in_size: int):
    """PyTorch ``interpolate(mode='bilinear', align_corners=False, scale_factor=scale)``'s source taps: the source
    coordinate uses ``1 / scale`` (the given factor), clamped below at 0. A dimension whose output size equals the
    input size (a 128-patch side, i.e. 2,048 pixels) is copied unchanged: PyTorch takes that path whatever the factor
    (measured on torch 2.15 CPU; tests/hy4/test_hy4_dfly_vision.py)."""
    if out_size == in_size:
        idx = torch.arange(out_size)
        return idx, idx, torch.zeros(out_size, dtype=F32)
    src = ((torch.arange(out_size, dtype=torch.float64) + 0.5) / scale - 0.5).clamp(min=0.0)
    i0 = src.floor().long().clamp(max=in_size - 1)
    i1 = (i0 + 1).clamp(max=in_size - 1)
    frac = (src - i0.to(torch.float64)).to(F32)
    return i0, i1, frac


def interpolate_pos(table: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """The learned grid (``table[1:]`` as 128 x 128) resampled to ``gh x gw`` -> ``[gh * gw, D]`` raster order."""
    D = table.shape[-1]
    grid = table[1:].reshape(POS_EDGE, POS_EDGE, D).to(F32)
    r0, r1, fr = _bilinear_src(gh, (gh + 0.1) / POS_EDGE, POS_EDGE)
    c0, c1, fc = _bilinear_src(gw, (gw + 0.1) / POS_EDGE, POS_EDGE)
    rows = grid[r0] * (1 - fr)[:, None, None] + grid[r1] * fr[:, None, None]  # [gh, 128, D]
    out = rows[:, c0] * (1 - fc)[None, :, None] + rows[:, c1] * fc[None, :, None]  # [gh, gw, D]
    return out.reshape(gh * gw, D)


def vit_forward(
    w: dict,
    pixel_values: torch.Tensor,
    grid_thw,
    num_layers: int = 40,
    heads: int = 16,
    eps: float = 1e-5,
    keep_layers=(),
):
    """One image: ``[N, 768]`` -> (last block output ``[N, 1536]``, {layer: block output} for ``keep_layers``)."""
    _, gh, gw = grid_thw
    D = w["embeddings.patch_embedding.weight"].shape[0]
    x = (
        pixel_values.to(F32) @ w["embeddings.patch_embedding.weight"].reshape(D, -1).T
        + w["embeddings.patch_embedding.bias"]
    )
    x = x + interpolate_pos(w["embeddings.position_embedding.weight"], gh, gw)
    N, hd = x.shape[0], D // heads
    kept = {}
    for i in range(num_layers):
        p = f"layers.{i}."
        h = F.layer_norm(x, (D,), w[p + "input_layernorm.weight"], w[p + "input_layernorm.bias"], eps)
        q, k, v = (
            (h @ w[p + f"self_attn.{n}_proj.weight"].T + w[p + f"self_attn.{n}_proj.bias"])
            .view(N, heads, hd)
            .transpose(0, 1)
            for n in "qkv"
        )
        a = torch.softmax((q @ k.transpose(1, 2)) * hd**-0.5, dim=-1) @ v
        x = x + a.transpose(0, 1).reshape(N, D) @ w[p + "self_attn.o_proj.weight"].T + w[p + "self_attn.o_proj.bias"]
        h = F.layer_norm(x, (D,), w[p + "post_attention_layernorm.weight"], w[p + "post_attention_layernorm.bias"], eps)
        h = F.gelu(h @ w[p + "mlp.dense_h_to_4h.weight"].T + w[p + "mlp.dense_h_to_4h.bias"])
        x = x + h @ w[p + "mlp.dense_4h_to_h.weight"].T + w[p + "mlp.dense_4h_to_h.bias"]
        if i in keep_layers:
            kept[i] = x.clone()
    return x, kept


def perceive(w: dict, x: torch.Tensor, grid_thw, eps: float = 1e-5) -> torch.Tensor:
    """The adapter: ``[gh * gw, 1536]`` -> ``[(gh / 2) * (gw / 2 + 1), 6144]`` (newline after every merged row)."""
    _, gh, gw = grid_thw
    D = x.shape[-1]
    x = x.to(F32)
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w["perceive.norm.weight"]
    # 2 x 2 stride-2 conv as a matmul over each 2 x 2 window, flattened [C, kh, kw] like the conv weight
    win = (
        x.reshape(gh // MERGE, MERGE, gw // MERGE, MERGE, D)
        .permute(0, 2, 4, 1, 3)
        .reshape(gh // MERGE, gw // MERGE, D * MERGE * MERGE)
    )
    w0 = w["perceive.proj.0.weight"]
    y = F.gelu(win @ w0.reshape(w0.shape[0], -1).T + w["perceive.proj.0.bias"])
    w2 = w["perceive.proj.2.weight"]
    y = y @ w2.reshape(w2.shape[0], -1).T + w["perceive.proj.2.bias"]  # [gh/2, gw/2, 6144]
    nl = w["perceive.image_newline"].view(1, 1, -1).expand(y.shape[0], 1, -1)
    return torch.cat([y, nl], 1).reshape(-1, y.shape[-1])


# ------------------------------------------------------------------------------------------------ prompt, positions
def mrope_positions(mm_token_type_ids: torch.Tensor, image_grids) -> tuple[torch.Tensor, int]:
    """``[S]`` token types (0 text, 1 image) and one ``(t, gh, gw)`` per image -> (position_ids ``[3, S]``,
    rope_delta)."""
    types = mm_token_type_ids.tolist()
    out, cur, i, grids = [], 0, 0, iter(image_grids)
    while i < len(types):
        j = i
        while j < len(types) and types[j] == types[i]:
            j += 1
        if types[i] == 0:
            out.append(torch.arange(cur, cur + j - i).view(1, -1).expand(3, -1))
            cur += j - i
        else:
            t, gh, gw = next(grids)
            h, w = gh // MERGE, gw // MERGE
            assert t == 1 and j - i == h * (w + 1), (j - i, h, w)
            rows = torch.arange(h).repeat_interleave(w + 1)
            cols = torch.arange(w + 1).repeat(h)
            out.append(torch.stack([torch.full_like(rows, cur), cur + rows, cur + cols]))
            cur = cur + max(h, w + 1)
        i = j
    pos = torch.cat(out, 1)
    return pos, int(pos.max()) + 1 - len(types)


def mrope_axis_of_frequency(num_freqs: int = 32, section=MROPE_SECTION) -> torch.Tensor:
    """Axis (0 T, 1 H, 2 W) whose position drives each RoPE frequency (``mrope_interleaved``)."""
    axis = torch.zeros(num_freqs, dtype=torch.long)
    for a, off in ((1, 1), (2, 2)):
        axis[off : section[a] * 3 : 3] = a
    return axis


def mrope_cos_sin(position_ids: torch.Tensor, dim: int = 64, theta: float = 1e7, section=MROPE_SECTION):
    """``[3, S]`` -> cos, sin ``[S, dim / 2]`` (angles in fp64, rounded once), as the reference's ``rope_cos_sin``."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(torch.float64) / dim))
    axis = mrope_axis_of_frequency(dim // 2, section)
    pos = position_ids.to(torch.float64)[axis]  # [32, S]: per frequency, its axis's positions
    ang = pos.T * inv_freq[None, :]
    return ang.cos().to(F32), ang.sin().to(F32)


def scatter_image_rows(
    embeds: torch.Tensor, input_ids: torch.Tensor, image_rows: torch.Tensor, image_token_id: int = 120120
):
    """The backbone's input rows: the token embeddings with the pad rows replaced, in order, by the image rows."""
    mask = input_ids == image_token_id
    assert int(mask.sum()) == image_rows.shape[0], (int(mask.sum()), image_rows.shape)
    out = embeds.clone()
    out[mask] = image_rows.to(out.dtype)
    return out


# ------------------------------------------------------------------------------------------------ test images
def synthetic_image(kind: str) -> torch.Tensor:
    """Deterministic test images (no download): ``shapes`` 192 x 256 (a red disc and a blue square on white, a green
    bar); ``gradient`` 64 x 96 (smooth RGB ramps plus a checker)."""
    if kind == "shapes":
        H, W = 192, 256
        yy, xx = torch.meshgrid(torch.arange(H, dtype=F32), torch.arange(W, dtype=F32), indexing="ij")
        img = torch.full((H, W, 3), 255.0)
        disc = (yy - 96) ** 2 + (xx - 70) ** 2 <= 45**2
        img[disc] = torch.tensor([220.0, 30.0, 30.0])
        square = (yy >= 56) & (yy < 136) & (xx >= 150) & (xx < 230)
        img[square] = torch.tensor([30.0, 60.0, 210.0])
        bar = (yy >= 165) & (yy < 180) & (xx >= 20) & (xx < 236)
        img[bar] = torch.tensor([40.0, 170.0, 60.0])
        return img.to(torch.uint8)
    if kind == "gradient":
        H, W = 64, 96
        yy, xx = torch.meshgrid(torch.arange(H, dtype=F32), torch.arange(W, dtype=F32), indexing="ij")
        r = xx / (W - 1) * 255
        g = yy / (H - 1) * 255
        b = (((yy // 8 + xx // 8) % 2) * 200 + 27).to(F32)
        return torch.stack([r, g, b], -1).round().clamp(0, 255).to(torch.uint8)
    raise ValueError(kind)
