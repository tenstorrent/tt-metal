# SPDX-License-Identifier: Apache-2.0
"""Qwen4 vision encoder on the HOST (CPU torch), self-contained (no transformers modeling import: the served stack pins
transformers 5.16, which has no qwen4_moe). Op for op as transformers 5.26.0 Qwen4MoeVisionModel:

  patch_embed  Conv3d(3 -> 1152, kernel = stride = (2, 16, 16)) over pixel_values [N, 3*2*16*16]
  + pos_embed  learned 48 x 48 table, bilinear (align_corners=True) resampled to each image's (h, w) patch grid,
               patches in spatial-merge-block order (2 x 2 blocks)
  27 blocks    x + attn(LN1(x)); x + MLP(LN2(x)) (LayerNorm eps 1e-6, MLP gelu_tanh 1152 -> 4304 -> 1152);
               attention: qkv (bias), 16 heads x 72, 2D axial RoPE (theta 1e4, inv_freq over 36 dims; cos/sin =
               [h-freqs | w-freqs] repeated twice), full attention within each frame (cu_seqlens), proj (bias)
  merger       LN(1152) -> view 4 x 1152 = 4608 -> fc1 4608 -> GELU(exact) -> fc2 -> 2048
Output: [sum(t * h * w / 4), 2048] in the order of the <|image_pad|> placeholders.

Validated against HF (reference/vision_ref.load_visual) by tools/vision_check.py (F1).
"""

import math

import torch
import torch.nn.functional as F


class VisionCfg:
    def __init__(self, vc: dict):
        g = vc.get if isinstance(vc, dict) else (lambda k, d=None: getattr(vc, k, d))
        self.depth = int(g("depth"))
        self.hidden = int(g("hidden_size"))
        self.heads = int(g("num_heads"))
        self.inter = int(g("intermediate_size"))
        self.out_hidden = int(g("out_hidden_size"))
        self.patch = int(g("patch_size"))
        self.merge = int(g("spatial_merge_size"))
        self.tpatch = int(g("temporal_patch_size"))
        self.in_ch = int(g("in_channels", 3))
        self.npos = int(g("num_position_embeddings"))
        rp = g("rope_parameters", None) or {}
        self.theta = float(rp.get("rope_theta", 10000.0))
        assert g("hidden_act") in ("gelu_pytorch_tanh",), g("hidden_act")
        assert not (g("deepstack_visual_indexes", None) or []), "deepstack not supported"
        self.head_dim = self.hidden // self.heads
        self.side = int(math.isqrt(self.npos))


def _axis_taps(index, size, side):
    """bilinear, align_corners=True, border padding (transformers vision_utils._interpolation_axis_taps_weights)"""
    index = index.to(torch.float32)
    src = index * (side - 1) / torch.clamp(size - 1, min=1)
    floor = torch.floor(src)
    offsets = torch.arange(0, 2)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    w = (1 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0)
    return taps, w


def interp_indices_weights(grid_thw, side, merge):
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum())) - starts) % (heights * widths)
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col
    ht, hw = _axis_taps(row, heights, side)
    wt, ww = _axis_taps(col, widths, side)
    idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4)
    wts = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
    return idx, wts


def vision_pos_ids(grid_thw, merge):
    out = []
    for t, h, w in grid_thw.tolist():
        hp, wp = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        shp = (h // merge, merge, w // merge, merge)
        hp = hp.reshape(shp).transpose(1, 2).flatten()
        wp = wp.reshape(shp).transpose(1, 2).flatten()
        out.append(torch.stack([hp, wp], -1).repeat(t, 1))
    return torch.cat(out, 0)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class Qwen4VisionHost:
    """weights: dict name -> tensor with keys relative to `model.visual.` (HF names). dtype: compute dtype on CPU.
    attn: "sdpa" (F.scaled_dot_product_attention per frame) or "eager" (HF eager math, fp32 softmax)."""

    def __init__(self, cfg: VisionCfg, weights: dict, dtype=torch.float32, attn="sdpa"):
        self.c, self.dtype, self.attn = cfg, dtype, attn
        W = {k: v.to(dtype) for k, v in weights.items()}
        self.W = W
        self.inv_freq = 1.0 / (
            cfg.theta ** (torch.arange(0, cfg.head_dim // 2, 2, dtype=torch.float) / (cfg.head_dim // 2))
        )

    @classmethod
    def from_checkpoint(cls, ckpt_dir, dtype=torch.float32, attn="sdpa"):
        import json

        from safetensors import safe_open

        conf = json.load(open(f"{ckpt_dir}/config.json"))
        wm = json.load(open(f"{ckpt_dir}/model.safetensors.index.json"))["weight_map"]
        pre = "model.visual."
        files = {}
        for k, f in wm.items():
            if k.startswith(pre):
                files.setdefault(f, []).append(k)
        W = {}
        for f, ks in files.items():
            with safe_open(f"{ckpt_dir}/{f}", framework="pt") as h:
                for k in ks:
                    W[k[len(pre) :]] = h.get_tensor(k)
        return cls(VisionCfg(conf["vision_config"]), W, dtype=dtype, attn=attn)

    def _ln(self, x, p):
        return F.layer_norm(x, (x.shape[-1],), self.W[p + ".weight"], self.W[p + ".bias"], 1e-6)

    def _lin(self, x, p):
        return F.linear(x, self.W[p + ".weight"], self.W.get(p + ".bias"))

    @torch.no_grad()
    def __call__(self, pixel_values, grid_thw):
        c, W = self.c, self.W
        grid_thw = torch.as_tensor(grid_thw).reshape(-1, 3).long()
        x = pixel_values.to(self.dtype).view(-1, c.in_ch, c.tpatch, c.patch, c.patch)
        x = F.conv3d(x, W["patch_embed.proj.weight"], W["patch_embed.proj.bias"], stride=(c.tpatch, c.patch, c.patch))
        x = x.view(-1, c.hidden)
        idx, wts = interp_indices_weights(grid_thw, c.side, c.merge)
        pe = (F.embedding(idx, W["pos_embed.weight"]) * wts[:, :, None]).sum(1)  # fp32 weights, as HF
        x = x + pe.to(x.dtype)
        pid = vision_pos_ids(grid_thw, c.merge)
        freqs = pid[..., None].float() * self.inv_freq  # [N, 2, 18]
        f = freqs.flatten(1)
        emb = torch.cat([f, f], -1)  # [N, 72]
        cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]  # fp32, broadcast over heads
        seg = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).tolist()
        N = x.shape[0]
        for i in range(c.depth):
            p = f"blocks.{i}."
            h = self._ln(x, p + "norm1")
            qkv = self._lin(h, p + "attn.qkv").reshape(N, 3, c.heads, -1).permute(1, 0, 2, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]
            qf, kf = q.float(), k.float()
            q = (qf * cos + _rotate_half(qf) * sin).to(self.dtype)
            k = (kf * cos + _rotate_half(kf) * sin).to(self.dtype)
            outs, o = [], 0
            for n in seg:
                qs, ks, vs = (t[o : o + n].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
                if self.attn == "eager":
                    a = torch.matmul(qs, ks.transpose(2, 3)) * c.head_dim**-0.5
                    a = F.softmax(a, dim=-1, dtype=torch.float32).to(qs.dtype)
                    r = torch.matmul(a, vs)
                else:
                    r = F.scaled_dot_product_attention(qs, ks, vs, scale=c.head_dim**-0.5)
                outs.append(r[0].transpose(0, 1).reshape(n, -1))
                o += n
            x = x + self._lin(torch.cat(outs, 0), p + "attn.proj")
            h = self._ln(x, p + "norm2")
            x = x + self._lin(F.gelu(self._lin(h, p + "mlp.linear_fc1"), approximate="tanh"), p + "mlp.linear_fc2")
        x = self._ln(x, "merger.norm").view(-1, c.hidden * c.merge * c.merge)
        x = self._lin(F.gelu(self._lin(x, "merger.linear_fc1")), "merger.linear_fc2")
        return x


IMAGE_TOKEN = 248056
VIDEO_TOKEN = 248057


def mrope_delta(grids, merge=2):
    """decode M-RoPE offset after the prompt (index + delta), when text follows the last image: each image advances the
    position by max(h, w) / merge while taking t * (h / merge) * (w / merge) tokens"""
    return sum(max(h, w) // merge - t * (h // merge) * (w // merge) for t, h, w in grids)


def rope_index(input_ids, grids, merge=2, image_token=IMAGE_TOKEN, video_token=VIDEO_TOKEN, partial_tail=False):
    """3D (t, h, w) M-RoPE positions of one prompt, as HF Qwen4MoeModel.get_rope_index (transformers 5.26).
    input_ids [L] (with the <|image_pad|> / <|video_pad|> placeholders expanded); grids: (t, h, w) per placeholder run in
    prompt order, videos already split into their temporal groups as (1, h, w) each (see ordered_grids; HF does the same
    split: every group sits between its own timestamp text and vision_start / vision_end, positioned like an image).
    Returns P3 [3, L] int64 and delta = max(P3) + 1 - L (decode position = index + delta)."""
    ids = torch.as_tensor(input_ids).reshape(-1)
    L = ids.numel()
    is_img = ((ids == image_token) | (ids == video_token)).tolist()
    P3 = torch.empty(3, L, dtype=torch.long)
    pos, i, gi = 0, 0, 0
    while i < L:
        if not is_img[i]:
            j = i
            while j < L and not is_img[j]:
                j += 1
            P3[:, i:j] = torch.arange(pos, pos + j - i)
            pos += j - i
            i = j
            continue
        t, h, w = (int(v) for v in grids[gi])
        gi += 1
        lh, lw = h // merge, w // merge
        n = t * lh * lw
        tt = torch.arange(t).view(-1, 1, 1).expand(t, lh, lw).reshape(-1)
        hh = torch.arange(lh).view(1, -1, 1).expand(t, lh, lw).reshape(-1)
        ww = torch.arange(lw).view(1, 1, -1).expand(t, lh, lw).reshape(-1)
        m = n
        if partial_tail and i + n > L:  # the history ends inside this image (chunked prefill): its first L - i rows
            m = L - i
        assert all(is_img[i : i + m]) and (i + m == L or not is_img[i + m]), "placeholder run != grid size"
        P3[0, i : i + m] = tt[:m] + pos
        P3[1, i : i + m] = hh[:m] + pos
        P3[2, i : i + m] = ww[:m] + pos
        pos += max(h, w) // merge
        i += m
    assert gi == len(grids) or partial_tail, (gi, len(grids))
    delta = int(P3.max()) + 1 - L if L else 0
    return P3, delta


def ordered_grids(input_ids, image_grids=None, video_grids=None, image_token=IMAGE_TOKEN, video_token=VIDEO_TOKEN):
    """the per-run grid list rope_index wants: image grids and video temporal groups (t, h, w) -> t x (1, h, w), in the
    order their placeholder runs appear in input_ids"""
    ids = torch.as_tensor(input_ids).reshape(-1).tolist()
    im = iter([tuple(int(v) for v in g) for g in (image_grids if image_grids is not None else [])])
    vg = []
    for g in video_grids if video_grids is not None else []:
        t, h, w = (int(v) for v in g)
        vg += [(1, h, w)] * t
    vi = iter(vg)
    out, prev = [], None
    for x in ids:
        kind = 1 if x == image_token else 2 if x == video_token else 0
        if kind and kind != prev:
            out.append(next(im) if kind == 1 else next(vi))
        prev = kind
    return out


def mrope_cos_sin32(P3, theta=1.0e7, rot=64, section=(11, 11, 10)):
    """[3, S] positions -> cos, sin [S, 32] fp32: the device RoPE layout (32 frequencies, rotate_half over 64 dims)
    with HF's interleaved M-RoPE axis choice per frequency (freq i: h if i % 3 == 1 and i < 3*section[1], w if
    i % 3 == 2 and i < 3*section[2], else t). For P3 rows all equal this equals qsa_ref.rope_cos_sin(index)."""
    inv = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.int64).float() / rot))
    n = rot // 2
    ax = torch.zeros(n, dtype=torch.long)
    ax[1 : section[1] * 3 : 3] = 1
    ax[2 : section[2] * 3 : 3] = 2
    pos = P3.long()[ax]  # [n, S]: the axis position each frequency uses
    f = pos.t().float() * inv  # [S, n]
    return f.cos(), f.sin()
