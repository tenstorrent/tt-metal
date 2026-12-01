"""t1104: the learned latent upscaler (VideoLatentResizer, 2D conv file) as one pure-torch function of its state dict.

Written from the node's code (tt-project/t1094/h3up_model.py, read as text): conv_in, 12 blocks at the input size with a
conv over frames after every second one, one bilinear resize of the 640-channel features, 12 blocks at the target size,
norm, SiLU, conv_out. prep1104.py checks it against the node's own model; the device port follows it.
"""
import torch
import torch.nn.functional as F

FREQS = 16


def gn(x, w, b):
    return F.group_norm(x, 32, w, b, 1e-5)


def embed(sd, scale_h, scale_w, tier=1):
    """The scale embedding: sin and cos of scale_h, scale_w and tier - 1 at 16 octaves (fp32, no pi), then two linears."""
    f = 2.0 ** torch.arange(FREQS).float()
    v = [torch.tensor([float(s)]).float()[:, None] * f[None] for s in (scale_h, scale_w, tier - 1.0)]
    e = torch.cat([fn(p) for p in v for fn in (torch.sin, torch.cos)], dim=1)
    e = F.linear(e, sd["resizer.embed.linear.0.weight"], sd["resizer.embed.linear.0.bias"])
    return F.linear(F.silu(e), sd["resizer.embed.linear.2.weight"], sd["resizer.embed.linear.2.bias"])


def block(sd, p, x, emb):
    h = F.conv2d(F.silu(gn(x, sd[p + "in_layers.0.weight"], sd[p + "in_layers.0.bias"])),
                 sd[p + "in_layers.2.weight"], sd[p + "in_layers.2.bias"], padding=1)
    s, t = F.linear(F.silu(emb), sd[p + "emb_layers.1.weight"], sd[p + "emb_layers.1.bias"]).chunk(2, dim=1)
    h = gn(h, sd[p + "out_norm.weight"], sd[p + "out_norm.bias"]) * (1 + s[..., None, None]) + t[..., None, None]
    return x + F.conv2d(F.silu(h), sd[p + "out_layers.2.weight"], sd[p + "out_layers.2.bias"], padding=1)


def temporal(sd, p, x):
    """x [T, C, H, W]: norm per frame, SiLU, a 5-frame depthwise conv, a 1x1x1 conv, residual."""
    h = F.silu(gn(x, sd[p + "norm.weight"], sd[p + "norm.bias"])).permute(1, 0, 2, 3)[None]
    h = F.conv3d(h, sd[p + "dwconv.weight"], sd[p + "dwconv.bias"], padding=(2, 0, 0), groups=h.shape[1])
    return x + F.conv3d(h, sd[p + "pwconv.weight"], sd[p + "pwconv.bias"])[0].permute(1, 0, 2, 3)


def ref_forward(sd, x, size, tier=1, tap=None):
    """x [1, 24, T, h, w], already normalised; size (H, W) of the output. Returns [1, 24, T, H, W], still normalised."""
    emb = embed(sd, size[0] / x.shape[3], size[1] / x.shape[4], tier)
    out = F.conv2d(x[0].permute(1, 0, 2, 3), sd["resizer.conv_in.weight"], sd["resizer.conv_in.bias"], padding=1)
    for stage, tb in (("in", 0), ("out", 1)):
        if tap:
            out = tap(stage, out, emb)
        n = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith(f"resizer.{stage}_blocks."))
        for i in range(n):
            out = block(sd, f"resizer.{stage}_blocks.{i}.", out, emb)
            if i % 2 == 0:
                out = temporal(sd, f"temporal_blocks.{tb}.", out)
        if stage == "in":
            out = F.interpolate(out, size=tuple(size), mode="bilinear")
    out = F.conv2d(F.silu(gn(out, sd["resizer.norm_out.weight"], sd["resizer.norm_out.bias"])),
                   sd["resizer.conv_out.weight"], sd["resizer.conv_out.bias"], padding=1)
    return out.permute(1, 0, 2, 3)[None]


def fold_block(sd, p, emb):
    """One block's device tensors: the scale and shift from the embedding go into the second norm's weight and bias."""
    s, t = F.linear(F.silu(emb), sd[p + "emb_layers.1.weight"], sd[p + "emb_layers.1.bias"])[0].chunk(2)
    return {
        "norm1.weight": sd[p + "in_layers.0.weight"], "norm1.bias": sd[p + "in_layers.0.bias"],
        "conv1.weight": sd[p + "in_layers.2.weight"][:, :, None], "conv1.bias": sd[p + "in_layers.2.bias"],
        "norm2.weight": sd[p + "out_norm.weight"] * (1 + s), "norm2.bias": sd[p + "out_norm.bias"] * (1 + s) + t,
        "conv2.weight": sd[p + "out_layers.2.weight"][:, :, None], "conv2.bias": sd[p + "out_layers.2.bias"],
    }


def fold_temporal(sd, p):
    """The conv over frames as ONE dense 5x1x1 conv: weight[o, i, k] = pw[o, i] * dw[i, k], bias = pw @ dw_bias + pw_bias."""
    pw = sd[p + "pwconv.weight"][:, :, 0, 0, 0]
    dw = sd[p + "dwconv.weight"][:, 0, :, 0, 0]
    return {
        "norm.weight": sd[p + "norm.weight"], "norm.bias": sd[p + "norm.bias"],
        "conv.weight": (pw[:, :, None] * dw[None])[..., None, None].contiguous(),
        "conv.bias": pw @ sd[p + "dwconv.bias"] + sd[p + "pwconv.bias"],
    }


def folded_block(w, x):
    h = F.conv2d(F.silu(gn(x, w["norm1.weight"], w["norm1.bias"])), w["conv1.weight"][:, :, 0], w["conv1.bias"], padding=1)
    return x + F.conv2d(F.silu(gn(h, w["norm2.weight"], w["norm2.bias"])), w["conv2.weight"][:, :, 0], w["conv2.bias"], padding=1)


def folded_temporal(w, x):
    h = F.silu(gn(x, w["norm.weight"], w["norm.bias"])).permute(1, 0, 2, 3)[None]
    return x + F.conv3d(h, w["conv.weight"], w["conv.bias"], padding=(2, 0, 0))[0].permute(1, 0, 2, 3)
