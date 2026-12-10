# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn port of the Chatterbox S3Gen conditional flow-matching estimator (`ConditionalDecoder`).

The estimator is a causal 1-D U-Net with a single resolution: 14 causal ResNet blocks (kernel 3, LayerNorm, Mish)
each followed by 4 pre-norm transformer blocks (8 heads x 64, GELU feed-forward), 56 transformer blocks in all.
It runs 10 times per utterance (Euler steps) on a batch of 2 (classifier-free guidance).

Activations are channel-last [B, 1, T, C] tiles. Time runs along dim 2. Sequences are padded to `t_pad` (a multiple
of 32); the convolutions are causal, so trailing padding never reaches real frames, and attention gets a key-padding
bias when `t_pad != t`.
"""

import math
import os

import torch

import ttnn


_FUSE_GELU = os.environ.get("CB_FUSE_GELU", "0") == "1"
_EW = ttnn.L1_MEMORY_CONFIG if os.environ.get("CB_L1_EW", "0") == "1" else None  # memory config for elementwise outputs


def _tt(t, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _row(v, device, dtype=ttnn.bfloat16):
    """A bias / affine vector as a [1, 1, 1, C] tile tensor (broadcast over batch and time)."""
    return _tt(v.detach().float().reshape(1, 1, 1, -1), device, dtype)


def _ln_param(v, device):
    """LayerNorm gamma / beta in the row-major [1, 1, C/32, 32] layout ttnn.layer_norm wants."""
    c = v.numel()
    return _tt(v.detach().float().reshape(1, 1, c // 32, 32), device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)


class _Linear:
    def __init__(self, w, b, device):
        self.w = _tt(w.detach().float().t().reshape(1, 1, w.shape[1], w.shape[0]), device)
        self.b = _row(b, device) if b is not None else None


class _CausalConv:
    """Causal conv1d (stride 1) as one matmul over the time-shifted, channel-concatenated input."""

    def __init__(self, conv, device):
        w = conv.weight.detach().float()  # [out, in, k]
        self.k = w.shape[2]
        self.cin = w.shape[1]
        # tap j multiplies x[t - (k-1) + j]
        wcat = torch.cat([w[:, :, j].t() for j in range(self.k)], dim=0)  # [k*in, out]
        self.w = _tt(wcat.reshape(1, 1, *wcat.shape), device)
        self.b = _row(conv.bias, device)


class TtCfmEstimator:
    def __init__(self, device, est, t_pad, batch=2, num_heads=8, head_dim=64, mm_fidelity=None, sdpa_chunk=256):
        self.device = device
        self.t_pad = t_pad
        self.batch = batch
        self.num_heads = num_heads
        self.head_dim = head_dim
        arch = device.arch()
        self.ck = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=mm_fidelity or getattr(ttnn.MathFidelity, os.environ.get("CB_MM_FID", "HiFi2")), math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        # attention: HiFi2 + approximate exp is as accurate as HiFi4 here (PCC 0.9997 either way) and 2x faster
        self.sdpa_ck = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=False
        )
        grid = device.compute_with_storage_grid_size()
        self.sdpa_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid, q_chunk_size=sdpa_chunk, k_chunk_size=sdpa_chunk, exp_approx_mode=True
        )
        self.est = est  # torch module, kept for the host-side time embedding
        self.resnets = []
        self.blocks = []
        # order of use in forward: down, mid x12, up
        self.stages = []
        for resnet, tblocks, down in est.down_blocks:
            self.stages.append(("down", self._resnet(resnet), [self._tblock(b) for b in tblocks], _CausalConv(down, device)))
        for resnet, tblocks in est.mid_blocks:
            self.stages.append(("mid", self._resnet(resnet), [self._tblock(b) for b in tblocks], None))
        for resnet, tblocks, up in est.up_blocks:
            self.stages.append(("up", self._resnet(resnet), [self._tblock(b) for b in tblocks], _CausalConv(up, device)))
        fb = est.final_block.block
        self.final_conv = _CausalConv(fb[0], device)
        self.final_ln = (_ln_param(fb[2].weight, device), _ln_param(fb[2].bias, device), fb[2].eps)
        self.final_proj = _Linear(est.final_proj.weight[:, :, 0], est.final_proj.bias, device)
        self.attn_bias = None
        self.t_real = None

    # ---- weight preparation -------------------------------------------------------------------------------------
    def _resnet(self, r):
        d = self.device
        c1, ln1 = r.block1.block[0], r.block1.block[2]
        c2, ln2 = r.block2.block[0], r.block2.block[2]
        return dict(
            conv1=_CausalConv(c1, d),
            ln1=(_ln_param(ln1.weight, d), _ln_param(ln1.bias, d), ln1.eps),
            conv2=_CausalConv(c2, d),
            ln2=(_ln_param(ln2.weight, d), _ln_param(ln2.bias, d), ln2.eps),
            res=_Linear(r.res_conv.weight[:, :, 0], r.res_conv.bias, d),
            tmlp=r.mlp[1],  # host-side: Mish(temb) -> Linear
        )

    def _tblock(self, b):
        d = self.device
        a = b.attn1
        wqkv = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight], dim=0).detach()  # [1536, 256]
        return dict(
            ln1=(_ln_param(b.norm1.weight, d), _ln_param(b.norm1.bias, d), b.norm1.eps),
            qkv=_Linear(wqkv, None, d),
            out=_Linear(a.to_out[0].weight, a.to_out[0].bias, d),
            ln3=(_ln_param(b.norm3.weight, d), _ln_param(b.norm3.bias, d), b.norm3.eps),
            ff1=_Linear(b.ff.net[0].proj.weight, b.ff.net[0].proj.bias, d),
            ff2=_Linear(b.ff.net[2].weight, b.ff.net[2].bias, d),
        )

    # ---- per-utterance / per-step setup ------------------------------------------------------------------------
    def set_length(self, t_real):
        """Key-padding bias for `t_real` real frames; a persistent device buffer updated in place (trace-safe)."""
        self.t_real = t_real
        if t_real == self.t_pad:
            # still need a buffer if the trace was captured with one; an all-zero bias is exact
            if self.attn_bias is None:
                return
        bias = torch.zeros(1, 1, 1, self.t_pad)
        bias[..., t_real:] = -1e9
        bias = bias.expand(self.batch, 1, self.t_pad, self.t_pad).contiguous()
        # block-float mask: reading it dominates attention time, and bf8 is exact for 0 / -1e9
        if self.attn_bias is None:
            self.attn_bias = _tt(bias, self.device, ttnn.bfloat8_b)
        else:
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(bias, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT), self.attn_bias)

    @torch.no_grad()
    def time_embeddings(self, t_values):
        """For each timestep value, the 14 per-resnet [1,1,1,256] device tensors (host MLP, tiny)."""
        out = []
        for t in t_values:
            tt = torch.tensor([float(t)])
            emb = self.est.time_mlp(self.est.time_embeddings(tt).to(tt.dtype))
            out.append([_row(r["tmlp"](torch.nn.functional.mish(emb)), self.device) for r in self._flat_resnets()])
        return out

    def _flat_resnets(self):
        return [s[1] for s in self.stages]

    # ---- ops -----------------------------------------------------------------------------------------------------
    def _shifted_cat(self, x, k):
        """[B,1,T,C] -> [B,1,T,k*C] where tap j is x delayed by (k-1-j) frames (zeros before t=0)."""
        if k == 1:
            return x
        b, _, t, c = x.shape
        xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        xp = ttnn.pad(xr, [(0, 0), (0, 0), (k - 1, 0), (0, 0)], 0.0)
        taps = [ttnn.slice(xp, [0, 0, j, 0], [b, 1, j + t, c]) for j in range(k)]
        cat = ttnn.concat(taps, dim=3)
        return ttnn.to_layout(cat, ttnn.TILE_LAYOUT)

    def _conv(self, x, conv):
        y = self._shifted_cat(x, conv.k)
        return ttnn.linear(y, conv.w, bias=conv.b, compute_kernel_config=self.ck)

    def _ln(self, x, p):
        return ttnn.layer_norm(x, weight=p[0], bias=p[1], epsilon=p[2], compute_kernel_config=self.ck, memory_config=_EW)

    def _resnet_fwd(self, x, r, temb):
        h = self._conv(x, r["conv1"])
        h = ttnn.mish(self._ln(h, r["ln1"]), memory_config=_EW)
        h = ttnn.add(h, temb, memory_config=_EW)
        h = self._conv(h, r["conv2"])
        h = ttnn.mish(self._ln(h, r["ln2"]))
        res = ttnn.linear(x, r["res"].w, bias=r["res"].b, compute_kernel_config=self.ck)
        return ttnn.add(h, res, memory_config=_EW)

    def _tblock_fwd(self, x, b):
        h = self._ln(x, b["ln1"])
        qkv = ttnn.linear(h, b["qkv"].w, compute_kernel_config=self.ck)
        bsz, _, t, _ = qkv.shape
        qkv = ttnn.reshape(qkv, (bsz, t, qkv.shape[3]))
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(
            qkv, num_heads=self.num_heads, transpose_key=False
        )
        a = ttnn.transformer.scaled_dot_product_attention(
            q, k, v, attn_mask=self.attn_bias, is_causal=False, scale=1.0 / math.sqrt(self.head_dim),
            program_config=self.sdpa_pc, compute_kernel_config=self.sdpa_ck,
        )
        a = ttnn.transformer.concatenate_heads(a)
        a = ttnn.reshape(a, (bsz, 1, t, a.shape[2]))
        a = ttnn.linear(a, b["out"].w, bias=b["out"].b, compute_kernel_config=self.ck)
        x = ttnn.add(x, a, memory_config=_EW)
        h = self._ln(x, b["ln3"])
        if _FUSE_GELU:
            h = ttnn.linear(h, b["ff1"].w, bias=b["ff1"].b, compute_kernel_config=self.ck, activation="gelu")
        else:
            h = ttnn.linear(h, b["ff1"].w, bias=b["ff1"].b, compute_kernel_config=self.ck)
            h = ttnn.gelu(h, fast_and_approximate_mode=False)
        h = ttnn.linear(h, b["ff2"].w, bias=b["ff2"].b, compute_kernel_config=self.ck)
        return ttnn.add(x, h, memory_config=_EW)

    def forward(self, x_in, temb):
        """x_in: [B,1,t_pad,320] bf16 tile tensor (x | mu | spks | cond). temb: 14 [1,1,1,256] tensors."""
        x = x_in
        hiddens = []
        for i, (kind, r, tblocks, conv) in enumerate(self.stages):
            if kind == "up":
                skip = hiddens.pop()
                x = ttnn.concat([x, skip], dim=3)
            x = self._resnet_fwd(x, r, temb[i])
            for b in tblocks:
                x = self._tblock_fwd(x, b)
            if kind == "down":
                hiddens.append(x)
                x = self._conv(x, conv)
            elif kind == "up":
                x = self._conv(x, conv)
        h = self._conv(x, self.final_conv)
        h = ttnn.mish(self._ln(h, self.final_ln))
        return ttnn.linear(h, self.final_proj.w, bias=self.final_proj.b, compute_kernel_config=self.ck)
