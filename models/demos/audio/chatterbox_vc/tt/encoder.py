# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn port of Chatterbox's S3Gen `UpsampleConformerEncoder` (+ the `encoder_proj` to 80 mel channels).

token embeddings [T, 512] -> linear+LN -> pre-lookahead convs -> 6 conformer layers (rel-pos attention + SiLU FFN)
-> x2 nearest upsample + conv -> linear+LN -> 4 conformer layers -> LN -> proj -> mu [2T, 80].

Sequences are padded to `t_in` (a multiple of 64) frames. Rows past the real length are zeroed where the reference
would see zeros (the right context of the lookahead conv), and masked as attention keys elsewhere.
"""

import math

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.estimator import _Linear, _ln_param, _row, _tt

XSCALE = math.sqrt(512)
HEADS, DK = 8, 64


def sincos_tables(t, dim=512):
    """sin/cos(i * w_k) for positions i < t and the 256 frequencies w_k of the sinusoidal relative encoding."""
    pos = torch.arange(t, dtype=torch.float32)[:, None]
    w = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * -(math.log(10000.0) / dim))[None]
    return torch.sin(pos * w), torch.cos(pos * w)  # [t, 256] each


class _Conv:
    """Conv1d (stride 1) as one matmul over taps x[t + off_j]; offsets say which frames each tap reads."""

    def __init__(self, conv, offsets, device):
        w = conv.weight.detach().float()  # [out, in, k]
        self.offsets = offsets
        wcat = torch.cat([w[:, :, j].t() for j in range(w.shape[2])], dim=0)
        self.w = _tt(wcat.reshape(1, 1, *wcat.shape), device)
        self.b = _row(conv.bias, device)


class TtUpsampleEncoder:
    def __init__(self, device, enc, proj, t_in, mm_fidelity=ttnn.MathFidelity.HiFi2):
        self.device = device
        self.t_in = t_in
        self.t_up = 2 * t_in
        arch = device.arch()
        self.ck = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=mm_fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.ck4 = ttnn.init_device_compute_kernel_config(
            arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        d = device

        def embed(m):  # LinearNoSubsampling: Linear -> LN, then x * sqrt(d) (folded into the LN affine)
            lin, ln = m.out[0], m.out[1]
            return (
                _Linear(lin.weight, lin.bias, d),
                (_ln_param(ln.weight * XSCALE, d), _ln_param(ln.bias * XSCALE, d), ln.eps),
            )

        self.embed = embed(enc.embed)
        self.up_embed = embed(enc.up_embed)
        self.look1 = _Conv(enc.pre_lookahead_layer.conv1, [0, 1, 2, 3], d)
        self.look2 = _Conv(enc.pre_lookahead_layer.conv2, [-2, -1, 0], d)
        self.up_conv = _Conv(enc.up_layer.conv, [-4, -3, -2, -1, 0], d)
        self.layers = [self._layer(l, t_in) for l in enc.encoders]
        self.up_layers = [self._layer(l, self.t_up) for l in enc.up_encoders]
        self.after_norm = (_ln_param(enc.after_norm.weight, d), _ln_param(enc.after_norm.bias, d), enc.after_norm.eps)
        self.proj = _Linear(proj.weight, proj.bias, d)
        self.tabs = {}
        for t in (t_in, self.t_up):
            sn, cs = sincos_tables(t)
            self.tabs[t] = dict(
                s=_tt(sn[None, None], d), c=_tt(cs[None, None], d),
                cs_t=_tt(torch.cat([cs.t(), sn.t()], dim=0)[None, None], d),  # [1,1,512,t]: rows cos then sin
            )
        self.mask_in = None  # [1,1,t_in,1] 1/0 rows (device, persistent)
        self.key_bias_in = None  # [1,1,1,t_in]
        self.key_bias_up = None  # [1,1,1,t_up]

    def _layer(self, l, t):
        d = self.device
        a = l.self_attn
        wqkv = torch.cat([a.linear_q.weight, a.linear_k.weight, a.linear_v.weight], dim=0).detach()
        bqkv = torch.cat([a.linear_q.bias, a.linear_k.bias, a.linear_v.bias], dim=0).detach()
        # BD[h,i,j] = qv_h,i . W_h . pe(i-j), and pe(i-j) splits by the angle-subtraction identities into functions of
        # i and of j, so the relative-shift term is a plain matmul. Columns of W_h are reordered [even | odd].
        wp = a.linear_pos.weight.detach().float().reshape(HEADS, DK, 512)
        perm = torch.cat([torch.arange(0, 512, 2), torch.arange(1, 512, 2)])
        wz = wp[:, :, perm][None]  # [1, 8, 64, 512]
        return dict(
            ln_mha=(_ln_param(l.norm_mha.weight, d), _ln_param(l.norm_mha.bias, d), l.norm_mha.eps),
            qkv=_Linear(wqkv, bqkv, d),
            out=_Linear(a.linear_out.weight, a.linear_out.bias, d),
            u=_tt(a.pos_bias_u.detach().float().reshape(1, HEADS, 1, DK), d),
            v=_tt(a.pos_bias_v.detach().float().reshape(1, HEADS, 1, DK), d),
            wz=_tt(wz, d),
            ln_ff=(_ln_param(l.norm_ff.weight, d), _ln_param(l.norm_ff.bias, d), l.norm_ff.eps),
            w1=_Linear(l.feed_forward.w_1.weight, l.feed_forward.w_1.bias, d),
            w2=_Linear(l.feed_forward.w_2.weight, l.feed_forward.w_2.bias, d),
        )

    def set_length(self, n_real):
        """Row mask and key-padding biases for `n_real` real input frames (in place once allocated)."""
        m = torch.zeros(1, 1, self.t_in, 1)
        m[:, :, :n_real] = 1
        kb_in = torch.zeros(1, 1, 1, self.t_in)
        kb_in[..., n_real:] = -1e9
        kb_up = torch.zeros(1, 1, 1, self.t_up)
        kb_up[..., 2 * n_real :] = -1e9
        for name, val in (("mask_in", m), ("key_bias_in", kb_in), ("key_bias_up", kb_up)):
            cur = getattr(self, name)
            if cur is None:
                setattr(self, name, _tt(val, self.device))
            else:
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(val, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), cur)

    # ---- ops -----------------------------------------------------------------------------------------------------
    def _ln(self, x, p):
        return ttnn.layer_norm(x, weight=p[0], bias=p[1], epsilon=p[2], compute_kernel_config=self.ck)

    def _lin(self, x, l, **kw):
        return ttnn.linear(x, l.w, bias=l.b, compute_kernel_config=self.ck, **kw)

    def _conv(self, x, conv):
        offs = conv.offsets
        lo, hi = min(offs), max(offs)
        b, _, t, c = x.shape
        xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        xp = ttnn.pad(xr, [(0, 0), (0, 0), (max(0, -lo), max(0, hi)), (0, 0)], 0.0)
        base = max(0, -lo)
        taps = [ttnn.slice(xp, [0, 0, base + o, 0], [b, 1, base + o + t, c]) for o in offs]
        y = ttnn.to_layout(ttnn.concat(taps, dim=3), ttnn.TILE_LAYOUT)
        return ttnn.linear(y, conv.w, bias=conv.b, compute_kernel_config=self.ck)

    def _attn(self, x, L, t, key_bias):
        h = self._ln(x, L["ln_mha"])
        qkv = self._lin(h, L["qkv"])  # [1,1,t,1536]
        qkv = ttnn.reshape(qkv, (1, t, 1536))
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(qkv, num_heads=HEADS, transpose_key=False)
        qu = ttnn.add(q, L["u"])
        qv = ttnn.add(q, L["v"])
        ac = ttnn.matmul(qu, ttnn.transpose(k, -2, -1), compute_kernel_config=self.ck4)  # [1,8,t,t]
        tab = self.tabs[t]
        z = ttnn.matmul(qv, L["wz"], compute_kernel_config=self.ck4)  # [1,8,t,512]: [even | odd] pe components
        ze, zo = z[:, :, :, :256], z[:, :, :, 256:]
        si, ci = tab["s"], tab["c"]
        a_ = ttnn.add(ttnn.multiply(ze, si), ttnn.multiply(zo, ci))
        b_ = ttnn.subtract(ttnn.multiply(zo, si), ttnn.multiply(ze, ci))
        bd = ttnn.matmul(ttnn.concat([a_, b_], dim=3), tab["cs_t"], compute_kernel_config=self.ck4)  # [1,8,t,t]
        s = ttnn.multiply(ttnn.add(ac, bd), 1.0 / math.sqrt(DK))
        s = ttnn.add(s, key_bias)
        s = ttnn.softmax(s, dim=-1, numeric_stable=True)
        o = ttnn.matmul(s, v, compute_kernel_config=self.ck)  # [1,8,t,64]
        o = ttnn.transformer.concatenate_heads(o)  # [1,t,512]
        o = ttnn.reshape(o, (1, 1, t, 512))
        return self._lin(o, L["out"])

    def _layer_fwd(self, x, L, t, key_bias):
        x = ttnn.add(x, self._attn(x, L, t, key_bias))
        h = self._ln(x, L["ln_ff"])
        h = self._lin(h, L["w1"], activation="silu")
        h = self._lin(h, L["w2"])
        return ttnn.add(x, h)

    def _embed(self, x, e):
        return self._ln(self._lin(x, e[0]), e[1])

    def forward(self, emb):
        """emb [1,1,t_in,512] bf16 tile (zero rows past the real length) -> mu [1,1,t_up,80]."""
        x = self._embed(emb, self.embed)
        x = ttnn.multiply(x, self.mask_in)  # the reference sees zeros, not LN(bias), to the right of the end
        h = self._conv(x, self.look1)
        h = ttnn.leaky_relu(h, negative_slope=0.01)
        h = self._conv(h, self.look2)
        x = ttnn.add(h, x)
        for L in self.layers:
            x = self._layer_fwd(x, L, self.t_in, self.key_bias_in)
        # x2 nearest upsample along time
        b, _, t, c = x.shape
        xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        xr = ttnn.reshape(xr, (b, t, 1, c))
        xr = ttnn.concat([xr, xr], dim=2)
        xr = ttnn.reshape(xr, (b, 1, 2 * t, c))
        x = ttnn.to_layout(xr, ttnn.TILE_LAYOUT)
        x = self._conv(x, self.up_conv)
        x = self._embed(x, self.up_embed)
        for L in self.up_layers:
            x = self._layer_fwd(x, L, self.t_up, self.key_bias_up)
        x = self._ln(x, self.after_norm)
        return self._lin(x, self.proj)
