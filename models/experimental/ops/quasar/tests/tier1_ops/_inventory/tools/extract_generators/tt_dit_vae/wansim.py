# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shape-level simulation of models/tt_dit/models/vae/vae_wan2_1.py (per-device)."""
import ast
from common import *

ROOT = "/localdev/bbradel/tt-metal/"
VW = "models/tt_dit/models/vae/vae_wan2_1.py"
MGR = "models/tt_dit/parallel/manager.py"
NORM = "models/tt_dit/layers/normalization.py"
LINF = "models/tt_dit/layers/linear.py"


def _tables():
    src = open(ROOT + "models/tt_dit/utils/conv3d.py").read()
    out = {}
    for node in ast.parse(src).body:
        tgt = None
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            tgt = node.target.id
        if tgt in (
            "_BLOCKINGS",
            "_DEFAULT_BLOCKINGS",
            "_SPLIT_BLOCKINGS",
            "_FP32_BLOCKINGS",
            "_FORCE_SPATIAL_KEYS",
            "_HALO_LAST_KEYS",
        ):
            out[tgt] = ast.literal_eval(node.value)
    return out


TB = _tables()


def aligned(c, unit=32):
    r = c % unit
    return c + (unit - r) if r else c


def nt(x, n=3):
    return tuple(x) if isinstance(x, (tuple, list)) else (x,) * n


def conv3d_cfg(ctx, cin, cout, k, dtype=BF16, hf=1, wf=1, T=0, H=0, W=0):
    """utils/conv3d.py::get_conv3d_config lookup chain."""
    k = tuple(k)
    if dtype == F32:
        b = TB["_FP32_BLOCKINGS"].get((cin, cout, k), (32, 32, 1, 1, 1))
        how = "fp32 table" if (cin, cout, k) in TB["_FP32_BLOCKINGS"] else "fp32 default"
    else:
        key = (hf, wf, cin, cout, k, T, H, W)
        if key in TB["_BLOCKINGS"]:
            b, how = TB["_BLOCKINGS"][key], "exact _BLOCKINGS"
        elif (ctx.arch, hf, wf, cin, cout, k) in TB["_SPLIT_BLOCKINGS"]:
            b, how = TB["_SPLIT_BLOCKINGS"][(ctx.arch, hf, wf, cin, cout, k)], "_SPLIT_BLOCKINGS"
        elif (cin, cout, k) in TB["_DEFAULT_BLOCKINGS"]:
            b, how = TB["_DEFAULT_BLOCKINGS"][(cin, cout, k)], "_DEFAULT_BLOCKINGS fallback"
        else:
            b, how = (cin, 32, 1, 1, 1), "hardcoded default"
    c = cfg(
        "Conv3dConfig",
        weights_dtype=dtype,
        output_layout="ROW_MAJOR",
        C_in_block=b[0],
        C_out_block=b[1],
        T_out_block=b[2],
        H_out_block=b[3],
        W_out_block=b[4],
        compute_with_storage_grid_size=ctx.grid,
    )
    return c, how


def conv_ckc(dtype):
    return ckc("HiFi4" if dtype == F32 else "HiFi2", False, True, False)


class Tn:
    __slots__ = ("s", "l", "d")

    def __init__(self, s, l=RM, d=BF16):
        self.s, self.l, self.d = [int(x) for x in s], l, d

    def T(self):
        return T(self.s, self.d, self.l)

    def w(self, s=None, l=None, d=None):
        return Tn(s if s is not None else self.s, l or self.l, d or self.d)


class WanSim:
    """ctx carries mesh; hp=(factor, axis), wp=(factor, axis); nl = ccl num_links."""

    def __init__(self, ctx, hp, wp, nl, dtype=BF16, w_only=False):
        self.c, self.hf, self.hax, self.wf, self.wax, self.nl = ctx, hp[0], hp[1], wp[0], wp[1], nl
        self.dt = dtype
        self.w_only = w_only

    # ---------------------------------------------------------------- primitive op records
    def r(self, op, src, args=(), kw=None, outs=(), **k):
        return rec(self.c, op, src, list(args), kw or {}, list(outs), **k)

    def to_layout(self, x, l, src):
        if x.l == l:
            return x
        y = x.w(l=l)
        self.r("ttnn.to_layout", src, [x.T(), lay(l)], {}, [y.T()])
        return y

    def reshape(self, x, s, src):
        y = x.w(s=s)
        self.r("ttnn.reshape", src, [x.T(), lit(list(s))], {}, [y.T()])
        return y

    def getitem(self, x, sls, src):
        out = []
        enc = []
        for i, d in enumerate(x.s):
            a, b, st = sls[i] if i < len(sls) else (0, d, 1)
            if a is not None and a < 0:
                a = max(d + a, 0)
            a = 0 if a is None else a
            b = d if b is None else min(b, d)
            enc.append([a, b, st])
            out.append(len(range(a, b, st)))
        y = x.w(s=out)
        if out != x.s:
            self.r("ttnn.Tensor.__getitem__", src, [x.T(), sl(*enc)], {}, [y.T()])
        return y

    def concat(self, xs, dim, src):
        s = list(xs[0].s)
        s[dim] = sum(x.s[dim] for x in xs)
        y = xs[0].w(s=s)
        self.r("ttnn.concat", src, [TL(*[x.T() for x in xs])], {"dim": lit(dim)}, [y.T()])
        return y

    def pad(self, x, padding, src):
        s = [d + p[0] + p[1] for d, p in zip(x.s, padding)]
        y = x.w(s=s)
        self.r("ttnn.pad", src, [x.T(), lit([list(p) for p in padding])], {"value": lit(0.0)}, [y.T()])
        return y

    def add(self, a, b, src):
        self.r("ttnn.add", src, [a.T(), b.T()], {}, [a.T()])
        return a

    def mesh_partition(self, x, dim, axis, src, n):
        s = list(x.s)
        s[dim] //= n
        y = x.w(s=s)
        self.r(
            "ttnn.mesh_partition",
            src,
            [x.T()],
            {"dim": lit(dim), "cluster_axis": lit(axis)},
            [y.T()],
            notes="mesh_partition: local slice of a replicated tensor (no fabric traffic)",
        )
        return y

    def all_gather(self, x, dim, axis, src):
        n = self.c.mesh[axis]
        if n == 1:
            return x
        rank = len(x.s)
        xs = x
        d = dim
        if rank < 4:
            xs = self.reshape(x, [1] * (4 - rank) + x.s, MGR + ":918")
            d += 4 - rank
        o = list(xs.s)
        o[d] *= n
        y = xs.w(s=o)
        self.r(
            "ttnn.experimental.all_gather_async",
            MGR + ":925 (" + src + ")",
            [xs.T()],
            {
                "dim": lit(d),
                "num_links": lit(self.nl),
                "topology": lit("Linear"),
                "cluster_axis": lit(axis),
                "persistent_output_buffer": lit("ag ping-pong persistent"),
            },
            [y.T()],
            multi_device=True,
            ccl={"cluster_axis": axis, "topology": "Linear", "num_links": self.nl, "dim": d, "ring_size": n},
            notes="CCLManager.all_gather_persistent_buffer (no hyperparams); VAE ccl manager is Linear",
        )
        if rank < 4:
            y = self.reshape(y, y.s[4 - rank :], MGR + ":943")
        return y

    def rms(self, x, C, src, ck=None, act="SILU", eps=1e-12):
        self.r(
            "ttnn.experimental.dit_rms_norm_unary_fused",
            NORM + ":67 (" + src + ")",
            [x.T()],
            {
                "weight": T([1, C], self.dt),
                "epsilon": lit(eps),
                "compute_kernel_config": ck,
                "activation": lit(act) if act else None,
            },
            [x.T()],
            notes="RMSNorm (no bias) over channel dim; layout preserved (RM input after conv3d stays RM)",
        )
        return x

    def linear(self, x, K, N, src, ck=None, block=None):
        Mpad = -(-x.s[-2] // 32) * 32
        y = x.w(s=x.s[:-1] + [N])
        blk = f"default_block_size={block}" if block else "default 8x8x8 (sub 2x2)"
        self.r(
            "ttnn.experimental.minimal_matmul",
            LINF + ":871 (" + src + ")",
            [],
            {
                "input_tensor": x.T(),
                "weight_tensor": T([K, N], self.dt),
                "bias_tensor": T([1, N], self.dt),
                "config": cfg(
                    "MinimalMatmulConfig",
                    compute_with_storage_grid_size=self.c.mm_grid,
                    blocking=f"get_matmul_config(M={Mpad},K={K},N={N}) table miss -> {blk}",
                ),
                "compute_kernel_config": ck or LIN_CKC,
            },
            [y.T()],
            notes="Linear._linear: total rows>128 (or default_block_size set) -> minimal_matmul",
        )
        return y

    # ---------------------------------------------------------------- modules
    def conv(self, cin, cout, k, stride=1, pad=0, dims=(0, 0, 0), name="", is2d=False):
        k, s, p = nt(k), nt(stride), nt(pad)
        ext, inn = list(p), list(p)
        ext[0] = 0 if is2d else 2 * p[0]
        inn[0] = 0
        if self.hf > 1:
            ext[1], inn[1] = p[1], 0
        if self.wf > 1:
            ext[2], inn[2] = p[2], 0
        cin_al = cin if is2d else aligned(cin)
        cf, how = conv3d_cfg(self.c, cin_al, cout, k, self.dt, self.hf, self.wf, *dims)
        return dict(cin=cin_al, cout=cout, k=k, s=s, ext=ext, inn=inn, cfg=cf, how=how, name=name, dims=dims, is2d=is2d)

    def conv_fwd(self, cv, x, logical_h, cache=None, logical_w=0):
        src = VW + (":888" if cv["is2d"] else ":476")
        tf = cv["ext"][0]
        if cache is not None and tf > 0:
            x = self.concat([cache, x], 1, VW + ":402")
            tf -= cache.s[1]
        hpad = cv["ext"][1] > 0 and self.hf > 1
        wpad = cv["ext"][2] > 0 and self.wf > 1
        if logical_w > 0 and self.wf > 1 and x.s[3] * self.wf > logical_w:
            m = Tn([1, 1, 1, x.s[3], 1], RM, self.dt)
            self.r(
                "ttnn.multiply",
                VW + (":844" if cv["is2d"] else ":421"),
                [x.T(), m.T()],
                {},
                [x.T()],
                notes="width-padding mask (logical_w not fused into neighbor_pad)",
            )
        fuse = tf > 0 and hpad
        if tf > 0 and not fuse:
            B, Tt, H, W, C = x.s
            y = self.reshape(x, [B, Tt, H * W, C], VW + ":432")
            y = self.pad(y, [(0, 0), (tf, 0), (0, 0), (0, 0)], VW + ":433")
            x = self.reshape(y, [B, Tt + tf, H, W, C], VW + ":434")
        if hpad or wpad:
            dims, pl, axes, links = [], [], [], []
            if hpad:
                dims.append(2)
                pl.append(cv["ext"][1])
                axes.append(self.hax)
                links.append(min(x.s[0] * x.s[1], self.nl))
            if wpad:
                dims.append(3)
                pl.append(cv["ext"][2])
                axes.append(self.wax)
                links.append(min(x.s[0] * x.s[1] * x.s[2], self.nl))
            flh = logical_h if hpad and x.s[2] * self.hf > logical_h else 0
            o = list(x.s)
            for d, p_ in zip(dims, pl):
                o[d] += 2 * p_
            if fuse:
                o[1] += tf
            y = x.w(s=o)
            self.r(
                "ttnn.experimental.neighbor_pad_async",
                MGR + ":842 (" + VW + (":876)" if cv["is2d"] else ":463)"),
                [x.T(), lit(dims), lit(pl), lit(pl), lit("zeros"), lit(axes)],
                {
                    "num_links": lit(links),
                    "topology": lit("Linear"),
                    "persistent_output_buffer": lit("np ping-pong persistent (zero-filled)"),
                    "logical_h": lit(flh),
                    "t_front_pad": lit(tf if fuse else 0),
                },
                [y.T()],
                multi_device=True,
                ccl={
                    "cluster_axis": axes[0],
                    "topology": "Linear",
                    "num_links": links[0],
                    "dim": dims[0],
                    "ring_size": self.c.mesh[axes[0]],
                },
                notes=f"halo exchange dims={dims} axes={axes} (2-phase H then W)",
            )
            x = y
        B, Tt, H, W, C = x.s
        kT, kH, kW = cv["k"]
        sT, sH, sW = cv["s"]
        pT, pH, pW = cv["inn"]
        To = (Tt + 2 * pT - kT) // sT + 1
        Ho = (H + 2 * pH - kH) // sH + 1
        Wo = (W + 2 * pW - kW) // sW + 1
        y = Tn([B, To, Ho, Wo, cv["cout"]], RM, self.dt)
        self.r(
            "ttnn.experimental.conv3d",
            src,
            [],
            {
                "input_tensor": x.T(),
                "weight_tensor": T([kT * kH * kW * cv["cin"], cv["cout"]], self.dt),
                "bias_tensor": T([1, cv["cout"]], self.dt),
                "config": cv["cfg"],
                "output_channels": lit(cv["cout"]),
                "kernel_size": lit(list(cv["k"])),
                "stride": lit(list(cv["s"])),
                "padding": lit(list(cv["inn"])),
                "padding_mode": lit("zeros"),
                "dtype": dt(self.dt),
                "compute_kernel_config": conv_ckc(self.dt),
            },
            [y.T()],
            notes=f"{cv['name']} conv3d; blocking via {cv['how']} key dims(T,H,W)={tuple(cv['dims'])}; "
            "weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, Cout])",
        )
        return y

    # residual block
    def resblock(self, cin, cout, dims=(0, 0, 0)):
        return dict(
            cin=cin,
            cout=cout,
            c1=self.conv(cin, cout, 3, 1, 1, dims, "res.conv1"),
            c2=self.conv(cout, cout, 3, 1, 1, dims, "res.conv2"),
        )

    def _cached(self, conv, x, lh, fc, fi, lw):
        if fc is not None:
            idx = fi[0]
            ts = x.s[1] - 2
            cx = self.getitem(x, [(0, None, 1), (ts, None, 1)], VW + ":620")
            if cx.s[1] < 2 and fc[idx] is not None:
                last = self.getitem(fc[idx], [(0, None, 1), (-1, None, 1)], VW + ":623")
                cx = self.concat([last, cx], 1, VW + ":623")
            y = self.conv_fwd(conv, x, lh, fc[idx], logical_w=lw)
            fc[idx] = cx
            fi[0] += 1
            return y
        return self.conv_fwd(conv, x, lh, logical_w=lw)

    def resblock_fwd(self, rb, x, lh, fc=None, fi=None, lw=0):
        mck = ckc("HiFi4" if (self.c.arch == "bh" or self.dt == F32) else "HiFi2", False, True, False)
        nck = ckc("HiFi4", False, True, False)
        h = x
        if rb["cin"] != rb["cout"]:
            h = self.linear(x, rb["cin"], rb["cout"], VW + ":608 conv_shortcut", ck=mck)
        y = self.rms(x, rb["cin"], VW + ":612 norm1", ck=nck)
        y = self.to_layout(y, RM, VW + ":613")
        y = self._cached(rb["c1"], y, lh, fc, fi, lw)
        y = self.rms(y, rb["cout"], VW + ":632 norm2", ck=nck)
        y = self._cached(rb["c2"], y, lh, fc, fi, lw)
        y = self.to_layout(y, TILE, VW + ":652")
        return self.add(h, y, VW + ":653")

    def attn_fwd(self, x, lh, lw=0):
        C = x.s[4]
        res = x
        if self.hf > 1:
            x = self.all_gather(x, 2, self.hax, VW + ":184")
        if self.wf > 1:
            x = self.all_gather(x, 3, self.wax, VW + ":188")
        x = self.to_layout(x, RM, VW + ":192")
        ph, pw = x.s[2], x.s[3]
        if ph > lh:
            x = self.getitem(x, [(0, None, 1), (0, None, 1), (0, lh, 1)], VW + ":200")
        if lw > 0 and pw > lw:
            x = self.getitem(x, [(0, None, 1), (0, None, 1), (0, None, 1), (0, lw, 1)], VW + ":202")
        B, Tt, H, W, C = x.s
        x = self.reshape(x, [B * Tt, H * W, C], VW + ":204")
        fd = self.wf if self.w_only else self.hf * self.wf
        BT = B * Tt
        split = fd > 1 and Tt > 1
        pBT = BT
        if split:
            pBT = -(-BT // fd) * fd
            if pBT > BT:
                x = self.pad(x, [(0, pBT - BT), (0, 0), (0, 0)], VW + ":222")
            if self.w_only:
                x = self.mesh_partition(x, 0, self.wax, VW + ":224", self.wf)
            else:
                s = list(x.s)
                s[0] //= fd
                y = x.w(s=s)
                self.r(
                    "ttnn.mesh_partition",
                    VW + ":226",
                    [x.T()],
                    {"dim": lit(0)},
                    [y.T()],
                    notes="mesh_partition over all devices (no cluster_axis)",
                )
                x = y
        x = self.to_layout(x, TILE, VW + ":228")
        self.rms(x, C, VW + ":229 attn.norm", ck=ckc("HiFi4", False, True, True), act=None)
        mm = ckc("HiFi4", False, False, True)
        blk = (2, 2, 2) if self.dt == F32 else (8, 8, 8)
        qkv = self.linear(x, C, 3 * C, VW + ":231 to_qkv", ck=mm, block=blk)
        n = qkv.s[1]
        q = Tn([qkv.s[0], 1, n, C], TILE, self.dt)
        self.r(
            "ttnn.transformer.split_query_key_value_and_split_heads",
            VW + ":234",
            [qkv.T()],
            {"num_heads": lit(1), "transpose_key": lit(False)},
            [q.T(), q.T(), q.T()],
        )
        self.r(
            "ttnn.transformer.scaled_dot_product_attention",
            VW + ":237",
            [q.T(), q.T(), q.T()],
            {
                "is_causal": lit(False),
                "program_config": cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=self.c.grid,
                    q_chunk_size=32,
                    k_chunk_size=256,
                    exp_approx_mode=False,
                ),
                "compute_kernel_config": ckc("HiFi2", False, True, False),
            },
            [q.T()],
        )
        o = Tn([qkv.s[0], n, C], TILE, self.dt)
        self.r("ttnn.transformer.concatenate_heads", VW + ":246", [q.T()], {}, [o.T()])
        o = self.linear(o, C, C, VW + ":247 proj", ck=mm, block=blk)
        if split:
            o = self.all_gather(o, 0, self.wax, VW + ":253")
            if not self.w_only:
                o = self.all_gather(o, 0, self.hax, VW + ":255")
            if pBT > BT:
                o = self.getitem(o, [(0, BT, 1)], VW + ":257")
        o = self.to_layout(o, RM, VW + ":259")
        nh = ph > lh
        nw = lw > 0 and pw > lw
        if nh or nw:
            o = self.reshape(o, [BT, H, W, C], VW + ":268")
            if nw:
                o = self.pad(o, [(0, 0), (0, 0), (0, pw - W), (0, 0)], VW + ":270")
            if nh:
                o = self.pad(o, [(0, 0), (0, ph - H), (0, 0), (0, 0)], VW + ":272")
            o = self.reshape(o, [B, Tt, o.s[1], o.s[2], C], VW + ":275")
        else:
            o = self.reshape(o, [B, Tt, H, W, C], VW + ":277")
        if self.hf > 1:
            o = self.mesh_partition(o, 2, self.hax, VW + ":281", self.hf)
        if self.wf > 1:
            o = self.mesh_partition(o, 3, self.wax, VW + ":285", self.wf)
        o = self.to_layout(o, TILE, VW + ":289")
        return self.add(o, res, VW + ":290")

    def mid(self, C, dims=(0, 0, 0)):
        return [self.resblock(C, C, dims), self.resblock(C, C, dims)]

    def mid_fwd(self, m, x, lh, fc, fi, lw=0):
        x = self.resblock_fwd(m[0], x, lh, fc, fi, lw)
        x = self.attn_fwd(x, lh, lw)
        return self.resblock_fwd(m[1], x, lh, fc, fi, lw)

    def resample(self, dim, mode, out_dim=None, tdims=(0, 0, 0), sdims=(0, 0, 0)):
        up = "upsample" in mode
        od = out_dim or (dim // 2 if up else dim)
        r = dict(
            mode=mode,
            up=up,
            is3d="3d" in mode,
            dim=dim,
            conv=self.conv(dim, od, (1, 3, 3), 1, (0, 1, 1), sdims, f"{mode}.conv", is2d=True),
        )
        if r["is3d"]:
            r["tconv"] = self.conv(
                dim,
                dim * 2 if up else dim,
                (3, 1, 1),
                (1, 1, 1) if up else (2, 1, 1),
                (1, 0, 0) if up else (0, 0, 0),
                tdims,
                f"{mode}.time_conv",
            )
        return r

    def _double_t(self, x, B, H, W, C, src):
        Tr = x.s[1]
        y = self.reshape(x, [B, Tr, H, W, 2, C], src[0])
        y2 = y.w(s=[B, Tr, 2, H, W, C])
        self.r("ttnn.permute", src[1], [y.T(), lit([0, 1, 4, 2, 3, 5])], {}, [y2.T()])
        return self.reshape(y2, [B, Tr * 2, H, W, C], src[2])

    def resample_fwd(self, r, x, lh, fc=None, fi=None, lw=0):
        B, Tt, H, W, C = x.s
        if r["is3d"] and r["up"]:
            if fc is not None:
                idx = fi[0]
                if fc[idx] is None:
                    fi[0] += 1
                    if Tt > 2:
                        xf = self.getitem(x, [(0, None, 1), (0, 1, 1)], VW + ":980")
                        xr = self.getitem(x, [(0, None, 1), (1, None, 1)], VW + ":981")
                        xt = self.conv_fwd(r["tconv"], xr, lh, logical_w=lw)
                        xd = self._double_t(xt, B, H, W, C, (VW + ":984", VW + ":985", VW + ":986"))
                        x = self.concat([xf, xd], 1, VW + ":987")
                        cs = max(xr.s[1] - 2, 0)
                        cx = self.getitem(xr, [(0, None, 1), (cs, None, 1)], VW + ":991")
                        if cx.s[1] < 2:
                            pt = 2 - cx.s[1]
                            y = self.reshape(cx, [B, cx.s[1], H * W, C], VW + ":994")
                            y = self.pad(y, [(0, 0), (pt, 0), (0, 0), (0, 0)], VW + ":995")
                            cx = self.reshape(y, [B, 2, H, W, C], VW + ":996")
                        fc[idx] = cx
                    else:
                        fc[idx] = "Rep"
                else:
                    ts = x.s[1] - 2
                    cx = self.getitem(x, [(0, None, 1), (ts, None, 1)], VW + ":1002")
                    rep = fc[idx] == "Rep"
                    if cx.s[1] < 2 and not rep:
                        last = self.getitem(fc[idx], [(0, None, 1), (-1, None, 1)], VW + ":1008")
                        cx = self.concat([last, cx], 1, VW + ":1008")
                    if cx.s[1] < 2 and rep:
                        y = self.reshape(cx, [B, 1, H * W, C], VW + ":1013")
                        y = self.pad(y, [(0, 0), (1, 0), (0, 0), (0, 0)], VW + ":1014")
                        cx = self.reshape(y, [B, 2, H, W, C], VW + ":1015")
                    xt = self.conv_fwd(r["tconv"], x, lh, None if rep else fc[idx], logical_w=lw)
                    fc[idx] = cx
                    fi[0] += 1
                    x = self._double_t(xt, B, H, W, C, (VW + ":1026", VW + ":1027", VW + ":1028"))
            else:
                xf = self.getitem(x, [(0, None, 1), (0, 1, 1)], VW + ":1050")
                if Tt > 2:
                    xr = self.getitem(x, [(0, None, 1), (1, None, 1)], VW + ":1052")
                    xt = self.conv_fwd(r["tconv"], xr, lh, logical_w=lw)
                    xd = self._double_t(xt, B, H, W, C, (VW + ":1057", VW + ":1058", VW + ":1059"))
                    x = self.concat([xf, xd], 1, VW + ":1060")
                else:
                    x = xf
        if r["up"]:
            T2 = x.s[1]
            y = self.reshape(x, [B * T2, H, W, C], VW + ":1065")
            u = y.w(s=[B * T2, 2 * H, 2 * W, C])
            self.r(
                "ttnn.upsample",
                VW + ":1066",
                [y.T()],
                {"scale_factor": lit(2)},
                [u.T()],
                notes="nearest 2x spatial upsample (RM, DRAM interleaved)",
            )
            lh *= 2
            if lw > 0:
                lw *= 2
            x = self.reshape(u, [B, T2, 2 * H, 2 * W, C], VW + ":1071")
            xc = self.conv_fwd(r["conv"], x, lh, logical_w=lw)
        else:
            xc = self.conv_fwd(r["conv"], x, lh, logical_w=lw)
            xc = self.getitem(xc, [(0, None, 1), (0, None, 1), (1, None, 2), (1, None, 2)], VW + ":1075")
            lh //= 2
            if lw > 0:
                lw //= 2
        if r["is3d"] and not r["up"]:
            if fc is not None:
                idx = fi[0]
                if fc[idx] is None:
                    self.r("ttnn.clone", VW + ":1087", [xc.T()], {}, [xc.T()])
                    fc[idx] = xc
                    fi[0] += 1
                else:
                    last = self.getitem(xc, [(0, None, 1), (-1, None, 1)], VW + ":1090")
                    self.r("ttnn.clone", VW + ":1090", [last.T()], {}, [last.T()])
                    pl = self.getitem(fc[idx], [(0, None, 1), (-1, None, 1)], VW + ":1092")
                    cc = self.concat([pl, xc], 1, VW + ":1092")
                    xc = self.conv_fwd(r["tconv"], cc, lh, logical_w=lw)
                    fc[idx] = last
                    fi[0] += 1
            else:
                if xc.s[1] > 2:
                    xf = self.getitem(xc, [(0, None, 1), (0, 1, 1)], VW + ":1110")
                    xt = self.conv_fwd(r["tconv"], xc, lh, logical_w=lw)
                    xc = self.concat([xf, xt], 1, VW + ":1112")
        return xc, lh, lw

    def upblock(self, cin, cout, nres, mode, rdims=(0, 0, 0), tdims=(0, 0, 0), sdims=(0, 0, 0)):
        rs = []
        cd = cin
        for _ in range(nres + 1):
            rs.append(self.resblock(cd, cout, rdims))
            cd = cout
        return dict(res=rs, ups=self.resample(cout, mode, None, tdims, sdims) if mode else None)

    def upblock_fwd(self, ub, x, lh, fc, fi, lw=0):
        for rb in ub["res"]:
            x = self.resblock_fwd(rb, x, lh, fc, fi, lw)
        if ub["ups"] is not None:
            x = self.to_layout(x, RM, VW + ":1190")
            x, lh, lw = self.resample_fwd(ub["ups"], x, lh, fc, fi, lw)
            x = self.to_layout(x, TILE, VW + ":1198")
        return x, lh, lw

    # decoder3d / decoder
    def decoder3d(
        self,
        dim=96,
        z=16,
        mult=(1, 2, 4, 4),
        nres=2,
        tup=(True, True, False),
        out=3,
        height=0,
        width=0,
        tchunk=None,
        cached=False,
    ):
        import math

        ch = [dim * u for u in [mult[-1]] + list(mult[::-1])]
        ns = len(mult) - 1
        if tchunk is None or tchunk < 1:
            shw = [(0, 0)] * (ns + 1)
            st = [(0, 0, 0)] * (ns + 1)
        else:
            lh_ = math.ceil(height / 2**ns / self.hf)
            lw_ = math.ceil(width / 2**ns / self.wf)
            shw = [(lh_ * 2**s, lw_ * 2**s) for s in range(ns + 1)]
            st = []
            cur = tchunk
            for i in range(ns + 1):
                hu = i < len(tup) and tup[i]
                if cached:
                    tt_, tsp = ((cur + 2) if hu else 0), ((2 * cur) if hu else cur)
                else:
                    tt_, tsp = ((cur + 1) if hu else 0), ((2 * (cur - 1) + 1) if hu else cur)
                st.append((cur + 2, tt_, tsp))
                if hu:
                    cur = tsp
        d = {}
        lat = (st[0][0], *shw[0])
        d["conv_in"] = self.conv(z, ch[0], 3, 1, 1, lat, "decoder.conv_in")
        d["mid"] = self.mid(ch[0], lat)
        d["ups"] = []
        for i, (ci, co) in enumerate(zip(ch[:-1], ch[1:])):
            if i > 0:
                ci //= 2
            upf = i != len(mult) - 1
            mode = None
            if upf and tup[i]:
                mode = "upsample3d"
            elif upf:
                mode = "upsample2d"
            sh, sw = shw[i]
            nh, nw = shw[i + 1] if upf else (0, 0)
            Tr, Ttc, Tsp = st[i]
            d["ups"].append(self.upblock(ci, co, nres, mode, (Tr, sh, sw), (Ttc, sh, sw), (Tsp, nh, nw)))
        fh, fw = shw[-1]
        d["out_dim"] = co
        d["conv_out"] = self.conv(co, out, 3, 1, 1, (st[-1][0], fh, fw), "decoder.conv_out")
        d["nconv"] = (
            1 + 4 + sum(2 * len(u["res"]) + ((2 if u["ups"]["is3d"] else 1) if u["ups"] else 0) for u in d["ups"]) + 1
        )
        return d

    def decoder3d_fwd(self, d, x, lh, fc=None, fi=None, lw=0):
        x = self._cached(d["conv_in"], x, lh, fc, fi, lw)
        x = self.to_layout(x, TILE, VW + ":1369")
        x = self.mid_fwd(d["mid"], x, lh, fc, fi, lw)
        for ub in d["ups"]:
            x, lh, lw = self.upblock_fwd(ub, x, lh, fc, fi, lw)
        x = self.rms(x, d["out_dim"], VW + ":1379 norm_out", ck=None)
        x = self.to_layout(x, RM, VW + ":1380")
        x = self._cached(d["conv_out"], x, lh, fc, fi, lw)
        return x, lh, lw

    def decoder_fwd(self, d, z, lh, tchunk, lw):
        B, Tt, H, W, C = z.s
        zt = self.to_layout(z, TILE, VW + ":1539")
        x = self.linear(zt, 32, 32, VW + ":1540 post_quant_conv")
        x = self.to_layout(x, RM, VW + ":1541")
        if tchunk is None or tchunk >= Tt:
            o, lh2, lw2 = self.decoder3d_fwd(d, x, lh, None, None, lw)
            out = self._perm5(o, VW + ":1552")
        else:
            fc = [None] * d["nconv"]
            bounds = [(0, 1)] + [(s, min(s + tchunk, Tt)) for s in range(1, Tt, tchunk)]
            out = None
            for a, b in bounds:
                fi = [0]
                xs = self.getitem(x, [(0, None, 1), (a, b, 1)], VW + ":1566")
                o, lh2, lw2 = self.decoder3d_fwd(d, xs, lh, fc, fi, lw)
                ob = self._perm5(o, VW + ":1572")
                out = ob if out is None else self.concat([out, ob], 2, VW + ":1576")
        ot = self.to_layout(out, TILE, VW + ":1579")
        self.r("ttnn.clamp", VW + ":1580", [ot.T()], {"min": lit(-1.0), "max": lit(1.0)}, [ot.T()])
        return self.to_layout(ot, RM, VW + ":1581")

    def _perm5(self, o, src):
        B, Tt, H, W, C = o.s
        y = o.w(s=[B, C, Tt, H, W])
        self.r("ttnn.permute", src, [o.T(), lit([0, 4, 1, 2, 3])], {}, [y.T()])
        return y

    # encoder
    def encoder3d(
        self, cin=3, dim=96, z=32, mult=(1, 2, 4, 4), nres=2, tdown=(False, True, True), height=0, width=0, tchunk=None
    ):
        import math

        ns = len(mult) - 1
        n = ns + 1
        if tchunk is None or tchunk < 1:
            shw = [(0, 0)] * n
            st = [(0, 0, 0)] * n
        else:
            fh, fw = math.ceil(height / self.hf), math.ceil(width / self.wf)
            shw = [(fh // 2**s, fw // 2**s) for s in range(n)]
            st = []
            cur = tchunk
            for i in range(n):
                hd = i < len(tdown) and tdown[i]
                st.append((cur + 2, cur if hd else 0, cur))
                if hd:
                    cur = (cur - 1) // 2 + 1
        dims = [dim * u for u in [1] + list(mult)]
        e = {"conv_in": self.conv(cin, dims[0], 3, 1, 1, (st[0][0], *shw[0]), "encoder.conv_in"), "down": []}
        for i, (ci, co) in enumerate(zip(dims[:-1], dims[1:])):
            sh, sw = shw[i]
            for _ in range(nres):
                e["down"].append(("res", self.resblock(ci, co, (st[i][0], sh, sw))))
                ci = co
            if i != len(mult) - 1:
                mode = "downsample3d" if tdown[i] else "downsample2d"
                nh, nw = shw[i + 1]
                e["down"].append(("rs", self.resample(co, mode, None, (st[i][1], nh, nw), (st[i][2], sh, sw))))
        lat = (st[-1][0], *shw[-1])
        e["mid"] = self.mid(co, lat)
        e["out_dim"] = co
        e["conv_out"] = self.conv(co, z, 3, 1, 1, lat, "encoder.conv_out")
        e["nconv"] = 2 + sum(2 if k == "res" else (2 if v["is3d"] else 1) for k, v in e["down"]) + 4
        return e

    def encoder3d_fwd(self, e, x, lh, fc=None, fi=None, lw=0):
        x = self._cached(e["conv_in"], x, lh, fc, fi, lw)
        x = self.to_layout(x, TILE, VW + ":1757")
        for k, b in e["down"]:
            if k == "rs":
                x = self.to_layout(x, RM, VW + ":1762")
                x, lh, lw = self.resample_fwd(b, x, lh, fc, fi, lw)
                x = self.to_layout(x, TILE, VW + ":1770")
            else:
                x = self.resblock_fwd(b, x, lh, fc, fi, lw)
        x = self.mid_fwd(e["mid"], x, lh, fc, fi, lw)
        x = self.rms(x, e["out_dim"], VW + ":1782 norm_out", ck=None)
        x = self.to_layout(x, RM, VW + ":1783")
        x = self._cached(e["conv_out"], x, lh, fc, fi, lw)
        return x, lh, lw

    def encoder_fwd(self, e, x, lh, tchunk, lw):
        Tt = x.s[1]
        if tchunk is None:
            o, _, _ = self.encoder3d_fwd(e, x, lh, None, None, lw)
        else:
            fc = [None] * e["nconv"]
            xs = self.getitem(x, [(0, None, 1), (0, 1, 1)], VW + ":1938")
            o, _, _ = self.encoder3d_fwd(e, xs, lh, fc, [0], lw)
            for i in range((Tt - 1) // tchunk):
                a = 1 + i * tchunk
                xs = self.getitem(x, [(0, None, 1), (a, a + tchunk, 1)], VW + ":1965")
                ob, lh2, lw2 = self.encoder3d_fwd(e, xs, lh, fc, [0], lw)
                o = self.concat([o, ob], 1, VW + ":1971")
        ot = self.to_layout(o, TILE, VW + ":1975")
        q = self.linear(ot, 32, 32, VW + ":1976 quant_conv")
        q = self.to_layout(q, RM, VW + ":1977")
        p = self._perm5(q, VW + ":1979")
        return self.getitem(p, [(0, None, 1), (0, 16, 1)], VW + ":1982")
