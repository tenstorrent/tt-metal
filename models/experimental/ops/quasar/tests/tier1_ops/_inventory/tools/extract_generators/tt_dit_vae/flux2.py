# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flux.2 VAE (decoder + encoder) per-device trace: models/tt_dit/models/vae/{vae_flux2.py,vae.py}, layers/conv2d.py,
layers/normalization.py (GroupNorm / DistributedGroupNorm), parallel/manager.py."""
import ast
import math
from common import *

R = "/localdev/bbradel/tt-metal/"
VF = "models/tt_dit/models/vae/vae_flux2.py"
VV = "models/tt_dit/models/vae/vae.py"
CV = "models/tt_dit/layers/conv2d.py"
NM = "models/tt_dit/layers/normalization.py"
MG = "models/tt_dit/parallel/manager.py"
TS = "models/tt_dit/utils/tensor.py"
TP = "models/tt_dit/tests/models/flux2/"

CONV_CKC = ckc("HiFi4", False, True, False)
GN_DIST_CKC = ckc("HiFi4", False, True, False)
ATT_MM_CKC = ckc("HiFi2", True, True, True)
SDPA_CKC = ckc("HiFi2", False, True, False)


def _slice_tables():
    src = open(R + CV).read()
    tree = ast.parse(src)
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Conv2d":
            for st in node.body:
                if (
                    isinstance(st, ast.Assign)
                    and isinstance(st.targets[0], ast.Name)
                    and st.targets[0].id in ("slice_params", "slice_default")
                ):
                    out[st.targets[0].id] = ast.literal_eval(st.value)
    return out


SLICE = _slice_tables()


def nvc_of(grid_x, groups, ch):
    n = min(grid_x, groups)
    while n > 0 and ((ch // n) % 32 != 0 or groups % n != 0):
        n -= 1
    return n


def gn_grid(maxx, maxy, ch, groups, nvc, nhw, nb=1):
    ht = nhw // 32
    best = best_rank = None
    for gx in range(1, maxx + 1):
        if nvc_of(gx, groups, ch) != nvc:
            continue
        vr = gx // nvc
        if vr == 0:
            continue
        for gy in range(1, maxy + 1):
            nv = vr * gy
            if nv > ht or ht % nv:
                continue
            if nv >= nb and nv % nb:
                continue
            rank = (gx % nvc == 0, nv, gx)
            if best_rank is None or rank > best_rank:
                best, best_rank = [gx, gy], rank
    return best


def tile_span(W, gs, tw=32):
    p = m = 0
    while p < W:
        e = p + gs
        m = max(m, (e - 1) // tw - p // tw + 1)
        p = e
    return m


class F2:
    """Per-device Flux2 VAE sim. Activations are [N,H,W,C] per device."""

    def __init__(self, ctx, tp_axis, h_axis, links):
        self.c = ctx
        self.tpa, self.ha = tp_axis, h_axis
        self.tp = ctx.mesh[tp_axis] if tp_axis is not None else 1
        self.hf = ctx.mesh[h_axis] if h_axis is not None else 1
        self.links = links
        self.prepared = set()

    def r(self, op, src, args, kw=None, outs=(), **k):
        return rec(self.c, op, src, args, kw or {}, outs, **k)

    # ---- CCL
    def ag(self, shape, dim, axis, src, layout=TILE, hyper=True, notes="", persistent=False):
        n = self.c.mesh[axis] if axis is not None else 1
        if n == 1:
            return list(shape)
        orig = list(shape)
        s = list(shape)
        d = dim + len(s) if dim < 0 else dim
        hrows = orig[2]
        if len(s) < 4:
            d += 4 - len(s)
            s = [1] * (4 - len(s)) + s
        o = list(s)
        o[d] *= n
        kw = {
            "dim": lit(d),
            "num_links": lit(self.links),
            "topology": lit("Linear"),
            "cluster_axis": lit(axis),
            "persistent_output_buffer": lit("ping-pong persistent") if persistent else None,
        }
        if hyper:
            big = hrows > 512
            kw.update(
                {
                    "chunks_per_sync": lit(16 if big else 10),
                    "num_workers_per_link": lit(3 if big else 2),
                    "num_buffers_per_channel": lit(2),
                }
            )
        self.r(
            "ttnn.experimental.all_gather_async",
            src + " -> " + MG + ":926",
            [T(s, BF16, layout)],
            kw,
            [T(o, BF16, layout)],
            multi_device=True,
            ccl={"cluster_axis": axis, "topology": "Linear", "num_links": self.links, "dim": d, "ring_size": n},
            notes=notes,
        )
        out = list(orig)
        out[dim] *= n
        return out

    def rs(self, shape, axis, src, persistent):
        n = self.c.mesh[axis]
        if n == 1:
            return list(shape)
        o = list(shape)
        o[-1] //= n
        self.r(
            "ttnn.experimental.reduce_scatter_minimal_async",
            src + " -> " + MG + ":973",
            [T(shape)],
            {
                "dim": lit(3),
                "num_links": lit(self.links),
                "memory_config": M(DRAM),
                "topology": lit("Linear"),
                "cluster_axis": lit(axis),
                "chunks_per_sync": lit(2),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
                "persistent_output_buffers": lit("ping-pong persistent") if persistent else None,
            },
            [T(o)],
            multi_device=True,
            ccl={"cluster_axis": axis, "topology": "Linear", "num_links": self.links, "dim": 3, "ring_size": n},
        )
        return o

    def to_layout(self, s, layout, src, frm):
        if frm == layout:
            return
        self.r("ttnn.to_layout", src, [T(s, BF16, frm), lay(layout)], {}, [T(s, BF16, layout)])

    # ---- conv
    def conv(
        self,
        x,
        lay_in,
        cin,
        cout,
        k=3,
        stride=1,
        pad=(1, 1, 1, 1),
        tparallel=True,
        force_out=False,
        barrier=True,
        src_cv=None,
    ):
        """VaeConv2d.forward -> Conv2d.forward. Returns (shape, layout)."""
        top, bot, left, right = pad
        hs = self.hf > 1 and (top > 0 or bot > 0)
        x = list(x)
        if hs:
            self.to_layout(x, RM, VV + ":371", lay_in)
            lay_in = RM
            x5 = [1] + x
            self.r("ttnn.unsqueeze", VV + ":374", [T(x, BF16, RM), lit(0)], {}, [T(x5, BF16, RM)])
            o5 = list(x5)
            o5[2] += top + bot
            self.r(
                "ttnn.experimental.neighbor_pad_async",
                VV + ":390 -> " + MG + ":842",
                [T(x5, BF16, RM), lit([2]), lit([top]), lit([bot]), lit("zeros"), lit([self.ha])],
                {
                    "num_links": lit([1]),
                    "topology": lit("Linear"),
                    "persistent_output_buffer": None,
                    "logical_h": lit(0),
                    "t_front_pad": lit(0),
                },
                [T(o5, BF16, RM)],
                multi_device=True,
                ccl={"cluster_axis": self.ha, "topology": "Linear", "num_links": 1, "dim": 2, "ring_size": self.hf},
                notes="VaeConv2d SP H-halo; num_links=min(prod(dims above H)=1, ccl.num_links)",
            )
            x = o5[1:]
            self.r("ttnn.squeeze", VV + ":400", [T(o5, BF16, RM), lit(0)], {}, [T(x, BF16, RM)])
            top = bot = 0
        out_greater = cout > cin or force_out
        tpn = self.tp if (tparallel and self.tpa is not None) else 1
        in_ax = tparallel and not out_greater and self.tpa is not None
        out_ax = tparallel and out_greater and self.tpa is not None
        b, h, w, c = x
        xin = T(x, BF16, lay_in)
        if out_ax and tpn > 1 and c == cin // tpn:
            # vae_all_gather: reshape [b,1,h*w,c], to TILE, all_gather_async (barrier, 4 workers/80 chunks/4 bufs)
            flat = [b, 1, h * w, c]
            self.r(
                "ttnn.reshape",
                "models/tt_dit/parallel/config.py:190",
                [T(x, BF16, lay_in), lit(flat)],
                {},
                [T(flat, BF16, lay_in)],
            )
            self.to_layout(flat, TILE, "models/tt_dit/parallel/config.py:193", lay_in)
            o = list(flat)
            o[3] *= tpn
            self.r(
                "ttnn.experimental.all_gather_async",
                CV + ":529 -> models/tt_dit/parallel/config.py:206",
                [T(flat)],
                {
                    "dim": lit(3),
                    "num_links": lit(self.links),
                    "topology": lit("Linear"),
                    "cluster_axis": lit(self.tpa),
                    "num_workers_per_link": lit(4),
                    "chunks_per_sync": lit(80),
                    "num_buffers_per_channel": lit(4),
                    "persistent_output_buffer": None,
                    "barrier_semaphore": lit("ccl barrier semaphore") if barrier else None,
                },
                [T(o)],
                multi_device=True,
                ccl={
                    "cluster_axis": self.tpa,
                    "topology": "Linear",
                    "num_links": self.links,
                    "dim": 3,
                    "ring_size": tpn,
                },
                notes="vae_all_gather: out-channel-parallel conv with channel-sharded input",
            )
            c = cin
            if h != 1:
                self.r(
                    "ttnn.reshape",
                    "models/tt_dit/parallel/config.py:225",
                    [T(o), lit([b, h, w, cin])],
                    {},
                    [T([b, h, w, cin])],
                )
                xin = T([b, h, w, cin])
            else:
                xin = T(o)
        ns = SLICE["slice_params"].get(tuple(self.c.mesh), SLICE["slice_default"]).get((h, w, cin, cout))
        slc = cfg("Conv2dSliceConfig", num_slices=ns, slice_type="Conv2dDRAMSliceWidth") if ns else None
        cin_d = cin // tpn if in_ax else cin
        cout_d = cout // tpn if out_ax else cout
        conv_cfg = cfg("Conv2dConfig", act_block_h_override=32, weights_dtype=BF16, config_tensors_in_dram=True)
        oh = (h + top + bot - k) // stride + 1
        ow = (w + left + right - k) // stride + 1
        padl = [top, bot, left, right]
        base = {
            "in_channels": lit(cin_d),
            "out_channels": lit(cout_d),
            "batch_size": lit(b),
            "input_height": lit(h),
            "input_width": lit(w),
            "kernel_size": lit([k, k]),
            "stride": lit([stride, stride]),
            "padding": lit(padl),
            "dilation": lit([1, 1]),
            "groups": lit(1),
            "conv_config": conv_cfg,
        }
        pk = (b, h, w, cin_d, cout_d, stride, tuple(padl), ns)
        if pk not in self.prepared:
            self.prepared.add(pk)
            self.r(
                "ttnn.prepare_conv_weights",
                CV + ":572",
                [],
                dict(
                    base,
                    weight_tensor=T([cout_d, cin_d, k, k], BF16, RM, mem(buffer="HOST")),
                    weights_format=lit("OIHW"),
                    input_memory_config=M(xin["mem"]),
                    input_layout=lay(xin["layout"]),
                    has_bias=lit(True),
                    input_dtype=dt(BF16),
                    slice_config=slc,
                ),
                [lit("prepared weight (host) -> to_device")],
                phase="setup",
                notes="once per (b,h,w,num_slices) per Conv2d instance; first forward",
            )
            self.r(
                "ttnn.prepare_conv_bias",
                CV + ":584",
                [],
                dict(
                    base,
                    bias_tensor=T([1, 1, 1, cout_d], BF16, RM, mem(buffer="HOST")),
                    input_memory_config=M(xin["mem"]),
                    input_layout=lay(xin["layout"]),
                    input_dtype=dt(BF16),
                ),
                [lit("prepared bias (host) -> to_device")],
                phase="setup",
            )
        yflat = [1, 1, b * oh * ow, cout_d]
        self.r(
            "ttnn.conv2d",
            CV + ":594",
            [],
            dict(
                base,
                input_tensor=xin,
                weight_tensor=lit("prepared (prepare_conv_weights)"),
                bias_tensor=lit("prepared (prepare_conv_bias)"),
                compute_config=CONV_CKC,
                slice_config=slc,
                return_output_dim=lit(True),
                return_weights_and_bias=lit(True),
            ),
            [T(yflat)],
            notes=(
                "in-channel TP (reduce_scatter after)"
                if in_ax and tpn > 1
                else "out-channel TP"
                if out_ax and tpn > 1
                else "no channel TP"
            )
            + f"; slice table key (h,w,Cin,Cout)=({h},{w},{cin},{cout}) -> {ns}; output layout/mem "
            "= conv2d default (TILE; L1-sharded unless DRAM-sliced)",
        )
        y = [b, oh, ow, cout_d]
        self.r("ttnn.reshape", CV + ":626", [T(yflat), lit(y)], {}, [T(y)])
        if in_ax and tpn > 1:
            y = self.rs(y, self.tpa, CV + ":629", persistent=False)
        return y, TILE

    # ---- norms
    def norm(self, x, C, act=True, force_plain=False):
        b, h, w, c = x
        tpn = self.tp
        Cl, Gl = C // tpn, 32 // tpn
        if self.hf > 1 and not force_plain:
            x4 = [b, 1, h * w, c]
            self.r("ttnn.reshape", NM + ":932", [T(x), lit(x4)], {}, [T(x4)])
            Cp, Gp = Cl, Gl
            wsh = [1, 1, math.ceil(Cp / 32), 32]
            msk = [1, Gp, 32, 32 * tile_span(Cp, Cp // Gp)]
            self.r(
                "ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer",
                NM + ":941",
                [T(x4), lit(Gp), lit(self.ha)],
                {},
                [lit("stats buffer")],
                phase="setup",
                notes="cached per (shape, groups, axis) in CCLManager.get_fused_norm_stats_buffer",
            )
            self.r(
                "ttnn.experimental.dit_fused_distributed_groupnorm",
                VV + ":826 -> " + NM + ":951",
                [T(x4)],
                {
                    "num_groups": lit(Gp),
                    "epsilon": lit(1e-6),
                    "cluster_axis": lit(self.ha),
                    "topology": lit("Linear"),
                    "input_mask": T(msk),
                    "weight": T(wsh, BF16, RM),
                    "bias": T(wsh, BF16, RM),
                    "persistent_output_buffer": lit("stats buffer"),
                    "compute_kernel_config": GN_DIST_CKC,
                    "activation": lit("silu") if act else None,
                    "multi_device_global_semaphore": lit("ag ping-pong semaphores"),
                },
                [T(x4)],
                multi_device=True,
                ccl={"cluster_axis": self.ha, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": self.hf},
                notes="_VaeSpatialGroupNorm (H-sharded): Welford stats all-gathered over H axis; nvc=1; "
                "channel TP local groups",
            )
            self.r("ttnn.reshape", NM + ":966", [T(x4), lit(x)], {}, [T(x)])
            return x
        x4 = [b, 1, h * w, c]
        self.r("ttnn.reshape", NM + ":727", [T(x), lit(x4)], {}, [T(x4)])
        Cp, Gp = Cl, Gl
        nvc = nvc_of(8, Gp, Cp)
        nhw = b * math.ceil(h * w / 32) * 32
        grid = gn_grid(8, 8, Cp, Gp, nvc, nhw, b)
        wsh = [1, 1, math.ceil(Cp // nvc / 32) * nvc, 32]
        msk = [1, Gp, 32, 32 * tile_span(Cp, Cp // Gp)]
        self.r(
            "ttnn.group_norm",
            NM + ":741",
            [T(x4)],
            {
                "weight": T(wsh, BF16, RM),
                "bias": T(wsh, BF16, RM),
                "input_mask": T(msk),
                "num_groups": lit(Gp),
                "epsilon": lit(1e-6),
                "core_grid": lit(grid),
                "inplace": lit(False),
                "num_out_blocks": lit(-1),
                "output_layout": lay(TILE),
            },
            [T(x4)],
            notes=f"GroupNorm (DRAM interleaved, channel TP={tpn}); num_virtual_cols={nvc}; core_grid via "
            f"dram_group_norm_core_grid(max 8x8)",
        )
        self.r("ttnn.reshape", NM + ":742", [T(x4), lit(x)], {}, [T(x)])
        if act:
            self.r("ttnn.silu", NM + ":744 (_apply_activation_fn)", [T(x)], {}, [T(x)])
        return x

    # ---- blocks
    def resnet(self, x, cin, cout):
        h = self.norm(x, cin)
        h, _ = self.conv(h, TILE, cin, cout)
        h = self.norm(h, cout)
        h, _ = self.conv(h, TILE, cout, cout)
        if cin != cout:
            rowpar(
                self.c,
                x,
                cin,
                cout,
                self.tpa,
                src=VV + ":454 -> models/tt_dit/layers/linear.py",
                notes="VaeResnetBlock.conv_shortcut (RowParallelLinear, 1x1)",
            )
            # rowpar records reduce_scatter with links=ctx.links
        self.r("ttnn.add", VV + ":457", [T(h), T(h)], {}, [T(h)])
        return h

    def attention(self, x, C):
        b, hl, w, cl = x
        full = self.ag(x, 1, self.ha, VV + ":81 (_all_gather_hw)") if self.hf > 1 else x
        H = full[1]
        s = [b, 1, H * w, cl]
        self.r("ttnn.reshape", VV + ":584", [T(full), lit(s)], {}, [T(s)])
        self.norm(s, C, act=False, force_plain=True)
        s2 = self.ag(s, -1, self.tpa, VV + ":591") if self.tp > 1 else s
        colpar(
            self.c,
            s2,
            C,
            3 * C,
            self.tpa,
            bias=True,
            chunks=3,
            ckc_=ATT_MM_CKC,
            notes="VaeAttention.to_qkv (ColParallelLinear chunks=3)",
        )
        q = [b, 1, H * w, C // self.tp]
        for _ in range(3):
            qq = self.ag(q, -1, self.tpa, VV + ":598") if self.tp > 1 else q
        grid = [12, 10] if self.c.arch == "bh" else self.c.grid
        self.r(
            "ttnn.transformer.scaled_dot_product_attention",
            VV + ":629",
            [T(qq), T(qq), T(qq)],
            {
                "is_causal": lit(False),
                "program_config": cfg(
                    "SDPAProgramConfig", compute_with_storage_grid_size=grid, q_chunk_size=128, k_chunk_size=128
                ),
                "compute_kernel_config": SDPA_CKC,
            },
            [T(qq)],
            notes="single-head VAE mid-block attention (head_dim = C); sdpa_chunk_size_map has no 512 entry -> 128/128",
        )
        colpar(self.c, qq, C, C, self.tpa, bias=True, ckc_=ATT_MM_CKC, notes="VaeAttention.to_out")
        o4 = [b, H, w, C // self.tp]
        self.r("ttnn.reshape", VV + ":648", [T(qq[:-1] + [C // self.tp]), lit(o4)], {}, [T(o4)])
        if self.hf > 1:
            self.to_layout(o4, RM, VV + ":97 (_partition_hw)", TILE)
            p = [b, hl, w, C // self.tp]
            self.r(
                "ttnn.mesh_partition",
                VV + ":99",
                [T(o4, BF16, RM)],
                {"dim": lit(1), "cluster_axis": lit(self.ha), "memory_config": M(DRAM)},
                [T(p, BF16, RM)],
                multi_device=True,
            )
            self.to_layout(p, TILE, VV + ":103", RM)
            o4 = p
        self.r("ttnn.add", VV + ":652", [T(o4), T(o4)], {}, [T(o4)])
        return o4

    def mid(self, x, C):
        x = self.resnet(x, C, C)
        x = self.attention(x, C)
        return self.resnet(x, C, C)

    # ---- models
    def decoder(self, z, layers_per_block):
        """z: [1, hl, W, 32] TILE (after preprocess_and_unpatchify)."""
        cc = [512, 512, 512, 256, 128]
        linear_(self.c, z, 32, 32, src=VF + ":165 post_quant_conv -> models/tt_dit/layers/linear.py:862")
        x, _ = self.conv(z, TILE, 32, 512)
        x = self.mid(x, 512)
        for i in range(4):
            ci, co = cc[i], cc[i + 1]
            for j in range(layers_per_block + 1):
                x = self.resnet(x, ci if j == 0 else co, co)
            if i != 3:
                b, h, w, c = x
                y = [b, 2 * h, 2 * w, c]
                self.r(
                    "ttnn.upsample",
                    VV + ":416 -> " + TS + ":847",
                    [T(x)],
                    {"scale_factor": lit(2)},
                    [T(y)],
                    notes="tensor.upsample: no layout change (shape == padded_shape)",
                )
                x, _ = self.conv(y, TILE, co, co)
        x = self.norm(x, 128)
        if self.tp > 1:
            x = self.ag(x, -1, self.tpa, VF + ":176")
        x, _ = self.conv(x, TILE, 128, 3, tparallel=False)
        if self.hf > 1:
            x = self.ag(x, 1, self.ha, VF + ":180 (_all_gather_hw)")
        return x

    def encoder(self, img):
        cc = [128, 128, 256, 512, 512]
        x, _ = self.conv(img, RM, 3, 128)
        for i in range(4):
            ci, co = cc[i], cc[i + 1]
            for j in range(2):
                x = self.resnet(x, ci if j == 0 else co, co)
            if i != 3:
                x, _ = self.conv(x, TILE, co, co, stride=2, pad=(0, 1, 0, 1))
        x = self.mid(x, 512)
        x = self.norm(x, 512)
        if self.tp > 1:
            x = self.ag(x, -1, self.tpa, VF + ":276")
        x, _ = self.conv(x, TILE, 512, 32, tparallel=False)
        if self.hf > 1:
            x = self.ag(x, 1, self.ha, VF + ":282 (_all_gather_hw)")
        return x

    def unpatchify(self, tok, H, W, src):
        """preprocess_and_unpatchify: tok [1, (hl/2)*(W/2), 128] -> [1, hl, W, 32]."""
        p = 2
        hl = H // self.hf
        self.r("ttnn.add", VF + ":134", [T([128]), lit(1e-4)], {}, [T([128])], notes="bn_running_var + eps")
        self.r("ttnn.sqrt", VF + ":134", [T([128])], {}, [T([128])])
        self.r("ttnn.multiply", VF + ":136", [T(tok), T([128])], {}, [T(tok)])
        self.r("ttnn.add", VF + ":136", [T(tok), T([128])], {}, [T(tok)])
        self.to_layout(tok, RM, VF + ":153", TILE)
        s6 = [1, hl // p, W // p, 32, p, p]
        self.r("ttnn.reshape", VF + ":154", [T(tok, BF16, RM), lit(s6)], {}, [T(s6, BF16, RM)])
        s6p = [1, hl // p, p, W // p, p, 32]
        self.r("ttnn.permute", VF + ":155", [T(s6, BF16, RM), lit([0, 1, 4, 2, 5, 3])], {}, [T(s6p, BF16, RM)])
        z = [1, hl, W, 32]
        self.r("ttnn.reshape", VF + ":156", [T(s6p, BF16, RM), lit(z)], {}, [T(z, BF16, RM)])
        self.to_layout(z, TILE, VF + ":157", RM)
        return z


def float_to_uint8(s, shape):
    s.to_layout(shape, TILE, TS + ":522", TILE)
    s.r("ttnn.add", TS + ":523", [T(shape), lit(1.0)], {}, [T(shape)])
    s.r("ttnn.multiply", TS + ":524", [T(shape), lit(127.5)], {}, [T(shape)])
    s.r("ttnn.clamp", TS + ":525", [T(shape)], {"min": lit(0.0), "max": lit(255.0)}, [T(shape)])
    s.to_layout(shape, RM, TS + ":526", TILE)
    s.r("ttnn.typecast", TS + ":527", [T(shape, BF16, RM), dt("UINT8")], {}, [T(shape, "UINT8", RM)])


def run():
    H = W = 1024
    lat = H // 8  # 128 (unpatchified latent)
    tests = [
        ([1, 1], ["bh_quietbox_2", "bh_sc1"], ["1x1"], False),
        ([2, 2], ["bh_quietbox_2"], ["2x2"], True),
        ([4, 8], ["bh_sc1"], ["4x8"], True),
    ]
    for mesh, skus, ids, enc in tests:
        rf = [f"{TP}test_vae_flux2.py::test_vae_flux2_decoder[{i}-1024]" for i in ids]
        c = Ctx(["flux.2-dev"], mesh, skus, "bh", rf, phase="unit_vae", links=1, topology="Linear")
        s = F2(c, 0, 1, 1)
        tok = [1, (lat // s.hf // 2) * (lat // 2), 128]
        z = s.unpatchify(tok, lat, lat, TP + "test_vae_flux2.py:84")
        s.decoder(z, 1)
        if enc:
            c2 = c.with_(
                reached_from=[f"{TP}test_vae_flux2.py::test_vae_flux2_encoder[{i}-1024]" for i in ids],
                phase="unit_vae_encode",
            )
            s2 = F2(c2, 0, 1, 1)
            s2.encoder([1, H // s2.hf, W, 3])
    # pipeline decode (layers_per_block=2): QB 2x2 vae tp1/h0 (h axis == sp axis 0), sc1 4x8 vae tp0/h1
    pipes = [
        (
            [2, 2],
            ["bh_quietbox_2"],
            1,
            0,
            [
                f"{TP}test_performance_flux2.py::test_flux2_performance[bh_qb-1024x1024]",
                f"{TP}test_pipeline_flux2.py::test_pipeline[dev-2x2sp0tp1vaetp1nl2_linear_is_fsdp1]",
            ],
        ),
        (
            [4, 8],
            ["bh_sc1"],
            0,
            1,
            [f"{TP}test_performance_flux2.py::test_flux2_performance[bh_glx_ring_sp0tp1_nofsdp-1024x1024]"],
        ),
    ]
    PF = "models/tt_dit/pipelines/flux2/pipeline_flux2.py"
    for mesh, skus, tpa, ha, rf in pipes:
        c = Ctx(["flux.2-dev"], mesh, skus, "bh", rf, phase="vae", links=2, topology="Linear")
        s = F2(c, tpa, ha, 2)
        sp_axis = 0
        ntok = (lat // 2) ** 2
        if ha == sp_axis:
            tok = [1, ntok // mesh[sp_axis], 128]
        else:
            g = s.ag(
                [1, ntok // mesh[sp_axis], 128],
                1,
                sp_axis,
                PF + ":660",
                notes="latents gathered from SP axis (VAE H axis differs)",
            )
            tok = [1, ntok // mesh[ha], 128]
            s.r(
                "ttnn.mesh_partition",
                PF + ":667",
                [T(g)],
                {"dim": lit(1), "cluster_axis": lit(ha), "memory_config": M(DRAM)},
                [T(tok)],
                multi_device=True,
            )
        z = s.unpatchify(tok, lat, lat, PF + ":674")
        out = s.decoder(z, 2)
        float_to_uint8(s, out)
    note(
        "Flux2 VAE: test_vae_flux2 decoder uses layers_per_block=1 (_LAYERS_PER_BLOCK) and Flux2VaeParallelConfig "
        "tp_axis=0, h_axis=1, w None, CCLManager(num_links=1, Linear); 1x1 runs on any SKU (single_device_params, "
        "recorded for bh_quietbox_2 + bh_sc1), 2x2 on QB, 4x8 on sc1; 1x8/2x4 ids never match a tier-1 SKU. Encoder "
        "uses HF config (layers_per_block=2). Pipeline decode: layers_per_block=2, VAE CCL Linear num_links=2, "
        "1024x1024 -> 128x128x32 latent; QB keeps SP-sharded latents (vae_h_axis == sp_axis), sc1 all-gathers "
        "on sp axis 0 then mesh_partitions on h axis 1. Decoder is traced (same ops). Conv2d slice_config from "
        "Conv2d.slice_params[mesh] / slice_default keyed on per-device input (h incl. halo, w, Cin, Cout) full "
        "channels; only 1x1 hits table entries. GroupNorm grid/nvc/mask shapes computed by re-implementing "
        "compute_num_virtual_cols / dram_group_norm_core_grid / find_max_tile_span."
    )
