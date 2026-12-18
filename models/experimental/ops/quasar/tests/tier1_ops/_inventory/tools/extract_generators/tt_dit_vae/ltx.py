# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LTX-2 video VAE decoder (2K) + production encoder per-device trace (models/tt_dit/models/vae/vae_ltx.py)."""
from common import *
from wansim import conv3d_cfg, aligned

VL = "models/tt_dit/models/vae/vae_ltx.py"
MG = "models/tt_dit/parallel/manager.py"
NM = "models/tt_dit/layers/normalization.py"
TPATH = "models/tt_dit/tests/models/ltx/test_vae_ltx.py"
NORM_CK = ckc("HiFi4", False, True, False)
CONV_CK = ckc("HiFi2", False, True, False)

DEC_BLOCKS = [
    ("res_x", 4),
    ("compress_space", 2),
    ("res_x", 6),
    ("compress_time", 2),
    ("res_x", 4),
    ("compress_all", 1),
    ("res_x", 2),
    ("compress_all", 2),
    ("res_x", 2),
]
ENC_BLOCKS = [
    ("res_x", 4),
    ("compress_space_res", 2),
    ("res_x", 6),
    ("compress_time_res", 2),
    ("res_x", 4),
    ("compress_all_res", 2),
    ("res_x", 2),
    ("compress_all_res", 1),
    ("res_x", 2),
]
STRIDE = {
    "compress_all": (2, 2, 2),
    "compress_space": (1, 2, 2),
    "compress_time": (2, 1, 1),
    "compress_time_res": (2, 1, 1),
    "compress_space_res": (1, 2, 2),
    "compress_all_res": (2, 2, 2),
}


class L:
    def __init__(self, ctx, hf, wf, ha, wa, links):
        self.c, self.hf, self.wf, self.ha, self.wa, self.links = ctx, hf, wf, ha, wa, links

    def r(self, op, src, args, kw=None, outs=(), **k):
        return rec(self.c, op, src, args, kw or {}, outs, **k)

    def T(self, s, d=BF16, l=RM):
        return T(s, d, l)

    def reshape(self, x, s, src, l=RM):
        self.r("ttnn.reshape", src, [T(x, BF16, l), lit(list(s))], {}, [T(s, BF16, l)])
        return list(s)

    def permute(self, x, p, src):
        o = [x[i] for i in p]
        self.r("ttnn.permute", src, [T(x, BF16, RM), lit(list(p))], {}, [T(o, BF16, RM)])
        return o

    def getitem(self, x, o, src, note=""):
        self.r("ttnn.Tensor.__getitem__", src, [T(x, BF16, RM), lit(note)], {}, [T(o, BF16, RM)])
        return o

    # -------------------------------------------------------------- causal conv
    def conv(
        self,
        x,
        cin,
        cout,
        k=3,
        causal=True,
        lh=0,
        lw=0,
        cf_in=False,
        cf_out=False,
        name="",
        kt=None,
        tzeros=False,
        dims_T=None,
    ):
        kt = k if kt is None else kt
        ip0 = kt // 2 if tzeros else 0
        """LTXCausalConv3d.forward; x is the (maybe padded) per-device RM BTHWC shape."""
        cin_al, cout_al = aligned(cin), max(32, cout)
        B, Tt, H, W, C = x
        pH = 1 if (k == 3 and self.hf > 1) else 0
        pW = 1 if (k == 3 and self.wf > 1) else 0
        ih, iw = (H - 2 * pH, W - 2 * pW) if cf_in else (H, W)
        tpad = 0 if tzeros else kt - 1
        if tpad:
            ff = self.getitem(x, [B, 1, H, W, C], VL + ":263", "[:, :1]")
            if causal:
                o = [B, Tt + tpad, H, W, C]
                self.r(
                    "ttnn.concat",
                    VL + ":266",
                    [TL(*[T(ff, BF16, RM)] * tpad, T(x, BF16, RM)), lit(1)],
                    {},
                    [T(o, BF16, RM)],
                )
            else:
                self.getitem(x, [B, 1, H, W, C], VL + ":268", "[:, -1:]")
                o = [B, Tt + tpad, H, W, C]
                self.r(
                    "ttnn.concat",
                    VL + ":272",
                    [TL(T(ff, BF16, RM), T(x, BF16, RM), T(ff, BF16, RM)), lit(1)],
                    {},
                    [T(o, BF16, RM)],
                )
            x = o
            Tt = o[1]
        dims_T = Tt if dims_T is None else dims_T
        ccfg, how = conv3d_cfg(self.c, cin_al, cout_al, (kt, k, k), BF16, self.hf, self.wf, dims_T, ih, iw)
        w_t = T([kt * k * k * cin_al, cout_al])
        b_t = T([1, cout_al])
        if pH and pW:
            # neighbor_pad_halo_scatter (persist-pad copy-free path)
            outer = Tt
            total = outer * 2 * ih * 0 + outer * 2 * 1 * iw + outer * 2 * 1 * (ih + 2)
            halo = [total, C]
            padded = [B, Tt, ih + 2, iw + 2, C]
            kw = {
                "np_padding_h": lit(1),
                "np_padding_w": lit(1),
                "np_cluster_axis": lit(self.ha),
                "np_num_links": lit(min(B * Tt, self.links)),
                "np_topology": lit("Linear"),
                "np_pad_dim2": lit(3),
                "np_pad2_left": lit(1),
                "np_pad2_right": lit(1),
                "np_pad2_cluster_axis": lit(self.wa),
                "np_pad2_num_links": lit(min(B * Tt * H, self.links)),
                "padding_mode": lit("zeros"),
                "input_pad_h": lit(1 if cf_in else 0),
                "input_pad_w": lit(1 if cf_in else 0),
                "padded_output": None if cf_in else T(padded, BF16, RM),
            }
            self.r(
                "ttnn.experimental.neighbor_pad_halo",
                MG + ":641 (neighbor_pad_halo_only via " + VL + ":323)",
                [T(x, BF16, RM), T(halo, BF16, RM)],
                kw,
                [T(halo, BF16, RM)],
                multi_device=True,
                ccl={
                    "cluster_axis": self.ha,
                    "topology": "Linear",
                    "num_links": min(B * Tt, self.links),
                    "dim": 2,
                    "ring_size": self.hf,
                },
                notes="H+W halo exchange into compact ping-pong buffer [T*(2*W_dev + 2*(H_dev+2)), C]; "
                + ("border-only (input already padded)" if cf_in else "fused interior copy into padded_output"),
            )
            self.r(
                "ttnn.experimental.halo_scatter",
                MG + (":703" if cf_in else ":722"),
                [T(halo, BF16, RM), T(padded, BF16, RM)],
                {"np_padding_h": lit(1), "np_padding_w": lit(1), "border_only": lit(True)},
                [T(padded, BF16, RM)],
            )
            cf_h = lh > 0 and ih * self.hf > lh
            cf_w = lw > 0 and iw * self.wf > lw
            pp_off = T([1, 1, 2], U32, RM) if (cf_h or cf_w) else None
            oT = Tt + 2 * ip0 - (kt - 1)
            out = [B, oT, ih + (2 if cf_out else 0), iw + (2 if cf_out else 0), cout_al]
            self.r(
                "ttnn.experimental.conv3d",
                VL + ":344",
                [],
                {
                    "input_tensor": T(padded, BF16, RM),
                    "weight_tensor": w_t,
                    "bias_tensor": b_t,
                    "config": ccfg,
                    "output_channels": lit(cout_al),
                    "kernel_size": lit([kt, k, k]),
                    "stride": lit([1, 1, 1]),
                    "padding": lit([ip0, 0, 0]),
                    "padding_mode": lit("zeros"),
                    "dtype": dt(BF16),
                    "compute_kernel_config": CONV_CK,
                    "logical_h_mask": lit(lh + 1 if cf_h else 0),
                    "logical_w_mask": lit(lw + 1 if cf_w else 0),
                    "pad_offset_tensor": pp_off,
                    "output_pad_h": lit(1 if cf_out else 0),
                    "output_pad_w": lit(1 if cf_out else 0),
                },
                [T(out, BF16, RM)],
                notes=f"{name} conv3d on halo-padded buffer; blocking via {how} key (T,H,W)=({dims_T},{ih},{iw})",
            )
            return out
        # no halo (k=1 or no spatial sharding)
        oT = Tt + 2 * ip0 - (kt - 1)
        out = [B, oT, H, W, cout_al]
        self.r(
            "ttnn.experimental.conv3d",
            VL + ":399",
            [],
            {
                "input_tensor": T(x, BF16, RM),
                "weight_tensor": w_t,
                "bias_tensor": b_t,
                "config": ccfg,
                "output_channels": lit(cout_al),
                "kernel_size": lit([kt, k, k]),
                "stride": lit([1, 1, 1]),
                "padding": lit([ip0, k // 2, k // 2]),
                "padding_mode": lit("zeros"),
                "dtype": dt(BF16),
                "compute_kernel_config": CONV_CK,
                "halo_buffer": None,
                "logical_h_mask": lit(0),
                "logical_w_mask": lit(0),
                "pad_offset_tensor": None,
            },
            [T(out, BF16, RM)],
            notes=f"{name} conv3d; blocking via {how}",
        )
        return out

    def rms(self, x, eps=1e-8, src=VL + ":547"):
        self.r(
            "ttnn.experimental.dit_rms_norm_unary_fused",
            NM + ":67 (" + src + ")",
            [T(x, BF16, RM)],
            {
                "weight": None,
                "bias": None,
                "epsilon": lit(eps),
                "compute_kernel_config": NORM_CK,
                "activation": lit("SILU"),
            },
            [T(x, BF16, RM)],
            notes="RMSNorm(elementwise_affine=False)+fused SiLU over C on RM conv3d output",
        )
        return x

    def resnet(self, x, C, causal, lh, lw):
        h = self.rms(x)
        h = self.conv(h, C, C, causal=causal, lh=lh, lw=lw, cf_out=True, name="resnet.conv1")
        h = self.rms(h)
        h = self.conv(h, C, C, causal=causal, lh=lh, lw=lw, cf_in=True, name="resnet.conv2")
        self.r("ttnn.add", VL + ":562", [T(x, BF16, RM), T(h, BF16, RM)], {}, [T(h, BF16, RM)])
        return h

    # -------------------------------------------------------------- decoder
    def decoder(self, F, Hpx, Wpx, causal=False):
        lt = (F - 1) // 8 + 1
        LH, LW = Hpx // 32, Wpx // 32
        Hd, Wd = -(-LH // self.hf), -(-LW // self.wf)
        lh, lw = LH, LW
        x = [1, lt, Hd, Wd, 128]
        self.r(
            "ttnn.multiply",
            VL + ":930",
            [T(x, BF16, RM), T([1, 128], F32)],
            {},
            [T(x)],
            notes="denorm: sample*std (+mean); input uploaded RM bf16 via typed_tensor_2dshard",
        )
        self.r("ttnn.add", VL + ":930", [T(x), T([1, 128], F32)], {}, [T(x)])
        self.r("ttnn.to_layout", VL + ":931", [T(x), lay(RM)], {}, [T(x, BF16, RM)])
        x = self.conv(x, 128, 1024, causal=causal, lh=lh, lw=lw, name="conv_in")
        ch = 1024
        for name, p in reversed(DEC_BLOCKS):
            if name == "res_x":
                for _ in range(p):
                    x = self.resnet(x, ch, causal, lh, lw)
            else:
                p1, p2, p3 = STRIDE[name]
                cout = p1 * p2 * p3 * ch // p
                B, Tt, H, W, _ = x
                y = self.conv(x, ch, cout, causal=causal, lh=lh, lw=lw, name=f"{name} upsample conv")
                C = cout // (p1 * p2 * p3)
                s8 = self.reshape(y, [B, Tt, H, W, p1, p2, p3, C], VL + ":657")
                s8p = self.permute(s8, (0, 1, 4, 2, 5, 3, 6, 7), VL + ":658")
                x = self.reshape(s8p, [B, Tt * p1, H * p2, W * p3, C], VL + ":659")
                if p1 == 2:
                    x = self.getitem(x, [B, Tt * 2 - 1, H * p2, W * p3, C], VL + ":692", "[:, 1:]")
                ch = C
                lh, lw = lh * p2, lw * p3
        x = self.rms(x, src=VL + ":944")
        y = self.conv(x, 128, 48, causal=causal, lh=lh, lw=lw, name="conv_out")
        B, Tt, H4, W4, _ = y
        s8 = self.reshape(y, [B, Tt, H4, W4, 3, 1, 4, 4], VL + ":985")
        s8p = self.permute(s8, (0, 4, 1, 5, 2, 7, 3, 6), VL + ":986")
        self.reshape(s8p, [B, 3, Tt, H4 * 4, W4 * 4], VL + ":987")

    # -------------------------------------------------------------- encoder
    def s2d(self, x, d, h, w, p, src):
        p1, p2, p3 = p
        B = x[0]
        C = x[-1]
        s8 = self.reshape(x, [B, d, p1, h, p2, w, p3, C], src)
        s8p = self.permute(s8, (0, 1, 3, 5, 7, 2, 4, 6), src)
        return self.reshape(s8p, [B, d, h, w, C * p1 * p2 * p3], src)

    def fold(self, x, d, h, w, p, cout, gs, src):
        xi = self.s2d(x, d, h, w, p, src)
        if gs > 1:
            s6 = self.reshape(xi, [xi[0], d, h, w, cout, gs], VL + ":1103")
            o = [xi[0], d, h, w, cout]
            self.r("ttnn.mean", VL + ":1104", [T(s6, BF16, RM)], {"dim": lit(5)}, [T(o)])
            return o
        return xi

    def ag_simple(self, x, dim, axis, n, src, layout=RM):
        o = list(x)
        o[dim] *= n
        self.r(
            "ttnn.experimental.all_gather_async",
            src + " -> " + MG + ":926",
            [T(x, BF16, layout)],
            {
                "dim": lit(dim),
                "num_links": lit(self.links),
                "topology": lit("Linear"),
                "cluster_axis": lit(axis),
                "persistent_output_buffer": None,
            },
            [T(o, BF16, layout)],
            multi_device=True,
            ccl={"cluster_axis": axis, "topology": "Linear", "num_links": self.links, "dim": dim, "ring_size": n},
            notes="5D BTHWC gather, no hyperparams",
        )
        return o

    def downsample(self, x, cin, cout, p, lh, lw):
        p1, p2, p3 = p
        prod = p1 * p2 * p3
        gs = cin * prod // cout
        conv_out = cout // prod
        if p1 == 2:
            ff = self.getitem(x, [x[0], 1] + x[2:], VL + ":1117", "[:, :1]")
            o = [x[0], x[1] + 1] + x[2:]
            self.r("ttnn.concat", VL + ":1118", [TL(T(ff, BF16, RM), T(x, BF16, RM)), lit(1)], {}, [T(o, BF16, RM)])
            x = o
        B, Tt, H, W, C = x
        gath = (self.hf > 1 and p2 > 1 and H % p2) or (self.wf > 1 and p3 > 1 and W % p3)
        if gath:
            xc = self.conv(x, cin, conv_out, lh=lh, lw=lw, name="s2d conv (gathered path)")
            full_r = self.ag_simple(x, 2, self.ha, self.hf, VL + ":1165")
            full_r = self.ag_simple(full_r, 3, self.wa, self.wf, VL + ":1167")
            full_c = self.ag_simple(xc, 2, self.ha, self.hf, VL + ":1165")
            full_c = self.ag_simple(full_c, 3, self.wa, self.wf, VL + ":1167")
            fh, fw = (lh or full_r[2]), (lw or full_r[3])
            rr = self.getitem(full_r, [B, Tt, fh, fw, C], VL + ":1208", "[:, :, :lh, :lw]")
            cc = self.getitem(full_c, [B, Tt, fh, fw, conv_out], VL + ":1209", "[:, :, :lh, :lw]")
            d, h, w = Tt // p1, fh // p2, fw // p3
            xi = self.fold(rr, d, h, w, p, cout, gs, VL + ":1101")
            xs = self.s2d(cc, d, h, w, p, VL + ":1094")
            self.r("ttnn.add", VL + ":1215", [T(xs), T(xi)], {}, [T(xs)])
            ph, pw = (-h) % self.hf, (-w) % self.wf
            if ph or pw:
                s4 = self.reshape(xs, [B * d, h, w, cout], VL + ":1183")
                po = [B * d, h + ph, w + pw, cout]
                self.r(
                    "ttnn.pad",
                    VL + ":1184",
                    [T(s4, BF16, RM), lit([[0, 0], [0, ph], [0, pw], [0, 0]])],
                    {"value": lit(0.0)},
                    [T(po, BF16, RM)],
                )
                xs = self.reshape(po, [B, d, h + ph, w + pw, cout], VL + ":1185")
            o1 = [B, d, (h + ph) // self.hf, w + pw, cout]
            self.r(
                "ttnn.mesh_partition",
                VL + ":1187",
                [T(xs, BF16, RM)],
                {"dim": lit(2), "cluster_axis": lit(self.ha)},
                [T(o1, BF16, RM)],
                multi_device=True,
            )
            o2 = [B, d, o1[2], (w + pw) // self.wf, cout]
            self.r(
                "ttnn.mesh_partition",
                VL + ":1189",
                [T(o1, BF16, RM)],
                {"dim": lit(3), "cluster_axis": lit(self.wa)},
                [T(o2, BF16, RM)],
                multi_device=True,
            )
            return o2, h, w, True
        d, h, w = Tt // p1, H // p2, W // p3
        xi = self.fold(x, d, h, w, p, cout, gs, VL + ":1101")
        xc = self.conv(x, cin, conv_out, lh=lh, lw=lw, name="s2d conv")
        xs = self.s2d(xc, d, h, w, p, VL + ":1094")
        self.r("ttnn.add", VL + ":1142", [T(xs), T(xi)], {}, [T(xs)])
        return xs, (lh // p2 if lh else 0), (lw // p3 if lw else 0), False

    def encoder(self, F, Hpx, Wpx):
        FH, FW = Hpx // 4, Wpx // 4
        Hp, Wp = -(-FH // self.hf) * self.hf, -(-FW // self.wf) * self.wf
        lh, lw = FH, FW
        x = [1, F, Hp // self.hf, Wp // self.wf, 64]
        x = self.conv(x, 48, 128, lh=lh, lw=lw, name="enc conv_in")
        ch = 128
        gathered = False
        for name, m in ENC_BLOCKS:
            if name == "res_x":
                for _ in range(m):
                    x = self.resnet(x, ch, True, lh, lw)
            else:
                x, lh, lw, g = self.downsample(x, ch, ch * m, STRIDE[name], lh, lw)
                gathered |= g
                ch = ch * m
        x = self.rms(x, eps=1e-6, src=VL + ":1500")
        y = self.conv(x, 1024, 128, lh=lh, lw=lw, name="enc conv_out")
        self.r("ttnn.subtract", VL + ":1506", [T(y, BF16, RM), T([1, 128], F32)], {}, [T(y)])
        self.r("ttnn.reciprocal", VL + ":1506", [T([1, 128], F32)], {}, [T([1, 128], F32)])
        self.r("ttnn.multiply", VL + ":1506", [T(y), T([1, 128], F32)], {}, [T(y)])
        return gathered


def run():
    c = Ctx(
        ["ltx-2.3"],
        [4, 8],
        ["bh_sc1", "bh_sc1_high_power"],
        "bh",
        [f"{TPATH}::test_ltx_video_decoder_2k[4x8h0w1nl2_line-std... 9f_1088x2048]"],
        phase="unit_vae",
        links=2,
        topology="Linear",
    )
    s = L(c, 4, 8, 0, 1, 2)
    s.decoder(9, 1088, 2048, causal=False)
    for tid, (F, H, W) in (
        ("1f_128x256_clean", (1, 128, 256)),
        ("1f_192x384_boundary", (1, 192, 384)),
        ("1f_544x960_stage0", (1, 544, 960)),
        ("1f_1088x1920_stage1", (1, 1088, 1920)),
    ):
        ce = c.with_(
            reached_from=[f"{TPATH}::test_ltx_video_encoder_prod[{tid}-4x8h0w1nl2_line]"], phase="unit_vae_encode"
        )
        se = L(ce, 4, 8, 0, 1, 2)
        se.encoder(F, H, W)
    note(
        "LTX VAE (test_vae_ltx -k '4x8h0w1nl2_line and not 145f'): selects test_ltx_video_decoder_2k "
        "(9f 1088x2048, causal=False, latent 2x34x64 -> per-device 9x8 after H pad to 36) and the 4 "
        "test_ltx_video_encoder_prod resolutions; all 4x8 h_axis0(4) w_axis1(8), CCLManager Linear num_links=2. "
        "Every k=3 conv3d takes the copy-free persist-pad halo path (neighbor_pad_halo + halo_scatter, then pad-0 "
        "conv3d); resnet conv1 writes a padded output that conv2 consumes border-only. Compact halo buffer shape "
        "computed from get_np_halo_buffer; neighbor_pad_halo num_links = min(prod(dims above), 2). conv3d blocking "
        "resolved through utils/conv3d.py tables (exact/_SPLIT/_DEFAULT/hardcoded). fast_device_to_host (no "
        "pre_transfer_fn) not recorded. Diffusers torch references run on host."
    )
