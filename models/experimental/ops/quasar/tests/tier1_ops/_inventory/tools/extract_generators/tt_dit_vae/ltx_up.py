# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LTX latent upsampler (models/tt_dit/models/upsampler/latent_upsampler_ltx.py) per-device trace."""
import math
from common import *
from ltx import L

UP = "models/tt_dit/models/upsampler/latent_upsampler_ltx.py"
NM = "models/tt_dit/layers/normalization.py"
TPATH = "models/tt_dit/tests/models/ltx/test_latent_upsampler.py"


def nvc_of(gx, groups, ch):
    n = min(gx, groups)
    while n > 0 and ((ch // n) % 32 != 0 or groups % n != 0):
        n -= 1
    return n


def expected_grid(maxx, maxy, ch, groups, nhw, nb=1):
    """C++ find_expected_dram_grid (groupnorm_grid_utils.cpp)."""
    Ht = nb * -(-(-(-nhw // nb)) // 32)
    fb = None
    for gx in range(maxx, 0, -1):
        nvc = nvc_of(gx, groups, ch)
        if nvc == 0:
            continue
        rpy = gx // nvc
        if rpy == 0:
            continue
        for gy in range(min(Ht // rpy, maxy), 0, -1):
            nv = rpy * gy
            if Ht % nv:
                continue
            if nv >= nb and nv % nb:
                continue
            if gx % nvc == 0:
                return [gx, gy]
            if fb is None:
                fb = [gx, gy]
    return fb


class U(L):
    def gn3d(self, x, C):
        B, Tt, H, W, _ = x
        thw = Tt * H * W
        grid = expected_grid(self.c.grid[0], self.c.grid[1], C, 32, B * thw, B)
        nvc = nvc_of(grid[0], 32, C)
        wsh = [1, 1, math.ceil(C // nvc / 32) * nvc, 32]
        f = self.reshape(x, [B, 1, thw, C], NM + ":1066")
        self.r(
            "ttnn.tilize_with_zero_padding",
            NM + ":1066",
            [T(f, BF16, RM)],
            {"use_multicore": lit(True)},
            [T(f, BF16, TILE)],
        )
        self.r(
            "ttnn.group_norm",
            NM + ":1067",
            [T(f)],
            {
                "num_groups": lit(32),
                "num_out_blocks": lit(-1),
                "weight": T(wsh, BF16, RM),
                "bias": T(wsh, BF16, RM),
                "epsilon": lit(1e-5),
                "memory_config": M(DRAM),
                "output_layout": lay(TILE),
                "core_grid": lit(grid),
                "inplace": lit(False),
                "use_welford": lit(True),
            },
            [T(f)],
            notes=f"GroupNorm3D: grid from determine_expected_group_norm_dram_grid_size (nvc={nvc}); no input_mask",
        )
        self.r("ttnn.to_layout", NM + ":1085", [T(f), lay(RM)], {}, [T(f, BF16, RM)])
        return self.reshape(f, x, NM + ":1086")

    def gn_sharded(self, x, C, lh, lw):
        g = self.ag_simple(x, 2, self.ha, self.hf, UP + ":19 (_all_gather_hw)")
        g = self.ag_simple(g, 3, self.wa, self.wf, UP + ":21 (_all_gather_hw)")
        B, Tt, ph, pw, _ = g
        crop = lh < ph or lw < pw
        if crop:
            g = self.getitem(g, [B, Tt, lh, lw, C], UP + ":48", "[:, :, :lh, :lw]")
        g = self.gn3d(g, C)
        if crop:
            s4 = self.reshape(g, [B * Tt, lh, lw, C], UP + ":53")
            if lw < pw:
                o = [B * Tt, lh, pw, C]
                self.r(
                    "ttnn.pad",
                    UP + ":55",
                    [T(s4, BF16, RM), lit([[0, 0], [0, 0], [0, pw - lw], [0, 0]])],
                    {"value": lit(0.0)},
                    [T(o, BF16, RM)],
                )
                s4 = o
            if lh < ph:
                o = [B * Tt, ph, s4[2], C]
                self.r(
                    "ttnn.pad",
                    UP + ":57",
                    [T(s4, BF16, RM), lit([[0, 0], [0, ph - lh], [0, 0], [0, 0]])],
                    {"value": lit(0.0)},
                    [T(o, BF16, RM)],
                )
                s4 = o
            g = self.reshape(s4, [B, Tt, ph, pw, C], UP + ":58")
        o1 = [B, Tt, ph // self.hf, pw, C]
        self.r(
            "ttnn.mesh_partition",
            UP + ":27",
            [T(g, BF16, RM)],
            {"dim": lit(2), "cluster_axis": lit(self.ha)},
            [T(o1, BF16, RM)],
            multi_device=True,
        )
        o2 = [B, Tt, o1[2], pw // self.wf, C]
        self.r(
            "ttnn.mesh_partition",
            UP + ":29",
            [T(o1, BF16, RM)],
            {"dim": lit(3), "cluster_axis": lit(self.wa)},
            [T(o2, BF16, RM)],
            multi_device=True,
        )
        if crop:
            self.r("ttnn.to_layout", UP + ":60", [T(o2, BF16, RM), lay(TILE)], {}, [T(o2)])
        return o2, (TILE if crop else RM)

    def resblock(self, x, C, lh, lw):
        y = self.conv(x, C, C, lh=lh, lw=lw, tzeros=True, dims_T=x[1] + 2, name="upsampler resblock conv1")
        y, l = self.gn_sharded(y, C, lh, lw)
        self.r("ttnn.silu", UP + ":124", [T(y, BF16, l)], {}, [T(y, BF16, l)])
        if l != RM:
            self.r("ttnn.to_layout", UP + ":124", [T(y, BF16, l), lay(RM)], {}, [T(y, BF16, RM)])
        y = self.conv(y, C, C, lh=lh, lw=lw, tzeros=True, dims_T=x[1] + 2, name="upsampler resblock conv2")
        y, l = self.gn_sharded(y, C, lh, lw)
        if l != RM:
            self.r("ttnn.to_layout", UP + ":128", [T(x, BF16, RM), lay(l)], {}, [T(x, BF16, l)])
        self.r("ttnn.add", UP + ":129", [T(y, BF16, l), T(x, BF16, l)], {}, [T(y, BF16, l)])
        self.r("ttnn.silu", UP + ":129", [T(y, BF16, l)], {}, [T(y, BF16, l)])
        if l != RM:
            self.r("ttnn.to_layout", UP + ":372", [T(y, BF16, l), lay(RM)], {}, [T(y, BF16, RM)])
        return y

    def upsampler(self, Tt, H, W, C=1024, cin=128):
        Hd, Wd = -(-H // self.hf), -(-W // self.wf)
        lh, lw = H, W
        x = [1, Tt, Hd, Wd, cin]
        x = self.conv(x, cin, C, lh=lh, lw=lw, tzeros=True, dims_T=Tt + 2, name="initial_conv")
        x, l = self.gn_sharded(x, C, lh, lw)
        self.r("ttnn.silu", UP + ":369", [T(x, BF16, l)], {}, [T(x, BF16, l)])
        if l != RM:
            self.r("ttnn.to_layout", UP + ":369", [T(x, BF16, l), lay(RM)], {}, [T(x, BF16, RM)])
        for _ in range(4):
            x = self.resblock(x, C, lh, lw)
        y = self.conv(x, C, 4 * C, kt=1, lh=lh, lw=lw, tzeros=True, dims_T=Tt, name="upsampler (1,3,3) conv")
        B, T_, H_, W_, _ = y
        s8 = self.reshape(y, [B, T_, H_, W_, 1, 2, 2, C], UP + ":72")
        s8p = self.permute(s8, (0, 1, 4, 2, 5, 3, 6, 7), UP + ":73")
        x = self.reshape(s8p, [B, T_, H_ * 2, W_ * 2, C], UP + ":74")
        lh, lw = lh * 2, lw * 2
        for _ in range(4):
            x = self.resblock(x, C, lh, lw)
        self.conv(x, C, cin, lh=lh, lw=lw, tzeros=True, dims_T=Tt + 2, name="final_conv")


def run():
    for hw in ((17, 30), (18, 32)):
        tid = "nondiv_17x30" if hw == (17, 30) else "div_18x32"
        c = Ctx(
            ["ltx-2.3"],
            [4, 8],
            ["bh_sc1", "bh_sc1_high_power"],
            "bh",
            [f"{TPATH}::test_ltx_upsampler_resblock[4x8h0w1nl2_line-{tid}]"],
            phase="unit_upsampler",
            links=2,
            topology="Linear",
        )
        u = U(c, 4, 8, 0, 1, 2)
        Hd, Wd = -(-hw[0] // 4), -(-hw[1] // 8)
        u.resblock([1, 19, Hd, Wd, 1024], 1024, hw[0], hw[1])
        c2 = c.with_(
            reached_from=[
                f"{TPATH}::test_ltx_latent_upsampler[4x8h0w1nl2_line-{tid}]",
                f"{TPATH}::test_ltx_latent_upsampler_real_checkpoint[4x8h0w1nl2_line-{tid}] (if ckpt present)",
            ]
        )
        u2 = U(c2, 4, 8, 0, 1, 2)
        u2.upsampler(19, hw[0], hw[1])
    note(
        "LTX latent upsampler (test_latent_upsampler -k 4x8h0w1nl2_line): T=19, in 128 / mid 1024, 4 res blocks per "
        "stage, spatial x2 via (1,3,3) conv + depth-to-space; GroupNorm3D runs on the all-gathered full (cropped) "
        "spatial extent then mesh_partitions back; conv3d temporal_padding_mode='zeros' (padding (1,0,0), no frame "
        "concat). real_checkpoint variant assumed to use the same config (in 128 / mid 1024 / 4 blocks)."
    )
