# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LTX audio Stage A (MelDecoder, models/tt_dit/models/audio_vae/mel_decoder_ltx.py) per-device trace."""
from common import *
from wansim import conv3d_cfg, aligned

MD = "models/tt_dit/models/audio_vae/mel_decoder_ltx.py"
AO = "models/tt_dit/layers/audio_ops.py"
TPATH = "models/tt_dit/tests/models/ltx/test_audio_ltx.py"
CK = ckc("HiFi4", False, True, False)


class A:
    def __init__(self, ctx):
        self.c = ctx

    def r(self, op, src, args, kw=None, outs=(), **k):
        return rec(self.c, op, src, args, kw or {}, outs, **k)

    def conv(self, x, cin, cout, k=3):
        B, H, W, C = x
        cin_al, cout_al = aligned(cin), max(32, cout)
        if k == 3:
            p = [B, H + 2, W, C]
            self.r(
                "ttnn.pad",
                AO + ":950",
                [T(x, BF16, RM), lit([[0, 0], [2, 0], [0, 0], [0, 0]]), lit(0.0)],
                {},
                [T(p, BF16, RM)],
                notes="causal_height pad",
            )
            x = p
        x5 = [x[0], 1, x[1], x[2], x[3]]
        self.r("ttnn.reshape", AO + ":954", [T(x, BF16, RM), lit(x5)], {}, [T(x5, BF16, RM)])
        ccfg, how = conv3d_cfg(self.c, cin_al, cout_al, (1, k, k), BF16, 1, 1, 0, 0, 0)
        o5 = [B, 1, H, W, cout_al]
        self.r(
            "ttnn.experimental.conv3d",
            AO + ":125 (conv3d_maybe_split off)",
            [],
            {
                "input_tensor": T(x5, BF16, RM),
                "weight_tensor": T([k * k * cin_al, cout_al]),
                "bias_tensor": T([1, cout_al]),
                "config": ccfg,
                "output_channels": lit(cout_al),
                "kernel_size": lit([1, k, k]),
                "stride": lit([1, 1, 1]),
                "padding": lit([0, 0, k // 2]),
                "padding_mode": lit("zeros"),
                "dtype": dt(BF16),
                "compute_kernel_config": CK,
            },
            [T(o5, BF16, RM)],
            notes=f"Conv2dViaConv3d (causal_height); blocking via {how}",
        )
        o = [B, H, W, cout_al]
        self.r("ttnn.reshape", AO + ":974", [T(o5, BF16, RM), lit(o)], {}, [T(o, BF16, RM)])
        return o

    def pixnorm(self, x):
        s = MD + ":27"
        m = x[:-1] + [1]
        self.r("ttnn.multiply", s, [T(x, BF16, RM), T(x, BF16, RM)], {}, [T(x, BF16, RM)])
        self.r("ttnn.mean", s, [T(x, BF16, RM)], {"dim": lit(-1), "keepdim": lit(True)}, [T(m)])
        self.r("ttnn.add", s, [T(m), lit(1e-6)], {}, [T(m)])
        self.r("ttnn.sqrt", s, [T(m)], {}, [T(m)])
        self.r("ttnn.reciprocal", s, [T(m)], {}, [T(m)])
        self.r("ttnn.multiply", s, [T(x, BF16, RM), T(m)], {}, [T(x)])
        self.r("ttnn.silu", MD + ":87", [T(x)], {}, [T(x)])
        self.r("ttnn.to_layout", MD + ":88", [T(x), lay(RM)], {}, [T(x, BF16, RM)])
        return x

    def res(self, x, cin, cout):
        h = self.pixnorm(x)
        h = self.conv(h, cin, cout)
        h = self.pixnorm(h)
        h = self.conv(h, cout, cout)
        if cin != cout:
            self.conv(x, cin, cout, k=1)
        self.r("ttnn.add", MD + ":101", [T(h, BF16, RM), T(h, BF16, RM)], {}, [T(h, BF16, RM)])
        return h

    def up(self, x):
        B, H, W, C = x
        y = [B, 2 * H, 2 * W, C]
        self.r("ttnn.upsample", MD + ":124", [T(x, BF16, RM)], {"scale_factor": lit(2)}, [T(y, BF16, RM)])
        y = self.conv(y, C, C)
        o = [B, 2 * H - 1, 2 * W, C]
        self.r("ttnn.Tensor.__getitem__", MD + ":126", [T(y, BF16, RM), lit("[:, 1:]")], {}, [T(o, BF16, RM)])
        return o

    def mel_decoder(self, T_=64, F=64, z=8):
        x = [1, T_, F, aligned(z)]
        x = self.conv(x, z, 512)
        x = self.res(x, 512, 512)
        x = self.res(x, 512, 512)
        cin = 512
        for level, cout in ((2, 512), (1, 256), (0, 128)):
            for j in range(3):
                x = self.res(x, cin if j == 0 else cout, cout)
            cin = cout
            if level != 0:
                x = self.up(x)
        x = self.pixnorm(x)
        self.conv(x, 128, 2)


def run():
    c = Ctx(
        ["ltx-2.3"],
        [4, 8],
        ["bh_sc1", "bh_sc1_high_power"],
        "bh",
        [f"{TPATH}::test_stage_a_audio_decoder[4x8sp1tp0nl2_ring_is_fsdp0]"],
        phase="unit_audio_vae",
        links=2,
        topology="Ring",
    )
    A(c).mel_decoder()
    note(
        "LTX audio Stage A: MelDecoder (ch 128, ch_mult (1,2,4), 2+1 res blocks/stage, z 8, mel 64, latent T 64) "
        "runs REPLICATED on the 4x8 submesh (no parallel config): per-device = full shapes, bf16, every conv is "
        "Conv2dViaConv3d (kernel (1,k,k), causal-height ttnn.pad + 5D reshape + conv3d). Stage B vocoder NOT traced "
        "(see skipped)."
    )
    skip(
        "ttnn.experimental.conv3d (+ vocoder resample/snake ops)",
        "models/tt_dit/models/audio_vae/vocoder_ltx.py:402 via test_audio_ltx.py::test_stage_b_vocoder[4x8sp1tp0nl2_ring_is_fsdp0]",
        "fp32 BigVGAN-style vocoder with AudioTCParallelConfig (T axis1 x8, C axis0 x4) plus an unsharded replay; "
        "ConvTranspose1dViaConv3d / Conv1dViaConv3d / Activation1d (kaiser-sinc resample + SnakeBeta) / t-pad tail "
        "masking produce ~15 op kinds with data-layout-dependent branches; not statically traced in this pass",
    )
