# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flux.1 pipeline VAE decode: models/tt_dit/models/vae/vae_sd35.py (VAEDecoder via VAEDecoderAdapter)."""
from common import *
from flux2 import F2

VS = "models/tt_dit/models/vae/vae_sd35.py"
PF = "models/tt_dit/pipelines/flux1/pipeline_flux1.py"
P = "models/tt_dit/tests/models/flux1/"


class SD35(F2):
    def conv_(self, x, cin, cout, k=3, lay_in=TILE):
        pad = (1, 1, 1, 1) if k == 3 else (0, 0, 0, 0)
        y, _ = self.conv(x, lay_in, cin, cout, k=k, pad=pad, force_out=True, barrier=False)
        return y

    def resnet(self, x, cin, cout):
        self.r("ttnn.clone", VS + ":122", [T(x)], {}, [T(x)])
        h = self.norm(x, cin)
        h = self.conv_(h, cin, cout)
        h = self.norm(h, cout)
        h = self.conv_(h, cout, cout)
        if cin != cout:
            self.conv_(x, cin, cout, k=1)
        self.r("ttnn.add", VS + ":132", [T(h), T(h)], {}, [T(h)])
        return h

    def attention(self, x, C):
        b, h, w, cl = x
        self.norm(x, C, act=False)
        full = [b, h, w, C]
        if cl < C:
            flat = [b, 1, h * w, cl]
            self.r("ttnn.reshape", "models/tt_dit/parallel/config.py:190", [T(x), lit(flat)], {}, [T(flat)])
            o = [b, 1, h * w, C]
            self.r(
                "ttnn.experimental.all_gather_async",
                VS + ":296 -> models/tt_dit/parallel/config.py:208",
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
                },
                [T(o)],
                multi_device=True,
                ccl={
                    "cluster_axis": self.tpa,
                    "topology": "Linear",
                    "num_links": self.links,
                    "dim": 3,
                    "ring_size": self.tp,
                },
                notes="vae_all_gather (use_barrier=False -> synchronize_device)",
            )
            self.r("ttnn.reshape", "models/tt_dit/parallel/config.py:225", [T(o), lit(full)], {}, [T(full)])
        for nm in ("to_q", "to_k", "to_v"):
            linear_(self.c, full, C, C, src=VS + f":309 {nm} -> models/tt_dit/layers/linear.py:871")
        r3 = [b, h * w, 1, C]
        q = [b, 1, h * w, C]
        self.r("ttnn.reshape", VS + ":290", [T(full), lit([b, -1, 1, C])], {}, [T(r3)])
        self.r("ttnn.permute", VS + ":290", [T(r3), lit([0, 2, 1, 3])], {}, [T(q)])
        self.r(
            "ttnn.transformer.scaled_dot_product_attention",
            VS + ":322",
            [T(q), T(q), T(q)],
            {"is_causal": lit(False)},
            [T(q)],
            notes="1 head, head_dim=512; default program/compute config",
        )
        self.r("ttnn.permute", VS + ":323", [T(q), lit([0, 2, 1, 3])], {}, [T(r3)])
        self.r("ttnn.reshape", VS + ":323", [T(r3), lit(full)], {}, [T(full)])
        colpar(self.c, full, C, C, self.tpa, src=VS + ":326", notes="to_out ColParallelLinear")
        o = [b, h, w, C // self.tp]
        self.r("ttnn.add", VS + ":328", [T(o), T(o)], {}, [T(o)])
        return o

    def decoder_sd35(self, z, zc=16):
        x = self.conv_(z, zc, 512)
        x = self.resnet(x, 512, 512)
        x = self.attention(x, 512)
        x = self.resnet(x, 512, 512)
        cc = [512, 512, 512, 256, 128]
        for i in range(4):
            ci, co = cc[i], cc[i + 1]
            for j in range(3):
                x = self.resnet(x, ci if j == 0 else co, co)
            if i != 3:
                self.to_layout(x, RM, VS + ":170", TILE)
                b, h, w, c = x
                y = [b, 2 * h, 2 * w, c]
                self.r("ttnn.upsample", VS + ":171", [T(x, BF16, RM)], {"scale_factor": lit(2)}, [T(y, BF16, RM)])
                x = self.conv_(y, co, co, lay_in=RM)
        x = self.norm(x, 128)
        self.r("ttnn.silu", VS + ":506", [T(x)], {}, [T(x)])
        b, h, w, c = x
        if self.tp > 1:
            flat = [b, 1, h * w, c]
            self.r("ttnn.reshape", "models/tt_dit/parallel/config.py:190", [T(x), lit(flat)], {}, [T(flat)])
            o = [b, 1, h * w, 128]
            self.r(
                "ttnn.experimental.all_gather_async",
                VS + ":507 -> models/tt_dit/parallel/config.py:208",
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
                },
                [T(o)],
                multi_device=True,
                ccl={
                    "cluster_axis": self.tpa,
                    "topology": "Linear",
                    "num_links": self.links,
                    "dim": 3,
                    "ring_size": self.tp,
                },
            )
            self.r(
                "ttnn.reshape",
                "models/tt_dit/parallel/config.py:225",
                [T(o), lit([b, h, w, 128])],
                {},
                [T([b, h, w, 128])],
            )
        y, _ = self.conv([b, h, w, 128], TILE, 128, 3, tparallel=False)
        return y


def run():
    for mesh, skus, tpn, nl, rf in (
        (
            [2, 2],
            ["bh_quietbox_2"],
            2,
            2,
            [
                f"{P}test_performance_flux1.py::test_flux1_pipeline_performance_speed[flux_{v}-2x2sp0tp1]"
                for v in ("schnell", "dev")
            ]
            + [
                f"{P}test_pipeline_flux1.py::test_flux1_pipeline[flux_{v}-2x2sp0tp1-encoder_device-not_traced]"
                for v in ("schnell", "dev")
            ],
        ),
        (
            [2, 4],
            ["bh_sc1"],
            4,
            1,
            [f"{P}test_pipeline_flux1.py::test_flux1_pipeline[flux_dev-2x4sp0tp1-encoder_device-not_traced]"],
        ),
    ):
        models = ["flux.1-schnell", "flux.1-dev"] if mesh == [2, 2] else ["flux-multihost-tests", "flux.1-dev"]
        c = Ctx(models, mesh, skus, "bh", rf, phase="vae", links=nl, topology="Linear")
        s = SD35(c, 1, None, nl)
        # _decode_latents: all_gather_persistent_buffer of packed latents [1, 4096/sp, 64] on sp axis 0
        s.ag([1, 4096 // mesh[0], 64], 1, 0, PF + ":398", persistent=True)
        s.decoder_sd35([1, 128, 128, 16])
    note(
        "Flux.1 VAE: VAEDecoderAdapter host-unpacks latents, from_torch TILE [1,128,128,16] replicated; every Conv2d "
        "is out-channel TP (vae_tp axis 1) with vae_all_gather(use_barrier=False) of channel-sharded input; "
        "GroupNorm default 8x8 max grid; 1024x1024 image. vae_traced defaults False."
    )
