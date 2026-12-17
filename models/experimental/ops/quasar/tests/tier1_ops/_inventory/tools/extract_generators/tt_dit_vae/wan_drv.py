# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Drivers: Wan VAE unit tests + Wan pipeline VAE decode / I2V encode."""
from common import *
from wansim import WanSim, Tn, aligned

P = "models/tt_dit/tests/models/wan2_2/"
TV = P + "test_vae_wan2_1.py"
WAN_MODELS = ["wan-2.2-t2v"]


def ceil_to(x, m):
    return -(-x // m) * m


def unit_meshes():
    """(mesh, skus, arch, h_axis, w_axis, nl, id) actually selected for MESH_CONFIGS_WITH_LINKS on the tier-1 SKUs
    (require_exact_physical_num_devices; skip_if_unsupported_num_links: WH galaxy 4 links, BH galaxy 2 links)."""
    return [
        ([4, 8], ["wh_galaxy"], "wh", 0, 1, 4, "4x8h0w1nl4"),
        ([4, 8], ["wh_galaxy", "bh_sc1"], None, 0, 1, 2, "4x8h0w1nl2"),
        ([1, 4], ["bh_quietbox_2"], "bh", 1, 0, 1, "1x4h1w0nl1"),
    ]


def expand(mesh_entry):
    mesh, skus, arch, ha, wa, nl, tid = mesh_entry
    if arch is None:  # same mesh id on two archs
        return [(mesh, ["wh_galaxy"], "wh", ha, wa, nl, tid), (mesh, ["bh_sc1"], "bh", ha, wa, nl, tid)]
    return [mesh_entry]


def sim_for(mesh, skus, arch, ha, wa, nl, rf, phase="unit_vae", models=None, w_only=False):
    c = Ctx(models or WAN_MODELS, mesh, skus, arch, rf, phase=phase, links=nl, topology="Linear")
    return WanSim(c, (mesh[ha], ha), (mesh[wa], wa), nl, BF16, w_only=w_only)


def tt_input(s, B, C, Tt, H, W, hm=1, wm=1, pad_c=False, pad_w=False, tile=False, src=TV + " torch_to_tt_input"):
    """torch_to_tt_input: pad H to hf*hm (and W if pad_w), shard H/W, optional to_layout TILE."""
    Hp = ceil_to(H, s.hf * hm)
    Wp = ceil_to(W, s.wf * wm) if pad_w else W
    Cc = aligned(C) if pad_c else C
    x = Tn([B, Tt, Hp // s.hf, Wp // s.wf, Cc], RM, BF16)
    if tile:
        x = s.to_layout(x, TILE, src)
    return x, H, (W if pad_w else 0)


def do_unit_tests():
    # ---- test_wan_rmsnorm: single `device` (1x1) on every SKU that runs the file
    for B, C, T_, H, W, img in [
        (1, 384, 1, 90, 160, False),
        (1, 192, 2, 180, 320, False),
        (1, 384, 2, 180, 320, False),
        (1, 192, 4, 360, 640, False),
        (1, 96, 4, 720, 1280, False),
        (1, 384, 1, 90, 160, True),
    ]:
        for arch, skus in (("wh", ["wh_galaxy"]), ("bh", ["bh_quietbox_2", "bh_sc1"])):
            c = Ctx(
                WAN_MODELS, [1, 1], skus, arch, [TV + "::test_wan_rmsnorm[*-input_0..5-none|silu]"], phase="unit_vae"
            )
            shape = [B * T_, H, W, C] if img else [B, T_, H, W, C]
            for act in (None, "SILU"):
                rec(
                    c,
                    "ttnn.experimental.dit_rms_norm_unary_fused",
                    "models/tt_dit/layers/normalization.py:67",
                    [T(shape)],
                    {"weight": T([1, C]), "epsilon": lit(1e-6), "activation": lit(act) if act else None},
                    [T(shape)],
                    confidence="resolved",
                    notes="RMSNorm(bias=False) on a single device; no compute_kernel_config",
                )

    for me in unit_meshes():
        for mesh, skus, arch, ha, wa, nl, tid in expand(me):

            def S(test, ids, w_only=False):
                return sim_for(mesh, skus, arch, ha, wa, nl, [f"{TV}::{test}[{tid}-{ids}]"])

            # ---- test_wan_attention (480p ids only)
            for Tt in (1, 3, 8):
                s = S("test_wan_attention", f"Tdim{Tt}-480p-bf16")
                x, lh, _ = tt_input(s, 1, 384, Tt, 60, 104, tile=True)
                s.attn_fwd(x, lh)
            # ---- test_wan_conv3d
            convs = [
                (16, 384, 1, 90, 160, 3, 1, 1),
                (384, 384, 1, 90, 160, 3, 1, 1),
                (192, 384, 2, 180, 320, 3, 1, 1),
                (384, 384, 2, 180, 320, 3, 1, 1),
                (192, 192, 4, 360, 640, 3, 1, 1),
                (96, 96, 4, 720, 1280, 3, 1, 1),
                (96, 3, 4, 720, 1280, 3, 1, 1),
                (384, 768, 1, 90, 160, (3, 1, 1), 1, (1, 0, 0)),
                (384, 768, 2, 180, 320, (3, 1, 1), 1, (1, 0, 0)),
            ]
            for i, (ci, co, Tt, H, W, k, st, p) in enumerate(convs):
                for cl in (None, 1, 2):
                    s = S("test_wan_conv3d", f"conv_{i}-cache_{cl or 'none'}-bf16")
                    x, lh, _ = tt_input(s, 1, ci, Tt, H, W, pad_c=True)
                    cache = tt_input(s, 1, ci, cl, H, W, pad_c=True)[0] if cl else None
                    cv = s.conv(ci, co, k, st, p, (0, 0, 0), "test conv")
                    s.conv_fwd(cv, x, lh, cache)
            # ---- test_wan_residual_block
            for ci, co, Tt, H, W in [
                (384, 384, 1, 90, 160),
                (192, 384, 2, 180, 320),
                (384, 384, 2, 180, 320),
                (192, 192, 4, 360, 640),
                (96, 96, 4, 720, 1280),
            ]:
                for cl in (None, 1, 2):
                    s = S("test_wan_residual_block", f"conv_*-cache_{cl or 'none'}-bf16")
                    x, lh, _ = tt_input(s, 1, ci, Tt, H, W, tile=True)
                    fc = [tt_input(s, 1, ci, cl, H, W)[0], tt_input(s, 1, co, cl, H, W)[0]] if cl else [None, None]
                    s.resblock_fwd(s.resblock(ci, co), x, lh, fc, [0])
            # ---- test_wan_mid_block
            for cl in (None, 1, 2):
                s = S("test_wan_mid_block", f"mid_block-cache_{cl or 'none'}-bf16")
                x, lh, _ = tt_input(s, 1, 384, 4, 60, 104, tile=True)
                fc = [tt_input(s, 1, 384, cl, 60, 104)[0] for _ in range(4)] if cl else [None] * 4
                s.mid_fwd(s.mid(384), x, lh, fc, [0])
            # ---- test_wan_resample (720p downsample ids excluded by -k)
            for dim, Tt, H, W, mode, tag in [
                (384, 1, 90, 160, "upsample3d", "upsample_0"),
                (384, 2, 180, 320, "upsample3d", "upsample_1"),
                (192, 4, 360, 640, "upsample2d", "upsample_2"),
                (96, 1, 480, 832, "downsample2d", "downsample_1_480p"),
                (192, 2, 240, 416, "downsample3d", "downsample_2_480p"),
                (384, 4, 120, 208, "downsample3d", "downsample_3_480p"),
            ]:
                for cl in (0, 1, 2):
                    s = S("test_wan_resample", f"{tag}-cache_{cl}")
                    hm = 2 if "down" in mode else 1
                    cd = 2 if "down" in mode else 1
                    x, lh, _ = tt_input(s, 1, dim, Tt, H, W, hm=hm)
                    r = s.resample(dim, mode)
                    nconv = 2 if r["is3d"] else 1
                    fc = [tt_input(s, 1, dim, cl, H // cd, W // cd)[0] if cl else None for _ in range(nconv)]
                    s.resample_fwd(r, x, lh, fc, [0])
            # ---- test_wan_upblock (4 iterations, caches start empty)
            for ci, co, Tt, H, W, mode in [
                (384, 384, 1, 90, 160, "upsample3d"),
                (192, 384, 2, 180, 320, "upsample3d"),
                (192, 192, 4, 360, 640, "upsample2d"),
                (96, 96, 4, 720, 1280, None),
                (96, 96, 4, 480, 832, None),
            ]:
                s = S("test_wan_upblock", "upblock_*-bf16")
                ub = s.upblock(ci, co, 2, mode)
                fc = [None] * 8
                for it in range(4):
                    x, lh, _ = tt_input(s, 1, ci, Tt, H, W, tile=True)
                    s.upblock_fwd(ub, x, lh, fc, [0])
            # ---- test_wan_decoder (480p; T 1/10; chunk 1/4/None)
            for Tt in (1, 10):
                for ch in (1, 4, None):
                    s = S("test_wan_decoder", f"480p-_{Tt}f-chunk_{ch or 'no_cache_fullT'}-bf16".replace("_10f", "10f"))
                    d = s.decoder3d(tup=(True, True, False))
                    x, lh, lw = tt_input(s, 1, 16, Tt, 60, 104, pad_c=True, pad_w=True)
                    s.decoder_fwd(d, x, lh, ch, lw or 104)
            # ---- test_wan_encoder (480p; T 1/10; forward encoder_t_chunk_size default 4)
            for Tt in (1, 10):
                s = S("test_wan_encoder", f"480p-_{Tt}f")
                e = s.encoder3d(tdown=(False, True, True))
                x, lh, lw = tt_input(s, 1, 3, Tt, 480, 832, hm=8, wm=8, pad_c=True, pad_w=True)
                s.encoder_fwd(e, x, lh, 4, lw)
            # ---- decoder3d / encoder3d only on their own mesh lists (4x8 nl4 WH, 1x4 h1w0 QB)
            if tid in ("4x8h0w1nl4", "1x4h1w0nl1"):
                s = S("test_wan_decoder3d", "480p-bf16")
                d = s.decoder3d(tup=(True, True, False))
                fc = [None] * d["nconv"]
                for it in range(3):
                    x, lh, _ = tt_input(s, 1, 16, 1, 60, 104, pad_c=True)
                    s.decoder3d_fwd(d, x, lh, fc, [0])
                s = S("test_wan_encoder3d", "480p")
                e = s.encoder3d(z=16, tdown=(True, True, False))
                fc = [None] * e["nconv"]
                for it in range(3):
                    x, lh, _ = tt_input(s, 1, 3, 1 if it == 0 else 4, 480, 832, hm=8, pad_c=True)
                    s.encoder3d_fwd(e, x, lh, fc, [0])
            # ---- 4x8 nl2 only: production blocking + chunked consistency (BH)
            if tid == "4x8h0w1nl2":
                s = S("test_wan_decoder_production_blocking", "480p_t7_cached-line")
                d = s.decoder3d(tup=(True, True, False), height=480, width=832, tchunk=7, cached=True)
                x, lh, lw = tt_input(s, 1, 16, 7, 60, 104, pad_c=True, pad_w=True)
                s.decoder_fwd(d, x, lh, 7, lw)
                if arch == "bh":
                    for Tt in (5, 10):
                        s = S("test_wan_decoder_chunked_consistency", f"480p-{Tt}f-bf16")
                        d = s.decoder3d(tup=(True, True, False))
                        x, lh, lw = tt_input(s, 1, 16, Tt, 60, 104, pad_c=True, pad_w=True)
                        for ch in [1] + [c_ for c_ in (2, 4, 8, 16, Tt) if c_ <= Tt]:
                            s.decoder_fwd(d, x, lh, ch, lw)
                    s = S("test_wan_encoder_production_blocking", "720p_t33_fullT")
                    e = s.encoder3d(tdown=(False, True, True), height=720, width=1280, tchunk=33)
                    x, lh, lw = tt_input(s, 1, 3, 33, 720, 1280, hm=8, wm=8, pad_c=True, pad_w=True)
                    s.encoder_fwd(e, x, lh, None, lw)
    note(
        "Wan VAE unit tests (test_vae_wan2_1.py): every component test runs on the meshes of MESH_CONFIGS_WITH_LINKS that "
        "match the SKU exactly (require_exact_physical_num_devices): wh_galaxy -> 4x8h0w1 nl4+nl2; bh_sc1 -> 4x8h0w1nl2 "
        "(nl4 assumed skipped: BH galaxy exposes 2 links/axis); bh_quietbox_2 -> 1x4h1w0nl1 (H split 4 ways on axis 1). "
        "-k 'not f32 and not 720p and not f81' drops f32 and the 720p-id params (attention Tdim*-720p, decoder/encoder 720p, "
        "downsample_*_720p, production 720p_t21); bh_sc1 additionally runs encoder_production_blocking[720p_t33_fullT]. "
        "decoder_chunked_consistency is pytest.skip on WH and its meshes (2x4/4x8nl2) only exist on bh_sc1. "
        "test_autoencoder_kl_wan is torch-on-meta only. Component tests (conv3d/resblock/upblock/decoder3d...) construct "
        "modules without height/width so conv3d blockings resolve via _SPLIT/_DEFAULT fallbacks (keys printed in notes)."
    )


def do_pipelines():
    PW = P + "test_performance_wan.py::test_pipeline_performance"
    PP = P + "test_pipeline_wan.py::test_pipeline_inference"
    # mesh, skus, arch, tp_axis(H), sp_axis(W), num_links, vae_t_chunk, res list, model_type, ids, w_only
    runs = [
        (
            [2, 2],
            ["bh_quietbox_2"],
            "bh",
            1,
            0,
            2,
            1,
            "480p",
            "t2v",
            [f"{PW}[2x2_sp0tp1-resolution_480p-t2v]", f"{PP}[2x2sp0tp1nl2_linear_is_fsdp1-resolution_480p-t2v]"],
            False,
        ),
        (
            [4, 8],
            ["wh_galaxy_perf"],
            "wh",
            0,
            1,
            4,
            1,
            "720p",
            "t2v",
            [f"{PW}[ring_bh_4x8_sp1tp0-resolution_720p-t2v]", f"{PP}[4x8sp1tp0nl2_ring_is_fsdp0-resolution_720p-t2v]"],
            False,
        ),
        (
            [4, 8],
            ["wh_galaxy"],
            "wh",
            0,
            1,
            4,
            1,
            "480p",
            "i2v",
            [f"{PP}[4x8sp1tp0nl2_ring_is_fsdp0-resolution_480p-i2v]"],
            False,
        ),
        (
            [4, 8],
            ["wh_galaxy"],
            "wh",
            0,
            1,
            4,
            1,
            "720p",
            "i2v",
            [f"{PP}[4x8sp1tp0nl2_ring_is_fsdp0-resolution_720p-i2v]"],
            False,
        ),
        (
            [4, 8],
            ["bh_sc1_high_power"],
            "bh",
            0,
            1,
            2,
            None,
            "480p",
            "t2v",
            [f"{PW}[ring_bh_4x8_sp1tp0-resolution_480p-t2v]"],
            False,
        ),
        (
            [4, 8],
            ["bh_sc1_high_power"],
            "bh",
            0,
            1,
            2,
            None,
            "720p",
            "t2v",
            [f"{PW}[ring_bh_4x8_sp1tp0-resolution_720p-t2v]", f"{PP}[4x8sp1tp0nl2_ring_is_fsdp0-resolution_720p-t2v]"],
            False,
        ),
        (
            [4, 8],
            ["bh_sc1_high_power", "bh_sc1"],
            "bh",
            0,
            1,
            2,
            None,
            "720p",
            "i2v",
            [f"{PP}[4x8sp1tp0nl2_linear_is_fsdp0-resolution_720p-i2v]"],
            False,
        ),
        (
            [4, 8],
            ["bh_sc1"],
            "bh",
            0,
            1,
            2,
            None,
            "480p",
            "i2v",
            [f"{PP}[4x8sp1tp0nl2_linear_is_fsdp0-resolution_480p-i2v]"],
            False,
        ),
        (
            [4, 32],
            ["bh_sc4", "bh_sc4_high_power"],
            "bh",
            0,
            1,
            2,
            None,
            "720p",
            "t2v",
            [f"{PP}[4x32sp1tp0nl2_ring_is_fsdp0-resolution_720p-t2v]", f"{PW}[bh_4x32sp1tp0-resolution_720p-t2v]"],
            True,
        ),
        (
            [4, 32],
            ["bh_sc4", "bh_sc4_high_power"],
            "bh",
            0,
            1,
            2,
            None,
            "720p",
            "i2v",
            [f"{PP}[4x32sp1tp0nl2_ring_is_fsdp0-resolution_720p-i2v]", f"{PW}[bh_4x32sp1tp0-resolution_720p-i2v]"],
            True,
        ),
    ]
    for mesh, skus, arch, ha, wa, nl, tch, res, mt, rf, w_only in runs:
        W, H = {"480p": (832, 480), "720p": (1280, 720)}[res]
        model = f"wan-2.2-{mt}"
        s = sim_for(mesh, skus, arch, ha, wa, nl, rf, phase="vae", models=[model], w_only=w_only)
        T_lat = (81 - 1) // 4 + 1
        d = s.decoder3d(
            tup=(True, True, False), height=H, width=W, tchunk=T_lat if tch is None else tch, cached=tch is not None
        )
        lat_h, lat_w = H // 8, W // 8
        x = Tn([1, T_lat, ceil_to(lat_h, s.hf) // s.hf, ceil_to(lat_w, s.wf) // s.wf, 32], RM, BF16)
        out = s.decoder_fwd(d, x, lat_h, tch, lat_w)
        # fast_device_to_host(pre_transfer_fn=float_to_uint8) (single-host path)
        U = "models/tt_dit/utils/tensor.py"
        o = s.to_layout(out, TILE, U + ":522")
        s.r("ttnn.add", U + ":523", [o.T(), lit(1.0)], {}, [o.T()])
        s.r("ttnn.multiply", U + ":524", [o.T(), lit(127.5)], {}, [o.T()])
        s.r("ttnn.clamp", U + ":525", [o.T()], {"min": lit(0.0), "max": lit(255.0)}, [o.T()])
        o = s.to_layout(o, RM, U + ":526")
        s.r("ttnn.typecast", U + ":527", [o.T(), dt("UINT8")], {}, [T(o.s, "UINT8", RM)])
        if mt == "i2v":
            s.c.phase = "vae_encode"
            chunk = {(2, 2): 4, (4, 8): 16, (4, 32): 40}[tuple(mesh)]
            chunk = min(chunk, 81)
            frames = min((81 - 1 + chunk - 1) // chunk * chunk + 1, 81)
            e = s.encoder3d(tdown=(False, True, True), height=H, width=W, tchunk=chunk)
            I = "models/tt_dit/pipelines/wan/pipeline_wan_i2v.py"
            hp, wp = ceil_to(H, s.hf * 8) // s.hf, ceil_to(W, s.wf * 8) // s.wf
            fr = Tn([1, 1, hp, wp, 3], RM, BF16)
            fp = s.pad(fr, [(0, 0), (0, 0), (0, 0), (0, 0), (0, 29)], I + ":367")
            vid = Tn([frames, hp, wp, 32], RM, BF16)
            s.r(
                "ttnn.zeros", I + ":385", [lit([frames, hp, wp, 32])], {"dtype": dt(BF16), "layout": lay(RM)}, [vid.T()]
            )
            sq = Tn([1, hp, wp, 32], RM, BF16)
            s.r("ttnn.squeeze", I + ":392", [fp.T(), lit(0)], {}, [sq.T()])
            s.r(
                "ttnn.experimental.slice_write",
                I + ":391",
                [sq.T(), vid.T(), lit([0, 0, 0, 0]), lit([1, hp, wp, 32]), lit([1, 1, 1, 1])],
                {},
                [vid.T()],
            )
            v5 = Tn([1, frames, hp, wp, 32], RM, BF16)
            s.r("ttnn.unsqueeze", I + ":403", [vid.T(), lit(0)], {}, [v5.T()])
            s.encoder_fwd(e, v5, H, chunk, W)
    note(
        "Wan pipeline VAE: decode via WanVAEDecoderAdapter (latent 21 frames, 81 output frames), VaeHWParallelConfig "
        "height=(mesh[tp_axis],tp_axis) width=(mesh[sp_axis],sp_axis), VAE CCLManager always Linear with preset num_links; "
        "vae_t_chunk_size from preset: BH 2x2 / WH 4x8 -> 1 (cached, frame-by-frame), BH 4x8 / 4x32 -> None (full-T; "
        "4x32 sets sdpa_t_fracture_w_only). conv3d blockings resolve via exact _BLOCKINGS keys (compute_decoder_dims) where "
        "present. I2V adds the WanEncoder image encode (encoder_t_chunk per mesh 4x8:16 4x32:40, 81 frames encoded). "
        "I2V height/width assumed equal to the nominal resolution (official_size() of the demo image may adjust them). "
        "fast_device_to_host modelled on its single-host path (float_to_uint8 pre-transfer); the multi-host branch "
        "(bh_sc4) adds an all_gather on the inter-host axis that is not recorded."
    )
