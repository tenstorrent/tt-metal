# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import sys

sys.path.insert(0, "/tmp/claude-1211405880/s/892938608155/scratchpad/gen")
from common import *
from sweep import sweep
from flux1 import flux1_transformer, flux1_pipeline_extras
from classic_dit import classic_attention
from flux2 import flux2_transformer
from wan import wan_transformer, wan_attention, wan_block
from t5 import t5_encoder

TD = "models/tt_dit/"
P = "models/tt_dit/tests/models/"


# ================================================================ FLUX.1
def do_flux1():
    for variant in ("schnell", "dev"):
        model = f"flux.1-{variant}"
        rf = [
            f"{P}flux1/test_performance_flux1.py::test_flux1_pipeline_performance_speed[flux_{variant}-2x2sp0tp1]",
            f"{P}flux1/test_pipeline_flux1.py::test_flux1_pipeline[flux_{variant}-2x2sp0tp1-encoder_device-not_traced]",
            f"{P}flux1/test_transformer_flux1.py::test_transformer[flux_{variant}-2x2sp0tp1]",
            f"{P}flux1/test_transformer_flux1.py::test_transformer_single_block[flux_{variant}-2x2sp0tp1]",
        ]
        if variant == "dev":
            rf.append(f"{P}flux1/test_transformer_block_flux1.py::test_transformer_block_flux1[2x2sp0tp1]")
        c = Ctx([model], [2, 2], ["bh_quietbox_2"], "bh", rf, sp=(2, 0), tp=(2, 1), links=2, topology="Linear")
        flux1_transformer(c, variant)
        flux1_pipeline_extras(c, 2048)
        enc = c.with_(phase="text_encoder", sp=(1, 0), tp=(2, 1), reached_from=rf[:2])
        t5_encoder(enc)
        sweep(
            enc,
            TD + "encoders/clip/model_clip.py",
            notes="CLIP-L text encoder (77 tokens, 768 hidden), encoder_tp=(2,1)",
        )
        vae = c.with_(phase="vae", tp=(2, 1), reached_from=rf[:2])
        flux_vae(vae, 128, 128, (128, 256, 512, 512), 16, "models/tt_dit/models/vae/vae_sd35.py")
    # Flux multihost (bh_sc1 restricted to 8 chips -> 2x4)
    rf = [f"{P}flux1/test_pipeline_flux1.py::test_flux1_pipeline[flux_dev-2x4sp0tp1-encoder_device-not_traced]"]
    c = Ctx(
        ["flux-multihost-tests", "flux.1-dev"],
        [2, 4],
        ["bh_sc1"],
        "bh",
        rf,
        sp=(2, 0),
        tp=(4, 1),
        links=1,
        topology="Linear",
    )
    flux1_transformer(c, "dev")
    flux1_pipeline_extras(c, 2048)
    enc = c.with_(phase="text_encoder", sp=(1, 0))
    t5_encoder(enc)
    sweep(enc, TD + "encoders/clip/model_clip.py", notes="CLIP-L text encoder, encoder_tp=(4,1)")
    flux_vae(c.with_(phase="vae"), 128, 128, (128, 256, 512, 512), 16, "models/tt_dit/models/vae/vae_sd35.py")
    # attention unit test (dev unit tests): 2x2 sp0tp1 and sp1tp0, Linear, links 1
    for sp, tp, tid in (((2, 0), (2, 1), "2x2sp0tp1"), ((2, 1), (2, 0), "2x2sp1tp0")):
        c = Ctx(
            ["flux.1-dev"],
            [2, 2],
            ["bh_quietbox_2"],
            "bh",
            [f"{P}flux1/test_attention_flux1.py::test_attention_flux1[{tid}]"],
            sp=sp,
            tp=tp,
            links=1,
            topology="Linear",
            phase="unit",
        )
        classic_attention(c, 2048, 512, 3072, 24, 128, 4096, 128, 512)


def flux_vae(ctx, h, w, blocks, zc, src):
    """SD3.5-family VAEDecoder (Flux.1 / Ideogram4): Conv2d (out-channel TP) + GroupNorm + mid attention + upsample."""
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    rb = list(reversed(blocks))
    convs = [(h, w, zc, rb[0])]
    res = [(h, w, rb[0], rb[0])] * 2
    H, W, cin = h, w, rb[0]
    for i, co in enumerate(rb):
        for j in range(3):
            res.append((H, W, cin if j == 0 else co, co))
        cin = co
        if i < len(rb) - 1:
            H, W = H * 2, W * 2
            convs.append((H, W, co, co))
    for H, W, ci, co in res:
        convs.append((H, W, ci, co))
        convs.append((H, W, co, co))
    convs.append((H, W, blocks[0], 3))
    for H, W, ci, co in sorted(set(convs)):
        cod = co // tpn if co != 3 else 3
        rec(
            ctx,
            "ttnn.conv2d",
            "models/tt_dit/layers/conv2d.py:597",
            [],
            {
                "input_tensor": T([1, H, W, ci], BF16, RM),
                "weight_tensor": lit("prepared (prepare_conv_weights)"),
                "in_channels": lit(ci),
                "out_channels": lit(cod),
                "kernel_size": lit([3, 3]),
                "stride": lit([1, 1]),
                "padding": lit([1, 1]),
                "batch_size": lit(1),
                "input_height": lit(H),
                "input_width": lit(W),
                "conv_config": cfg("Conv2dConfig", act_block_h_override=32, weights_dtype=BF16),
                "slice_config": lit("Conv2dSliceConfig(DRAMSliceWidth) if slice_params table hit else None"),
                "return_output_dim": lit(True),
                "return_weights_and_bias": lit(True),
            },
            [T([1, H, W, cod], BF16, RM)],
            notes="Conv2d with out_mesh_axis TP (input all-gathered first). 3x3 pad 1; "
            "resnet shortcut 1x1 convs omitted",
            count_hint="per conv",
        )
        if tpn > 1 and co != 3:
            all_gather(
                ctx,
                [1, 1, H * W, co // tpn],
                3,
                tp_axis,
                vae=True,
                layout=TILE,
                src="models/tt_dit/parallel/config.py:206 (vae_all_gather)",
            )
        rec(
            ctx,
            "ttnn.group_norm",
            "models/tt_dit/layers/normalization.py:741",
            [T([1, 1, H * W, ci // tpn])],
            {
                "num_groups": lit(32 // tpn),
                "epsilon": lit(1e-6),
                "core_grid": lit("dram_group_norm_core_grid(...)"),
                "inplace": lit(False),
                "output_layout": lay(TILE),
                "num_out_blocks": lit("bounded_group_norm_out_blocks"),
                "input_mask": T([1, 32 // tpn, 32, 32]),
                "weight": T([1, 1, 1, ci // tpn], BF16, RM),
                "bias": T([1, 1, 1, ci // tpn], BF16, RM),
            },
            [T([1, 1, H * W, ci // tpn])],
            count_hint="per resnet x2",
        )
        rec(ctx, "ttnn.silu", src, [T([1, H, W, ci // tpn])], {}, [T([1, H, W, ci // tpn])])
    sweep(ctx, src, notes="VAE decoder file-local ops (upsample, mid-block attention sdpa, clone, add)")
    sweep(
        ctx,
        "models/tt_dit/layers/conv2d.py",
        only_ops={"ttnn.prepare_conv_weights", "ttnn.prepare_conv_bias", "ttnn.reshape"},
        notes="conv2d weight prep (first call per shape)",
    )


# ================================================================ FLUX.2
def do_flux2():
    rf_qb = [
        f"{P}flux2/test_performance_flux2.py::test_flux2_performance[bh_qb-1024x1024]",
        f"{P}flux2/test_pipeline_flux2.py::test_pipeline[dev-2x2sp0tp1vaetp1nl2_linear_is_fsdp1]",
        f"{P}flux2/test_transformer_flux2.py::test_transformer[bh_2x2_linear-all_blocks]",
        f"{P}flux2/test_transformer_flux2.py::test_transformer[bh_2x2_linear-single_blocks]",
    ]
    c = Ctx(["flux.2-dev"], [2, 2], ["bh_quietbox_2"], "bh", rf_qb, sp=(2, 0), tp=(2, 1), links=2, topology="Linear")
    flux2_transformer(c, fsdp=True)
    flux1_pipeline_extras(c.with_(reached_from=rf_qb[:2]), 2048)
    rf_g = [
        f"{P}flux2/test_performance_flux2.py::test_flux2_performance[bh_glx_ring_sp0tp1_nofsdp-1024x1024]",
        f"{P}flux2/test_transformer_flux2.py::test_transformer[bh_4x8_ring-all_blocks]",
        f"{P}flux2/test_transformer_flux2.py::test_transformer[bh_4x8_ring-single_blocks]",
    ]
    g = Ctx(["flux.2-dev"], [4, 8], ["bh_sc1"], "bh", rf_g, sp=(4, 0), tp=(8, 1), links=2, topology="Ring")
    flux2_transformer(g, fsdp=False, shard_prompt=True)
    flux1_pipeline_extras(g.with_(reached_from=rf_g[:1]), 1024)
    # prompt encoder (Mistral-Small-3.x via encoders/transformer.py), VAE
    for cc, tag, rfe in ((c, "2x2-dev", rf_qb[:2]), (g, "4x8-dev", rf_g[:1])):
        e = cc.with_(phase="text_encoder", reached_from=rfe + [f"{P}flux2/test_prompt_encoder.py::test_encode[{tag}]"])
        sweep(e, TD + "encoders/transformer.py", notes="Mistral3 (24B) text encoder via TransformerEncoder; prompt 512")
        sweep(e, TD + "encoders/mistral3/model_mistral3.py")
        sweep(e, TD + "pipelines/flux2/pipeline_flux2.py", phase="pipeline") if False else None
        shared_encoder_layers(e, L=512, D=5120, heads=32, kv_heads=8, hd=128, ff=32768)
    for cc, ids in (
        (c.with_(mesh=[1, 1], skus=["bh_quietbox_2", "bh_sc1"], tp=(1, 1), sp=(1, 0)), ["1x1"]),
        (c, ["2x2"]),
        (g.with_(topology="Linear"), ["4x8"]),
    ):
        v = cc.with_(
            phase="vae",
            reached_from=[f"{P}flux2/test_vae_flux2.py::test_vae_flux2_decoder[{i}-1024]" for i in ids]
            + ([f"{P}flux2/test_vae_flux2.py::test_vae_flux2_encoder[{i}-1024]" for i in ids if i != "1x1"]),
        )
        sweep(v, TD + "models/vae/vae_flux2.py", notes="Flux2 VAE (32 latent ch, 1024x1024)")
        sweep(
            v,
            TD + "layers/conv2d.py",
            only_ops={"ttnn.conv2d", "ttnn.prepare_conv_weights", "ttnn.prepare_conv_bias", "ttnn.reshape"},
        )
        sweep(
            v,
            TD + "layers/normalization.py",
            lines=(590, 1000),
            notes="GroupNorm / DistributedGroupNorm (dit_fused_distributed_groupnorm when cluster_axis set)",
        )
    sweep(c, TD + "pipelines/flux2/pipeline_flux2.py", phase="pipeline")


def shared_encoder_layers(ctx, L, D, heads, kv_heads, hd, ff, rows_note=""):
    """Approximate shared-layer records for a TransformerEncoder-style LLM encoder (TP on encoder axis)."""
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    ch = "per encoder layer"
    colpar(
        ctx,
        [1, L, D],
        D,
        (heads + 2 * kv_heads) * hd,
        tp_axis,
        bias=False,
        count_hint=ch,
        notes="fused qkv projection (approx; encoders/transformer.py)",
    )
    colpar(ctx, [1, L, D], D, 2 * ff, tp_axis, bias=False, swiglu=True, count_hint=ch, notes="gate/up (approx)")
    rowpar(ctx, [1, L, ff // tpn], ff, D, tp_axis, bias=False, count_hint=ch, notes="down proj (approx)")
    rowpar(ctx, [1, L, heads * hd // tpn], heads * hd, D, tp_axis, bias=False, count_hint=ch, notes="o proj (approx)")
    rms_unary(ctx, [1, L, D], 1e-5, count_hint=ch, src="models/tt_dit/layers/normalization.py:67 (RMSNorm)")


# ================================================================ Ideogram 4
def do_ideogram4():
    rf = [
        f"{P}ideogram4/test_perf_ideogram4.py::test_perf[bh_galaxy_sp8tp4-512px_turbo12]",
        f"{P}ideogram4/test_serving_ideogram4.py::test_serving[bh_galaxy_sp8tp4]",
    ]
    c = Ctx(["ideogram-4"], [4, 8], ["bh_sc1"], "bh", rf, sp=(8, 1), tp=(4, 0), links=2, topology="Ring")
    D, H, hd = 4608, 18, 256
    S = expr("(1024 image + text tokens) padded / sp")
    sweep(c, TD + "models/transformers/transformer_ideogram4.py", notes="Ideogram4 DiT (34 layers, 4608, 18x256)")
    # shared layers with resolved widths; rows symbolic
    Lr = 256  # assumed per-device rows ((1024 img + ~1024 txt)/8)
    ch = "per layer x 34 x 12 steps"
    note(
        "Ideogram4: per-device rows assumed 256 ((1024 image tokens + <=1024 text tokens) / sp8); exact text length data dependent."
    )
    colpar(
        c, [1, Lr, D // 4], D, 3 * D, 0, chunks=3, parallel=True, count_hint=ch, bias=False, notes="qkv (rows assumed)"
    )
    dist_rmsnorm(
        c,
        [1, 1, Lr, D // 4],
        0,
        heads=H // 4 if H % 4 == 0 else 5,
        out_shape=[1, 5, Lr, hd],
        count_hint=ch,
        notes="per-head QK RMSNorm; 18 heads padded? (18/4 not integral -> padding_config)",
    )
    colpar(
        c, [1, Lr, D // 4], D, D, 0, parallel=True, count_hint=ch, bias=False, notes="o (ColParallel output fracture)"
    )
    colpar(
        c,
        [1, Lr, D // 4],
        D,
        2 * 4 * D,
        0,
        swiglu=True,
        parallel=True,
        count_hint=ch,
        bias=False,
        notes="ff1 swiglu (inner assumed 4D)",
    )
    colpar(
        c, [1, Lr, D], 4 * D, D, 0, parallel=True, count_hint=ch, bias=False, notes="ff2 ColParallel (input gathered)"
    )
    colpar(c, [1, 1, D], D, 4 * D, 0, count_hint=ch, notes="adaln_modulation (rows=1)")
    for f in ("pipelines/ideogram4/pipeline_ideogram4.py", "pipelines/ideogram4/sampler.py"):
        sweep(c.with_(phase="pipeline"), TD + f)
    e = c.with_(phase="text_encoder")
    sweep(e, TD + "encoders/qwen3vl/model_qwen3vl.py", notes="Qwen3-VL-8B LM, 13-layer feature tap")
    shared_encoder_layers(e, L=expr("prompt tokens") and 512, D=4096, heads=32, kv_heads=8, hd=128, ff=12288)
    v = c.with_(phase="vae", tp=(4, 0))
    sweep(v, TD + "models/vae/vae_ideogram4.py")
    flux_vae(v, 64, 64, (128, 256, 512, 512), 32, "models/tt_dit/models/vae/vae_sd35.py")


# ================================================================ Wan 2.2
WAN_CFGS = []


def do_wan():
    def W(models, mesh, skus, arch, rf, sp, tp, links, topo, fsdp, res, mt="t2v", phase="denoise"):
        c = Ctx(models, mesh, skus, arch, rf, sp=sp, tp=tp, links=links, topology=topo, phase=phase)
        w, h = {"480p": (832, 480), "720p": (1280, 720)}[res]
        S, N, Np = wan_transformer(c, w, h, mt, fsdp)
        return c, S, N

    pw, ppl, ptr = (
        f"{P}wan2_2/test_performance_wan.py::test_pipeline_performance",
        f"{P}wan2_2/test_pipeline_wan.py::test_pipeline_inference",
        f"{P}wan2_2/test_transformer_wan.py",
    )
    runs = [
        (
            ["wan-2.2-t2v"],
            [2, 2],
            ["bh_quietbox_2"],
            "bh",
            [f"{pw}[2x2_sp0tp1-resolution_480p-t2v]", f"{ppl}[2x2sp0tp1nl2_linear_is_fsdp1-resolution_480p-t2v]"],
            (2, 0),
            (2, 1),
            2,
            "Linear",
            True,
            "480p",
            "t2v",
        ),
        (
            ["wan-2.2-t2v"],
            [4, 8],
            ["wh_galaxy_perf"],
            "wh",
            [f"{pw}[ring_bh_4x8_sp1tp0-resolution_720p-t2v]", f"{ppl}[4x8sp1tp0nl2_ring_is_fsdp0-resolution_720p-t2v]"],
            (8, 1),
            (4, 0),
            4,
            "Ring",
            True,
            "720p",
            "t2v",
        ),
        (
            ["wan-2.2-i2v"],
            [4, 8],
            ["wh_galaxy"],
            "wh",
            [f"{ppl}[4x8sp1tp0nl2_ring_is_fsdp0-resolution_480p-i2v]"],
            (8, 1),
            (4, 0),
            4,
            "Ring",
            True,
            "480p",
            "i2v",
        ),
        (
            ["wan-2.2-i2v"],
            [4, 8],
            ["wh_galaxy"],
            "wh",
            [f"{ppl}[4x8sp1tp0nl2_ring_is_fsdp0-resolution_720p-i2v]"],
            (8, 1),
            (4, 0),
            4,
            "Ring",
            True,
            "720p",
            "i2v",
        ),
        (
            ["wan-2.2-t2v"],
            [4, 8],
            ["bh_sc1_high_power"],
            "bh",
            [f"{pw}[ring_bh_4x8_sp1tp0-resolution_480p-t2v]"],
            (8, 1),
            (4, 0),
            2,
            "Ring",
            False,
            "480p",
            "t2v",
        ),
        (
            ["wan-2.2-t2v"],
            [4, 8],
            ["bh_sc1_high_power"],
            "bh",
            [f"{pw}[ring_bh_4x8_sp1tp0-resolution_720p-t2v]", f"{ppl}[4x8sp1tp0nl2_ring_is_fsdp0-resolution_720p-t2v]"],
            (8, 1),
            (4, 0),
            2,
            "Ring",
            False,
            "720p",
            "t2v",
        ),
        (
            ["wan-2.2-i2v"],
            [4, 8],
            ["bh_sc1_high_power", "bh_sc1"],
            "bh",
            [f"{ppl}[4x8sp1tp0nl2_linear_is_fsdp0-resolution_720p-i2v]"],
            (8, 1),
            (4, 0),
            2,
            "Linear",
            False,
            "720p",
            "i2v",
        ),
        (
            ["wan-2.2-i2v"],
            [4, 8],
            ["bh_sc1"],
            "bh",
            [f"{ppl}[4x8sp1tp0nl2_linear_is_fsdp0-resolution_480p-i2v]"],
            (8, 1),
            (4, 0),
            2,
            "Linear",
            False,
            "480p",
            "i2v",
        ),
        (
            ["wan-2.2-t2v"],
            [4, 32],
            ["bh_sc4", "bh_sc4_high_power"],
            "bh",
            [f"{ppl}[4x32sp1tp0nl2_ring_is_fsdp0-resolution_720p-t2v]", f"{pw}[bh_4x32sp1tp0-resolution_720p-t2v]"],
            (32, 1),
            (4, 0),
            2,
            "Ring",
            False,
            "720p",
            "t2v",
        ),
        (
            ["wan-2.2-i2v"],
            [4, 32],
            ["bh_sc4", "bh_sc4_high_power"],
            "bh",
            [f"{ppl}[4x32sp1tp0nl2_ring_is_fsdp0-resolution_720p-i2v]", f"{pw}[bh_4x32sp1tp0-resolution_720p-i2v]"],
            (32, 1),
            (4, 0),
            2,
            "Ring",
            False,
            "720p",
            "i2v",
        ),
    ]
    for r in runs:
        c, S, N = W(*r)
        WAN_CFGS.append(c)
        e = c.with_(phase="text_encoder", sp=(1, 0))
        t5_encoder(e, umt5=True)
        sweep(c.with_(phase="pipeline"), TD + "pipelines/wan/pipeline_wan.py")
        if r[-1] == "i2v":
            sweep(c.with_(phase="pipeline"), TD + "pipelines/wan/pipeline_wan_i2v.py")
        v = c.with_(phase="vae", topology="Linear")
        sweep(
            v,
            TD + "models/vae/vae_wan2_1.py",
            notes=f"Wan2.1 VAE decoder (16 latent ch) {r[-2]}; conv3d+neighbor_pad H/W parallel",
        )
        sweep(v, TD + "layers/conv3d.py")
        sweep(v, TD + "utils/conv3d.py")
        sweep(
            v,
            TD + "parallel/manager.py",
            only_ops={
                "ttnn.experimental.neighbor_pad_async",
                "ttnn.experimental.halo_scatter",
                "ttnn.experimental.neighbor_pad_halo",
                "ttnn.experimental.slice_reshard_async",
                "ttnn.experimental.conv3d",
            },
        )
        sweep(
            v,
            TD + "layers/normalization.py",
            lines=(990, 1086),
            notes="DRAM group_norm path (tilize_with_zero_padding)",
        )
    # Wan transformer unit tests (14b-480p only: -k "not 720p"; prompt 512 for block test)
    units = [
        ([2, 2], ["bh_quietbox_2"], "bh", "2x2sp0tp1nl2_line_is_fsdp0", (2, 0), (2, 1), 2, "Linear", False),
        ([4, 8], ["wh_galaxy"], "wh", "4x8sp1tp0nl4_ring_is_fsdp1", (8, 1), (4, 0), 4, "Ring", True),
        ([4, 8], ["bh_sc1"], "bh", "4x8sp1tp0nl2_ring_is_fsdp0", (8, 1), (4, 0), 2, "Ring", False),
        ([4, 8], ["bh_sc1"], "bh", "4x8sp1tp0nl2_line_is_fsdp0", (8, 1), (4, 0), 2, "Linear", False),
    ]
    for mesh, skus, arch, tid, sp, tp, links, topo, fsdp in units:
        c = Ctx(
            ["wan-2.2-t2v"],
            mesh,
            skus,
            arch,
            [
                f"{ptr}::test_wan_transformer_block[{tid}-14b-480p]",
                f"{ptr}::test_wan_transformer_model[{tid}-14b-480p]",
            ],
            sp=sp,
            tp=tp,
            links=links,
            topology=topo,
            phase="unit",
        )
        spn = c.axis_size(sp[1])
        N = 21 * 30 * 52
        S = -(-N // (32 * spn)) * 32
        wan_block(c, S, 5120, 40, 13824, N, sp[1] if fsdp else None, "x1 block (block test) / x40 (model test)")
    # 14b-720p block on 4x32 (bh_sc4)
    c = Ctx(
        ["wan-2.2-t2v"],
        [4, 32],
        ["bh_sc4"],
        "bh",
        [f"{ptr}::test_wan_transformer_block[4x32sp1tp0nl2_ring_is_fsdp0-14b-720p]"],
        sp=(32, 1),
        tp=(4, 0),
        links=2,
        topology="Ring",
        phase="unit",
    )
    wan_block(c, 2368, 5120, 40, 13824, 75600, None, "block test")
    # Wan attention unit test (4x8 only; prompt 26/126; spatial 14b-480p/720p, 5b-720p)
    pa = f"{P}wan2_2/test_attention_wan.py::test_wan_attention"
    for mesh, skus, arch, tid, links, topo in (
        ([4, 8], ["wh_galaxy"], "wh", "4x8sp1tp0nl4", 4, "Ring"),
        ([4, 8], ["bh_sc1"], "bh", "4x8sp1tp0nl2", 2, "Linear"),
    ):
        for F, Hh, Ww, sid in ((21, 60, 104, "14b-480p"), (21, 90, 160, "14b-720p")):
            N = F * Hh * Ww // 4
            S = -(-N // 256) * 32
            for pl in (None, 26, 126):
                c = Ctx(
                    ["wan-2.2-t2v"],
                    mesh,
                    skus,
                    arch,
                    [
                        f"{pa}[{tid}-{sid}-{'no_prompt' if pl is None else ('short_prompt' if pl == 26 else 'long_prompt')}]"
                    ],
                    sp=(8, 1),
                    tp=(4, 0),
                    links=links,
                    topology=topo,
                    phase="unit",
                )
                wan_attention(
                    c, S, 5120, 40, N, None if topo == "Linear" else 1, pl is None, P=pl or 0, ch="attention test"
                )
        note("Wan attention test 5b-720p params (dim 3072/24 heads) not emitted separately (same op set).")
    # Wan VAE unit + rope unit
    for mesh, skus, arch in (
        ([2, 2], ["bh_quietbox_2"], "bh"),
        ([4, 8], ["wh_galaxy"], "wh"),
        ([4, 8], ["bh_sc1"], "bh"),
    ):
        v = Ctx(
            ["wan-2.2-t2v"],
            mesh,
            skus,
            arch,
            [
                f"{P}wan2_2/test_vae_wan2_1.py (-k 'not f32 and not 720p and not f81' / bh_sc1 also 720p_t33_fullT)",
                f"{P}wan2_2/test_rope.py",
            ],
            sp=(1, 0),
            tp=(1, 1),
            links=2,
            topology="Linear",
            phase="unit_vae",
        )
        sweep(v, TD + "models/vae/vae_wan2_1.py")
        sweep(v, TD + "layers/conv3d.py")
        sweep(v, TD + "utils/conv3d.py")
        sweep(v, P + "wan2_2/test_vae_wan2_1.py", notes="ops called directly in test")
        sweep(v.with_(phase="unit"), P + "wan2_2/test_rope.py", notes="Wan rope test direct ops")
        sweep(v.with_(phase="unit"), TD + "blocks/rope.py")


# ================================================================ LTX-2.3
def do_ltx():
    lp = f"{P}ltx/"
    rf = [
        f"{lp}test_pipeline_ltx_one_stage.py::test_pipeline_one_stage[4x8sp1tp0nl2_ring_is_fsdp0-resolution_1080p]",
        f"{lp}test_pipeline_ltx_distilled.py::test_pipeline_distilled[4x8sp1tp0nl2_ring_is_fsdp0]",
        f"{lp}test_pipeline_ltx_two_stages.py::test_pipeline_two_stages_i2v_smoke[i2v_4x8sp1tp0nl2_ring_is_fsdp0]",
        f"{lp}test_pipeline_ltx_distilled.py::test_pipeline_distilled_i2v[i2v_4x8sp1tp0nl2_ring_is_fsdp0]",
        f"{lp}test_transformer_ltx.py (-k '4x8sp1tp0nl2_ring_is_fsdp0 and ckpt_fast and (video or (av and stage_1 ...)))')",
    ]
    c = Ctx(
        ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-fast-i2v", "ltx-2.3"],
        [4, 8],
        ["bh_sc1", "bh_sc1_high_power"],
        "bh",
        rf,
        sp=(8, 1),
        tp=(4, 0),
        links=2,
        topology="Ring",
    )
    for f in (
        "models/transformers/ltx/transformer_ltx.py",
        "models/transformers/ltx/attention_ltx.py",
        "models/transformers/ltx/rope_ltx.py",
        "layers/lora.py",
    ):
        sweep(c, TD + f, notes="LTX-2.3 22B AV DiT (48 layers, video 4096/32 heads, audio 2048)")
    # shared-layer records: video stream, 1080p x 145 frames -> 19*34*60=38760 tokens -> pad 256 -> 4864/device
    Sv = 4864
    D, Dl = 4096, 1024
    ch = "per layer x 48 x steps"
    note(
        "LTX video tokens: 1920x1088x145f -> 19x34x60=38760 (pad to 256 -> 4864/device on sp8); distilled stage-1 half-res "
        "and audio stream shapes not separately resolved; text (Gemma-3-12B) length data dependent."
    )
    for L in (Sv,):
        colpar(c, [1, 1, L, Dl], D, 3 * D, 0, chunks=3, parallel=True, count_hint=ch, notes="attn1 to_qkv (video)")
        dist_rmsnorm(
            c, [1, 1, L, Dl], 0, heads=8, out_shape=[1, 8, L, 128], count_hint=ch, notes="norm_q/norm_k (video)"
        )
        dist_rmsnorm(
            c,
            [1, 1, L, Dl],
            0,
            weight=False,
            dyn_bias=False,
            count_hint=ch,
            notes="norm1/2/3 (video, adaLN applied after)",
        )
        colpar(
            c,
            [1, 1, L, Dl],
            D,
            D,
            0,
            parallel=True,
            addcmul=(T([1, 1, L, Dl]), T([1, 1, 1, Dl])),
            count_hint=ch,
            notes="attn1 to_out fused addcmul",
        )
        colpar(c, [1, 1, L, Dl], D, 4 * D, 0, act="gelu_tanh", parallel=True, count_hint=ch, notes="ffn.ff1")
        rowpar_fused_addcmul(c, [1, 1, L, Dl], 4 * D, D, 0, T([1, 1, L, Dl]), T([1, 1, 1, Dl]), count_hint=ch)
    e = c.with_(phase="text_encoder")
    for f in (
        "encoders/gemma/model_gemma.py",
        "encoders/gemma/embeddings_connector.py",
        "encoders/gemma/feature_extractor.py",
        "encoders/gemma/encoder_pair.py",
    ):
        sweep(e, TD + f, notes="Gemma-3-12B text encoder + LTX embeddings connector")
    for f in (
        "pipelines/ltx/pipeline_ltx.py",
        "pipelines/ltx/pipeline_ltx_one_stage.py",
        "pipelines/ltx/pipeline_ltx_distilled.py",
        "pipelines/ltx/pipeline_ltx_two_stages.py",
    ):
        sweep(c.with_(phase="pipeline"), TD + f)
    v = c.with_(phase="vae", topology="Linear")
    for f in (
        "models/vae/vae_ltx.py",
        "layers/conv3d.py",
        "utils/conv3d.py",
        "models/upsampler/latent_upsampler_ltx.py",
        "models/audio_vae/audio_decoder_ltx.py",
        "models/audio_vae/vocoder_ltx.py",
        "models/audio_vae/bwe_ltx.py",
        "models/audio_vae/mel_decoder_ltx.py",
        "layers/audio_ops.py",
        "layers/audio_resample.py",
        "layers/audio_aa_snake.py",
        "layers/audio_pack.py",
    ):
        sweep(v, TD + f, notes="LTX video VAE (h0w1 H/W parallel) / latent upsampler / audio VAE + vocoder")
    # component unit tests
    u = c.with_(
        phase="unit",
        reached_from=[
            f"{lp}test_embeddings_ltx.py",
            f"{lp}test_rope_ltx.py",
            f"{lp}test_attention_ltx.py[4x8sp1tp0nl2_line_is_fsdp0]",
            f"{lp}test_ltx_lora_ondevice.py[bh_4x8sp1tp0]",
            f"{lp}test_latent_upsampler.py[4x8h0w1nl2_line]",
            f"{lp}test_vae_ltx.py[4x8h0w1nl2_line, not 145f]",
            f"{lp}test_audio_ltx.py[4x8sp1tp0nl2_ring_is_fsdp0-stage_a|stage_b]",
        ],
    )
    for f in (
        "tests/models/ltx/test_embeddings_ltx.py",
        "tests/models/ltx/test_rope_ltx.py",
        "tests/models/ltx/test_attention_ltx.py",
        "tests/models/ltx/test_ltx_lora_ondevice.py",
        "tests/models/ltx/test_latent_upsampler.py",
        "tests/models/ltx/test_vae_ltx.py",
        "tests/models/ltx/test_audio_ltx.py",
        "layers/embeddings.py",
    ):
        sweep(u, TD + f)
    sweep(
        u.with_(topology="Linear"),
        TD + "models/transformers/ltx/attention_ltx.py",
        notes="attention test uses Linear 4x8",
    )


# ================================================================ MiniMax-H3
def do_h3():
    hp = f"{P}minimax_h3/"
    c = Ctx(
        ["minimax-h3"],
        [4, 8],
        ["bh_sc1"],
        "bh",
        [
            f"{hp}test_vsa_attention_minimax_h3.py::test_vsa_attention[blackhole-vsa_vs_dense-perf_only-15s-1344x768-4x8sp1tp0nl2_ring_is_fsdp0]",
            f"{hp}test_vsa_attention_minimax_h3.py::test_vsa_attention[blackhole-vsa_vs_dense-perf_only-ref2va-l-15s-4x8sp1tp0nl2_ring_is_fsdp0]",
            f"{hp}test_transformer_minimax_h3.py (-k '4x8sp1tp0nl2_ring_is_fsdp0 and not perf and not prod_768p and not real_weights and not ref2va')",
        ],
        sp=(8, 1),
        tp=(4, 0),
        links=2,
        topology="Ring",
    )
    for f in (
        "models/transformers/minimax_h3/transformer_minimax_h3.py",
        "models/transformers/minimax_h3/attention_minimax_h3.py",
        "models/transformers/minimax_h3/transformer_block_minimax_h3.py",
        "models/transformers/minimax_h3/token_refiner_minimax_h3.py",
        "models/transformers/minimax_h3/vsa_prepass.py",
        "models/transformers/minimax_h3/sol_prepass.py",
        "models/transformers/minimax_h3/adaln_tilerow.py",
        "layers/block_topk_routing.py",
        "tests/models/minimax_h3/test_vsa_attention_minimax_h3.py",
        "tests/models/minimax_h3/test_transformer_minimax_h3.py",
        "tests/models/minimax_h3/common.py",
    ):
        sweep(
            c,
            TD + f,
            notes="MiniMax-H3 DiT (VSA sparse ring SDPA); small_s2048 / unaligned_s2112 / prompt_cap / attention small_s1024 / block small_s2048 / token_refiner l512",
        )
    # shared-layer approximations (H3 per-device widths from utils/sweep_mm_block_sizes.py qkv_nt/ff1_swiglu_nt entries)
    ch = "per block"
    for M in (2048 // 8, 2112 // 8):
        colpar(
            c,
            [1, 1, M, 1344],
            5376,
            3 * 5376,
            0,
            chunks=3,
            parallel=True,
            count_hint=ch,
            notes="H3 qkv (D=5376 assumed from sweep table; small_s2048 test rows/sp8)",
        )
        colpar(
            c,
            [1, 1, M, 1344],
            5376,
            2 * 14336,
            0,
            swiglu=True,
            parallel=True,
            count_hint=ch,
            notes="H3 ff1 swiglu (inner assumed)",
        )
        dist_rmsnorm(c, [1, 1, M, 1344], 0, count_hint=ch, notes="H3 DistributedRMSNorm")
    note(
        "MiniMax-H3: transformer dims taken from utils/sweep_mm_block_sizes.py (K=5376) -> inferred; most op signatures unresolved (sweep). "
        "Memory test test_mock_oom_minimax_h3.py runs under TT_METAL_MOCK_CLUSTER_DESC_PATH (mock 6U cluster): no kernels execute; "
        "treated as allocation-only, no records."
    )
    skip(
        "(all ops)",
        f"{hp}test_mock_oom_minimax_h3.py",
        "mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH) on wh_llmbox: allocation/OOM probe only, no device execution",
    )


# ================================================================ common unit tests
UNIT_MAP = {
    "test_conv2d.py": ["layers/conv2d.py"],
    "test_conv3d.py": ["layers/conv3d.py", "utils/conv3d.py"],
    "test_distributed_rmsnorm_fused.py": [],
    "test_dit_rmsnorm_local.py": [],
    "test_dit_rmsnorm_tilerow.py": [],
    "test_normalization.py": ["layers/normalization.py"],
    "test_embeddings.py": ["layers/embeddings.py"],
    "test_exp_ring_joint_attention.py": [],
    "test_ring_joint_attention.py": [],
    "test_feedforward.py": ["layers/feedforward.py"],
    "test_linear.py": ["layers/linear.py"],
    "test_rope.py": ["blocks/rope.py"],
    "test_tensor_utils.py": ["utils/tensor.py"],
    "test_planar_concat.py": ["utils/planar_concat.py"],
    "test_solvers.py": ["solvers/euler.py", "solvers/unipc.py"],
    "test_fast_device_to_host.py": ["utils/tensor.py"],
    "test_audio_tap_path.py": ["layers/audio_ops.py"],
    "test_module.py": [],
    "test_lora_promote.py": ["layers/lora.py"],
    "test_qwen3vl_dynamic_length.py": [],
    "test_cache_verify.py": [],
    "test_tap_sweep_lifetime.py": [],
}


def do_unit():
    import re

    for fn, deps in UNIT_MAP.items():
        src = open(
            "/localdev/bbradel/tt-metal/" + P.replace("models/", "")
            if False
            else "/localdev/bbradel/tt-metal/models/tt_dit/tests/unit/" + fn
        ).read()
        meshes = {tuple(map(int, m)) for m in re.findall(r"\((\d), (\d)\)", src)}
        rf = [f"models/tt_dit/tests/unit/{fn}"]
        ctxs = []
        if (1, 1) in meshes or not meshes:
            ctxs.append(Ctx(["dit-common"], [1, 1], ["wh_n150", "bh_quietbox_2"], "wh", rf, phase="unit"))
        qb = sorted([m for m in meshes if 1 < m[0] * m[1] <= 4], key=lambda m: -m[0] * m[1])
        for m in qb[:2]:
            ctxs.append(
                Ctx(
                    ["dit-common"],
                    list(m),
                    ["bh_quietbox_2"],
                    "bh",
                    rf,
                    sp=(m[0], 0),
                    tp=(m[1], 1),
                    links=1,
                    topology="Linear",
                    phase="unit",
                )
            )
        for cx in ctxs:
            sweep(cx, "models/tt_dit/tests/unit/" + fn, notes=f"mesh candidates in file: {sorted(meshes)}")
            for d in deps:
                sweep(cx, TD + d)
    note(
        "Common unit tests: mesh shapes per file are heuristic (tuples found in the file, <=4 chips for QB2, (1,1) for n150); "
        "host-only files (vbench, hf mirror, dbcache, observability, policy/scheduler-like, residency, torch threads, "
        "tracer registry, ltx_* asset/cache, minimax_h3_* settings/weights/hyperflow, sdpa_min_blocked_pack_tiles_callers (AST lint), "
        "audio_pack) produce no device ops."
    )
    # Wan time/text embedding on galaxies
    for mesh, skus, arch, k in (([4, 8], ["wh_galaxy"], "wh", "wh_glx"), ([4, 8], ["bh_sc1"], "bh", "bh_glx")):
        c = Ctx(
            ["wan-2.2-t2v"],
            mesh,
            skus,
            arch,
            [f"models/tt_dit/tests/unit/test_embeddings.py::test_wan_time_text_image_embedding[{k}]"],
            sp=(8, 1),
            tp=(4, 0),
            links=2 if arch == "bh" else 4,
            topology="Linear",
            phase="unit",
        )

        sweep(
            c,
            TD + "layers/embeddings.py",
            lines=(29, 120),
            notes="Timesteps/TimestepEmbedding/PixArtAlphaTextProjection",
        )
        sweep(c, TD + "layers/embeddings.py", lines=(546, 630), notes="WanTimeTextImageEmbedding")
        colpar(c, [1, 1, 1, 5120], 5120, 5120, 0, wdtype=F32, xdtype=F32, notes="time_embedder.linear_2 (fp32)")
        rowpar(c, [1, 1, 1, 1280], 5120, 6 * 5120, 0, wdtype=F32, xdtype=F32, notes="time_proj (fp32)")
        linear_(c, [1, 1, 512, 4096], 4096, 5120, act="gelu_tanh", notes="text_embedder.linear_1")
        linear_(c, [1, 1, 512, 5120], 5120, 5120, notes="text_embedder.linear_2")
        # umt5 encoder test on galaxies
        e = Ctx(
            ["wan-2.2-t2v"],
            mesh,
            skus,
            arch,
            [f"models/tt_dit/tests/encoders/umt5/test_umt5.py[{k}]"],
            sp=(1, 0),
            tp=(4, 0),
            links=2 if arch == "bh" else 4,
            topology="Linear",
            phase="text_encoder",
        )
        t5_encoder(e, umt5=True)


# ================================================================ encoder unit tests (wh_llmbox)
def do_encoders():
    import re

    base = "models/tt_dit/tests/encoders/"
    files = {
        "clip/test_clip_embeddings.py": ["encoders/clip/model_clip.py"],
        "clip/test_clip_encoder_all_layers.py": ["encoders/clip/model_clip.py"],
        "clip/test_clip_encoder_single_layer.py": ["encoders/clip/model_clip.py"],
        "clip/test_clip_full_no_projection.py": ["encoders/clip/model_clip.py"],
        "clip/test_clip_full_projection.py": ["encoders/clip/model_clip.py"],
        "qwen25vl/test_qwen25vl.py": [
            "encoders/qwen25vl/model_qwen25vl.py",
            "encoders/transformer.py",
            "encoders/mrope.py",
        ],
        "qwen25vl/test_qwen25vl_vision.py": ["encoders/qwen25vl/vision_qwen25vl.py", "encoders/vision.py"],
        "qwen3vl/test_fibo_vlm.py": ["encoders/qwen3vl/model_qwen3vl.py"],
        "qwen3vl/test_perf_fibo_vlm.py": ["encoders/qwen3vl/model_qwen3vl.py"],
        "qwen3vl/test_qwen3vl.py": ["encoders/qwen3vl/model_qwen3vl.py"],
        "qwen3vl/test_qwen3vl_decoder_block.py": ["encoders/qwen3vl/model_qwen3vl.py"],
        "qwen3vl/test_qwen3vl_v2_vision_injection.py": [
            "encoders/qwen3vl/model_qwen3vl_v2.py",
            "encoders/qwen3vl/vision_qwen3vl.py",
        ],
        "qwen3vl/test_qwen3vl_vision_block.py": ["encoders/qwen3vl/vision_qwen3vl.py"],
        "smollm3/test_smollm3.py": ["encoders/smollm3/model_smollm3.py", "encoders/transformer.py"],
        "t5/test_t5_embeddings.py": [],
        "t5/test_t5_encoder_all_layers.py": [],
        "t5/test_t5_encoder_single_layer.py": [],
        "t5/test_t5_full.py": [],
        "test_transformer.py": ["encoders/transformer.py"],
        "umt5/test_umt5.py": [],
    }
    for fn, deps in files.items():
        src = open("/localdev/bbradel/tt-metal/" + base + fn).read()
        meshes = {tuple(map(int, m)) for m in re.findall(r"\((\d), (\d)\)", src)}
        cand = sorted([m for m in meshes if m[0] * m[1] <= 8], key=lambda m: -m[0] * m[1])
        m = cand[0] if cand else (1, 8)
        c = Ctx(
            ["dit-encoders"],
            list(m),
            ["wh_llmbox"],
            "wh",
            [base + fn],
            sp=(1, 0),
            tp=(m[1], 1) if m[1] > 1 else (m[0], 0),
            links=1,
            topology="Linear",
            phase="text_encoder",
        )
        sweep(c, base + fn, notes=f"mesh candidates {sorted(meshes)}; picked largest <=8 chips")
        for d in deps:
            sweep(c, TD + d)
        if fn.startswith("t5/") or fn.startswith("umt5/"):
            t5_encoder(c, umt5=fn.startswith("umt5"))
        if fn.startswith("clip/"):
            shared_clip(c)
        if "qwen" in fn or "smollm" in fn or fn == "test_transformer.py":
            shared_encoder_layers(
                c,
                L=128,
                D=3584 if "qwen25" in fn else 4096,
                heads=28 if "qwen25" in fn else 32,
                kv_heads=4 if "qwen25" in fn else 8,
                hd=128,
                ff=18944 if "qwen25" in fn else 12288,
            )
    note(
        "Encoder tests (wh_llmbox): mistral3, gemma, qwen3vl vision tower ignored by invocation; DIT_UNIT_TEST=1 and "
        "TT_DIT_CACHE_VERIFY=1 only affect weight caching / reduced-size paths. Mesh per file = largest tuple <=8 chips found "
        "in the file (heuristic). Encoder rows (seq) for LLM-style encoders assumed 128 (prompt-dependent)."
    )


def shared_clip(c):
    tp_axis = c.tp[1]
    for D, ff, L, name in ((768, 3072, 77, "CLIP-L"), (1280, 5120, 77, "CLIP-G")):
        colpar(c, [1, L, D], D, 3 * D, tp_axis, notes=f"{name} qkv (approx)")
        colpar(c, [1, L, D], D, ff, tp_axis, notes=f"{name} fc1 (quick_gelu unfused)")
        rowpar(c, [1, L, ff // c.axis_size(tp_axis)], ff, D, tp_axis, notes=f"{name} fc2")


if __name__ == "__main__":
    for fn in (do_flux1, do_flux2, do_ideogram4, do_wan, do_ltx, do_h3, do_unit, do_encoders):
        fn()
    note(
        "Coverage: see per-record reached_from. Flux.1: QB2 runs only 2x2 params (require_exact_physical_num_devices); traced "
        "pipeline variant skipped under CI. Flux.2: QB2 2x2 (FSDP, Linear), bh_sc1 4x8 Ring sp4/tp8 (shard_prompt). "
        "Wan: i2v on BH 4x8 Ring non-FSDP skipped ('not brought up for I2V'); 2x2 720p skipped (DRAM). "
        "Conventions: per-device shapes; BH grid 12x10 (matmul grid clamped 11x10 on >=32-chip BH meshes), WH 8x8 (<=8 chips) / 8x9 (galaxy). "
        "MinimalMatmulConfig blockings come from shape-keyed tables (utils/matmul.py) and are recorded symbolically. "
        "Records with confidence 'unresolved' come from an AST sweep of the file (op name + call site + symbolic args): they "
        "guarantee op recall but may include call sites on branches not taken for the given config; operator overloads "
        "(a*b, a+b) inside swept files are NOT captured by the sweep."
    )
    n = dump("/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/tt_dit.json")
    print("records", n)
