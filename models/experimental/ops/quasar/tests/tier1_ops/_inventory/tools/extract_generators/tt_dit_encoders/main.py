# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Generate tt_dit_encoders.json (static trace of text / vision-language encoders)."""
import sys

sys.path.insert(0, "/tmp/claude-1211405880/s/892938608155/scratchpad/ttdit_enc")
from lib import *  # noqa
import lib
import te
import models_enc as me

OUT = REPO + "/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/tt_dit_encoders.json"
TE_ = "models/tt_dit/tests/encoders/"
TP_ = "models/tt_dit/tests/models/"
ENC = ["dit-encoders"]
WH8 = ["wh_llmbox"]


def wh(mesh, rf, sp=(1, 0), tp=(1, 1), links=1, topology="Linear", models=ENC, skus=WH8, phase="unit"):
    return Ctx(models, mesh, skus, "wh", rf, phase=phase, sp=sp, tp=tp, links=links, topology=topology)


def bh(mesh, rf, models, skus, links=1, topology="Linear", phase="text_encoder"):
    return Ctx(models, mesh, skus, "bh", rf, phase=phase, links=links, topology=topology)


# =============================================================== CLIP
CLIP_L = dict(D=768, FF=3072, H=12, L=12, proj=768)
CLIP_G = dict(D=1280, FF=5120, H=20, L=32, proj=1280)
S_CLIP = 19


def do_clip():
    note(
        "CLIP unit tests: prompt tokenized with padding=True (single prompt) -> S=19 assumed (data dependent; "
        "pipeline pads to 77)."
    )
    c = TE_ + "clip/"
    for enc, cf in (("encoder_1", CLIP_L), ("encoder_2", CLIP_G)):
        for sub in ((1, 4), (2, 2)):
            tid = f"{sub[0]}x{sub[1]}"
            tp = sub[1]
            ctx = wh(list(sub), [f"{c}test_clip_embeddings.py::test_clip_embeddings[*-{tid}-t3k-{enc}]"])
            me.clip_embeddings(ctx, cf["D"], 1, S_CLIP)
            ctx = wh(list(sub), [f"{c}test_clip_encoder_all_layers.py::test_clip_encoder[*-{tid}-t3k-{enc}]"])
            me.clip_full(
                ctx, cf["D"], cf["FF"], cf["H"], cf["L"], "quick_gelu", 1, S_CLIP, tp, 1, final=False, emb=False
            )
            ctx = wh(list(sub), [f"{c}test_clip_full_no_projection.py::*[*-{tid}-t3k-{enc}]"])
            me.clip_full(
                ctx,
                cf["D"],
                cf["FF"],
                cf["H"],
                cf["L"],
                "quick_gelu" if enc == "encoder_1" else "decomposed_gelu",
                1,
                S_CLIP,
                tp,
                1,
                final=True,
            )
        for parent, sub in (("t3k", (1, 1)), ("single_device", (1, 1)), ("t3k", (1, 4)), ("t3k", (2, 2))):
            tid = f"{sub[0]}x{sub[1]}"
            ctx = wh(list(sub), [f"{c}test_clip_encoder_single_layer.py::*[*-{tid}-{parent}-{enc}]"])
            me.clip_full(ctx, cf["D"], cf["FF"], cf["H"], 1, "quick_gelu", 1, S_CLIP, sub[1], 1, final=False, emb=False)
        # DIT_UNIT_TEST=1 -> 2-layer random config
        act = "quick_gelu" if enc == "encoder_1" else "decomposed_gelu"
        for parent, sub, tp in (
            ("t3k", (1, 4), 4),
            ("t3k", (2, 2), 2),
            ("t3k", (1, 1), 1),
            ("t3k", (1, 2), 2),
            ("n300", (1, 1), 1),
            ("n300", (1, 2), 1),
        ):
            tid = f"{sub[0]}x{sub[1]}"
            ctx = wh(list(sub), [f"{c}test_clip_full_projection.py::*[*-{tid}-{parent}-{enc}]"])
            me.clip_full(ctx, cf["D"], cf["FF"], cf["H"], 2, act, 1, S_CLIP, tp, 1, final=True, proj=cf["proj"])
    # Flux.1 pipeline CLIP-L (77 tokens)
    P = TP_ + "flux1/"
    for variant in ("schnell", "dev"):
        rf = [
            f"{P}test_performance_flux1.py::test_flux1_pipeline_performance_speed[flux_{variant}-2x2sp0tp1]",
            f"{P}test_pipeline_flux1.py::test_flux1_pipeline[flux_{variant}-2x2sp0tp1-encoder_device-not_traced]",
        ]
        ctx = bh([2, 2], rf, [f"flux.1-{variant}"], ["bh_quietbox_2"], links=2)
        me.clip_full(ctx, 768, 3072, 12, 12, "quick_gelu", 1, 77, 2, 1, final=True)
    ctx = bh(
        [2, 4],
        [f"{P}test_pipeline_flux1.py::test_flux1_pipeline[flux_dev-2x4sp0tp1-encoder_device-not_traced]"],
        ["flux-multihost-tests", "flux.1-dev"],
        ["bh_sc1"],
        links=1,
    )
    me.clip_full(ctx, 768, 3072, 12, 12, "quick_gelu", 1, 77, 4, 1, final=True)


# =============================================================== TransformerEncoder users
TINY = dict(V=512, E=128, FF=256, L=2, H=4, KV=2, hd=32, eps=1e-6, theta=10000.0, qkv_bias=False)
SMOL = dict(V=128256, E=2048, FF=11008, L=36, H=16, KV=4, hd=128, eps=1e-6, theta=5e6, qkv_bias=False, nope=9)
Q25T = dict(
    V=152064,
    E=3584,
    FF=18944,
    L=28,
    H=28,
    KV=4,
    hd=128,
    eps=1e-6,
    theta=1e6,
    qkv_bias=True,
    out_bias=False,
    qkv_dtype=BF16,
    mrope=[16, 24, 24],
    mrope_interleaved=False,
)
MIS3 = dict(V=131072, E=5120, FF=32768, L=40, H=32, KV=8, hd=128, eps=1e-5, theta=1e9, qkv_bias=False)
Q3TINY = dict(
    V=256,
    E=128,
    FF=256,
    H=4,
    KV=2,
    hd=32,
    eps=1e-6,
    theta=10000.0,
    qkv_bias=False,
    qk_norm=True,
    mrope=[6, 5, 5],
    mrope_interleaved=True,
)
Q3_4B = dict(
    V=151936,
    E=2560,
    FF=9728,
    L=36,
    H=32,
    KV=8,
    hd=128,
    eps=1e-6,
    theta=5e6,
    qkv_bias=False,
    qk_norm=True,
    mrope=[24, 20, 20],
    mrope_interleaved=True,
)


def do_transformer_tests():
    f = TE_ + "test_transformer.py"
    for arch, extra in (("llama", {}), ("qwen2", {"qkv_bias": True}), ("qwen3", {"qk_norm": True})):
        c = dict(TINY, **extra)
        for mesh, sp in (((1, 1), None), ((1, 2), None), ((2, 2), 0)):
            tid = f"{mesh[0]}x{mesh[1]}" + ("sp" if sp is not None else "")
            tpa = 1 if mesh[1] > 1 else None
            for masked in (False, True):
                mid = "masked" if masked else "unmasked"
                ctx = wh(list(mesh), [f"{f}::test_prefill[{mid}-{arch}-line-{tid}]"])
                m = te.Model(ctx, c, tp_axis=tpa, sp_axis=sp)
                S = 64 // (2 if sp is not None else 1)
                m.forward(2, S, masked=masked, positions=1 if masked else 0, out_hidden=3, skip_final_linear=False)
        for mesh in ((1, 1), (1, 2)):
            tpa = 1 if mesh[1] > 1 else None
            for masked in (False, True):
                mid = "masked" if masked else "unmasked"
                ctx = wh(
                    list(mesh),
                    [
                        f"{f}::test_generate[{tr}-{mid}-{arch}-line-{mesh[0]}x{mesh[1]}]"
                        for tr in ("untraced", "traced")
                    ],
                )
                m = te.Model(ctx, c, tp_axis=tpa)
                m.generate(2, 56, 64, masked)


def do_smollm3():
    ctx = wh([2, 2], [TE_ + "smollm3/test_smollm3.py (2x2 sp0 tp1, masked)"])
    m = te.Model(ctx, SMOL, tp_axis=1, sp_axis=0)
    m.forward(2, 256, masked=True, skip_final_linear=True)


def do_qwen25():
    f = TE_ + "qwen25vl/test_qwen25vl.py"
    for mesh in ((1, 2), (1, 4), (1, 8)):
        for masked in (False, True):
            ctx = wh(
                list(mesh), [f"{f}::test_text_only_forward[{'masked' if masked else 'unmasked'}-*-{mesh[0]}x{mesh[1]}]"]
            )
            m = te.Model(ctx, Q25T, tp_axis=1)
            m.forward(1, 512, masked=masked, out_hidden=29, skip_final_linear=True)
    note(
        "Qwen2.5-VL image prompt (384x384): 784 patches padded to 896 (tile/128 block), 196 merged tokens, LM prompt "
        "~280 tokens (data dependent) -> mask of ones -> padded 384."
    )
    for mesh in ((1, 4), (1, 8)):
        ctx = wh(list(mesh), [f"{f}::test_image_prompt_forward[384-*-{mesh[0]}x{mesh[1]}]"])
        me.q25_tower(ctx, 896, 1, 196)
        m = te.Model(ctx, Q25T, tp_axis=1)
        m.forward(1, 280, masked=False, positions=3, vision=(196, 280), skip_final_linear=True)
    ctx = wh([1, 4], [f"{f}::test_qwen25vl_encoder_pair[traced-line-2x4_1x4]"])
    note("QwenImage encoder pair: prompt template drop_idx 34 + bucket 128 -> 162 tokens with mask -> padded 256.")
    m = te.Model(ctx, Q25T, tp_axis=1)
    m.forward(1, 162, masked=True, skip_final_linear=True)
    fv = TE_ + "qwen25vl/test_qwen25vl_vision.py"
    for N, tid in (
        (5504, "test_tower[edit_1to1-1x4tp4]"),
        (5376, "test_tower[edit_16to9-1x4tp4]"),
        (896, "test_tower[plus_1x-1x4tp4]"),
        (2432, "test_tower[plus_3x-1x4tp4]"),
        (896, "test_tower_photo[384-0-1x4tp4]"),
        (1408, "test_tower_photo[384-500-1x4tp4]"),
        (5504, "test_tower_photo[1024-0-1x4tp4]"),
        (6016, "test_tower_photo[1024-500-1x4tp4]"),
    ):
        ctx = wh([1, 4], [f"{fv}::{tid}"])
        me.q25_tower(ctx, N, 1, N // 4)


def do_qwen3vl_unit():
    d = TE_ + "qwen3vl/"
    Q3_8B = dict(V=151936, E=4096, FF=12288, L=36, H=32, KV=8, hd=128, eps=1e-6)
    for tpa, fsa, tid in ((1, 0, "tp4_fsdp2"), (0, 1, "tp2_fsdp4")):
        for masked in (False, True):
            ctx = wh(
                [2, 4],
                [
                    f"{d}test_qwen3vl.py::test_qwen3vl_text_encoder[128-{'masked' if masked else 'nomask'}-random-*-{tid}]"
                ],
            )
            me.q3_text(ctx, Q3_8B, 128, masked, tpa, fsa, taps=13)
    # decoder block (MiniMax-H3 dims) on the single-device mesh only (others need 32 chips)
    MM = dict(V=0, E=5120, FF=25600, L=1, H=64, KV=8, hd=128, eps=1e-6)
    for S in (128, 9536):
        ctx = wh(
            [1, 1],
            [
                f"{d}test_qwen3vl_decoder_block.py::test_decoder_block[*-{'short_128' if S == 128 else 'two_refs_9536'}-single]",
                f"{d}test_qwen3vl_decoder_block.py::test_attention[*-single]",
                f"{d}test_qwen3vl_decoder_block.py::test_mlp[*-single]",
            ],
        )
        me.q3_text(ctx, MM, S, False, None, None, taps=1, embed=False)
    # vision block (single device)
    for N, blocks, gid in ((2304, 1, "canvas_1to1"), (23296, 4, "image_and_video")):
        ctx = wh([1, 1], [f"{d}test_qwen3vl_vision_block.py::test_block_on_device[{gid}-single]"])
        me.q3_vis_block(ctx, N, 1152, 16, 4304, None, None, blocks, "once")
    # v2 vision injection (tiny Qwen3-VL text config)
    f = d + "test_qwen3vl_v2_vision_injection.py"
    for mesh, tpa in (((1, 1), None), ((1, 4), 1)):
        tid = f"{mesh[0]}x{mesh[1]}"
        ctx = wh(list(mesh), [f"{f}::test_text_only_path_is_unchanged[{tid}]"])
        te.Model(ctx, dict(Q3TINY, L=2), tp_axis=tpa).forward(1, 50, skip_final_linear=True)
        for nd in (0, 2):
            ctx = wh(
                list(mesh),
                [f"{f}::test_vision_injection_matches_reference[{'no_deepstack' if nd == 0 else 'deepstack2'}-{tid}]"],
            )
            m = te.Model(ctx, dict(Q3TINY, L=4), tp_axis=tpa)
            m.forward(1, 50, positions=3, vision=(8, 50), deepstack=nd, skip_final_linear=True)
            m.forward(1, 50, skip_final_linear=True)
    ctx = wh([1, 1], [f"{f}::test_generation_after_image_matches_reference[1x1]"])
    m = te.Model(ctx, dict(Q3TINY, L=4), tp_axis=None)
    m.generate(1, 50, 58, False, positions=3, vision=(8, 50), deepstack=2)
    # FIBO VLM (1x4, prompt 1024, cache 2048)
    note("FIBO-vlm text/vision dims assumed = Qwen3-VL-4B (checkpoint config not in repo) -> unresolved.")
    rf = [f"{d}test_fibo_vlm.py::test_generation[text|inspire|refine_cropped-1x4]", f"{d}test_perf_fibo_vlm.py (1x4)"]
    ctx = wh([1, 4], rf)
    m = te.Model(ctx, Q3_4B, tp_axis=1)
    m.generate(1, 1024, 1024 + 32, False, positions=3, vision=(784, 1024), deepstack=3, prefill_len=1024, steps=31)
    lin(ctx, [3136, 1536], 1536, 1024, True, BF16, LIN_F32, count="once", notes="Qwen3VlVisionModel patch_embed")
    binop(
        ctx,
        "ttnn.add",
        src(
            "encoders/qwen3vl/vision_qwen3vl.py",
            "hidden_states = ttnn.add(self.patch_embed.forward(patches), pos_embeds)",
        ),
        [3136, 1024],
        [3136, 1024],
        count="once",
    )
    me.q3_vis_block(ctx, 3136, 1024, 16, 4096, 1, LIN_F32, 1, "per block x 24")
    me.q3_vis_merger(ctx, 3136, 1024, 2560, 1, LIN_F32, True, "x 3 (deepstack mergers)")
    me.q3_vis_merger(ctx, 3136, 1024, 2560, 1, LIN_F32, False, "once (final merger)")


def do_rotate_half():
    f = "models/tt_dit/tests/unit/test_qwen3vl_dynamic_length.py::test_rotate_half_matmul"
    for arch, skus in (("wh", ["wh_n150"]), ("bh", ["bh_quietbox_2"])):
        ctx = Ctx(["dit-common"], [1, 1], skus, arch, [f], phase="unit")
        for heads in (16, 2):
            for rows in (320, 32, 64, 96, 640):
                me.q3_rotate_half_test(ctx, heads, rows)


def do_flux2():
    P = TP_ + "flux2/"
    for mesh, skus, tag in (((2, 2), ["bh_quietbox_2"], "2x2-dev"), ((4, 8), ["bh_sc1"], "4x8-dev")):
        ctx = bh(list(mesh), [f"{P}test_prompt_encoder.py::test_encode[{tag}]"], ["flux.2-dev"], skus, links=1)
        m = te.Model(ctx, MIS3, tp_axis=1)
        x = m.forward(2, 64, masked=True, out_hidden=3, skip_final_linear=True, tok_layout=RM)
        concat(
            ctx,
            src("pipelines/flux2/prompt_encoder.py", "tt_prompt_embeds = ttnn.concat(tt_hidden_states, dim=-1)"),
            [x] * 3,
            -1,
            BF16,
            "once",
        )
    for mesh, skus, links, topo, rf in (
        (
            (2, 2),
            ["bh_quietbox_2"],
            2,
            "Linear",
            [
                f"{P}test_performance_flux2.py::test_flux2_performance[bh_qb-1024x1024]",
                f"{P}test_pipeline_flux2.py::test_pipeline[dev-2x2sp0tp1vaetp1nl2_linear_is_fsdp1]",
            ],
        ),
        (
            (4, 8),
            ["bh_sc1"],
            2,
            "Ring",
            [f"{P}test_performance_flux2.py::test_flux2_performance[bh_glx_ring_sp0tp1_nofsdp-1024x1024]"],
        ),
    ):
        ctx = bh(list(mesh), rf, ["flux.2-dev"], skus, links=links, topology=topo)
        m = te.Model(ctx, MIS3, tp_axis=1)
        x = m.forward(1, 512, masked=True, out_hidden=3, skip_final_linear=True, tok_layout=RM)
        concat(
            ctx,
            src("pipelines/flux2/prompt_encoder.py", "tt_prompt_embeds = ttnn.concat(tt_hidden_states, dim=-1)"),
            [x] * 3,
            -1,
            BF16,
            "once",
        )


def do_ideogram4():
    rf = [
        "models/tt_dit/tests/models/ideogram4/test_perf_ideogram4.py::test_perf[bh_galaxy_sp8tp4-512px_turbo12]",
        "models/tt_dit/tests/models/ideogram4/test_serving_ideogram4.py::test_serving[bh_galaxy_sp8tp4]",
    ]
    ctx = bh([4, 8], rf, ["ideogram-4"], ["bh_sc1"], links=2, topology="Ring")
    Q3_8B = dict(V=151936, E=4096, FF=12288, L=36, H=32, KV=8, hd=128, eps=1e-6)
    x = me.q3_text(ctx, Q3_8B, 2048, False, 0, 1, taps=13)
    s = src("pipelines/ideogram4/pipeline_ideogram4.py", "part = ttnn.slice(t, [0, 0, 0], [1, rows, t.shape[-1]])")
    sw = src("pipelines/ideogram4/pipeline_ideogram4.py", "ttnn.deallocate(ttnn.slice(taps[0], [0, 0, 0], [1, bucket")
    for rows in range(256, 2049, 256):
        op(
            ctx,
            "ttnn.slice",
            sw + "; " + s,
            [T(x), lit([0, 0, 0]), lit([1, rows, 4096])],
            {},
            [T([1, rows, 4096])],
            "warmup once per bucket; per prompt x 13 taps at the prompt's bucket",
            notes="readback slice rounded up to a 256-row bucket",
        )


def do_ltx():
    lp = "models/tt_dit/tests/models/ltx/"
    rf = [
        f"{lp}test_pipeline_ltx_one_stage.py::test_pipeline_one_stage[4x8sp1tp0nl2_ring_is_fsdp0-resolution_1080p]",
        f"{lp}test_pipeline_ltx_distilled.py::test_pipeline_distilled[4x8sp1tp0nl2_ring_is_fsdp0]",
        f"{lp}test_pipeline_ltx_two_stages.py::test_pipeline_two_stages_i2v_smoke[i2v_4x8sp1tp0nl2_ring_is_fsdp0]",
        f"{lp}test_pipeline_ltx_distilled.py::test_pipeline_distilled_i2v[i2v_4x8sp1tp0nl2_ring_is_fsdp0]",
    ]
    ctx = bh(
        [4, 8],
        rf,
        ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-fast-i2v", "ltx-2.3"],
        ["bh_sc1", "bh_sc1_high_power"],
        links=2,
        topology="Linear",
    )
    me.gemma_pair(ctx, 1024)


def main():
    for fn in (
        do_clip,
        do_transformer_tests,
        do_smollm3,
        do_qwen25,
        do_qwen3vl_unit,
        do_rotate_half,
        do_flux2,
        do_ideogram4,
        do_ltx,
    ):
        fn()
    skip(
        "TransformerEncoder (MiniMax-H3 text encoder)",
        "models/tt_dit/pipelines/minimax_h3",
        "MiniMax-H3 tier-1 tests (component tests + mock OOM) never run the text encoder on device",
    )
    skip(
        "Gemma / Mistral3 encoder unit tests",
        "models/tt_dit/tests/encoders/{gemma,mistral3}",
        "--ignore'd by the 'TT-DiT encoder unit tests' CI entry (covered only via LTX / Flux.2 pipeline tests)",
    )
    skip(
        "Qwen3VlVisionModel tower test",
        "models/tt_dit/tests/encoders/qwen3vl/test_qwen3vl_vision_tower.py",
        "--ignore'd by the CI entry",
    )
    skip(
        "Qwen2.5-VL edit text encoder",
        "models/tt_dit/tests/encoders/qwen25vl/test_qwen25vl.py::test_edit_text_encoder[plus]",
        "multi-image edit prompt shapes (tower patch bucket, LM bucket) not resolvable statically; ops identical to "
        "test_image_prompt_forward + encoder_pair records at other lengths",
    )
    for k, r in lib.C.RECORDS.items():
        if (
            r["confidence"] == "inferred"
            and any("fibo" in x for x in r["reached_from"])
            and all("fibo" in x for x in r["reached_from"])
        ):
            r["confidence"] = "unresolved"
            r["notes"] = (r["notes"] + " | FIBO-vlm dims assumed (Qwen3-VL-4B)").strip(" |")
    fixed = (
        "test_transformer.py",
        "test_qwen3vl.py::",
        "test_qwen3vl_dynamic_length.py",
        "test_text_only_forward",
        "test_qwen25vl_vision.py",
        "test_qwen3vl_vision_block.py",
        "test_qwen3vl_decoder_block.py",
        "test_qwen3vl_v2_vision_injection.py",
        "test_prompt_encoder.py",
        "test_smollm3.py",
        "ideogram4/",
    )
    for r in lib.C.RECORDS.values():
        if r["confidence"] == "inferred" and all(any(f in x for f in fixed) for x in r["reached_from"]):
            r["confidence"] = "resolved"
    n = lib.C.dump(OUT, cluster="tt_dit_encoders")
    print(n, "records")


if __name__ == "__main__":
    main()
