# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tt_dit common unit tests (dit-common: wh_n150 1x1 + bh_quietbox_2 4xBH)."""
from common import *  # noqa

TU = "models/tt_dit/tests/unit/"
EMB = "models/tt_dit/layers/embeddings.py"
HIFI4_L1 = ckc("HiFi4", False, True, True)
HIFI4_NOL1 = ckc("HiFi4", False, True, False)
SDPA_RJ = ckc("HiFi2", False, False, False)


def C(mesh, rf, sku=None, **kw):
    out = []
    if sku in (None, "n150") and list(mesh) == [1, 1]:
        out.append(Ctx(["dit-common"], [1, 1], ["wh_n150"], "wh", rf, phase="unit", **kw))
    if sku in (None, "qb2"):
        out.append(Ctx(["dit-common"], list(mesh), ["bh_quietbox_2"], "bh", rf, phase="unit", **kw))
    return out


def ts_embed(ctx, B, nch, dtype, src):
    half = nch // 2
    o = [1, 1, B, half] if False else [B, 1, 1, half]
    rec(ctx, "ttnn.multiply", src + ":62", [T([B, 1, 1, 1], dtype), lit(1)], {}, [T([B, 1, 1, 1], dtype)])
    rec(ctx, "ttnn.multiply", src + ":62", [T([B, 1, 1, 1], dtype), T([1, 1, 1, half], dtype)], {}, [T(o, dtype)])
    rec(ctx, "ttnn.cos", src + ":63", [T(o, dtype)], {}, [T(o, dtype)])
    rec(ctx, "ttnn.sin", src + ":64", [T(o, dtype)], {}, [T(o, dtype)])
    rec(ctx, "ttnn.concat", src + ":66", [TL(T(o, dtype), T(o, dtype))], {"dim": lit(-1)}, [T(o[:-1] + [nch], dtype)])


def do_units():
    SD = [
        (1, 1, 256, 2432),
        (1, 1, 2432, 2432),
        (1, 333, 2048, 2432),
        (1, 333, 2432, 2432),
        (1, 4096, 2432, 7296),
        (1, 333, 2432, 7296),
        (1, 4096, 2432, 2432),
        (1, 4096, 2432, 9728),
        (1, 4096, 9728, 2432),
        (1, 333, 2432, 9728),
        (1, 333, 9728, 2432),
        (1, 1, 2432, 14592),
        (1, 1, 2432, 4864),
        (1, 4096, 2432, 64),
    ]
    FLUX = [(1, 1, 256, 6144), (1, 1, 6144, 6144), (1, 1, 6144, 4608), (1, 1, 6144, 2304), (1, 1, 6144, 1536)]
    MOCHI = [
        (1, 1, 3072, 12288),
        (1, 1, 3072, 6144),
        (1, 44520, 3072, 3072),
        (1, 118, 1536, 3072),
        (1, 118, 3072, 1536),
    ]
    # ---------------- test_linear
    rf = [TU + "test_linear.py::test_linear"]
    for mesh in ((1, 1), (1, 2), (2, 1)):
        for c in C(mesh, rf):
            for B, M_, K, N in SD + FLUX:
                linear_(c, [1, B, M_, K], K, N, notes="replicated Linear")
    for tp_axis in (0, 1):
        for fsdp in (False, True):
            rfc = [TU + f"test_linear.py::test_col_parallel_linear[tp{tp_axis}-fsdp{int(fsdp)}]"]
            rfr = [TU + f"test_linear.py::test_row_parallel_linear[tp{tp_axis}-fsdp{int(fsdp)}]"]
            for mesh in ((1, 1), (2, 2)):
                for c in C(mesh, rfc, sku=None if mesh == (1, 1) else "qb2"):
                    fa = 1 - tp_axis if fsdp else None
                    for B, M_, K, N in SD + MOCHI:
                        colpar(c, [1, B, M_, K], K, N, tp_axis, fsdp_axis=fa)
                for c in C(mesh, rfr, sku=None if mesh == (1, 1) else "qb2"):
                    fa = 1 - tp_axis if fsdp else None
                    for B, M_, K, N in SD:
                        rowpar(c, [1, B, M_, K // c.axis_size(tp_axis)], K, N, tp_axis, fsdp_axis=fa)
    for c in C((1, 1), [TU + "test_linear.py::test_pinned_projection"]):
        for rows in (320, 32, 64, 96, 640, 128, 160):
            pin = cfg("MinimalMatmulConfig", blocking="pinned matmul_config (test)")
            linear_(
                c, [1, rows, 5120], 5120, 2560, ckc_=HIFI4_L1, matmul_config=pin, notes="ColParallel mesh_axis=None"
            )
            linear_(
                c, [1, rows, 6400], 6400, 5120, ckc_=HIFI4_L1, matmul_config=pin, notes="RowParallel mesh_axis=None"
            )
    # ---------------- test_feedforward
    for mesh in ((1, 1), (1, 2), (2, 1)):
        for c in C(mesh, [TU + "test_feedforward.py::test_feedforward"]):
            for B, S, d, inner, out in (
                (1, 1, 256, 2432, 2432),
                (1, 333, 2048, 2432, 2432),
                (1, 4096, 2432, 9728, 2432),
                (1, 333, 2432, 9728, 2432),
            ):
                for act in (None, "gelu"):
                    a = ("GELU", False) if act else None
                    linear_(c, [1, B, S, d], d, inner, act=a, notes="ff1")
                    linear_(c, [1, B, S, inner], inner, out, notes="ff2")
    for c in C((1, 1), [TU + "test_feedforward.py::test_feedforward_swiglu_fused"]):
        for S, d, inner in ((256, 2048, 4096), (512, 1536, 4096), (128, 3072, 8192)):
            linear_(c, [1, 1, S, d], d, 2 * inner, swiglu=True, notes="ff1 swiglu fused")
            linear_(c, [1, 1, S, inner], inner, d, notes="ff2")
    for tp_axis in (0, 1):
        for fsdp in (False, True):
            rf = [TU + f"test_feedforward.py::test_parallel_feedforward[tp{tp_axis}-fsdp{int(fsdp)}]"]
            for mesh in ((1, 1), (2, 2)):
                for c in C(mesh, rf, sku=None if mesh == (1, 1) else "qb2"):
                    fa = 1 - tp_axis if fsdp else None
                    tpn = c.axis_size(tp_axis)
                    for B, S, d, inner, out, act in (
                        (1, 1, 256, 2432, 2432, "gelu"),
                        (1, 333, 2048, 2432, 2432, "gelu"),
                        (1, 4096, 2432, 9728, 2432, "gelu"),
                        (1, 333, 2432, 9728, 2432, "gelu"),
                        (1, 44520, 3072, 8192, 3072, "swiglu"),
                        (1, 118, 1536, 4096, 1536, "swiglu"),
                    ):
                        sw = act == "swiglu"
                        colpar(
                            c,
                            [1, B, S, d],
                            d,
                            (2 if sw else 1) * inner,
                            tp_axis,
                            act=None if sw else ("GELU", False),
                            swiglu=sw,
                            bias=not sw,
                            fsdp_axis=fa,
                            notes="ff1",
                        )
                        rowpar(c, [1, B, S, inner // tpn], inner, out, tp_axis, bias=not sw, fsdp_axis=fa, notes="ff2")
    # ---------------- test_embeddings (1x1)
    rfe = TU + "test_embeddings.py::"
    for c in C((1, 1), [rfe + "test_timestep_encoding"]):
        ts_embed(c, 40, 256, F32, EMB)
        rec(
            c,
            "ttnn.typecast",
            TU + "test_embeddings.py",
            [T([40, 1, 1, 256], F32)],
            {"dtype": dt(BF16)},
            [T([40, 1, 1, 256])],
        )
    for c in C((1, 1), [rfe + "test_timestep_embedding"]):
        for B, i, d in ((1, 256, 2432), (2, 256, 1536), (1, 128, 1024)):
            linear_(c, [B, 1, 1, i], i, d, notes="linear_1")
            rec(c, "ttnn.silu", EMB + ":105", [T([B, 1, 1, d])], {}, [T([B, 1, 1, d])])
            linear_(c, [B, 1, 1, d], d, d, notes="linear_2")
    for c in C((1, 1), [rfe + "test_pixart_alpha_text_projection"]):
        for B, i, d in ((1, 2048, 2432), (2, 1152, 1536), (1, 512, 1024)):
            linear_(c, [B, 1, 1, i], i, d, notes="linear_1")
            rec(c, "ttnn.silu", EMB, [T([B, 1, 1, d])], {}, [T([B, 1, 1, d])])
            linear_(c, [B, 1, 1, d], d, d, notes="linear_2")
    for c in C((1, 1), [rfe + "test_sd35_combined_timestep_text_projection_embeddings"]):
        for B, d, pd in ((1, 2432, 2048), (2, 1536, 1152), (1, 1024, 768)):
            ts_embed(c, B, 256, BF16, EMB)
            linear_(c, [B, 1, 1, 256], 256, d, notes="timestep linear_1")
            rec(c, "ttnn.silu", EMB, [T([B, 1, 1, d])], {}, [T([B, 1, 1, d])])
            linear_(c, [B, 1, 1, d], d, d, notes="timestep linear_2 / text linear_2")
            linear_(c, [B, 1, 1, pd], pd, d, notes="text linear_1")
            rec(c, "ttnn.add", EMB, [T([B, 1, 1, d]), T([B, 1, 1, d])], {}, [T([B, 1, 1, d])])
    for c in C((1, 1), [rfe + "test_flux_combined_timestep_guidance_text_projection_embeddings"]):
        B, d, pd = 10, 3072, 768
        ts_embed(c, B, 256, F32, EMB)
        for nm in ("timestep", "guidance"):
            linear_(c, [B, 1, 1, 256], 256, d, xdtype=F32, notes=f"{nm} linear_1")
            linear_(c, [B, 1, 1, d], d, d, notes=f"{nm} linear_2")
        rec(c, "ttnn.silu", EMB, [T([B, 1, 1, d])], {}, [T([B, 1, 1, d])])
        linear_(c, [B, 1, 1, pd], pd, d, notes="text linear_1")
        rec(c, "ttnn.add", EMB, [T([B, 1, 1, d]), T([B, 1, 1, d])], {}, [T([B, 1, 1, d])], notes="x2")
    for c in C((1, 1), [rfe + "test_wan_patch_embed"]):
        for rows, K, N in ((32760, 64, 5120), (24800, 64, 5120), (2048, 96, 3072)):
            rec(
                c,
                "ttnn.experimental.minimal_matmul",
                EMB,
                [],
                {
                    "input_tensor": T([1, 1, rows, K]),
                    "weight_tensor": T([K, N]),
                    "bias_tensor": T([1, N]),
                    "config": mm_cfg(c, rows, K, N),
                    "compute_kernel_config": ckc("HiFi4", False, True, False),
                },
                [T([1, 1, rows, N])],
                notes="Conv3d-as-matmul patch embed",
            )
    for mesh in ((1, 1), (1, 2)):
        for c in C(mesh, [rfe + "test_embedding"]):
            for w in (3584, 1792):
                rec(
                    c,
                    "ttnn.embedding",
                    EMB + ":646",
                    [T([2, 512], U32, RM), T([152064, w], BF16, RM)],
                    {"layout": lay(TILE)},
                    [T([2, 512, w])],
                    notes="vocab-parallel width per device",
                )
    # ---------------- test_rope (Qwen3-VL mrope, 1x1)
    for c in C((1, 1), [TU + "test_rope.py::test_mrope"]):
        S_all = (24, 17, 16, 9, 15, 10, 1054, 2067)
        rec(
            c,
            "ttnn.arange",
            "models/tt_dit/blocks/rope.py",
            [lit(0), lit(64)],
            {"dtype": dt(F32), "layout": lay(TILE)},
            [T([64], F32)],
            confidence="resolved",
        )
        rec(c, "ttnn.multiply", "models/tt_dit/blocks/rope.py", [T([64], F32), lit(-2 / 128)], {}, [T([64], F32)])
        rec(c, "ttnn.pow", "models/tt_dit/blocks/rope.py", [lit("theta"), T([64], F32)], {}, [T([64], F32)])
        for opn in ("ttnn.remainder", "ttnn.eq", "ttnn.lt", "ttnn.ge", "ttnn.logical_and", "ttnn.add", "ttnn.rsub"):
            rec(
                c,
                opn,
                "models/tt_dit/blocks/rope.py",
                [T([64], F32), T([64], F32)] if opn == "ttnn.logical_and" else [T([64], F32), lit("scalar")],
                {},
                [T([64], F32)],
                notes="axis-section mask (chunked/interleaved)",
            )
        rec(c, "ttnn.multiply", "models/tt_dit/blocks/rope.py", [T([64], F32), T([64], F32)], {}, [T([64], F32)])
        unsq(c, [64], 0, "models/tt_dit/blocks/rope.py", dtype=F32)
        for S in S_all:
            unsq(c, [1, S], 2, "models/tt_dit/blocks/rope.py", dtype=F32)
            rec(
                c,
                "ttnn.multiply",
                "models/tt_dit/blocks/rope.py",
                [T([1, S, 1], F32), T([1, 64], F32)],
                {},
                [T([1, S, 64], F32)],
                notes="x3 axes",
            )
            rec(
                c,
                "ttnn.add",
                "models/tt_dit/blocks/rope.py",
                [T([1, S, 64], F32), T([1, S, 64], F32)],
                {},
                [T([1, S, 64], F32)],
            )
            rec(
                c,
                "ttnn.concat",
                "models/tt_dit/blocks/rope.py",
                [TL(T([1, S, 64], F32), T([1, S, 64], F32))],
                {"dim": lit(-1)},
                [T([1, S, 128], F32)],
            )
            for o in ("ttnn.cos", "ttnn.sin"):
                rec(c, o, "models/tt_dit/blocks/rope.py", [T([1, S, 128], F32)], {}, [T([1, S, 128], F32)])
    # ---------------- test_module
    for c in C((1, 1), [TU + "test_module.py::test_save_and_load"]):
        linear_(c, [1, 10], 10, 20, notes="input is rank-1 [10] in test; recorded as [1,10]")
        rec(c, "ttnn.silu", TU + "test_module.py", [T([20])], {}, [T([20])])
        linear_(c, [1, 20], 20, 30)
    for c in C((2, 2), [TU + "test_module.py::test_shard_and_gather"], sku="qb2"):
        for shp in ([512, 256], [512, 128]):
            reshape(c, shp, [1, 1] + shp, "models/tt_dit/layers/module.py")
            rec(
                c,
                "ttnn.mesh_partition",
                "models/tt_dit/layers/module.py",
                [T([1, 1] + shp), lit(2)],
                {"cluster_axis": lit(1)},
                [T([1, 1, shp[0] // 2, shp[1]])],
                multi_device=True,
                ccl=ccl_block(c, 1, 2),
            )
            reshape(c, [1, 1, shp[0] // 2, shp[1]], [shp[0] // 2, shp[1]], "models/tt_dit/layers/module.py")
            all_gather(c, [shp[0] // 2, shp[1]], 0, 1, persistent=False, hyper=False)
    # ---------------- test_tensor_utils
    TT = "models/tt_dit/utils/tensor.py"
    for c in C((1, 1), [TU + "test_tensor_utils.py"]):
        rec(c, "ttnn.fill", TT, [T([32, 32]), lit(10)], {}, [T([32, 32])])
        rec(c, "ttnn.fill", TT, [T([5]), lit(2)], {}, [T([5])])
        rec(c, "ttnn.cumsum", TT, [T([5]), lit(0)], {}, [T([5])])
        rec(c, "ttnn.add", TT, [T([5]), lit(8)], {}, [T([5])])
        for dtp, n in ((U32, 77), (I32, 8)):
            rec(c, "ttnn.fill", TT, [T([n], dtp), lit(1)], {}, [T([n], dtp)])
            rec(c, "ttnn.cumsum", TT, [T([n], dtp), lit(0)], {}, [T([n], dtp)])
            rec(c, "ttnn.subtract", TT, [T([n], dtp), lit(1)], {}, [T([n], dtp)])
        for a, p, o in (
            ([2, 32, 64], [[0, 2], [0, 0], [0, 0]], [4, 32, 64]),
            ([2, 32, 64], [[0, 0], [0, 3], [0, 0]], [2, 35, 64]),
            ([2, 2, 2, 32, 64], [[0, 0]] * 3 + [[0, 2], [0, 0]], [2, 2, 2, 34, 64]),
            ([2, 2, 2, 32, 64], [[0, 0]] * 4 + [[0, 4]], [2, 2, 2, 32, 68]),
            ([1, 8, 32, 64], [[0, 0], [0, 8], [0, 0], [0, 0]], [1, 16, 32, 64]),
            ([2, 4, 32, 64], [[0, 0], [0, 6], [0, 0], [0, 0]], [2, 10, 32, 64]),
        ):
            rec(c, "ttnn.pad", TT, [T(a), lit(p), lit(0.0)], {}, [T(o)])
        for a, b in (
            ([2, 2, 2, 32, 64], [1, 8, 32, 64]),
            ([1, 16, 32, 64], [4, 2, 2, 32, 64]),
            ([2, 2, 2, 32, 64], [2, 4, 32, 64]),
            ([2, 10, 32, 64], [2, 5, 2, 32, 64]),
        ):
            reshape(c, a, b, TT)
        rec(c, "ttnn.fill", TT, [T([64, 64], BF8.replace("8", "4")), lit(1.0)], {}, [T([64, 64], "BFLOAT4_B")])
        for o in ("ttnn.tril", "ttnn.triu"):
            for d in (0, 1, -1):
                rec(c, o, TT, [T([64, 64], "BFLOAT4_B")], {"diagonal": lit(d)}, [T([64, 64], "BFLOAT4_B")])
        rec(c, "ttnn.multiply", TT, [T([1, 1, 64, 64]), T([64, 64], "BFLOAT4_B")], {}, [T([1, 1, 64, 64])])
        rec(c, "ttnn.multiply", TT, [T([1, 1, 64, 64]), lit(2.0)], {}, [T([1, 1, 64, 64])])
    # ---------------- test_dit_rmsnorm_local
    for c in C((1, 1), [TU + "test_dit_rmsnorm_local.py::test_dit_rmsnorm_local"]):
        for H in (32, 64):
            rec(
                c,
                "ttnn.experimental.dit_fused_distributed_rmsnorm",
                "models/tt_dit/layers/normalization.py:296",
                [T([1, H, 1824, 64]), lit(None)],
                {
                    "num_heads_per_device": lit(1),
                    "per_head_norm": lit(False),
                    "epsilon": lit(1e-6),
                    "weight": T([1, 64]),
                    "compute_kernel_config": NORM_CKC,
                    "transformation_mat": T([1, 1, 32, 32]),
                    "rope_cos": T([1, 1, 1824, 64], F32),
                    "rope_sin": T([1, 1, 1824, 64], F32),
                },
                [T([1, H, 1824, 64])],
                notes="local (axis None) path, fused RoPE",
            )
    # ---------------- test_ring_joint_attention (QB2 2x2, Linear, 2 links, ring over axis 0)
    shapes = {
        "wan720": (40, 75600, 0, 128),
        "wan480": (40, 32760, 0, 128),
        "mochi": (24, 44520, 118, 128),
        "flux": (24, 4096, 512, 128),
        "sd35": (38, 4096, 333, 64),
    }
    dit_chunks = {
        "wan720": (128, 512),
        "wan480": (128, 512),
        "mochi": (128, 512),
        "flux": (128, 512),
        "sd35": (256, 512),
    }

    def rj(c, nm, qc, kc, mb):
        nh, N, J, d = shapes[nm]
        H = nh // 2
        Np = -(-N // 64) * 64 if nm != "wan480" else 32768
        S = Np // 2
        rec(
            c,
            "ttnn.transformer.ring_joint_scaled_dot_product_attention",
            "models/tt_dit/tests/unit/test_ring_joint_attention.py",
            [T([1, H, S, d]), T([1, H, S, d]), T([1, H, S, d]), T([1, H, J, d]), T([1, H, J, d]), T([1, H, J, d])],
            {
                "joint_strategy": lit("rear"),
                "logical_n": lit(N),
                "program_config": cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=[12, 9],
                    q_chunk_size=qc,
                    k_chunk_size=kc,
                    exp_approx_mode=False,
                    min_blocked_pack_tiles=mb,
                ),
                "compute_kernel_config": SDPA_RJ,
                "dim": lit(2),
                "num_links": lit(2),
                "cluster_axis": lit(0),
                "topology": lit("Linear"),
                "ccl_core_grid_offset": lit([0, 9]),
                "persistent_output_buffer_k": lit("persistent"),
                "persistent_output_buffer_v": lit("persistent"),
            },
            [T([1, H, S, d]), T([1, H, J, d]), T([1, H, S, 32], F32)],
            multi_device=True,
            ccl=ccl_block(c, 0, 2),
            notes="ring over 2 devices on axis 0; heads TP over axis 1",
        )

    for c in C(
        (2, 2),
        [TU + "test_ring_joint_attention.py::test_ring_joint_sdpa[bh_qb_ge]"],
        sku="qb2",
        links=2,
        topology="Linear",
    ):
        for nm in shapes:
            for qc in (64, 128, 256):
                for kc in (64, 128, 256, 512):
                    rj(c, nm, qc, kc, None)
    for c in C(
        (2, 2),
        [TU + "test_ring_joint_attention.py::test_ring_joint_sdpa_dit_bh_qb_ge"],
        sku="qb2",
        links=2,
        topology="Linear",
    ):
        for nm, (qc, kc) in dit_chunks.items():
            rj(c, nm, qc, kc, 2)
    for c in C(
        (2, 2),
        [TU + "test_ring_joint_attention.py::test_ring_joint_sdpa_min_blocked_pack_tiles[bh_qb_ge]"],
        sku="qb2",
        links=2,
        topology="Linear",
    ):
        for qc, kc in ((256, 512), (256, 256), (128, 512)):
            for mb in (None, 2):
                rj(c, "flux", qc, kc, mb)
    note(
        "dit-common unit tests: wh_n150 runs only 1x1 params; bh_quietbox_2 (4 BH) runs 1x1, and 1x2/2x1 submeshes "
        "for tests without require_exact_physical_num_devices (test_linear, test_feedforward, test_embedding), 2x2 "
        "for exact-4 tests. Col/Row-parallel tests use CCLManager Linear, 1 link. ring_joint_attention: only bh_qb_ge "
        "(2x2, Linear, 2 links) params run on QB2; full q/k chunk sweep recorded. Skipped on both SKUs (mesh/arch "
        "params unavailable): test_exp_ring_joint_attention, test_distributed_rmsnorm_fused, test_dit_rmsnorm_tilerow, "
        "test_fast_device_to_host. Host-only (no device ops): test_dbcache, test_sdpa_min_blocked_pack_tiles_callers, "
        "audio_pack, hf_local_mirror, ltx_ci_quality, ltx_lora_asset, ltx_traced_default, ltx_weight_cache_subfolder, "
        "minimax_h3_adapter_settings/hyperflow/weights, observability, residency, torch_threads, tracer_registry, "
        "vbench_*. Device-touching unit files NOT assigned here (untraced): audio_tap_path, cache_verify, "
        "lora_promote, qwen3vl_dynamic_length, solvers, tap_sweep_lifetime."
    )
    skip(
        "ttnn.experimental.dit_rmsnorm_create_stats_buffer / allocate_tensor_on_device",
        TU + "test_dit_rmsnorm_local.py",
        "allocation helpers, not compute ops",
    )
    skip(
        "ttnn.generic_op",
        "models/tt_dit/layers/block_topk_routing.py:607; models/tt_dit/models/transformers/minimax_h3/vsa_prepass.py",
        "generic_op custom programs (VSA routing / SOL prepass) are not recorded per brief",
    )
