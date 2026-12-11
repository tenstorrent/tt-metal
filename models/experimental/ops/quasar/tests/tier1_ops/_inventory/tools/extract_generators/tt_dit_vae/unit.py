# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""models/tt_dit/tests/unit/{test_conv2d,test_conv3d,test_normalization,test_planar_concat}.py per-device trace."""
import math
from common import *
from flux2 import SLICE, nvc_of, gn_grid, tile_span

U = "models/tt_dit/tests/unit/"
CV = "models/tt_dit/layers/conv2d.py"
NM = "models/tt_dit/layers/normalization.py"
CFG = "models/tt_dit/parallel/config.py"
CONV_CKC = ckc("HiFi4", False, True, False)
N4 = ckc("HiFi4", False, True, False)


def C(mesh, skus, arch, rf):
    return Ctx(["dit-common"], mesh, skus, arch, rf, phase="unit", links=1, topology="Linear")


def vae_ag(c, x, axis, src, barrier=True):
    b, h, w, ch = x
    n = c.mesh[axis]
    if n == 1:
        return x
    flat = [b, 1, h * w, ch] if h != 1 else x
    if h != 1:
        rec(c, "ttnn.reshape", CFG + ":190", [T(x), lit(flat)], {}, [T(flat)])
    o = list(flat)
    o[3] *= n
    rec(
        c,
        "ttnn.experimental.all_gather_async",
        src + " -> " + CFG + ":208",
        [T(flat)],
        {
            "dim": lit(3),
            "num_links": lit(1),
            "topology": lit("Linear"),
            "cluster_axis": lit(axis),
            "num_workers_per_link": lit(4),
            "chunks_per_sync": lit(80),
            "num_buffers_per_channel": lit(4),
            "persistent_output_buffer": None,
            "barrier_semaphore": lit("ccl barrier semaphore") if barrier else None,
        },
        [T(o)],
        multi_device=True,
        ccl={"cluster_axis": axis, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": n},
        notes="vae_all_gather",
    )
    full = [b, h, w, ch * n]
    if h != 1:
        rec(c, "ttnn.reshape", CFG + ":225", [T(o), lit(full)], {}, [T(full)])
    return full


def conv2d(c, x, cin, cout, in_ax=None, out_ax=None, slice_extra=None, src=CV):
    """layers/conv2d.py Conv2d.forward (3x3, pad (1,1), stride 1, config_tensors_in_dram False)."""
    b, h, w, ch = x
    ina = c.mesh[in_ax] if in_ax is not None else 1
    outa = c.mesh[out_ax] if out_ax is not None else 1
    if in_ax is None and outa != 1 and ch == cin // outa:
        x = vae_ag(c, x, out_ax, CV + ":529")
    table = dict(SLICE["slice_params"].get(tuple(c.mesh), SLICE["slice_default"]))
    if slice_extra:
        table.update(slice_extra)
    ns = table.get((h, w, cin, cout))
    slc = cfg("Conv2dSliceConfig", num_slices=ns, slice_type="Conv2dDRAMSliceWidth") if ns else None
    cin_d, cout_d = cin // ina, cout // outa
    cc = cfg("Conv2dConfig", act_block_h_override=32, weights_dtype=BF16, config_tensors_in_dram=False)
    base = {
        "in_channels": lit(cin_d),
        "out_channels": lit(cout_d),
        "batch_size": lit(b),
        "input_height": lit(h),
        "input_width": lit(w),
        "kernel_size": lit([3, 3]),
        "stride": lit([1, 1]),
        "padding": lit([1, 1]),
        "dilation": lit([1, 1]),
        "groups": lit(1),
        "conv_config": cc,
    }
    rec(
        c,
        "ttnn.prepare_conv_weights",
        CV + ":572",
        [],
        dict(
            base,
            weight_tensor=T([cout_d, cin_d, 3, 3], BF16, RM, mem(buffer="HOST")),
            weights_format=lit("OIHW"),
            input_memory_config=M(DRAM),
            input_layout=lay(TILE),
            has_bias=lit(True),
            input_dtype=dt(BF16),
            slice_config=slc,
        ),
        [lit("prepared weight")],
        phase="setup",
    )
    rec(
        c,
        "ttnn.prepare_conv_bias",
        CV + ":584",
        [],
        dict(
            base,
            bias_tensor=T([1, 1, 1, cout_d], BF16, RM, mem(buffer="HOST")),
            input_memory_config=M(DRAM),
            input_layout=lay(TILE),
            input_dtype=dt(BF16),
        ),
        [lit("prepared bias")],
        phase="setup",
    )
    yf = [1, 1, b * h * w, cout_d]
    rec(
        c,
        "ttnn.conv2d",
        CV + ":594",
        [],
        dict(
            base,
            input_tensor=T(x),
            weight_tensor=lit("prepared"),
            bias_tensor=lit("prepared"),
            compute_config=CONV_CKC,
            slice_config=slc,
            return_output_dim=lit(True),
            return_weights_and_bias=lit(True),
        ),
        [T(yf)],
        notes=f"slice table (h,w,Cin,Cout)=({h},{w},{cin},{cout}) -> {ns}",
    )
    y = [b, h, w, cout_d]
    rec(c, "ttnn.reshape", CV + ":626", [T(yf), lit(y)], {}, [T(y)])
    if in_ax is not None and ina > 1:
        o = [b, h, w, cout // ina]
        rec(
            c,
            "ttnn.experimental.reduce_scatter_minimal_async",
            CV + ":629 -> models/tt_dit/parallel/manager.py:973",
            [T(y)],
            {
                "dim": lit(3),
                "num_links": lit(1),
                "memory_config": M(DRAM),
                "topology": lit("Linear"),
                "cluster_axis": lit(in_ax),
                "chunks_per_sync": lit(2),
                "num_workers_per_link": lit(2),
                "num_buffers_per_channel": lit(2),
                "persistent_output_buffers": lit("ping-pong persistent"),
            },
            [T(o)],
            multi_device=True,
            ccl={"cluster_axis": in_ax, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": ina},
        )
        y = o
    return y


def do_conv2d():
    qb = ["bh_quietbox_2"]
    rows = [
        (1, 128, 128, 16, 512, False, 1),
        (1, 128, 128, 512, 512, True, 1),
        (1, 256, 256, 512, 512, True, 1),
        (1, 512, 512, 512, 512, True, 1),
        (1, 512, 512, 512, 256, True, 1),
        (1, 512, 512, 256, 256, True, 1),
        (1, 1024, 1024, 256, 256, True, 1),
        (1, 1024, 1024, 256, 128, True, 1),
        (1, 1024, 1024, 128, 128, True, 1),
        (1, 1024, 1024, 128, 3, False, None),
    ]
    c = C([1, 4], qb, "bh", [U + "test_conv2d.py::test_conv2d"])
    for b, h, w, ci, co, sh, ax in rows:
        x = [b, h, w, ci // 4 if sh else ci]
        y = conv2d(c, x, ci, co, out_ax=ax)
        if ax is not None:
            vae_ag(c, y, ax, U + "test_conv2d.py:93")
    c = C([1, 4], qb, "bh", [U + "test_conv2d.py::test_conv2d_input_parallel"])
    for b, h, w, ci, co, _, _ in rows[:-1]:
        y = conv2d(c, [b, h, w, ci // 4], ci, co, in_ax=1)
        vae_ag(c, y, 1, U + "test_conv2d.py:171")
    c = C([1, 4], qb, "bh", [U + "test_conv2d.py::test_conv2d_input_size_change"])
    for ci, co, sa, sb, extra in ((256, 128, (1024, 1024), (720, 1280), 40), (512, 512, (128, 128), (256, 256), None)):
        ex = {(sb[0], sb[1], ci, co): extra} if extra else None
        for h, w in (sa, sb):
            y = conv2d(c, [1, h, w, ci // 4], ci, co, out_ax=1, slice_extra=ex)
            vae_ag(c, y, 1, U + "test_conv2d.py:228")


def do_conv3d():
    c = C(
        [1, 1],
        ["wh_n150", "bh_quietbox_2"],
        "wh",
        [U + "test_conv3d.py::test_context_parallel_conv3d_forward_noshard[768]"],
    )
    L3 = "models/tt_dit/layers/conv3d.py"
    x = [1, 28, 60, 106, 768]
    rec(
        c,
        "ttnn.experimental.prepare_conv3d_weights",
        L3 + ":143",
        [],
        {"weight_tensor": T([768, 768, 3, 3, 3], BF16, TILE, mem(buffer="HOST")), "C_in_block": lit(128)},
        [T([27 * 768, 768])],
        phase="setup",
        notes="from_torch on host (no device) then prepared on device",
    )
    rec(c, "ttnn.to_layout", U + "test_conv3d.py:93", [T(x), lay(RM)], {}, [T(x, BF16, RM)])
    ff = [1, 1, 60, 106, 768]
    rec(c, "ttnn.Tensor.__getitem__", L3 + ":156", [T(x, BF16, RM), lit("[:, 0:1]")], {}, [T(ff, BF16, RM)])
    xp = [1, 30, 60, 106, 768]
    rec(
        c,
        "ttnn.concat",
        L3 + ":157",
        [TL(T(ff, BF16, RM), T(ff, BF16, RM), T(x, BF16, RM)), lit(1)],
        {},
        [T(xp, BF16, RM)],
        notes="causal replicate pad front 2",
    )
    rec(
        c,
        "ttnn.experimental.conv3d",
        L3 + ":196",
        [],
        {
            "input_tensor": T(xp, BF16, RM),
            "weight_tensor": T([27 * 768, 768]),
            "bias_tensor": T([1, 768]),
            "config": cfg(
                "Conv3dConfig",
                weights_dtype=BF16,
                output_layout="ROW_MAJOR",
                C_in_block=128,
                C_out_block=96,
                T_out_block=1,
                H_out_block=2,
                W_out_block=16,
                compute_with_storage_grid_size="device grid",
            ),
            "output_channels": lit(768),
            "kernel_size": lit([3, 3, 3]),
            "stride": lit([1, 1, 1]),
            "padding": lit([0, 1, 1]),
            "padding_mode": lit("replicate"),
            "dtype": dt(BF16),
            "groups": lit(1),
            "compute_kernel_config": ckc("HiFi2", False, True, False),
        },
        [T([1, 28, 60, 106, 768], BF16, RM)],
        notes="ContextParallelConv3d (Mochi VAE), no sharding; blocking from layers/conv3d.py shape_to_blocking[768]",
    )
    skip(
        "ttnn.experimental.conv3d",
        U + "test_conv3d.py::test_context_parallel_conv3d_forward",
        "pytest.mark.skip (test busted)",
    )


def do_norm():
    T_ = U + "test_normalization.py"
    for mesh, skus in (
        ([1, 1], ["wh_n150", "bh_quietbox_2"]),
        ([1, 2], ["bh_quietbox_2"]),
        ([2, 1], ["bh_quietbox_2"]),
    ):
        arch = "wh" if mesh == [1, 1] else "bh"
        c = C(mesh, skus, arch, [T_ + "::test_rmsnorm", T_ + "::test_layernorm"])
        for s in ((1, 38, 4096, 64), (1, 38, 333, 64)):
            rec(
                c,
                "ttnn.experimental.dit_rms_norm_unary_fused",
                NM + ":67",
                [T(s)],
                {
                    "weight": T([1, 64]),
                    "bias": None,
                    "epsilon": lit(1e-5),
                    "program_config": None,
                    "compute_kernel_config": None,
                    "activation": None,
                },
                [T(s)],
                notes="RMSNorm affine, replicated input",
            )
        for s, rmw in (((1, 1, 4096, 2432), False), ((1, 1, 333, 2432), False), ((1, 1, 22528, 3072), True)):
            d = s[-1]
            wsh = [d // 32, 32] if rmw else [1, d]
            wl = RM if rmw else TILE
            rec(
                c,
                "ttnn.layer_norm",
                NM + ":166",
                [T(s)],
                {"weight": T(wsh, BF16, wl), "bias": None, "epsilon": lit(1e-5), "compute_kernel_config": N4},
                [T(s)],
                notes="LayerNorm" + (" row-major weight workaround" if rmw else ""),
            )
    # distributed rms norm: require_exact -> only 2x2 meshes on QB
    for ax in (0, 1):
        c = C([2, 2], ["bh_quietbox_2"], "bh", [f"{T_}::test_distributed_rms_norm[2x2_{ax}]"])
        for s in ((1, 1, 4096, 2432), (1, 1, 333, 2432), (1, 1, 32768, 384)):
            sl = list(s)
            sl[-1] //= 2
            for aff in (True, False):
                dist_rmsnorm(
                    c,
                    sl,
                    ax,
                    eps=1e-5,
                    weight=T([1, sl[-1]]) if aff else None,
                    src=NM + ":296",
                    notes="DistributedRMSNorm (C sharded on mesh_axis)",
                )
    # distributed layernorm: tp1 (1x1 any) + tp4 (1x4 QB)
    for mesh, skus, ax, arch in (([1, 1], ["wh_n150", "bh_quietbox_2"], 0, "wh"), ([1, 4], ["bh_quietbox_2"], 1, "bh")):
        c = C(mesh, skus, arch, [f"{T_}::test_distributed_layernorm[tp{mesh[1]}_axis{ax}]"])
        n = mesh[ax]
        for D in (1920, 2048, 2432, 3072, 5120):
            for bsz, L in ((1, 512), (1, 2048), (1, 4096), (1, 9472), (2, 334), (2, 4100)):
                s = [1, bsz, L, D // n]
                for mode in ("none", "static", "dynamic"):
                    w = T([1, D // n]) if mode == "static" else (T([1, 1, D // n]) if mode == "dynamic" else None)
                    rec(
                        c,
                        "ttnn.experimental.dit_fused_distributed_layernorm",
                        NM + ":458",
                        [T(s), lit(ax)],
                        {
                            "topology": lit("Linear"),
                            "epsilon": lit(1e-5),
                            "weight": w,
                            "bias": w,
                            "compute_kernel_config": N4,
                            "num_preferred_links": lit(1),
                            "reciprocals": T([1, 1, 1, D // n], F32, RM),
                            "dtype": None,
                            "persistent_output_buffer": lit("stats buffer (create_stats_buffer)"),
                        },
                        [T(s)],
                        multi_device=n > 1,
                        ccl=ccl_block(c, ax, 3) if n > 1 else None,
                        notes=f"DistributedLayerNorm {mode} affine; dynamic weight shape assumed [1,1,D/tp]",
                    )
    # group norm (1,4) QB
    c = C([1, 4], ["bh_quietbox_2"], "bh", [f"{T_}::test_group_norm"])
    for ax in (1, None):
        tpn = 4 if ax is not None else 1
        for G, (b, ch, h, w) in (
            (32, (1, 512, 128, 128)),
            (32, (1, 512, 256, 256)),
            (32, (1, 512, 512, 512)),
            (32, (1, 256, 512, 512)),
            (32, (1, 256, 1024, 1024)),
            (8, (1, 64, 1024, 1024)),
            (32, (1, 512, 169, 96)),
            (32, (2, 256, 35, 96)),
        ):
            Cl = ch // tpn
            Cp = -(-Cl // 32) * 32
            Gp = G // tpn * Cp // Cl
            nvc = nvc_of(8, Gp, Cp)
            grid = gn_grid(8, 8, Cp, Gp, nvc, b * math.ceil(h * w / 32) * 32, b)
            x4 = [b, 1, h * w, Cl]
            rec(c, "ttnn.reshape", NM + ":727", [T([b, h, w, Cl]), lit(x4)], {}, [T(x4)])
            wsh = [1, 1, math.ceil(Cp // nvc / 32) * nvc, 32]
            msk = [1, Gp, 32, 32 * tile_span(Cp, Cp // Gp)]
            rec(
                c,
                "ttnn.group_norm",
                NM + ":741",
                [T(x4)],
                {
                    "weight": T(wsh, BF16, RM),
                    "bias": T(wsh, BF16, RM),
                    "input_mask": T(msk),
                    "num_groups": lit(Gp),
                    "epsilon": lit(1e-5),
                    "core_grid": lit(grid),
                    "inplace": lit(False),
                    "num_out_blocks": lit(-1),
                    "output_layout": lay(TILE),
                },
                [T(x4)],
                notes=f"GroupNorm mesh_axis={ax}; nvc={nvc}",
            )
            rec(c, "ttnn.reshape", NM + ":742", [T(x4), lit([b, h, w, Cl])], {}, [T([b, h, w, Cl])])
    # distributed group norm (fused): local 1x1 + sp4_axis1 (1,4) on QB
    for mesh, skus, arch, ax in (([1, 1], ["wh_n150", "bh_quietbox_2"], "wh", 1), ([1, 4], ["bh_quietbox_2"], "bh", 1)):
        c = C(
            mesh,
            skus,
            arch,
            [f"{T_}::test_distributed_group_norm", f"{T_}::test_distributed_group_norm_program_cache_hit"],
        )
        n = mesh[ax]
        for G, (b, ch, h, w) in ((32, (1, 128, 64, 64)), (32, (1, 256, 128, 128)), (8, (1, 64, 64, 64))):
            hl = h // n
            x4 = [b, 1, hl * w, ch]
            rec(c, "ttnn.reshape", NM + ":932", [T([b, hl, w, ch]), lit(x4)], {}, [T(x4)])
            wsh = [1, 1, math.ceil(ch / 32), 32]
            msk = [1, G, 32, 32 * tile_span(ch, ch // G)]
            if n > 1:
                rec(
                    c,
                    "ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer",
                    NM + ":941",
                    [T(x4), lit(G), lit(ax)],
                    {},
                    [lit("stats buffer")],
                    phase="setup",
                )
            for act in (None, "silu"):
                rec(
                    c,
                    "ttnn.experimental.dit_fused_distributed_groupnorm",
                    NM + ":951",
                    [T(x4)],
                    {
                        "num_groups": lit(G),
                        "epsilon": lit(1e-5),
                        "cluster_axis": lit(ax),
                        "topology": lit("Linear"),
                        "input_mask": T(msk),
                        "weight": T(wsh, BF16, RM),
                        "bias": T(wsh, BF16, RM),
                        "persistent_output_buffer": lit("stats buffer") if n > 1 else None,
                        "compute_kernel_config": None,
                        "activation": lit(act) if act else None,
                    },
                    [T(x4)],
                    multi_device=n > 1,
                    ccl={"cluster_axis": ax, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": n}
                    if n > 1
                    else None,
                    notes="DistributedGroupNorm fused path (H sharded on cluster_axis); eps assumed torch default 1e-5",
                )
            rec(c, "ttnn.reshape", NM + ":966", [T(x4), lit([b, hl, w, ch])], {}, [T([b, hl, w, ch])])
    note(
        "test_normalization: require_exact_physical_num_devices filters to (1,1) any SKU, (1,4)/(2,2) on QB; (1,2)/"
        "(2,1)/(2,4)/(4,2)/(1,8)/(4,8) params never run on wh_n150/bh_quietbox_2. Host-only grid-helper tests have no "
        "device ops. Distributed norms' eps = torch module default (1e-5) via from_torch/ctor default."
    )


def do_planar():
    T_ = U + "test_planar_concat.py::test_fast_device_to_host_yuv_reads_back_any_frame_count"
    for mesh, skus, arch in (
        ([1, 1], ["wh_n150", "bh_quietbox_2"], "wh"),
        ([1, 2], ["bh_quietbox_2"], "bh"),
        ([2, 1], ["bh_quietbox_2"], "bh"),
    ):
        c = C(mesh, skus, arch, [T_])
        Y = "models/tt_dit/utils/yuv_d2h.py"
        for F in (32, 33, 153):
            full = [1, 3, F, 32, 64]
            p1 = [1, 3, F, 32 // mesh[0], 64]
            p2 = [1, 3, F, 32 // mesh[0], 64 // mesh[1]]
            if mesh[0] > 1 or True:
                rec(
                    c,
                    "ttnn.mesh_partition",
                    U + "test_planar_concat.py:208",
                    [T(full, BF16, RM)],
                    {"dim": lit(3), "cluster_axis": lit(0)},
                    [T(p1, BF16, RM)],
                    multi_device=mesh[0] > 1,
                )
                rec(
                    c,
                    "ttnn.mesh_partition",
                    U + "test_planar_concat.py:209",
                    [T(p1, BF16, RM)],
                    {"dim": lit(4), "cluster_axis": lit(1)},
                    [T(p2, BF16, RM)],
                    multi_device=mesh[1] > 1,
                )
            for src, shp, wide in (
                (Y + ":466 (fast_device_to_host_yuv)", p2, F <= 32),
                (Y + ":592 (replicated_to_host_yuv)", p2, None),
            ):
                h, w = shp[3], shp[4]
                pr = [1, 3, h, w, F]
                rec(c, "ttnn.permute", src, [T(shp, BF16, RM), lit([0, 1, 3, 4, 2])], {}, [T(pr, BF16, RM)])
                ch = [3, h, w, F]
                rec(c, "ttnn.reshape", src, [T(pr, BF16, RM), lit(ch)], {}, [T(ch, BF16, RM)])
                rec(
                    c,
                    "ttnn.experimental.rgb_to_yuv",
                    src,
                    [T(ch, BF16, RM)],
                    {"coefficients": lit("BT.601 limited"), "wide_rows": lit(wide) if wide is not None else None},
                    [
                        T([1, h, w, F], "UINT8", RM),
                        T([1, h // 2, w // 2, F], "UINT8", RM),
                        T([1, h // 2, w // 2, F], "UINT8", RM),
                    ],
                    notes="output shapes inferred from planar_concat CHWT shard layout",
                )
            # replicated_to_host_yuv partitions the replicated tensor itself (same mesh_partition shapes)
    note(
        "test_planar_concat: all tests except test_fast_device_to_host_yuv_reads_back_any_frame_count are host-only "
        "(numpy / C++ planar_concat). mesh_partition on a 1-sized axis recorded as single-device."
    )


def run():
    do_conv2d()
    do_conv3d()
    do_norm()
    do_planar()
