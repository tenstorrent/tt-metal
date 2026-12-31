# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json

OUT = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/resnet50.json"
M = "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resnet50.py"
L = "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resnet50_large.py"
EX = "models/tt_cnn/tt/executor.py"
R = "models/demos/vision/classification/resnet50"


def mem(layout="INTERLEAVED", buffer="L1", grid=None, shape=None, orient="ROW_MAJOR"):
    return {
        "layout": layout,
        "buffer": buffer,
        "shard": None if grid is None else {"grid": grid, "shape": shape, "orientation": orient},
    }


def T(shape, dtype="BFLOAT8_B", layout="TILE", m=None):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": m}


def lit(v):
    return {"k": "lit", "v": v}


def M_(m):
    d = dict(m)
    d["k"] = "mem"
    return d


def cfg(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


def dt(v):
    return {"k": "dtype", "v": v}


def HOST(shape, dtype="FLOAT32"):
    return T(shape, dtype, "ROW_MAJOR", None)


G64 = [[0, 0, 7, 7]]
G56 = [[0, 0, 7, 6]]
G48 = [[0, 0, 5, 7]]


def HS(grid, sh):
    return mem("HEIGHT_SHARDED", "L1", grid, sh)


def BS(grid, sh):
    return mem("BLOCK_SHARDED", "L1", grid, sh)


def WS(grid, sh):
    return mem("WIDTH_SHARDED", "L1", grid, sh)


DRAM = mem("INTERLEAVED", "DRAM")
L1I = mem("INTERLEAVED", "L1")


def ckc(fid="LoFi", approx=True, fp32=False, l1acc=False):
    return cfg(
        "WormholeComputeKernelConfig",
        math_fidelity=fid,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=l1acc,
        dst_full_sync_en=False,
    )


records = []
MESHES_MAIN = [
    ({"shape": [1, 1], "skus": ["wh_n150"]}, "n150"),
    ({"shape": [1, 8], "skus": ["wh_llmbox", "wh_llmbox_perf"]}, "llmbox"),
]
RF_MAIN = {
    "n150": [
        f"{R}/wormhole/tests/test_resnet50_performant.py::test_run_resnet50_inference[*]",
        f"{R}/wormhole/tests/test_resnet50_performant.py::test_run_resnet50_trace_inference",
        f"{R}/wormhole/tests/test_resnet50_performant.py::test_run_resnet50_2cqs_inference",
        f"{R}/wormhole/tests/test_resnet50_performant.py::test_run_resnet50_trace_2cqs_inference",
        f"{R}/wormhole/demo/demo.py::test_demo_imagenet",
        f"{R}/wormhole/demo/demo.py::test_demo_sample",
        f"{R}/wormhole/demo/demo.py::test_demo_trace_with_imagenet",
        f"{R}/wormhole/tests/test_resnet50_stability.py::test_resnet_stability[short]",
    ],
    "llmbox": [
        f"{R}/ttnn_resnet/tests/test_resnet50_performant.py::test_run_resnet50_inference",
        f"{R}/ttnn_resnet/tests/test_resnet50_performant.py::test_run_resnet50_trace_inference",
        f"{R}/ttnn_resnet/tests/test_resnet50_performant.py::test_run_resnet50_2cqs_inference",
        f"{R}/ttnn_resnet/tests/test_resnet50_performant.py::test_run_resnet50_trace_2cqs_inference",
        f"{R}/ttnn_resnet/tests/test_demo.py::test_demo_imagenet",
        f"{R}/ttnn_resnet/tests/test_demo.py::test_demo_sample",
        f"{R}/ttnn_resnet/tests/test_demo.py::test_demo_trace_with_imagenet",
    ],
}
RF_LARGE = [f"{R}/wormhole/tests/test_ttnn_functional_resnet50_large.py::test_resnet_50[1-...LoFi]"]
MESH_LARGE = {"shape": [1, 1], "skus": ["wh_n150"]}


def add_main(op, source, args, kwargs, outs, conf="resolved", notes="", count=None, phase="vision", only=None):
    for mesh, key in MESHES_MAIN:
        if only and key not in only:
            continue
        r = {
            "op": op,
            "source": source,
            "reached_from": RF_MAIN[key],
            "models": ["resnet50"],
            "phase": phase,
            "mesh": mesh,
            "multi_device": False,
            "args": args,
            "kwargs": kwargs,
            "outs": outs,
        }
        if count:
            r["count_hint"] = count
        r["confidence"] = conf
        r["notes"] = notes
        records.append(r)


def add_large(op, source, args, kwargs, outs, conf="inferred", notes="", count=None):
    r = {
        "op": op,
        "source": source,
        "reached_from": RF_LARGE,
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": MESH_LARGE,
        "multi_device": False,
        "args": args,
        "kwargs": kwargs,
        "outs": outs,
    }
    if count:
        r["count_hint"] = count
    r["confidence"] = conf
    r["notes"] = notes
    records.append(r)


# ---------------- MAIN (batch 16/device, 224x224) ----------------
B = 16
# input reshard (trace / 2CQ pipeline executors)
dram_in = T([B, 3, 224, 224], "BFLOAT16", "ROW_MAJOR", mem("HEIGHT_SHARDED", "DRAM", [[0, 0, 11, 0]], [896, 224]))
l1_in_mem = HS(G48, [224, 224])
l1_in = T([B, 3, 224, 224], "BFLOAT16", "ROW_MAJOR", l1_in_mem)
add_main(
    "ttnn.reshard",
    f"{EX}:224; {EX}:352; {EX}:371; {EX}:479",
    [dram_in, M_(l1_in_mem)],
    {},
    [l1_in],
    notes="pipeline input DRAM HEIGHT_SHARDED (WH dram grid 12x1, shard [divup(16*3*224,12)=896,224]) -> L1 HEIGHT_SHARDED CoreGrid(y=8,x=6) shard [224,224]; trace compile / 2CQ paths. Non-trace 1CQ path uses to_device(L1 mem) instead (not recorded).",
    count="once per inference (trace/2cq tests only)",
    phase="setup",
)
add_main(
    "ttnn.reshard",
    f"{EX}:242; {EX}:539",
    [dram_in, M_(l1_in_mem), l1_in],
    {},
    [l1_in],
    notes="traced executors reshard into the persistent L1 input tensor (output_tensor positional)",
    count="once per trace replay",
    phase="setup",
)

# fold
fold_mem = HS(G64, [3307, 16])
add_main(
    "ttnn.space_to_depth",
    f"{M}:609",
    [l1_in, lit(2), lit(2)],
    {
        "use_transpose_as_fold": lit(True),
        "padding": lit([3, 3, 3, 3, 0, 1]),
        "grid_size": lit("CoreRangeSet{(0,0)-(7,7)}"),
        "override_memory_config": M_(fold_mem),
    },
    [T([B, 115, 115, 16], "BFLOAT16", "ROW_MAJOR", fold_mem)],
    notes="stride 2x2, pad h/w by kernel_size=3, C 3->4 (pad_c=1); override mem: HEIGHT_SHARDED full WH 8x8 grid, shard [ceil(115*115*16/64)=3307, 16]",
)
add_main(
    "ttnn.reshape",
    f"{M}:619",
    [T([B, 115, 115, 16], "BFLOAT16", "ROW_MAJOR", fold_mem), lit([1, 1, 211600, 16])],
    {},
    [T([1, 1, 211600, 16], "BFLOAT16", "ROW_MAJOR", fold_mem)],
)


def conv_cfg(**f):
    d = {"weights_dtype": "BFLOAT8_B"}
    d.update(f)
    return cfg("Conv2dConfig", **d)


RELU = "UnaryWithParam(RELU)"


def conv_kwargs(inp, cin, cout, h, w, k, s, p, conf, comp, ret_dim, extra=None, bs=B, wshape=None, wdt="FLOAT32"):
    kw = {
        "input_tensor": inp,
        "weight_tensor": HOST(wshape or [cout, cin, k, k], wdt),
        "bias_tensor": HOST([1, 1, 1, cout], wdt),
        "in_channels": lit(cin),
        "out_channels": lit(cout),
        "batch_size": lit(bs),
        "input_height": lit(h),
        "input_width": lit(w),
        "kernel_size": lit([k, k]),
        "stride": lit([s, s]),
        "padding": lit([p, p]),
        "dilation": lit([1, 1]),
        "groups": lit(1),
        "conv_config": conf,
        "compute_config": comp,
        "return_output_dim": lit(ret_dim),
        "return_weights_and_bias": lit(True),
        "dtype": dt("BFLOAT8_B"),
    }
    if extra:
        kw.update(extra)
    return kw


WNOTE = " weight/bias recorded as the first-call host tensors (torch fp32 RM, BN folded); later calls pass the prepared device weights returned by return_weights_and_bias=True."
# stem conv
stem_out_mem = HS(G64, [3136, 64])
stem_in = T([1, 1, 211600, 16], "BFLOAT16", "ROW_MAJOR", fold_mem)
stem_out = T([1, 1, 200704, 64], "BFLOAT8_B", "TILE", stem_out_mem)
add_main(
    "ttnn.conv2d",
    f"{M}:641",
    [],
    conv_kwargs(
        stem_in,
        16,
        64,
        115,
        115,
        4,
        1,
        0,
        conv_cfg(
            activation=RELU,
            deallocate_activation=True,
            act_block_h_override=1568,
            enable_act_double_buffer=True,
            shard_layout="HEIGHT_SHARDED",
            reshard_if_not_optimal=False,
            enable_activation_reuse=True,
        ),
        ckc(l1acc=True),
        True,
        wshape=[64, 16, 4, 4],
    ),
    [stem_out],
    conf="inferred",
    notes="stem conv on folded input (7x7 s2 filter padded+folded to 4x4 s1, Cin 16). WH: act_block_h_override=49*32; enable_activation_reuse True (WH, <=8 devices). Output keeps input HS 64-core grid; NHW 16*112*112=200704 -> shard 3136."
    + WNOTE,
)
# max pool
mp_out_mem = HS(G64, [784, 64])
mp_out = T([1, 1, 50176, 64], "BFLOAT16", "ROW_MAJOR", mp_out_mem)
add_main(
    "ttnn.max_pool2d",
    f"{M}:652",
    [],
    {
        "input_tensor": stem_out,
        "batch_size": lit(B),
        "input_h": lit(112),
        "input_w": lit(112),
        "channels": lit(64),
        "kernel_size": lit([3, 3]),
        "stride": lit([2, 2]),
        "padding": lit([1, 1]),
        "dilation": lit([1, 1]),
    },
    [mp_out],
    conf="inferred",
    notes="output defaults: bf16 ROW_MAJOR, sharding follows input HS grid (shard shape inferred 50176/64)",
)
l1_mem = HS(G56, [896, 64])
add_main(
    "ttnn.to_memory_config",
    f"{M}:676",
    [mp_out, M_(l1_mem)],
    {},
    [T([1, 1, 50176, 64], "BFLOAT16", "ROW_MAJOR", l1_mem)],
    notes="WH-only: create_sharded_memory_config_(x.shape, CoreGrid(x=8,y=7), HEIGHT, tile_layout=True) -> shard [896,64]",
)
add_main(
    "ttnn.to_layout",
    f"{M}:677",
    [T([1, 1, 50176, 64], "BFLOAT16", "ROW_MAJOR", l1_mem), {"k": "layout", "v": "TILE"}],
    {"dtype": dt("BFLOAT8_B")},
    [T([1, 1, 50176, 64], "BFLOAT8_B", "TILE", l1_mem)],
)


# Bottlenecks
def bottleneck_main(
    tag, mods, H, cin, mid, cout, stride, ds, hs, in_mem_fn, mid_mem_fn, out_mem_fn, ds_mid_from, ab2=0, src_line=""
):
    """in_mem_fn(c) -> mem of module input with C=c at H; mid_mem_fn(c) mem at output H"""
    Ho = H // stride
    nhw_i = B * H * H
    nhw_o = B * Ho * Ho
    hs_eff = hs  # height_sharding argument
    shard = "HEIGHT_SHARDED" if hs_eff else "BLOCK_SHARDED"
    x = T([1, 1, nhw_i, cin], "BFLOAT8_B", "TILE", in_mem_fn(cin))
    o1 = T([1, 1, nhw_i, mid], "BFLOAT8_B", "TILE", in_mem_fn(mid))
    add_main(
        "ttnn.conv2d",
        f"{M}:196",
        [],
        conv_kwargs(
            x,
            cin,
            mid,
            H,
            H,
            1,
            1,
            0,
            conv_cfg(activation=RELU, shard_layout=shard, reshard_if_not_optimal=False),
            ckc(l1acc=True),
            True,
        ),
        [o1],
        conf="inferred",
        count=mods,
        notes=f"{tag} conv1 1x1 {cin}->{mid} @ {H}x{H}."
        + (
            " Requested BLOCK but input already sharded and reshard_if_not_optimal=False -> conv keeps input sharding (conv2d_utils.cpp get_conv_padded_input_shape_and_mem_config)."
            if (not hs and in_mem_fn(cin)["layout"] != "BLOCK_SHARDED")
            else ""
        )
        + WNOTE,
    )
    o2 = T([1, 1, nhw_o, mid], "BFLOAT8_B", "TILE", mid_mem_fn(mid))
    c2 = dict(
        activation=RELU,
        deallocate_activation=True,
        reallocate_halo_output=False,
        act_block_h_override=ab2,
        shard_layout=shard,
        reshard_if_not_optimal=False,
        enable_act_double_buffer=True,
        enable_weights_double_buffer=True,
        full_inner_dim=True,
        enable_activation_reuse=bool(hs and stride == 1),
    )
    add_main(
        "ttnn.conv2d",
        f"{M}:260",
        [],
        conv_kwargs(o1, mid, mid, H, H, 3, stride, 1, conv_cfg(**c2), ckc(l1acc=True), True),
        [o2],
        conf="inferred",
        count=mods,
        notes=f"{tag} conv2 3x3 s{stride} {mid}->{mid} {H}->{Ho}; WH act_block_h_override={ab2}." + WNOTE,
    )
    o3 = T([1, 1, nhw_o, cout], "BFLOAT8_B", "TILE", out_mem_fn(cout))
    add_main(
        "ttnn.conv2d",
        f"{M}:299",
        [],
        conv_kwargs(
            o2,
            mid,
            cout,
            Ho,
            Ho,
            1,
            1,
            0,
            conv_cfg(shard_layout=shard, reshard_if_not_optimal=False, deallocate_activation=True),
            ckc(l1acc=True),
            False,
        ),
        [o3],
        conf="inferred",
        count=mods,
        notes=f"{tag} conv3 1x1 {mid}->{cout} @ {Ho}x{Ho}." + WNOTE,
    )
    if ds:
        ds_shard = "HEIGHT_SHARDED" if (hs and H != 28) else "BLOCK_SHARDED"
        dc = dict(
            shard_layout=ds_shard,
            deallocate_activation=True,
            reallocate_halo_output=False,
            reshard_if_not_optimal=False,
            enable_act_double_buffer=True,
            enable_weights_double_buffer=(H < 56),
            full_inner_dim=True,
            enable_activation_reuse=bool(hs and stride == 1),
        )
        add_main(
            "ttnn.conv2d",
            f"{M}:135",
            [],
            conv_kwargs(x, cin, cout, H, H, 1, stride, 0, conv_cfg(**dc), ckc(l1acc=True), False),
            [o3],
            conf="inferred",
            count=mods,
            notes=f"{tag} downsample 1x1 s{stride} {cin}->{cout}; output mem equals conv3 output -> no to_memory_config."
            + WNOTE,
        )
        r = o3
    else:
        r = x
    add_main(
        "ttnn.add_",
        f"{M}:329",
        [o3, r],
        {"activations": {"k": "acts", "v": ["relu"]}},
        [o3],
        conf="inferred",
        count=mods,
        notes=f"{tag} residual in-place add + fused relu (UnaryWithParam RELU)",
    )


l1m = lambda c: HS(G56, [896, c])
l2m = lambda c: HS(G56, [224, c])
bottleneck_main("layer1_module1", "x1", 56, 64, 64, 256, 1, True, True, l1m, l1m, l1m, None, ab2=0)
bottleneck_main("layer1_module2/3", "x2", 56, 256, 64, 256, 1, False, None, l1m, l1m, l1m, None, ab2=448)
bottleneck_main("layer2_module1", "x1", 56, 256, 128, 512, 2, True, True, l1m, l2m, l2m, None, ab2=0)
bottleneck_main("layer2_module2-4", "x3", 28, 512, 128, 512, 1, False, None, l2m, l2m, l2m, None, ab2=0)
# layer3 reshard
l3in = BS(G64, [1568, 64])
add_main(
    "ttnn.to_memory_config",
    f"{M}:763",
    [T([1, 1, 12544, 512], "BFLOAT8_B", "TILE", l2m(512)), M_(l3in)],
    {},
    [T([1, 1, 12544, 512], "BFLOAT8_B", "TILE", l3in)],
    notes="WH: create_sharded_memory_config(x.shape, CoreGrid(8,8), BLOCK) -> shard [12544/8, 512/8]",
)
l3a = lambda c: BS(G64, [1568, c // 8])
l3b = lambda c: BS(G64, [416, c // 8])
bottleneck_main("layer3_module1", "x1", 28, 512, 256, 1024, 2, True, False, l3a, l3b, l3b, None, ab2=0)
bottleneck_main("layer3_module2-6", "x5", 14, 1024, 256, 1024, 1, False, None, l3b, l3b, l3b, None, ab2=0)
l4in = BS(G56, [448, 128])
add_main(
    "ttnn.to_memory_config",
    f"{M}:838",
    [T([1, 1, 3136, 1024], "BFLOAT8_B", "TILE", l3b(1024)), M_(l4in)],
    {},
    [T([1, 1, 3136, 1024], "BFLOAT8_B", "TILE", l4in)],
    conf="inferred",
    notes="WH: create_sharded_memory_config(x.shape, CoreGrid(x=8,y=7), BLOCK) -> shard [448,128]; input conv output block shard [416,128] (NHW 3136 over 8 rows, tile-rounded; inferred)",
)
l4a = lambda c: BS(G56, [448, c // 8])
l4b = lambda c: BS(G56, [128, c // 8])
bottleneck_main("layer4_module1", "x1", 14, 1024, 512, 2048, 2, True, False, l4a, l4b, l4b, None, ab2=0)
bottleneck_main("layer4_module2-3", "x2", 7, 2048, 512, 2048, 1, False, None, l4b, l4b, l4b, None, ab2=0)
# head
w64 = WS(G64, [800, 32])
add_main(
    "ttnn.to_memory_config",
    f"{M}:892",
    [T([1, 1, 784, 2048], "BFLOAT8_B", "TILE", l4b(2048)), M_(w64)],
    {},
    [T([1, 1, 784, 2048], "BFLOAT8_B", "TILE", w64)],
    notes="WIDTH 8x8 shard [nearest_32(784)=800, 2048/64=32]",
)
ap_out = T([1, 1, 16, 2048], "BFLOAT8_B", "TILE", WS(G64, [32, 32]))
add_main(
    "ttnn.avg_pool2d",
    f"{M}:894",
    [],
    {
        "input_tensor": T([1, 1, 784, 2048], "BFLOAT8_B", "TILE", w64),
        "batch_size": lit(B),
        "input_h": lit(7),
        "input_w": lit(7),
        "channels": lit(2048),
        "kernel_size": lit([7, 7]),
        "stride": lit([1, 1]),
        "padding": lit([0, 0, 0, 0]),
        "output_layout": {"k": "layout", "v": "TILE"},
        "dtype": dt("BFLOAT8_B"),
        "compute_kernel_config": ckc(l1acc=False),
    },
    [ap_out],
    conf="inferred",
    notes="global 7x7 average pool; output mem follows input WIDTH sharding (inferred)",
)
w32 = WS([[0, 0, 7, 3]], [32, 64])
add_main(
    "ttnn.to_memory_config",
    f"{M}:919",
    [ap_out, M_(w32)],
    {},
    [T([1, 1, 16, 2048], "BFLOAT8_B", "TILE", w32)],
    conf="inferred",
    notes="WIDTH CoreGrid(x=8,y=4) shard [32, 64]",
)
fc_out = T([1, 1, 16, 1000], "BFLOAT8_B", "TILE", mem("WIDTH_SHARDED", "L1"))
add_main(
    "ttnn.linear",
    f"{M}:44",
    [T([1, 1, 16, 2048], "BFLOAT8_B", "TILE", w32), T([1, 1, 2048, 1000], "BFLOAT16", "TILE", DRAM)],
    {
        "bias": T([1, 1, 1, 1000], "BFLOAT16", "TILE", DRAM),
        "program_config": cfg(
            "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            compute_with_storage_grid_size=[8, 4],
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=1,
            per_core_M=1,
            per_core_N=1,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        ),
        "memory_config": M_(mem("WIDTH_SHARDED", "L1")),
        "dtype": dt("BFLOAT8_B"),
        "compute_kernel_config": ckc(l1acc=True),
    },
    [fc_out],
    conf="inferred",
    notes="fc 2048->1000 (tile-padded 1024 = 32 cores x per_core_N 1); weight/bias default nn.Linear preprocessing (bf16 TILE), to_device default DRAM; out L1_WIDTH_SHARDED_MEMORY_CONFIG (no shard spec)",
)
uo = T([1, 1, 16, 1000], "BFLOAT16", "ROW_MAJOR", L1I)
add_main(
    "ttnn.untilize_with_unpadding",
    f"{M}:924",
    [fc_out],
    {"output_tensor_end": lit([0, 0, 15, 999]), "memory_config": M_(L1I)},
    [uo],
    conf="inferred",
    notes="final_output_mem_config = L1_MEMORY_CONFIG; bf8 input untilizes to bf16 (inferred)",
)
add_main(
    "ttnn.reshape", f"{M}:929", [uo, lit([16, 1, 1, 1000])], {}, [T([16, 1, 1, 1000], "BFLOAT16", "ROW_MAJOR", L1I)]
)

# ---------------- LARGE (batch 1, 1024x1024), wh_n150 only ----------------
LB = 1
LN = "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2-3=optimized_run."
lcomp = ckc(l1acc=False)


def lslice():
    return {"slice_config": cfg("Op2DSliceConfig", slice_type="L1_FULL")}


def LH(nhw, c, grid=G64, nc=64):
    return HS(grid, [nhw // nc, c])


def LBS(nhw, c):
    return BS(G64, [nhw // 8, c // 8])


x_host = T([1, 1024, 1024, 3], "BFLOAT16", "ROW_MAJOR", None)
s_out_mem = LH(262144, 64)
s_out = T([1, 1, 262144, 64], "BFLOAT8_B", "TILE", s_out_mem)
for run, extra_cfg, src in (
    ("first_run", {"reallocate_halo_output": True}, f"{L}:563"),
    ("optimized_run", {}, f"{L}:841"),
):
    c = dict(activation=RELU, deallocate_activation=True, act_block_h_override=256)
    c.update(extra_cfg)
    kw = conv_kwargs(
        x_host, 3, 64, 1024, 1024, 7, 2, 3, conv_cfg(**c), lcomp, True, extra=lslice(), bs=LB, wshape=[64, 3, 7, 7]
    )
    add_large(
        "ttnn.conv2d",
        src,
        [],
        kw,
        [s_out],
        notes=f"{run}: stem 7x7 s2 p3 on HOST NHWC bf16 input (from_torch, no device) -> conv shards internally; shard_layout auto (HEIGHT, 64 cores inferred)."
        + WNOTE,
    )
add_large("ttnn.reallocate", f"{L}:579; {L}:857", [s_out], {}, [s_out])
s_rm = T([1, 1, 262144, 64], "BFLOAT16", "ROW_MAJOR", s_out_mem)
add_large(
    "ttnn.to_layout",
    f"{L}:584; {L}:862",
    [s_out, {"k": "layout", "v": "ROW_MAJOR"}],
    {},
    [s_rm],
    notes="bf8 TILE -> ROW_MAJOR (bf16 out)",
)
add_large("ttnn.reallocate", f"{L}:586; {L}:864", [s_rm], {}, [s_rm])
lmp = T([1, 1, 65536, 64], "BFLOAT16", "ROW_MAJOR", LH(65536, 64))
add_large(
    "ttnn.max_pool2d",
    f"{L}:589; {L}:867",
    [],
    {
        "input_tensor": s_rm,
        "batch_size": lit(1),
        "input_h": lit(512),
        "input_w": lit(512),
        "channels": lit(64),
        "kernel_size": lit([3, 3]),
        "stride": lit([2, 2]),
        "padding": lit([1, 1]),
        "dilation": lit([1, 1]),
    },
    [lmp],
)
add_large("ttnn.reshape", f"{L}:604; {L}:882", [lmp, lit([1, 1, 65536, 64])], {}, [lmp])
lmpt = T([1, 1, 65536, 64], "BFLOAT8_B", "TILE", LH(65536, 64))
add_large(
    "ttnn.to_layout", f"{L}:605; {L}:883", [lmp, {"k": "layout", "v": "TILE"}], {"dtype": dt("BFLOAT8_B")}, [lmpt]
)


def bottleneck_large(
    tag,
    count,
    H,
    cin,
    mid,
    cout,
    stride,
    ds,
    shard,
    reshard,
    ab2,
    mf_in,
    mf_mid,
    mf_out,
    ds_rm,
    add_inplace=True,
    run="both",
    mf_x=None,
):
    Ho = H // stride
    ni = H * H
    no = Ho * Ho
    x = T([1, 1, ni, cin], "BFLOAT8_B", "TILE", (mf_x or mf_in)(ni, cin))
    o1 = T([1, 1, ni, mid], "BFLOAT8_B", "TILE", mf_in(ni, mid))
    rn = f" [{run}]" if run != "both" else ""
    add_large(
        "ttnn.conv2d",
        f"{L}:205",
        [],
        conv_kwargs(
            x,
            cin,
            mid,
            H,
            H,
            1,
            1,
            0,
            conv_cfg(activation=RELU, shard_layout=shard, reshard_if_not_optimal=reshard),
            lcomp,
            True,
            extra=lslice(),
            bs=LB,
        ),
        [o1],
        count=count,
        notes=f"{tag}{rn} conv1 1x1 {cin}->{mid} @{H}." + WNOTE,
    )
    o1r = T([1, 1, ni, mid], "BFLOAT16", "ROW_MAJOR", mf_in(ni, mid))
    add_large(
        "ttnn.to_layout",
        f"{L}:220",
        [o1, {"k": "layout", "v": "ROW_MAJOR"}],
        {},
        [o1r],
        count=count,
        notes=f"{tag} WH conv1 output -> RM",
    )
    add_large("ttnn.reallocate", f"{L}:222", [o1r], {}, [o1r], count=count)
    o3 = T([1, 1, no, cout], "BFLOAT8_B", "TILE", mf_out(no, cout))
    if ds:
        xin = x
        if ds_rm:
            xr = T([1, 1, ni, cin], "BFLOAT16", "ROW_MAJOR", (mf_x or mf_in)(ni, cin))
            add_large(
                "ttnn.to_layout",
                f"{L}:272",
                [x, {"k": "layout", "v": "ROW_MAJOR"}],
                {},
                [xr],
                count=count,
                notes=f"{tag} WH b1 H=256 downsample input -> RM",
            )
            add_large("ttnn.reallocate", f"{L}:274", [xr], {}, [xr], count=count)
            xin = xr
        add_large(
            "ttnn.conv2d",
            f"{L}:145",
            [],
            conv_kwargs(
                xin,
                cin,
                cout,
                H,
                H,
                1,
                stride,
                0,
                conv_cfg(
                    shard_layout=shard,
                    deallocate_activation=True,
                    reallocate_halo_output=True,
                    reshard_if_not_optimal=reshard,
                ),
                lcomp,
                False,
                extra=lslice(),
                bs=LB,
            ),
            [o3],
            count=count,
            notes=f"{tag}{rn} downsample 1x1 s{stride} {cin}->{cout} (run BEFORE conv2: H!=56)." + WNOTE,
        )
        add_large("ttnn.reallocate", f"{L}:159", [o3], {}, [o3], count=count)
    o2 = T([1, 1, no, mid], "BFLOAT8_B", "TILE", mf_mid(no, mid))
    add_large(
        "ttnn.conv2d",
        f"{L}:318",
        [],
        conv_kwargs(
            o1r,
            mid,
            mid,
            H,
            H,
            3,
            stride,
            1,
            conv_cfg(
                activation=RELU,
                deallocate_activation=True,
                reallocate_halo_output=False,
                act_block_h_override=ab2,
                shard_layout=shard,
                reshard_if_not_optimal=reshard,
            ),
            lcomp,
            True,
            extra=lslice(),
            bs=LB,
        ),
        [o2],
        count=count,
        notes=f"{tag}{rn} conv2 3x3 s{stride} {H}->{Ho}, act_block_h_override={ab2} (WH b1 rules)." + WNOTE,
    )
    add_large(
        "ttnn.conv2d",
        f"{L}:355",
        [],
        conv_kwargs(
            o2,
            mid,
            cout,
            Ho,
            Ho,
            1,
            1,
            0,
            conv_cfg(shard_layout=shard, reshard_if_not_optimal=reshard),
            lcomp,
            False,
            extra=lslice(),
            bs=LB,
        ),
        [o3],
        count=count,
        notes=f"{tag}{rn} conv3 1x1 {mid}->{cout}." + WNOTE,
    )
    res = o3 if ds else x
    if add_inplace:
        add_large("ttnn.add_", f"{L}:383", [o3, res], {"activations": {"k": "acts", "v": ["relu"]}}, [o3], count=count)
    else:
        oi = T([1, 1, no, cout], "BFLOAT8_B", "TILE", L1I)
        add_large(
            "ttnn.add",
            f"{L}:390",
            [o3, res],
            {"activations": {"k": "acts", "v": ["relu"]}, "memory_config": M_(L1I)},
            [oi],
            count=count,
            notes="layer3_module6 uses out-of-place add to L1 interleaved",
        )


HSs = lambda n, c: LH(n, c)
bottleneck_large(
    "L-layer1_module1", "x1 per run", 256, 64, 64, 256, 1, True, "BLOCK_SHARDED", False, 512, HSs, HSs, HSs, True
)
bottleneck_large(
    "L-layer1_module2/3", "x2 per run", 256, 256, 64, 256, 1, False, "BLOCK_SHARDED", False, 512, HSs, HSs, HSs, False
)
bottleneck_large(
    "L-layer2_module1", "x1 per run", 256, 256, 128, 512, 2, True, "BLOCK_SHARDED", False, 256, HSs, HSs, HSs, True
)
bottleneck_large(
    "L-layer2_module2-4", "x3 per run", 128, 512, 128, 512, 1, False, "BLOCK_SHARDED", False, 256, HSs, HSs, HSs, False
)
# layer3 module1: first_run reshard=True on HS input; optimized_run to_memory_config then reshard False
l3o_in = LBS(16384, 512)
add_large(
    "ttnn.to_memory_config",
    f"{L}:903",
    [T([1, 1, 16384, 512], "BFLOAT8_B", "TILE", LH(16384, 512)), M_(l3o_in)],
    {},
    [T([1, 1, 16384, 512], "BFLOAT8_B", "TILE", l3o_in)],
    notes="optimized_run: reshard to layer3_module1 output grid captured in first_run (BLOCK 8x8 inferred)",
    count="x2 (runs 2,3)",
)
bottleneck_large(
    "L-layer3_module1",
    "x1 (run1)",
    128,
    512,
    256,
    1024,
    2,
    True,
    "BLOCK_SHARDED",
    True,
    512,
    LBS,
    LBS,
    LBS,
    False,
    run="first_run",
    mf_x=lambda n, c: LH(n, c),
)
bottleneck_large(
    "L-layer3_module1",
    "x2 (runs 2,3)",
    128,
    512,
    256,
    1024,
    2,
    True,
    "BLOCK_SHARDED",
    False,
    512,
    LBS,
    LBS,
    LBS,
    False,
    run="optimized_run",
)
bottleneck_large(
    "L-layer3_module2-5", "x4 per run", 64, 1024, 256, 1024, 1, False, "BLOCK_SHARDED", False, 512, LBS, LBS, LBS, False
)
bottleneck_large(
    "L-layer3_module6",
    "x1 per run",
    64,
    1024,
    256,
    1024,
    1,
    False,
    "BLOCK_SHARDED",
    False,
    512,
    LBS,
    LBS,
    LBS,
    False,
    add_inplace=False,
)
l4o_in = LBS(4096, 1024)
add_large(
    "ttnn.to_memory_config",
    f"{L}:919",
    [T([1, 1, 4096, 1024], "BFLOAT8_B", "TILE", L1I), M_(l4o_in)],
    {},
    [T([1, 1, 4096, 1024], "BFLOAT8_B", "TILE", l4o_in)],
    notes="optimized_run: L1-interleaved (from layer3_module6 add) -> layer4_module1 grid (BLOCK 8x8 inferred)",
    count="x2 (runs 2,3)",
)
I_ = lambda n, c: L1I
bottleneck_large(
    "L-layer4_module1",
    "x1 (run1)",
    64,
    1024,
    512,
    2048,
    2,
    True,
    "BLOCK_SHARDED",
    True,
    128,
    LBS,
    LBS,
    LBS,
    False,
    run="first_run",
    mf_x=I_,
)
bottleneck_large(
    "L-layer4_module1",
    "x2 (runs 2,3)",
    64,
    1024,
    512,
    2048,
    2,
    True,
    "BLOCK_SHARDED",
    True,
    128,
    LBS,
    LBS,
    LBS,
    False,
    run="optimized_run",
)
bottleneck_large(
    "L-layer4_module2-3", "x2 per run", 32, 2048, 512, 2048, 1, False, "BLOCK_SHARDED", False, 128, LBS, LBS, LBS, False
)
lw64 = WS(G64, [1024, 32])
add_large(
    "ttnn.to_memory_config",
    f"{L}:758; {L}:935",
    [T([1, 1, 1024, 2048], "BFLOAT8_B", "TILE", LBS(1024, 2048)), M_(lw64)],
    {},
    [T([1, 1, 1024, 2048], "BFLOAT8_B", "TILE", lw64)],
)
lap = T([1, 1, 1, 2048], "BFLOAT8_B", "TILE", WS(G64, [32, 32]))
add_large(
    "ttnn.avg_pool2d",
    f"{L}:760; {L}:937",
    [],
    {
        "input_tensor": T([1, 1, 1024, 2048], "BFLOAT8_B", "TILE", lw64),
        "batch_size": lit(1),
        "input_h": lit(32),
        "input_w": lit(32),
        "channels": lit(2048),
        "kernel_size": lit([32, 32]),
        "stride": lit([1, 1]),
        "padding": lit([0, 0, 0, 0]),
        "output_layout": {"k": "layout", "v": "TILE"},
        "dtype": dt("BFLOAT8_B"),
    },
    [lap],
    notes="global 32x32 avg pool, no compute_kernel_config",
)
lw32 = WS([[0, 0, 7, 3]], [32, 64])
add_large(
    "ttnn.to_memory_config", f"{L}:782; {L}:959", [lap, M_(lw32)], {}, [T([1, 1, 1, 2048], "BFLOAT8_B", "TILE", lw32)]
)
lfc = T([1, 1, 1, 1000], "BFLOAT8_B", "TILE", mem("WIDTH_SHARDED", "L1"))
add_large(
    "ttnn.linear",
    f"{L}:40",
    [T([1, 1, 1, 2048], "BFLOAT8_B", "TILE", lw32), T([1, 1, 2048, 1000], "BFLOAT16", "TILE", DRAM)],
    {
        "bias": T([1, 1, 1, 1000], "BFLOAT16", "TILE", DRAM),
        "program_config": cfg(
            "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            compute_with_storage_grid_size=[8, 4],
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=1,
            per_core_M=1,
            per_core_N=1,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        ),
        "memory_config": M_(mem("WIDTH_SHARDED", "L1")),
        "dtype": dt("BFLOAT8_B"),
        "compute_kernel_config": cfg(
            "WormholeComputeKernelConfig",
            math_fidelity="LoFi",
            math_approx_mode=True,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        ),
    },
    [lfc],
)
luo = T([1, 1, 1, 1000], "BFLOAT16", "ROW_MAJOR", L1I)
add_large(
    "ttnn.untilize_with_unpadding",
    f"{L}:787; {L}:964",
    [lfc],
    {"output_tensor_end": lit([0, 0, 0, 999]), "memory_config": M_(L1I)},
    [luo],
)
add_large("ttnn.reshape", f"{L}:797; {L}:974", [luo, lit([1, 1, 1, 1000])], {}, [luo])

for r in records:
    if r["phase"] == "vision_large_1024":
        r["notes"] = (
            (r["notes"] + " | " if r["notes"] else "")
            + LN
            + " Shard grids of the large model are auto-selected by conv (HS 64 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed."
        )

# collapse identical
seen = {}
out = []
for r in records:
    key = json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]], sort_keys=True)
    if key in seen:
        p = seen[key]
        for s in r["source"].split("; "):
            if s not in p["source"].split("; "):
                p["source"] += "; " + s
        if r.get("count_hint") and r.get("count_hint") != p.get("count_hint"):
            p["count_hint"] = (p.get("count_hint") or "") + " + " + r["count_hint"]
        continue
    seen[key] = r
    out.append(r)

doc = {
    "cluster": "resnet50",
    "records": out,
    "skipped": [
        {
            "op": "ttnn.to_device / ttnn.from_torch / ttnn.to_torch / ttnn.deallocate / copy_host_to_device_tensor / trace capture+execute / record_event / wait_for_event",
            "source": f"{EX}; {M}",
            "reason": "excluded by brief",
        },
        {"op": "ttnn.dump_device_memory_state", "source": f"{L}:267,275", "reason": "host-side debug helper"},
        {
            "op": "ttnn.create_sharded_memory_config / create_sharded_memory_config_ / init_device_compute_kernel_config / Conv2dConfig",
            "source": f"{M}; {L}",
            "reason": "config constructors",
        },
        {
            "op": "ttnn.experimental.quasar.* (conv2d, max_pool2d, fold, to_layout, ...)",
            "source": f"{R}/quasar/tt/ttnn_functional_resnet50*.py",
            "reason": "quasar-routed resnet fork lives in resnet50/quasar/ and is NOT imported by any tier-1 CI test; CI (WH) path ttnn_resnet/tt/*.py calls only plain ttnn ops (grep: no 'quasar' in ttnn_resnet/ or wormhole/)",
        },
    ],
    "notes": (
        "COVERAGE. Unit entry: wh_n150 (1x1) runs wormhole/tests/test_resnet50_performant.py (4 tests: plain[skip_compile_run True/False], trace, 2cqs, trace_2cqs; batch16 bf8/bf8 LoFi) and wormhole/tests/test_ttnn_functional_resnet50_large.py::test_resnet_50 (batch 1, 1024x1024, ttnn_functional_resnet50_large.py, run 3x: first_run then optimized_run x2); ttnn_resnet/tests/test_resnet50_performant.py skips (needs exactly 8 devices). wh_llmbox (mesh (1,8): mesh_device fixture unparametrized -> MeshShape(1, system size)) runs ttnn_resnet/tests/test_resnet50_performant.py (4 tests); wormhole/* tests skip (get_num_devices()>=8). "
        "E2E entry: wh_n150 runs wormhole/demo/demo.py (test_demo_imagenet, test_demo_sample, test_demo_trace_with_imagenet) + test_resnet50_stability.py -k short (=trace_2cqs path); ttnn_resnet/tests/test_demo.py skips. wh_llmbox_perf runs ttnn_resnet/tests/test_demo.py (3 tests); wormhole/* skip. "
        "MAIN MODEL (ttnn_functional_resnet50.py) is data-parallel: inputs ShardTensorToMesh dim0, weights replicated; per-device batch 16, 224x224 -> identical per-device op records on [1,1] and [1,8] (emitted once per mesh). No CCLs. WH-only branches taken (is_wormhole_b0). "
        "Conv sharding: conv keeps an already-sharded input's grid when reshard_if_not_optimal=False even if Conv2dConfig.shard_layout differs (layer1_module2/3 and layer2_module2-4 request BLOCK but run HEIGHT 56-core). Conv output shard shapes are inferred from NHW/num_cores (tile-rounded), not computed by running determine_parallel_config. "
        "Weights: conv weight/bias recorded as host fp32 torch-layout tensors (first call); subsequent calls (all runs after compile, every trace replay) pass prepared device weights (bf8 tiled) returned via return_weights_and_bias=True. ttnn.conv2d internal ops (halo, tilize, reshard, prepare_conv_weights) are not recorded. "
        "Pipeline (models/tt_cnn/tt/executor.py): trace and 2CQ executors reshard DRAM-HS input -> L1-HS each iteration; plain 1CQ executor and ttnn_resnet/demo run_resnet_* use to_device directly. "
        "LARGE MODEL (n150 only): bottleneck WH path converts conv1 output to ROW_MAJOR + reallocate, downsample runs before conv2 (H != 56), slice_config=Conv2dL1FullSliceConfig, compute configs without packer_l1_acc; stem conv takes a HOST tensor. Its grids/shards are inferred. "
        "Quasar: this branch has a separate resnet50/quasar/ variant routing to ttnn.experimental.quasar.* ops but no tier-1 CI test imports it."
    ),
}
json.dump(doc, open(OUT, "w"), indent=1)
print(len(out), sorted(set(r["op"] for r in out)))
