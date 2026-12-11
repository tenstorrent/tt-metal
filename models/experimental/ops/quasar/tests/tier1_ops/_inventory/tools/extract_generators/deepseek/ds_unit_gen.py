# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, math

OUT = "/tmp/claude-1211405880/s/892938608155/scratchpad/unit_t3k.json"
U = "models/demos/deepseek_v3/tests/unit/"
MODEL = ["deepseek-v3"]
SKU = ["wh_llmbox"]
M18 = {"shape": [1, 8], "skus": SKU}
M11 = {"shape": [1, 1], "skus": SKU}


def mem(layout="INTERLEAVED", buf="DRAM", shard=None):
    return {"layout": layout, "buffer": buf, "shard": shard}


DRAM = mem()
L1 = mem(buf="L1")


def sh(grid, shape, o="ROW_MAJOR"):
    return {"grid": grid, "shape": list(shape), "orientation": o}


def T(shape, dtype="BFLOAT16", layout="TILE", m=None):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": m or DRAM}


def MEM(m):
    d = dict(m)
    d["k"] = "mem"
    return d


def lit(v):
    return {"k": "lit", "v": v}


def cfg(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


def ckc(fid, approx, fp32, l1):
    return cfg(
        "WormholeComputeKernelConfig",
        math_fidelity=fid,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=l1,
    )


LOFI = ckc("LoFi", False, False, True)
HIFI2 = ckc("HiFi2", True, True, True)
HIFI2_FP16 = ckc("HiFi2", False, False, True)
SDPA = ckc("HiFi4", False, True, False)
HIFI4_NOFP32 = ckc("HiFi4", False, False, True)
HIFI4_APPROX = ckc("HiFi4", True, False, False)

recs = {}


def add(
    op,
    source,
    rid,
    args,
    kwargs=None,
    outs=None,
    mesh=M18,
    phase="unit",
    conf="resolved",
    notes="",
    multi=False,
    ccl=None,
    count=None,
):
    kwargs = kwargs or {}
    key = json.dumps([op, args, kwargs, mesh["shape"]], sort_keys=True)
    if key in recs:
        r = recs[key]
        if rid not in r["reached_from"]:
            r["reached_from"].append(rid)
        if source not in r["source"].split("; "):
            r["source"] += "; " + source
        if phase not in r["phase"].split("/"):
            r["phase"] += "/" + phase
        return
    r = {
        "op": op,
        "source": source,
        "reached_from": [rid],
        "models": MODEL,
        "phase": phase,
        "mesh": mesh,
        "multi_device": multi,
    }
    if multi:
        r["ccl"] = ccl
    r.update({"args": args, "kwargs": kwargs, "outs": outs or [], "confidence": conf, "notes": notes})
    if count:
        r["count_hint"] = count
    recs[key] = r


def crs_rowwise(n, gx, gy):
    rows = n // gx
    rem = n % gx
    out = []
    if rows:
        out.append([0, 0, gx - 1, rows - 1])
    if rem:
        out.append([0, rows, rem - 1, rows])
    return out


TRACE = ["notrace", "trace"]
REPL = "replicated (ReplicateTensorToMesh) -> per-device shape = full shape"

# ---- test_concat
f = U + "test_concat.py"
lists = [
    [(1, 32, 32, 512), (1, 32, 32, 64)],
    [(1, 16, 32, 576)] * 8,
    [(1, 1, 32, 512), (1, 1, 32, 64)],
    [(1, 4, 128, 512)] * 8,
    [(1, 16, 32, 128)] * 8,
]
for i, sl in enumerate(lists):
    for dim in (3, 1):
        if len(set(tuple(x for j, x in enumerate(s) if j != dim) for s in sl)) != 1:
            continue
        out = list(sl[0])
        out[dim] = sum(s[dim] for s in sl)
        for tr in TRACE:
            add(
                "ttnn.concat",
                f + ":85",
                f"{f}::test_concat_deepseek[shape_list{i}-dim{dim}-{tr}]",
                [{"k": "tlist", "v": [T(s) for s in sl]}],
                {"dim": lit(dim)},
                [T(out)],
                notes=REPL + "; bf16 TILE DRAM inputs",
            )
# ---- test_embedding
f = U + "test_embedding.py"
for i, (ish, wsh) in enumerate([([1, 1, 1, 32], [1, 1, 4096, 64]), ([1, 1, 1, 32], [1, 1, 129280, 224])]):
    for tr in TRACE:
        add(
            "ttnn.embedding",
            f + ":55",
            f"{f}::test_embedding[shape_pair{i}-{tr}]",
            [T(ish[-2:], "UINT32", "ROW_MAJOR"), T(wsh[-2:], "BFLOAT16", "ROW_MAJOR")],
            {"layout": {"k": "layout", "v": "TILE"}},
            [T([1, 32, wsh[-1]])],
            notes="input/weights from_torch w/o layout -> ROW_MAJOR, no mesh_mapper -> replicated; 2D input [1,32]",
        )
# ---- test_gather
f = U + "test_gather.py"
for tr in TRACE:
    add(
        "ttnn.gather",
        f + ":54",
        f"{f}::test_gather_deepseek[{tr}]",
        [T([1, 1, 32, 256], m=L1), lit(3)],
        {"index": T([1, 1, 32, 8], "UINT16", m=L1)},
        [T([1, 1, 32, 8], m=L1)],
        notes=REPL,
    )
# ---- test_mesh_partition
f = U + "test_mesh_partition.py"
for s in [[1, 32, 128, 576], [1, 32, 32, 576], [1, 128, 32, 512]]:
    o = list(s)
    o[1] //= 8
    for tr in TRACE:
        add(
            "ttnn.mesh_partition",
            f + ":71",
            f"{f}::test_mesh_partition_deepseek[{'x'.join(map(str,s))}-{tr}]",
            [T(s)],
            {"dim": lit(1), "cluster_axis": lit(1)},
            [T(o)],
            multi=True,
            ccl={"cluster_axis": 1, "topology": None, "num_links": None, "dim": 1, "ring_size": 8},
            notes="replicated input, each device keeps its 1/8 slice along dim 1 (no fabric traffic, but mesh-aware)",
        )
# ---- test_pad
f = U + "test_pad.py"
for i, (s, p, v, m) in enumerate(
    [
        ((1, 1, 32, 576), (1, 32, 32, 576), 0, DRAM),
        ((1, 32, 8, 32), (1, 32, 32, 64), "-inf", L1),
        ((1, 1, 32, 8), (1, 1, 32, 64), "-inf", L1),
    ]
):
    for tr in TRACE:
        add(
            "ttnn.pad",
            f + ":51",
            f"{f}::test_pad_deepseek[test_config{i}-{tr}]",
            [T(s, m=m), lit(list(p)), lit([0, 0, 0, 0])],
            {"value": lit(v), "use_multicore": lit(True)},
            [T(p, m=m)],
            notes=REPL + ("; value=float('-inf') encoded as string" if v == "-inf" else ""),
        )
# ---- test_permute
f = U + "test_permute.py"
for i, (s, perm, lay, m) in enumerate(
    [((32, 1, 16, 128), (1, 2, 0, 3), "TILE", DRAM), ((7168, 1, 32, 8), (3, 1, 2, 0), "ROW_MAJOR", L1)]
):
    o = [s[j] for j in perm]
    for tr in TRACE:
        add(
            "ttnn.permute",
            f + ":48",
            f"{f}::test_permute_deepseek[test_config{i}-{tr}]",
            [T(s, layout=lay, m=m), lit(list(perm))],
            {},
            [T(o, layout=lay, m=m)],
            notes=REPL,
        )
# ---- test_reduce
f = U + "test_reduce.py"
for s, sid in [((1, 32, 8, 2), "32x8x2"), ((1, 1, 32, 8), "1x32x8")]:
    o = list(s)
    o[-1] = 1
    kw = {"dim": lit(-1), "keepdim": lit(True), "memory_config": MEM(L1), "compute_kernel_config": SDPA}
    add(
        "ttnn.sum",
        f + ":45",
        f"{f}::test_reduce_sum_single_device[{sid}]",
        [T(s, m=L1)],
        kw,
        [T(o, m=L1)],
        mesh=M11,
        notes="single `device` fixture (device 0 of T3K)",
    )
    for tr in TRACE:
        add(
            "ttnn.sum",
            f + ":97",
            f"{f}::test_reduce_sum_mesh_device[{sid}-{tr}]",
            [T(s, m=L1)],
            kw,
            [T(o, m=L1)],
            notes=REPL + "; mesh_device (8,8) indirect param ignored by deepseek fixture -> MESH_DEVICE=T3K (1,8)",
        )
# ---- test_repeat
f = U + "test_repeat.py"
for i, (s, r, dt, m) in enumerate(
    [
        ([1, 1, 1, 256], [1, 32, 1, 1], "FLOAT32", DRAM),
        ([1, 1, 1, 8], [1, 32, 1, 1], "BFLOAT16", DRAM),
        ([1, 1, 1, 4], [1, 32, 1, 1], "BFLOAT16", DRAM),
        ([1, 1, 256, 1], [1, 1, 1, 32], "BFLOAT16", DRAM),
        ([1, 1, 1, 8], [1, 32, 1, 1], "BFLOAT16", DRAM),
        ([1, 1, 128, 7168], [1, 8, 1, 1], "BFLOAT16", L1),
        ([1, 1, 32, 8], [1, 7168, 1, 1], "BFLOAT16", L1),
    ]
):
    o = [a * b for a, b in zip(s, r)]
    for tr in TRACE:
        add(
            "ttnn.repeat",
            f + ":44",
            f"{f}::test_repeat[s{i}-{tr}]",
            [T(s, dt, "ROW_MAJOR", m), lit(r)],
            {},
            [T(o, dt, "ROW_MAJOR", m)],
            notes=REPL,
        )
# ---- test_reshape
f = U + "test_reshape.py"
for i, (a, b, lay, m) in enumerate(
    [
        ([1, 1, 32, 3072], [1, 32, 16, 192], "TILE", DRAM),
        ([1, 32, 128, 128], [1, 1, 32, 16384], "TILE", DRAM),
        ([1, 1, 32, 256], [1, 32, 8, 32], "TILE", L1),
        ([1, 32, 8, 1], [1, 1, 32, 8], "TILE", L1),
        ([1, 1, 32, 8], [1, 1, 256, 1], "ROW_MAJOR", DRAM),
        ([1, 1, 256, 32], [1, 1, 32, 256], "ROW_MAJOR", DRAM),
    ]
):
    for tr in TRACE:
        add(
            "ttnn.reshape",
            f + ":49",
            f"{f}::test_reshape[s{i}-{tr}]",
            [T(a, layout=lay, m=m), lit(b)],
            {},
            [T(b, layout=lay, m=m)],
            notes=REPL,
        )
# ---- test_scatter
f = U + "test_scatter.py"
for tr in TRACE:
    add(
        "ttnn.scatter",
        f + ":88",
        f"{f}::test_scatter[{tr}]",
        [
            T([1, 1, 32, 8], layout="ROW_MAJOR"),
            lit(3),
            T([1, 1, 32, 4], "UINT16", "ROW_MAJOR", L1),
            T([1, 1, 32, 4], layout="ROW_MAJOR"),
        ],
        {},
        [T([1, 1, 32, 8], layout="ROW_MAJOR")],
        notes=REPL,
    )
# ---- test_slice
f = U + "test_slice.py"
for i, (s, st, en) in enumerate(
    [
        ([32, 1, 16, 192], [0, 0, 0, 0], [32, 1, 16, 128]),
        ([32, 1, 16, 192], [0, 0, 0, 128], [32, 1, 16, 192]),
        ([1, 1, 32, 576], [0, 0, 0, 0], [1, 1, 32, 512]),
        ([1, 1, 32, 576], [0, 0, 0, 512], [1, 1, 32, 576]),
    ]
):
    o = [e - b for b, e in zip(st, en)]
    for tr in TRACE:
        add("ttnn.slice", f + ":64", f"{f}::test_slice[s{i}-{tr}]", [T(s), lit(st), lit(en)], {}, [T(o)], notes=REPL)
# ---- test_tilize
f = U + "test_tilize.py"
for i, (s, dt, m) in enumerate(
    [
        ([1, 1, 32, 256], "FLOAT32", DRAM),
        ([1, 1, 32, 256], "BFLOAT16", DRAM),
        ([1, 8, 128, 7168], "BFLOAT16", L1),
        ([8, 1, 32, 7168], "BFLOAT16", L1),
    ]
):
    for tr in TRACE:
        add(
            "ttnn.tilize",
            f + ":43",
            f"{f}::test_tilize[s{i}-{tr}]",
            [T(s, dt, "ROW_MAJOR", m)],
            {},
            [T(s, dt, "TILE", m)],
            notes=REPL + "; skip_with_llk_assert inactive (LLK asserts not enabled in this CI env)",
        )
for tr in TRACE:
    add(
        "ttnn.tilize_with_val_padding",
        f + ":79",
        f"{f}::test_tilize_with_val_padding[{tr}]",
        [T([1, 1, 32, 8], layout="ROW_MAJOR"), lit([1, 1, 32, 32]), lit(0)],
        {},
        [T([1, 1, 32, 32])],
        notes=REPL,
    )
# ---- test_untilize
f = U + "test_untilize.py"
for i, (s, m) in enumerate(
    [([1, 1, 4096, 64], DRAM), ([1, 1, 129280, 224], DRAM), ([1, 1, 32, 7168], L1), ([1, 8, 128, 7168], L1)]
):
    for tr in TRACE:
        add(
            "ttnn.untilize",
            f + ":42",
            f"{f}::test_untilize[s{i}-{tr}]",
            [T(s, m=m)],
            {},
            [T(s, layout="ROW_MAJOR", m=m)],
            notes=REPL,
        )
for i, (s, dt) in enumerate([([1, 1, 32, 4], "UINT16"), ([1, 1, 32, 8], "UINT16"), ([1, 1, 32, 8], "BFLOAT16")]):
    for tr in TRACE:
        add(
            "ttnn.untilize_with_unpadding",
            f + ":81",
            f"{f}::test_untilize_with_unpadding[s{i}-{tr}]",
            [T(s, dt, m=L1), lit([x - 1 for x in s])],
            {},
            [T(s, dt, "ROW_MAJOR", L1)],
            notes=REPL,
        )
# ---- test_topk
f = U + "test_topk.py"
for s, k, tid in [
    ([1, 32, 8, 64], 2, "topk_within_expert_groups"),
    ([1, 1, 32, 64], 4, "topk_expert_groups"),
    ([1, 1, 32, 256], 8, "topk_experts"),
]:
    o = list(s)
    o[-1] = k
    kw = {"k": lit(k), "dim": lit(-1), "largest": lit(True), "sorted": lit(True), "memory_config": MEM(L1)}
    outs = [T(o, m=L1), T(o, "UINT16", m=L1)]
    add(
        "ttnn.topk",
        f + ":48",
        f"{f}::test_topk_single_device[{tid}]",
        [T(s, m=L1)],
        kw,
        outs,
        mesh=M11,
        conf="inferred",
        notes="single `device`; index dtype UINT16 assumed (ttnn topk default for W<=65536)",
    )
    kw2 = dict(kw)
    kw2["sub_core_grids"] = lit([[0, 0, 6, 7]])
    for tr in TRACE:
        add(
            "ttnn.topk",
            f + ":105",
            f"{f}::test_topk_mesh_device[{tid}-{tr}]",
            [T(s, m=L1)],
            kw2,
            outs,
            conf="inferred",
            notes=REPL
            + "; sub_core_grids=CoreRangeSet{(0,0)-(6,7)} encoded as lit [[x0,y0,x1,y1]]; index dtype UINT16 assumed",
        )
# ---- test_transpose
f = U + "test_transpose.py"
for i, (s, tt) in enumerate(
    [
        ([1, 1, 32, 64], "HC"),
        ([1, 16, 32, 512], "HC"),
        ([32, 1, 16, 64], "CN"),
        ([1, 32, 16, 576], "HC"),
        ([1, 128, 32, 576], "HC"),
        ([1, 32, 1, 64], "HC"),
        ([1, 32, 32, 576], "HC"),
        ([1, 32, 128, 512], "HC"),
        ([1, 32, 16, 512], "HC"),
        ([1, 128, 32, 128], "HC"),
    ]
):
    d1, d2 = (1, 2) if tt == "HC" else (0, 1)
    o = list(s)
    o[d1], o[d2] = o[d2], o[d1]
    for tr in TRACE:
        add(
            "ttnn.transpose",
            f + ":53",
            f"{f}::test_transpose[s{i}-{tt}-{tr}]",
            [T(s), lit(d1), lit(d2)],
            {"pad_value": lit(0)},
            [T(o)],
            notes=REPL,
        )
# ---- test_to_memory_config (sharded_to_interleaved)
f = U + "test_to_memory_config.py"
for s, ty, cores, ss in [([1, 1, 32, 512], "W", (2, 8), (32, 32)), ([1, 32, 16, 64], "H", (4, 8), (32, 64))]:
    g = [[0, 0, cores[0] - 1, cores[1] - 1]]
    lay = "WIDTH_SHARDED" if ty == "W" else "HEIGHT_SHARDED"
    for tr in TRACE:
        add(
            "ttnn.to_memory_config",
            f + ":202",
            f"{f}::test_sharded_to_interleaved[{ty}-{tr}]",
            [T(s, m=mem(lay, "L1", sh(g, ss))), MEM(L1)],
            {},
            [T(s, m=L1)],
            notes=REPL + "; H shard height uses tile-padded [1,32,32,64] -> 1024/32 cores",
        )
# ---- test_deepseek_moe_post_combine_tilize (shard orientation, single device)
f = U + "test_deepseek_moe_post_combine_tilize.py"
for s, ss, ge in [
    ((1, 1, 64, 128), [32, 64], (1, 1)),
    ((1, 1, 128, 128), [32, 64], (1, 3)),
    ((1, 1, 64, 256), [32, 64], (3, 1)),
    ((8, 1, 32, 1024), [32, 256], (3, 7)),
]:
    for o in ("ROW_MAJOR", "COL_MAJOR"):
        om = mem("ND_SHARDED", "L1", sh([[0, 0, ge[0], ge[1]]], ss, o))
        add(
            "ttnn.experimental.deepseek_moe_post_combine_tilize",
            f + ":149",
            f"{f}::test_deepseek_moe_post_combine_tilize_shard_orientation[{'x'.join(map(str,s))}-{o.lower()}]",
            [T(s, layout="ROW_MAJOR")],
            {"output_memory_config": MEM(om)},
            [T(s, m=om)],
            mesh=M11,
            notes="single `device`; MemoryConfig(L1, NdShardSpec) -> ND_SHARDED; output layout TILE assumed (op tilizes)",
            conf="inferred" if False else "resolved",
        )

# ---- test_matmul DRAM sharded
f = U + "test_matmul.py"


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def fld(n, mx=8):
    return max([d for d in divisors(n) if d <= mx] or [1])


def in0bw(kt, nt, ins):
    pck = kt // ins
    base = fld(pck)
    pwn = math.ceil(nt / 8)
    bud = 800 * 1024 // (3 * 1088)
    for bw in range(min(16, kt), base, -1):
        if kt % bw:
            continue
        if pck % bw and bw % pck:
            continue
        if bw * pwn <= bud:
            return bw
    return base


def ru(x, m=32):
    return (x + m - 1) // m * m


for (Mm, K, N), tid in zip(
    [(32, 7168, 2304), (32, 2304, 7168), (32, 7168, 256), (32, 256, 7168), (32, 7168, 4064)],
    [
        "32x7168x2304_mlp_w1_style",
        "32x2304x7168_mlp_w2_style",
        "32x7168x256_small_output",
        "32x256x7168_small_input",
        "32x7168x4064_lm_head_style",
    ],
):
    if (Mm, K, N) == (32, 7168, 256):
        continue  # watcher skip
    inc = max(d for d in divisors(K // 32) if d <= 64)
    outc = max(d for d in divisors(math.ceil(N / 32)) if d <= 64)
    pc = cfg(
        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
        in0_block_w=in0bw(K // 32, math.ceil(N / 32), inc),
        per_core_M=1,
        per_core_N=math.ceil(N / 32) // outc,
        fused_activation=None,
    )
    in0m = mem("WIDTH_SHARDED", "L1", sh(crs_rowwise(inc, 8, 8), (32, ru(K // inc))))
    outm = mem("WIDTH_SHARDED", "L1", sh(crs_rowwise(outc, 8, 8), (32, ru(N // outc))))
    w = mem("WIDTH_SHARDED", "DRAM", sh([[0, 0, 11, 0]], (K, ru(math.ceil(N / 12)))))
    nts = f"grid 8x8 (64 cores; ROW dispatch); input shards={inc}, output shards={outc}; WH dram_grid 12x1; TT_DRAM_SHARDED_MULTICORE unset -> with_dram_sharded_cores_per_bank no-op"
    for mesh, ids, src in [
        (M11, [f"{f}::test_matmul_dram_sharded_single_device[bf16_bf4b_bf16-{tid}]"], (":135", ":146", ":156")),
        (
            M18,
            [f"{f}::test_matmul_dram_sharded_mesh_device[{tr}-bf16_bf4b_bf16-{tid}]" for tr in TRACE],
            (":354", ":366", ":374"),
        ),
    ]:
        for rid in ids:
            add(
                "ttnn.to_memory_config",
                f + src[0],
                rid,
                [T([1, 1, Mm, K]), MEM(in0m)],
                {},
                [T([1, 1, Mm, K], m=in0m)],
                mesh=mesh,
                notes=nts,
            )
            add(
                "ttnn.linear",
                f + src[1],
                rid,
                [T([1, 1, Mm, K], m=in0m), T([1, 1, K, N], "BFLOAT4_B", m=w)],
                {
                    "program_config": pc,
                    "memory_config": MEM(outm),
                    "dtype": {"k": "dtype", "v": "BFLOAT16"},
                    "compute_kernel_config": LOFI,
                },
                [T([1, 1, Mm, N], m=outm)],
                mesh=mesh,
                notes=nts,
            )
            add(
                "ttnn.sharded_to_interleaved",
                f + src[2],
                rid,
                [T([1, 1, Mm, N], m=outm), MEM(DRAM)],
                {},
                [T([1, 1, Mm, N])],
                mesh=mesh,
                notes=nts,
            )
# interleaved
ilist = [
    ((1, 1, 32, 896), (1, 1, 896, 1536), "BFLOAT8_B", DRAM, DRAM, HIFI2_FP16, "32x896x1536_HiFi2_FP16_DRAM"),
    ((1, 1, 32, 1536), (1, 1, 1536, 3072), "BFLOAT8_B", DRAM, DRAM, HIFI2_FP16, "32x1536x3072_HiFi2_FP16_DRAM"),
    ((1, 16, 32, 128), (1, 16, 128, 512), "BFLOAT8_B", DRAM, DRAM, HIFI2_FP16, "16x32x128x512_HiFi2_FP16_DRAM_batched"),
    ((1, 1, 32, 896), (1, 1, 896, 576), "BFLOAT8_B", DRAM, DRAM, HIFI2_FP16, "32x896x576_HiFi2_FP16_DRAM"),
    ((1, 16, 32, 512), (1, 16, 512, 128), "BFLOAT8_B", DRAM, DRAM, HIFI2_FP16, "16x32x512x128_HiFi2_FP16_DRAM_batched"),
    ((1, 1, 32, 16384), (1, 1, 16384, 896), "BFLOAT8_B", DRAM, DRAM, HIFI2_FP16, "32x16384x896_HiFi2_FP16_DRAM"),
    ((1, 1, 32, 7168), (1, 1, 7168, 256), "BFLOAT16", L1, L1, HIFI2, "32x7168x256_HiFi2_L1_fp32acc"),
    ((1, 8, 128, 7168), (1, 8, 7168, 2048), "BFLOAT4_B", L1, L1, LOFI, "8x128x7168x2048_LoFi_L1_batched"),
    ((1, 8, 128, 2048), (1, 8, 2048, 7168), "BFLOAT4_B", L1, L1, LOFI, "8x128x2048x7168_LoFi_L1_batched"),
]
for a, b, bdt, am, om, ck, tid in ilist:
    o = list(a[:-1]) + [b[-1]]
    args = [T(a, m=am), T(b, bdt)]
    kw = {"memory_config": MEM(om), "dtype": {"k": "dtype", "v": "BFLOAT16"}, "compute_kernel_config": ck}
    nt = "no program_config (auto-selected, shape-dependent); in1 DRAM interleaved"
    add(
        "ttnn.matmul",
        f + ":522",
        f"{f}::test_matmul_interleaved_single_device[out_bf16-{tid}]",
        args,
        kw,
        [T(o, m=om)],
        mesh=M11,
        notes=nt,
    )
    for tr in TRACE:
        add(
            "ttnn.matmul",
            f + ":760",
            f"{f}::test_matmul_interleaved_mesh_device[{tr}-out_bf16-{tid}]",
            args,
            kw,
            [T(o, m=om)],
            notes=nt + "; " + REPL,
        )

# ---- test_rmsnorm (unit)
f = U + "test_rmsnorm.py"
g47 = [[0, 0, 3, 6]]
ws = mem("WIDTH_SHARDED", "L1", sh(g47, (32, 32)))
lnpc = cfg(
    "LayerNormShardedMultiCoreProgramConfig",
    compute_with_storage_grid_size=[4, 7],
    subblock_w=1,
    block_h=1,
    block_w=1,
    inplace=False,
)
statsm = mem("WIDTH_SHARDED", "L1", sh([[0, 0, 0, 0]], (32, 256)))
nt = "create_sharded_norm_config(grid 4x7, 896, 32): block_w=1, subblock_w=1, block_h=1"
for rid, src, mesh in [(f"{f}::test_rmsnorm_pre_all_gather_single_device", (":105", ":108"), M11)] + [
    (f"{f}::test_rmsnorm_pre_all_gather_mesh_device[{tr}]", (":195", ":198"), M18) for tr in TRACE
]:
    add(
        "ttnn.to_memory_config",
        f + src[0],
        rid,
        [T([1, 1, 32, 896]), MEM(ws)],
        {},
        [T([1, 1, 32, 896], m=ws)],
        mesh=mesh,
        notes="DRAM -> width-sharded 28 cores (4x7) shard (32,32)",
    )
    add(
        "ttnn.rms_norm_pre_all_gather",
        f + src[1],
        rid,
        [T([1, 1, 32, 896], m=ws)],
        {"compute_kernel_config": HIFI4_APPROX, "program_config": lnpc, "dtype": {"k": "dtype", "v": "BFLOAT16"}},
        [T([1, 1, 32, 32], m=mem("WIDTH_SHARDED", "L1", None))],
        mesh=mesh,
        conf="resolved",
        notes=nt + "; output stats mem inferred (sharded)",
    )
rid = f"{f}::test_rmsnorm_post_all_gather"
add(
    "ttnn.to_memory_config",
    f + ":332",
    rid,
    [T([1, 1, 32, 896]), MEM(ws)],
    {},
    [T([1, 1, 32, 896], m=ws)],
    mesh=M11,
    notes="DRAM -> width-sharded 28 cores (4x7) shard (32,32)",
)
add(
    "ttnn.to_memory_config",
    f + ":352",
    rid,
    [T([1, 1, 32, 256]), MEM(statsm)],
    {},
    [T([1, 1, 32, 256], m=statsm)],
    mesh=M11,
    notes="stats DRAM -> width-sharded 1 core shard (32,256)",
)
add(
    "ttnn.rms_norm_post_all_gather",
    f + ":355",
    rid,
    [T([1, 1, 32, 896], m=ws), T([1, 1, 32, 256], m=statsm)],
    {
        "epsilon": lit(1e-6),
        "weight": T([1, 1, 28, 32], layout="ROW_MAJOR"),
        "compute_kernel_config": HIFI4_APPROX,
        "program_config": lnpc,
        "dtype": {"k": "dtype", "v": "BFLOAT16"},
    },
    [T([1, 1, 32, 896], m=ws)],
    mesh=M11,
    notes=nt + "; skip_with_llk_assert inactive",
)
for s, w, sid in [((1, 1, 32, 1536), (1, 1, 48, 32), "32x1536"), ((1, 1, 32, 512), (1, 1, 16, 32), "32x512")]:
    args = [T(s)]
    kw = {
        "epsilon": lit(1e-6),
        "weight": T(w, layout="ROW_MAJOR"),
        "compute_kernel_config": LOFI,
        "program_config": cfg("LayerNormDefaultProgramConfig"),
        "memory_config": MEM(DRAM),
    }
    add("ttnn.rms_norm", f + ":600", f"{f}::test_rmsnorm_single_device[{sid}]", args, kw, [T(s)], mesh=M11)
    for tr in TRACE:
        add("ttnn.rms_norm", f + ":672", f"{f}::test_rmsnorm_mesh_device[{tr}-{sid}]", args, kw, [T(s)], notes=REPL)

# ---- test_rms_norm.py (module)
f = "models/demos/deepseek_v3/tests/test_rms_norm.py"
R = "models/demos/deepseek_v3/tt/rms_norm/"
cases = [
    (None, "Dist", "hidden_size"),
    ("model.layers.0.input_layernorm", "Dist", "hidden_size"),
    ("model.layers.0.post_attention_layernorm", "Dist", "hidden_size"),
    (None, "RMS", "kv_lora_rank"),
    (None, "RMS", "q_lora_rank"),
    ("model.layers.0.self_attn.kv_a_layernorm", "RMS", "kv_lora_rank"),
    ("model.layers.0.self_attn.q_a_layernorm", "RMS", "q_lora_rank"),
]
H = {"hidden_size": 7168, "kv_lora_rank": 512, "q_lora_rank": 1536}
runs = []
for mode, sl in [("decode", 32), ("prefill", 512)]:
    for i, (p, c, a) in enumerate(cases):
        runs.append((f"{f}::test_forward_pass[{p or 'random'}-{c}-{a}-{mode}-{sl}]", mode, sl, c, a, 32))
for p, c, a in [
    ("model.layers.0.input_layernorm", "Dist", "hidden_size"),
    ("model.layers.0.self_attn.kv_a_layernorm", "RMS", "kv_lora_rank"),
]:
    runs.append((f"{f}::test_mode_decode_forward_pass_batch_8_users_per_row[{p}-{c}-{a}]", "decode", 8, c, a, 8))
ag_ccl = {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 8}
for rid, mode, sl, c, a, bpr in runs:
    h = H[a]
    if c == "RMS":
        s = [1, 1, sl, h]
        add(
            "ttnn.rms_norm",
            R + "rms_norm.py:88",
            rid,
            [T(s, m=L1)],
            {
                "program_config": cfg("LayerNormDefaultProgramConfig"),
                "epsilon": lit(1e-6),
                "weight": T([1, 1, h // 32, 32], layout="ROW_MAJOR"),
                "compute_kernel_config": HIFI4_NOFP32,
            },
            [T(s, m=L1)],
            phase=mode,
            notes="RMSNorm (non-distributed): input replicated across 8 cols (ShardTensor2dMesh dims (0,None), 1 row), L1 interleaved -> _get_pc -> LayerNormDefaultProgramConfig; weight [1,1,h/32,32] RM DRAM replicated; memory_config not passed (None dropped)",
        )
    else:
        hd = h // 8
        s = [1, 1, sl, hd]
        if mode == "decode":
            im = mem("WIDTH_SHARDED", "L1", sh(g47, (ru(bpr), ru(hd // 28))))
            pc = lnpc
            stm = statsm
            stin = mem("WIDTH_SHARDED", "L1", None)
            pn = "decode: input width-sharded 4x7 shard (32,32) -> LayerNormShardedMultiCoreProgramConfig(grid 4x7, subblock_w 1, block_h 1, block_w 1)"
        else:
            im = DRAM
            pc = cfg("LayerNormDefaultProgramConfig")
            stm = DRAM
            stin = DRAM
            pn = "prefill: DRAM interleaved -> LayerNormDefaultProgramConfig; stats DRAM"
        st = [1, 1, sl, 32]
        ga = [1, 1, sl, 256]
        add(
            "ttnn.rms_norm_pre_all_gather",
            R + "distributed_rms_norm.py:187",
            rid,
            [T(s, m=im)],
            {"program_config": pc, "dtype": {"k": "dtype", "v": "BFLOAT16"}, "compute_kernel_config": HIFI4_NOFP32},
            [T(st, m=stin)],
            phase=mode,
            conf="inferred" if mode == "decode" else "resolved",
            notes=pn
            + "; hidden 7168 width-sharded over 8 devices (896/dev)"
            + ("; stats output mem inferred" if mode == "decode" else ""),
        )
        add(
            "ttnn.experimental.all_gather_async",
            R + "distributed_rms_norm.py:201",
            rid,
            [T(st, m=stin)],
            {
                "dim": lit(3),
                "cluster_axis": lit(1),
                "mesh_device": lit("mesh_device(1x8)"),
                "topology": lit("Linear"),
                "num_links": lit(1),
                "memory_config": MEM(stm),
                "multi_device_global_semaphore": lit("2x GlobalSemaphore (CCL.gather_sems)"),
                "barrier_semaphore": lit("GlobalSemaphore"),
            },
            [T(ga, m=stm)],
            phase=mode,
            multi=True,
            ccl=ag_ccl,
            conf="inferred",
            notes="AllGatherAsyncConfig via CCL.populate_all_gather_runtime_args; topology=optimal_topology (Linear, USE_TORUS_MODE unset); num_links=ttnn.get_num_links(T3K,axis1) assumed 1",
        )
        add(
            "ttnn.rms_norm_post_all_gather",
            R + "distributed_rms_norm.py:219",
            rid,
            [T(s, m=im), T(ga, m=stm)],
            {
                "program_config": pc,
                "epsilon": lit(1e-6),
                "weight": T([1, 1, 28, 32], layout="ROW_MAJOR"),
                "dtype": {"k": "dtype", "v": "BFLOAT16"},
                "compute_kernel_config": HIFI4_NOFP32,
            },
            [T(s, m=im)],
            phase=mode,
            notes=pn + "; weight [1,1,224,32] sharded dims (0,-2) -> [1,1,28,32] per device RM DRAM",
        )

skipped = [
    {
        "op": "ttnn.all_gather",
        "source": U + "test_all_gather.py:91",
        "reason": "test_deepseek: @skip_with_watcher (TT_METAL_WATCHER=30 set in CI) -> all 12 params skipped",
    },
    {
        "op": "ttnn.experimental.reduce_scatter_minimal_async",
        "source": U + "test_reduce_scatter.py:114",
        "reason": "test_nd requires_device TG only -> skipped on T3K",
    },
    {
        "op": "ttnn.to_memory_config (interleaved_to_sharded)",
        "source": U + "test_to_memory_config.py:131",
        "reason": "test_interleaved_to_sharded_deepseek requires_device TG/DUAL/QUAD",
    },
    {
        "op": "ttnn.experimental.deepseek_moe_post_combine_tilize + ttnn.multiply",
        "source": U + "test_deepseek_moe_post_combine_tilize.py:72",
        "reason": "test_deepseek_moe_post_combine_tilize requires_device TG",
    },
    {
        "op": "ttnn.rms_norm_pre_all_gather/all_gather_async/rms_norm_post_all_gather (TG)",
        "source": U + "test_rmsnorm.py:374",
        "reason": "test_rmsnorm_distributed_mesh_device requires_device TG/DUAL/QUAD",
    },
    {
        "op": "ttnn.typecast + ttnn.tilize (fp8)",
        "source": U + "test_tilize.py:107",
        "reason": "test_tilize_fp8 skips in body on non-Blackhole (WH)",
    },
    {
        "op": "ttnn.to_memory_config/ttnn.linear/ttnn.sharded_to_interleaved",
        "source": U + "test_matmul.py:215,284",
        "reason": "32x7168x256_small_output DRAM-sharded (single+mesh) skipped when watcher enabled (#36314)",
    },
]
notes = (
    "Static extraction, CI 'DeepSeek-V3 unit tests' on wh_llmbox, MESH_DEVICE=T3K, TT_METAL_WATCHER=30. "
    "Mesh: deepseek conftest mesh_device ignores the indirect (8,8) param and always opens SYSTEM_NAME_TO_MESH_SHAPE[T3K]=(1,8) with dispatch COL default; tests using the root `device` fixture run single-chip -> mesh [1,1]. "
    "All unit-test inputs are replicated (ReplicateTensorToMesh or no mapper), so per-device shape = full shape; only mesh_partition and the DistributedRMSNorm all_gather_async are multi_device. "
    "COVERED: test_concat_deepseek (8 valid of 10 shape/dim combos; 2 pytest.skip invalid), test_embedding, test_gather_deepseek, test_mesh_partition_deepseek, test_pad_deepseek, test_permute_deepseek, test_reduce_sum_single_device/_mesh_device, test_repeat, test_reshape, test_scatter, test_slice, test_tilize, test_tilize_with_val_padding, test_untilize, test_untilize_with_unpadding, test_topk_single_device/_mesh_device, test_transpose, test_sharded_to_interleaved, test_deepseek_moe_post_combine_tilize_shard_orientation, test_matmul_dram_sharded_single/mesh (4 of 5 shapes), test_matmul_interleaved_single/mesh, test_rmsnorm_pre_all_gather_single/mesh, test_rmsnorm_post_all_gather, test_rmsnorm_single/mesh_device; test_rms_norm.py test_forward_pass (7 norm variants x decode32/prefill512) + test_mode_decode_forward_pass_batch_8_users_per_row (2). "
    "SKIPPED: see skipped[] (watcher: all_gather + 32x7168x256 DRAM-sharded; TG-only: reduce_scatter, interleaved_to_sharded, post_combine_tilize iterations test, rmsnorm_distributed; fp8 tilize BH-only). LLK asserts not enabled so skip_with_llk_assert inactive. "
    "enable_trace=True variants use trace_region_size=0; the op is still executed once untraced before capture (same signature) so both variants are merged; trace capture itself may fail but that is irrelevant to op inventory. "
    "pytest ids in reached_from are descriptive approximations, not exact pytest node ids. "
    "DRAM-sharded matmul: WH grid 8x8 (ROW dispatch for mesh test; root device fixture default) -> in0_block_w via dram_decode_in0_block_w; TT_DRAM_SHARDED_MULTICORE unset. "
    "test_rms_norm.py: R1-0528 config hidden 7168, kv_lora 512, q_lora 1536, eps 1e-6; DEEPSEEK_MAX_SEQ_LEN_OVERRIDE unset -> prefill 512; USERS_PER_ROW=32. Real-weight vs random-weight variants have identical signatures (merged). Weight conversion (shard_and_save/from_torch) not recorded. "
    "Uncertain: all_gather_async num_links (assumed 1 from ttnn.get_num_links on T3K), topk index dtype, rms_norm_pre_all_gather output memory config for sharded input, pad value -inf encoded as string."
)
recl = list(recs.values())
json.dump({"cluster": "deepseek", "records": recl, "skipped": skipped, "notes": notes}, open(OUT, "w"), indent=1)
from collections import Counter

print(len(recl))
print(Counter(r["op"] for r in recl))
