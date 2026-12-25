# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, math, sys

OUT = sys.argv[1]
MESH = {"shape": [1, 4], "skus": ["bh_quietbox_2"]}
MODEL = ["z-image-turbo"]
DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}


def M():
    return dict(DRAM, k="mem")


def T(shape, dtype="BFLOAT16", layout="TILE"):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": dict(DRAM)}


def L(v):
    return {"k": "lit", "v": v}


def DT(v):
    return {"k": "dtype", "v": v}


def LY(v):
    return {"k": "layout", "v": v}


def CK(fid="HiFi4", approx=False, fp32=True, l1acc=False):
    return {
        "k": "cfg",
        "kind": "WormholeComputeKernelConfig",
        "fields": {"math_fidelity": fid, "math_approx_mode": approx, "fp32_dest_acc_en": fp32, "packer_l1_acc": l1acc},
    }


NORM_K = CK(l1acc=True)
RED_K = CK(l1acc=False)

T_TE = "models/demos/z_image_turbo/tests/test_text_encoder.py::test_text_encoder_vs_pytorch[mesh_device0]"
T_DIT = "models/demos/z_image_turbo/tests/test_dit.py::test_dit_vs_pytorch[mesh_device0]"
T_VAE = "models/demos/z_image_turbo/tests/test_vae.py::test_vae_vs_pytorch[mesh_device0]"
T_PIPE = "models/demos/z_image_turbo/tests/test_pipeline.py::test_z_image_turbo_pipeline[mesh_device0-device_params0]"
TE = "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py"
DIT = "models/demos/z_image_turbo/tt/dit/model_ttnn.py"
DCE = "models/demos/z_image_turbo/tt/dit/consteval.py"
VAE = "models/demos/z_image_turbo/tt/vae/model_ttnn.py"
VCE = "models/demos/z_image_turbo/tt/vae/consteval.py"
MGR = "models/tt_dit/parallel/manager.py"

recs = {}
order = []


def rec(
    op, src, phase, reached, args, kwargs=None, outs=None, conf="resolved", notes="", count=None, multi=False, ccl=None
):
    kwargs = kwargs or {}
    key = (op, json.dumps(args, sort_keys=True), json.dumps(kwargs, sort_keys=True))
    if key in recs:
        r = recs[key]
        for s in src.split("; "):
            if s not in r["_src"]:
                r["_src"].append(s)
        for x in reached:
            if x not in r["reached_from"]:
                r["reached_from"].append(x)
        if phase not in r["_ph"]:
            r["_ph"].append(phase)
        if notes and notes not in r["_notes"]:
            r["_notes"].append(notes)
        if count and count not in r["_cnt"]:
            r["_cnt"].append(count)
        rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
        if rank[conf] > rank[r["confidence"]]:
            r["confidence"] = conf
        return
    r = {
        "op": op,
        "_src": src.split("; "),
        "reached_from": list(reached),
        "models": MODEL,
        "_ph": [phase],
        "mesh": MESH,
        "multi_device": multi,
    }
    if ccl:
        r["ccl"] = ccl
    r.update(
        {
            "args": args,
            "kwargs": kwargs,
            "outs": outs or [],
            "_cnt": [count] if count else [],
            "confidence": conf,
            "_notes": [notes] if notes else [],
        }
    )
    recs[key] = r
    order.append(key)


def mm_cfg(Mm, K, N):
    mb, kb, nb = 8, 8, 8
    if math.ceil(Mm / 32) < mb:
        mb = 2
    if math.ceil(N / 32) < nb:
        nb = 2
    return {
        "k": "cfg",
        "kind": "MinimalMatmulConfig",
        "fields": {
            "M_block_size": mb,
            "K_block_size": kb,
            "N_block_size": nb,
            "subblock_h": 2,
            "subblock_w": 2,
            "compute_with_storage_grid_size": [11, 10],
        },
    }


# =========================== TEXT ENCODER ===========================
R = [T_TE, T_PIPE]
ph = "text_encoder"
S, H = 128, 2560
rec(
    "ttnn.to_layout",
    f"{TE}:161",
    ph,
    R,
    [T([1, S], "INT32", "ROW_MAJOR"), LY("TILE"), L(None)],
    {"memory_config": L(None)},
    [T([1, S], "INT32")],
    count="x1 per TE forward",
)
rec(
    "ttnn.typecast",
    f"{TE}:162",
    ph,
    R,
    [T([1, S], "INT32"), DT("UINT32")],
    {"memory_config": M()},
    [T([1, S], "UINT32")],
)
rec(
    "ttnn.to_layout",
    f"{TE}:164",
    ph,
    R,
    [T([1, S], "UINT32"), LY("ROW_MAJOR"), L(None)],
    {"memory_config": L(None)},
    [T([1, S], "UINT32", "ROW_MAJOR")],
)
rec(
    "ttnn.embedding",
    f"{TE}:167",
    ph,
    R,
    [T([1, S], "UINT32", "ROW_MAJOR"), T([151936, H], "BFLOAT16", "ROW_MAJOR")],
    {"padding_idx": L(None), "layout": LY("TILE"), "dtype": DT("BFLOAT16"), "memory_config": M()},
    [T([1, S, H])],
    conf="inferred",
    notes="embed_tokens replicated; vocab 151936 assumed from Qwen3-4B config (not checked offline)",
)
rec(
    "ttnn.reshape",
    f"{TE}:177; {TE}:286",
    ph,
    R,
    [T([1, S, H]), L([S, H])],
    {"memory_config": M()},
    [T([S, H])],
    count="x37 (embed + 36 layers>0 + final)",
)
rec(
    "ttnn.reshape",
    f"{TE}:286",
    ph,
    R,
    [T([S, H]), L([S, H])],
    {"memory_config": M()},
    [T([S, H])],
    count="layer 0 only (input already 2D)",
)
rec("ttnn.reshape", f"{TE}:141; {TE}:317", ph, R, [T([1, S, H]), L([S, H])], {"memory_config": M()}, [T([S, H])])


def te_rms(src, xs, ws, cnt):
    rec(
        "ttnn.rms_norm",
        src,
        ph,
        R,
        [T(xs)],
        {
            "epsilon": L(1e-6),
            "weight": T(ws),
            "bias": L(None),
            "residual_input_tensor": L(None),
            "memory_config": M(),
            "program_config": L(None),
            "compute_kernel_config": NORM_K,
        },
        [T(xs)],
        count=cnt,
        notes="norm weights are 1-D TILE (from_torch of [N] torch tensor)",
    )


te_rms(f"{TE}:291; {TE}:321", [S, H], [H], "x2 per layer x36")
te_rms(f"{TE}:392", [1, S, 8, 128], [128], "x36 (q_norm)")
te_rms(f"{TE}:439", [1, S, 2, 128], [128], "x36 (k_norm)")


def te_mm(src, a, w, out, act=None, cnt="x36"):
    rec(
        "ttnn.matmul",
        src,
        ph,
        R,
        [T(a), T(w)],
        {
            "transpose_a": L(False),
            "transpose_b": L(True),
            "memory_config": M(),
            "dtype": DT("BFLOAT16"),
            "program_config": L(None),
            "activation": L(act),
            "compute_kernel_config": L(None),
        },
        [T(out)],
        count=cnt,
        notes="TP=4 column/row-parallel weight shard (per device); program config auto",
    )


te_mm(f"{TE}:375", [S, H], [1024, H], [S, 1024])
te_mm(f"{TE}:422; {TE}:469", [S, H], [256, H], [S, 256], cnt="x2 per layer (k,v) x36")
te_mm(f"{TE}:554", [S, 1024], [H, 1024], [S, H])
te_mm(f"{TE}:630", [S, H], [2432, H], [S, 2432], act="silu")
te_mm(f"{TE}:643", [S, H], [2432, H], [S, 2432])
te_mm(f"{TE}:662", [S, 2432], [H, 2432], [S, H])
rec("ttnn.reshape", f"{TE}:387", ph, R, [T([S, 1024]), L([1, S, 8, 128])], {"memory_config": M()}, [T([1, S, 8, 128])])
rec(
    "ttnn.reshape",
    f"{TE}:434; {TE}:481",
    ph,
    R,
    [T([S, 256]), L([1, S, 2, 128])],
    {"memory_config": M()},
    [T([1, S, 2, 128])],
)
rec(
    "ttnn.permute",
    f"{TE}:404",
    ph,
    R,
    [T([1, S, 8, 128]), L([0, 2, 1, 3])],
    {"memory_config": M(), "pad_value": L(0.0)},
    [T([1, 8, S, 128])],
)
rec(
    "ttnn.permute",
    f"{TE}:451; {TE}:486",
    ph,
    R,
    [T([1, S, 2, 128]), L([0, 2, 1, 3])],
    {"memory_config": M(), "pad_value": L(0.0)},
    [T([1, 2, S, 128])],
)
for nh, src in ((8, f"{TE}:408"), (2, f"{TE}:455")):
    rec(
        "ttnn.experimental.rotary_embedding",
        src,
        ph,
        R,
        [T([1, nh, S, 128]), T([1, 1, S, 128]), T([1, 1, S, 128]), L(None)],
        {"memory_config": M()},
        [T([1, nh, S, 128])],
        notes="cos/sin precomputed host tables [1,1,128,128] replicated; token_index None (prefill)",
    )
rec(
    "ttnn.slice",
    f"{TE}:412",
    ph,
    R,
    [T([1, 8, S, 128]), L([0, 0, 0, 0]), L([1, 8, S, 128]), L([1, 1, 1, 1])],
    {"memory_config": M()},
    [T([1, 8, S, 128])],
)
rec(
    "ttnn.slice",
    f"{TE}:459",
    ph,
    R,
    [T([1, 2, S, 128]), L([0, 0, 0, 0]), L([1, 2, S, 128]), L([1, 1, 1, 1])],
    {"memory_config": M()},
    [T([1, 2, S, 128])],
)
for i in range(2):
    rec(
        "ttnn.slice",
        f"{TE}:592",
        ph,
        R,
        [T([1, 2, S, 128]), L([0, i, 0, 0]), L([1, i + 1, S, 128]), L([1, 1, 1, 1])],
        {"memory_config": M()},
        [T([1, 1, S, 128])],
        count="x2 (k,v) per layer x36",
    )
rec(
    "ttnn.concat",
    f"{TE}:602",
    ph,
    R,
    [{"k": "tlist", "v": [T([1, 1, S, 128])] * 8}],
    {"dim": L(1), "memory_config": M()},
    [T([1, 8, S, 128])],
    count="x2 (k,v) per layer x36",
    notes="GQA expand: each of 2 KV heads repeated 4x",
)
rec(
    "ttnn.matmul",
    f"{TE}:503",
    ph,
    R,
    [T([1, 8, S, 128]), T([1, 8, S, 128])],
    {"transpose_a": L(False), "transpose_b": L(True), "memory_config": M(), "dtype": DT("BFLOAT16")},
    [T([1, 8, S, S])],
    count="x36",
)
rec(
    "ttnn.multiply",
    f"{TE}:514",
    ph,
    R,
    [T([1, 8, S, S]), L(1.0 / math.sqrt(128))],
    {"dtype": DT("BFLOAT16"), "memory_config": M()},
    [T([1, 8, S, S])],
)
rec(
    "ttnn.add",
    f"{TE}:522",
    ph,
    R,
    [T([1, 8, S, S]), T([1, 1, S, S])],
    {"dtype": DT("BFLOAT16"), "memory_config": M()},
    [T([1, 8, S, S])],
    notes="causal mask broadcast",
)
rec("ttnn.softmax", f"{TE}:530", ph, R, [T([1, 8, S, S])], {"dim": L(-1), "memory_config": M()}, [T([1, 8, S, S])])
rec(
    "ttnn.matmul",
    f"{TE}:533",
    ph,
    R,
    [T([1, 8, S, S]), T([1, 8, S, 128])],
    {"transpose_a": L(False), "transpose_b": L(False), "memory_config": M(), "dtype": DT("BFLOAT16")},
    [T([1, 8, S, 128])],
)
rec(
    "ttnn.transformer.concatenate_heads",
    f"{TE}:544",
    ph,
    R,
    [T([1, 8, S, 128])],
    {"memory_config": M()},
    [T([1, S, 1024])],
    conf="inferred",
    notes="output rank per op impl ([1,1,S,1024] or [1,S,1024]); followed by reshape [S,1024]",
)
rec(
    "ttnn.reshape",
    f"{TE}:548",
    ph,
    R,
    [T([1, S, 1024]), L([S, 1024])],
    {"memory_config": M()},
    [T([S, 1024])],
    conf="inferred",
)
rec(
    "ttnn.reshape",
    f"{TE}:697",
    ph,
    R,
    [T([S, H]), L([1, 1, S, H])],
    {"memory_config": M()},
    [T([1, 1, S, H])],
    count="x2 per layer x36",
)
rec(
    "ttnn.reduce_scatter",
    f"{TE}:700",
    ph,
    R,
    [],
    {
        "input_tensor": T([1, 1, S, H]),
        "dim": L(3),
        "cluster_axis": L(1),
        "subdevice_id": L(None),
        "memory_config": M(),
        "num_links": L(None),
        "topology": L("Ring"),
        "compute_kernel_config": RED_K,
    },
    [T([1, 1, S, H // 4])],
    multi=True,
    ccl={"cluster_axis": 1, "topology": "Ring", "num_links": None, "dim": 3, "ring_size": 4},
    count="x2 per layer x36",
    notes="TP all-reduce = reduce_scatter + all_gather",
)
rec(
    "ttnn.reshape", f"{TE}:712", ph, R, [T([1, 1, S, H // 4]), L([S, H // 4])], {"memory_config": M()}, [T([S, H // 4])]
)
rec(
    "ttnn.all_gather",
    f"{TE}:716",
    ph,
    R,
    [],
    {
        "input_tensor": T([S, H // 4]),
        "dim": L(1),
        "cluster_axis": L(1),
        "subdevice_id": L(None),
        "memory_config": M(),
        "num_links": L(None),
        "topology": L("Ring"),
    },
    [T([S, H])],
    multi=True,
    ccl={"cluster_axis": 1, "topology": "Ring", "num_links": None, "dim": 1, "ring_size": 4},
    count="x2 per layer x36",
)
rec("ttnn.reshape", f"{TE}:727", ph, R, [T([S, H]), L([1, S, H])], {"memory_config": M()}, [T([1, S, H])])
rec(
    "ttnn.add",
    f"{TE}:307; {TE}:337",
    ph,
    R,
    [T([S, H]), T([1, S, H])],
    {"dtype": DT("BFLOAT16"), "memory_config": M()},
    [T([1, S, H])],
    count="x2 per layer x36",
)
rec(
    "ttnn.multiply",
    f"{TE}:656",
    ph,
    R,
    [T([S, 2432]), T([S, 2432])],
    {"dtype": DT("BFLOAT16"), "memory_config": M()},
    [T([S, 2432])],
)

# =========================== DIT ===========================
R = [T_DIT, T_PIPE]
ph = "dit"
HD = 3840
IMG = 1024
CAP = 128
JS = IMG + CAP
cnt_step = "per DIT forward (test_dit: 2 runs; pipeline: compile + trace capture + 8 replays x2 generations)"
# patchify
rec(
    "ttnn.reshape",
    f"{DIT}:433",
    ph,
    R,
    [T([16, 1, 64, 64], "BFLOAT16", "ROW_MAJOR"), L([16, 1, 1, 32, 2, 32, 2])],
    {"memory_config": M()},
    [T([16, 1, 1, 32, 2, 32, 2], "BFLOAT16", "ROW_MAJOR")],
)
rec(
    "ttnn.permute",
    f"{DIT}:434",
    ph,
    R,
    [T([16, 1, 1, 32, 2, 32, 2], "BFLOAT16", "ROW_MAJOR"), L([1, 3, 5, 2, 4, 6, 0])],
    {"memory_config": M(), "pad_value": L(0.0)},
    [T([1, 32, 32, 1, 2, 2, 16], "BFLOAT16", "ROW_MAJOR")],
)
rec(
    "ttnn.reshape",
    f"{DIT}:436",
    ph,
    R,
    [T([1, 32, 32, 1, 2, 2, 16], "BFLOAT16", "ROW_MAJOR"), L([IMG, 64])],
    {"memory_config": M()},
    [T([IMG, 64], "BFLOAT16", "ROW_MAJOR")],
)
rec(
    "ttnn.to_layout",
    f"{DIT}:438",
    ph,
    R,
    [T([IMG, 64], "BFLOAT16", "ROW_MAJOR"), LY("TILE")],
    {"memory_config": M()},
    [T([IMG, 64])],
)


def plain_mm(src, a, w, out, tb=False, ck=None, cnt=None, notes=""):
    kw = {"transpose_a": L(False), "transpose_b": L(tb), "memory_config": M(), "dtype": DT("BFLOAT16")}
    if ck:
        kw["compute_kernel_config"] = ck
    rec("ttnn.matmul", src, ph, R, [T(a), T(w)], kw, [T(out)], count=cnt, notes=notes)


def badd(src, a, b, out, dt="BFLOAT16", cnt=None, notes="", conf="resolved"):
    rec(
        "ttnn.add",
        src,
        ph,
        R,
        [T(a, "FLOAT32" if dt == "FLOAT32" else "BFLOAT16"), T(b, "FLOAT32" if dt == "FLOAT32" else "BFLOAT16")],
        {"dtype": DT(dt), "memory_config": M()},
        [T(out, dt)],
        count=cnt,
        notes=notes,
        conf=conf,
    )


def bmul(src, a, b, out, dt="BFLOAT16", adt=None, bdt=None, cnt=None, notes="", conf="resolved", alay="TILE"):
    rec(
        "ttnn.multiply",
        src,
        ph,
        R,
        [T(a, adt or dt, alay), T(b, bdt or dt)],
        {"dtype": DT(dt), "memory_config": M()},
        [T(out, dt)],
        count=cnt,
        notes=notes,
        conf=conf,
    )


def rsh(src, a, new, dt="BFLOAT16", lay="TILE", cnt=None, conf="resolved", notes=""):
    rec(
        "ttnn.reshape",
        src,
        ph,
        R,
        [T(a, dt, lay), L(new)],
        {"memory_config": M()},
        [T(new, dt, lay)],
        count=cnt,
        conf=conf,
        notes=notes,
    )


plain_mm(f"{DIT}:440", [IMG, 64], [64, HD], [IMG, HD])
badd(f"{DIT}:449", [IMG, HD], [HD], [IMG, HD])
rsh(f"{DIT}:456", [IMG, HD], [1, IMG, HD])
# timestep
bmul(
    f"{DIT}:491",
    [1],
    [1, 1],
    [1, 1],
    alay="ROW_MAJOR",
    conf="inferred",
    notes="timestep [1] BF16 ROW_MAJOR x _t_scale [1,1] TILE (1000.0); broadcast output shape/layout inferred",
)
rec(
    "ttnn.typecast",
    f"{DIT}:494",
    ph,
    R,
    [T([1, 1]), DT("FLOAT32")],
    {"memory_config": M()},
    [T([1, 1], "FLOAT32")],
    conf="inferred",
)
rsh(f"{DIT}:496", [1, 1], [1, 1], dt="FLOAT32", conf="inferred")
bmul(f"{DIT}:498", [1, 1], [1, 128], [1, 128], dt="FLOAT32")
rec("ttnn.cos", f"{DIT}:502", ph, R, [T([1, 128], "FLOAT32")], {"memory_config": M()}, [T([1, 128], "FLOAT32")])
rec("ttnn.sin", f"{DIT}:503", ph, R, [T([1, 128], "FLOAT32")], {"memory_config": M()}, [T([1, 128], "FLOAT32")])
rec(
    "ttnn.concat",
    f"{DIT}:505",
    ph,
    R,
    [{"k": "tlist", "v": [T([1, 128], "FLOAT32")] * 2}],
    {"dim": L(1), "memory_config": M()},
    [T([1, 256], "FLOAT32")],
)
rec(
    "ttnn.typecast",
    f"{DIT}:512",
    ph,
    R,
    [T([1, 256], "FLOAT32"), DT("BFLOAT16")],
    {"memory_config": M()},
    [T([1, 256])],
)
plain_mm(f"{DIT}:514", [1, 256], [256, 1024], [1, 1024])
badd(f"{DIT}:523", [1, 1024], [1024], [1, 1024])
rec("ttnn.silu", f"{DIT}:530", ph, R, [T([1, 1024])], {"memory_config": M()}, [T([1, 1024])])
plain_mm(f"{DIT}:532", [1, 1024], [1024, 256], [1, 256])
badd(f"{DIT}:541", [1, 256], [256], [1, 256])
rsh(f"{DIT}:548", [1, 256], [1, 256])
# cap embed
rsh(f"{DIT}:462", [1, CAP, 2560], [CAP, 2560], lay="ROW_MAJOR")
rec(
    "ttnn.to_layout",
    f"{DIT}:194",
    ph,
    R,
    [T([CAP, 2560], "BFLOAT16", "ROW_MAJOR"), LY("TILE")],
    {"memory_config": M()},
    [T([CAP, 2560])],
    notes="_ensure_tile before cap_embedder RMSNorm",
)


def drms(src, xs, ws, cnt=None, notes=""):
    rec(
        "ttnn.rms_norm",
        src,
        ph,
        R,
        [T(xs)],
        {"epsilon": L(1e-5), "weight": T(ws), "memory_config": M(), "compute_kernel_config": RED_K},
        [T(xs)],
        count=cnt,
        notes=notes,
    )


drms(f"{DIT}:214", [CAP, 2560], [1, 2560])
plain_mm(f"{DIT}:470", [CAP, 2560], [2560, HD], [CAP, HD])
badd(f"{DIT}:479", [CAP, HD], [HD], [CAP, HD])
rsh(f"{DIT}:486", [CAP, HD], [1, CAP, HD])
rsh(f"{DIT}:847", [1, IMG, HD], [1, IMG, HD])
rsh(f"{DIT}:849", [1, CAP, HD], [1, CAP, HD])


def freqs(S):
    # embed_freq / build_freqs
    def ef(n, tab_rows, half):
        rsh(f"{DIT}:684", [1, n], [n], dt="UINT32", lay="ROW_MAJOR")
        rec(
            "ttnn.embedding",
            f"{DIT}:685",
            ph,
            R,
            [T([n], "UINT32", "ROW_MAJOR"), T([tab_rows, half * 2], "BFLOAT16", "ROW_MAJOR")],
            {"padding_idx": L(None), "layout": LY("ROW_MAJOR"), "dtype": DT("BFLOAT16"), "memory_config": M()},
            [T([n, half * 2], "BFLOAT16", "ROW_MAJOR")],
            conf="inferred",
            notes="RoPE freq-table gather; F table rows = axes_lens[0] (diffusers default 1024; HF config value not checked offline), H/W 512",
        )
        rsh(f"{DIT}:693", [n, half * 2], [1, n, 1, half, 2], lay="ROW_MAJOR")

    if S in (IMG, JS):
        ef(IMG, 1024, 16)
        ef(IMG, 512, 24)
        rec(
            "ttnn.concat",
            f"{DIT}:676",
            ph,
            R,
            [
                {
                    "k": "tlist",
                    "v": [
                        T([1, IMG, 1, 16, 2], "BFLOAT16", "ROW_MAJOR"),
                        T([1, IMG, 1, 24, 2], "BFLOAT16", "ROW_MAJOR"),
                        T([1, IMG, 1, 24, 2], "BFLOAT16", "ROW_MAJOR"),
                    ],
                }
            ],
            {"dim": L(3), "memory_config": M()},
            [T([1, IMG, 1, 64, 2], "BFLOAT16", "ROW_MAJOR")],
        )
    if S in (CAP, JS):
        ef(CAP, 1024, 16)
        ef(CAP, 512, 24)
        rec(
            "ttnn.concat",
            f"{DIT}:681",
            ph,
            R,
            [
                {
                    "k": "tlist",
                    "v": [
                        T([1, CAP, 1, 16, 2], "BFLOAT16", "ROW_MAJOR"),
                        T([1, CAP, 1, 24, 2], "BFLOAT16", "ROW_MAJOR"),
                        T([1, CAP, 1, 24, 2], "BFLOAT16", "ROW_MAJOR"),
                    ],
                }
            ],
            {"dim": L(3), "memory_config": M()},
            [T([1, CAP, 1, 64, 2], "BFLOAT16", "ROW_MAJOR")],
        )
    if S == JS:
        rec(
            "ttnn.concat",
            f"{DIT}:668",
            ph,
            R,
            [
                {
                    "k": "tlist",
                    "v": [
                        T([1, IMG, 1, 64, 2], "BFLOAT16", "ROW_MAJOR"),
                        T([1, CAP, 1, 64, 2], "BFLOAT16", "ROW_MAJOR"),
                    ],
                }
            ],
            {"dim": L(1), "memory_config": M()},
            [T([1, JS, 1, 64, 2], "BFLOAT16", "ROW_MAJOR")],
        )
    rec(
        "ttnn.to_layout",
        f"{DIT}:588",
        ph,
        R,
        [T([1, S, 1, 64, 2], "BFLOAT16", "ROW_MAJOR"), LY("TILE")],
        {"memory_config": M()},
        [T([1, S, 1, 64, 2])],
        notes="RoPE tables rebuilt on device for q and k every attention (x2 per block)",
    )


def rope(S):
    freqs(S)
    nh = 8
    rsh(f"{DIT}:590", [1, S, nh, 128], [1, S, nh, 64, 2])
    for st, en, src in (([0, 0, 0, 0, 0], [1, S, nh, 64, 1], 591), ([0, 0, 0, 0, 1], [1, S, nh, 64, 2], 598)):
        rec(
            "ttnn.slice",
            f"{DIT}:{src}",
            ph,
            R,
            [T([1, S, nh, 64, 2]), L(st), L(en), L([1, 1, 1, 1, 1])],
            {"memory_config": M()},
            [T([1, S, nh, 64, 1])],
        )
    for st, en, src in (([0, 0, 0, 0, 0], [1, S, 1, 64, 1], 606), ([0, 0, 0, 0, 1], [1, S, 1, 64, 2], 613)):
        rec(
            "ttnn.slice",
            f"{DIT}:{src}",
            ph,
            R,
            [T([1, S, 1, 64, 2]), L(st), L(en), L([1, 1, 1, 1, 1])],
            {"memory_config": M()},
            [T([1, S, 1, 64, 1])],
        )
    bmul(
        f"{DIT}:622; {DIT}:623; {DIT}:633; {DIT}:636",
        [1, S, nh, 64, 1],
        [1, S, 1, 64, 1],
        [1, S, nh, 64, 1],
        dt="FLOAT32",
        adt="BFLOAT16",
        bdt="BFLOAT16",
        cnt="x4 per rope",
        notes="complex rope real/imag products, bf16 inputs -> f32 output",
    )
    rec(
        "ttnn.subtract",
        f"{DIT}:624",
        ph,
        R,
        [T([1, S, nh, 64, 1], "FLOAT32"), T([1, S, nh, 64, 1], "FLOAT32")],
        {"dtype": DT("FLOAT32"), "memory_config": M()},
        [T([1, S, nh, 64, 1], "FLOAT32")],
    )
    badd(f"{DIT}:639", [1, S, nh, 64, 1], [1, S, nh, 64, 1], [1, S, nh, 64, 1], dt="FLOAT32")
    rec(
        "ttnn.concat",
        f"{DIT}:647",
        ph,
        R,
        [{"k": "tlist", "v": [T([1, S, nh, 64, 1], "FLOAT32")] * 2}],
        {"dim": L(4), "memory_config": M()},
        [T([1, S, nh, 64, 2], "FLOAT32")],
    )
    rsh(f"{DIT}:650", [1, S, nh, 64, 2], [1, S, nh, 128], dt="FLOAT32")
    rec(
        "ttnn.permute",
        f"{DIT}:654",
        ph,
        R,
        [T([1, S, nh, 128], "FLOAT32"), L([0, 2, 1, 3])],
        {"memory_config": M(), "pad_value": L(0.0)},
        [T([1, nh, S, 128], "FLOAT32")],
    )
    rec(
        "ttnn.typecast",
        f"{DIT}:658",
        ph,
        R,
        [T([1, nh, S, 128], "FLOAT32"), DT("BFLOAT16")],
        {"memory_config": M()},
        [T([1, nh, S, 128])],
    )


def mmin(src, a, w, Mm, K, N):
    rec(
        "ttnn.experimental.minimal_matmul",
        src,
        ph,
        R,
        [],
        {
            "input_tensor": T(a),
            "weight_tensor": T(w),
            "config": mm_cfg(Mm, K, N),
            "compute_kernel_config": RED_K,
            "dtype": DT("BFLOAT16"),
            "memory_config": M(),
        },
        [T([Mm, N])],
        conf="inferred",
        notes="get_matmul_config: no table entry for this (M,K,N) on 11x10 -> default 8x8x8 blocks, subblock 2x2 (M_block->2 when M<256); BH compute grid assumed 11x10",
    )


def allreduce(S):
    rsh(f"{DIT}:348", [S, HD], [1, 1, S, HD])
    rec(
        "ttnn.experimental.reduce_scatter_minimal_async",
        f"{MGR}:964",
        ph,
        R,
        [T([1, 1, S, HD])],
        {
            "persistent_output_buffers": {"k": "tlist", "v": [T([1, 1, S, HD]), T([1, 1, S, HD // 4])]},
            "barrier_semaphore": L(None),
            "dim": L(3),
            "multi_device_global_semaphore": L("<rs ping-pong GlobalSemaphores>"),
            "num_links": L(1),
            "memory_config": M(),
            "topology": L("Ring"),
            "cluster_axis": L(1),
            "chunks_per_sync": L(2),
            "num_workers_per_link": L(2),
            "num_buffers_per_channel": L(2),
        },
        [T([1, 1, S, HD // 4])],
        multi=True,
        ccl={"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4},
        count="x2 per block",
        notes="CCLManager.reduce_scatter use_persistent_buffer=True; persistent [intermediate, output]",
    )
    hp = (16, 3, 2) if S > 512 else (10, 2, 2)
    rec(
        "ttnn.experimental.all_gather_async",
        f"{MGR}:925",
        ph,
        R,
        [T([1, 1, S, HD // 4])],
        {
            "persistent_output_buffer": T([1, 1, S, HD]),
            "barrier_semaphore": L(None),
            "dim": L(3),
            "multi_device_global_semaphore": L("<ag ping-pong GlobalSemaphores>"),
            "num_links": L(1),
            "topology": L("Ring"),
            "cluster_axis": L(1),
            "chunks_per_sync": L(hp[0]),
            "num_workers_per_link": L(hp[1]),
            "num_buffers_per_channel": L(hp[2]),
        },
        [T([1, 1, S, HD])],
        multi=True,
        ccl={"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4},
        count="x2 per block",
        notes="CCLManager.all_gather use_hyperparams (rows>512 -> 16/3/2 else 10/2/2), persistent buffer",
    )
    rsh(f"{DIT}:356", [1, 1, S, HD], [1, S, HD])


def attention(S, in_shape):
    rsh(f"{DIT}:247", in_shape, [S, HD])
    rec(
        "ttnn.experimental.minimal_matmul_split",
        f"{DIT}:253",
        ph,
        R,
        [T([S, HD]), T([HD, 3072])],
        {
            "chunks": L(3),
            "dim": L(-1),
            "config": mm_cfg(S, HD, 3072),
            "compute_kernel_config": RED_K,
            "dtype": DT("BFLOAT16"),
            "memory_config": M(),
        },
        [T([S, 1024])] * 3,
        conf="inferred",
        notes="fused QKV [3840,3*1024] per device (30->32 heads padded, 8 heads/dev); config default-block (see minimal_matmul)",
    )
    rsh(f"{DIT}:266; {DIT}:276", [S, 1024], [1, S, 8, 128], cnt="x2 (q,k)")
    drms(f"{DIT}:235", [1, S, 8, 128], [1, 1, 1, 128], cnt="x2 (q,k)", notes="QK RMSNorm over head_dim")
    rope(S)
    rsh(f"{DIT}:286", [S, 1024], [1, 1, S, 1024])
    rec(
        "ttnn.experimental.nlp_create_qkv_heads",
        f"{DIT}:291",
        ph,
        R,
        [T([1, 1, S, 1024])],
        {"num_heads": L(8), "num_kv_heads": L(0), "transpose_k_heads": L(False), "memory_config": M()},
        [T([1, 8, S, 128])],
        conf="inferred",
        notes="used only to head-split V; K/V outputs discarded",
    )
    rec(
        "ttnn.transformer.scaled_dot_product_attention",
        f"{DIT}:301",
        ph,
        R,
        [T([1, 8, S, 128])] * 3,
        {
            "attn_mask": L(None),
            "is_causal": L(False),
            "scale": L(1 / math.sqrt(128)),
            "sliding_window_size": L(None),
            "memory_config": M(),
        },
        [T([1, 8, S, 128])],
        notes="no program_config -> auto",
    )
    rec(
        "ttnn.transformer.concatenate_heads",
        f"{DIT}:314",
        ph,
        R,
        [T([1, 8, S, 128])],
        {"memory_config": M()},
        [T([1, 1, S, 1024])],
        conf="inferred",
    )
    rsh(f"{DIT}:316", [1, 1, S, 1024], [S, 1024], conf="inferred")
    mmin(f"{DIT}:200", [S, 1024], [1024, HD], S, 1024, HD)
    allreduce(S)


def mlp(S):
    mmin(f"{DIT}:200", [S, HD], [HD, 2560], S, HD, 2560)
    rec("ttnn.silu", f"{DIT}:334", ph, R, [T([S, 2560])], {"memory_config": M()}, [T([S, 2560])])
    bmul(f"{DIT}:337", [S, 2560], [S, 2560], [S, 2560])
    mmin(f"{DIT}:200", [S, 2560], [2560, HD], S, 2560, HD)
    allreduce(S)


def block_adaln(S):
    plain_mm(f"{DIT}:559", [1, 256], [256, 4 * HD], [1, 4 * HD])
    badd(f"{DIT}:567", [1, 4 * HD], [4 * HD], [1, 4 * HD])
    rsh(f"{DIT}:571", [1, 4 * HD], [1, 1, 4 * HD])
    for j in range(4):
        rec(
            "ttnn.slice",
            f"{DIT}:574",
            ph,
            R,
            [T([1, 1, 4 * HD]), L([0, 0, j * HD]), L([1, 1, (j + 1) * HD]), L([1, 1, 1])],
            {"memory_config": M()},
            [T([1, 1, HD])],
        )
    badd(
        f"{DIT}:575; {DIT}:579",
        [1, 1],
        [1, 1, HD],
        [1, 1, HD],
        cnt="x2 per block",
        notes="1 + scale (scalar _one [1,1] broadcast)",
    )
    rec("ttnn.tanh", f"{DIT}:578; {DIT}:582", ph, R, [T([1, 1, HD])], {"memory_config": M()}, [T([1, 1, HD])])
    rsh(f"{DIT}:697", [1, S, HD], [1, S, HD])
    drms(f"{DIT}:214", [1, S, HD], [1, HD], notes="attention_norm1 / ffn_norm1 weight [1,3840]")
    bmul(f"{DIT}:704; {DIT}:734", [1, S, HD], [1, 1, HD], [1, S, HD])
    attention(S, [1, S, HD])
    drms(f"{DIT}:214", [1, S, HD], [1, 1, HD], notes="attention_norm2 / ffn_norm2 weight [1,1,3840]")
    bmul(f"{DIT}:716; {DIT}:748", [1, 1, HD], [1, S, HD], [1, S, HD])
    badd(f"{DIT}:721; {DIT}:753", [1, S, HD], [1, S, HD], [1, S, HD])
    rsh(f"{DIT}:739", [1, S, HD], [S, HD])
    mlp(S)


def block_noadaln(S):
    rsh(f"{DIT}:764", [1, S, HD], [1, S, HD])
    drms(f"{DIT}:214", [1, S, HD], [1, HD])
    attention(S, [1, S, HD])
    drms(f"{DIT}:214", [1, S, HD], [1, 1, HD])
    badd(f"{DIT}:778; {DIT}:800", [1, S, HD], [1, S, HD], [1, S, HD])
    rsh(f"{DIT}:791", [1, S, HD], [S, HD])
    mlp(S)


block_adaln(IMG)  # noise_refiner x2
block_noadaln(CAP)  # context_refiner x2
rec(
    "ttnn.concat",
    f"{DIT}:857",
    ph,
    R,
    [{"k": "tlist", "v": [T([1, IMG, HD]), T([1, CAP, HD])]}],
    {"dim": L(1), "memory_config": M()},
    [T([1, JS, HD])],
)
rsh(f"{DIT}:860", [1, JS, HD], [1, JS, HD])
block_adaln(JS)  # layers x30
rec(
    "ttnn.slice",
    f"{DIT}:869",
    ph,
    R,
    [T([1, JS, HD]), L([0, 0, 0]), L([1, IMG, HD]), L([1, 1, 1])],
    {"memory_config": M()},
    [T([1, IMG, HD])],
)
# final layer
rec("ttnn.silu", f"{DIT}:366", ph, R, [T([1, 256])], {"memory_config": M()}, [T([1, 256])])
plain_mm(f"{DIT}:367", [1, 256], [256, HD], [1, HD])
badd(f"{DIT}:376", [1, HD], [HD], [1, HD])
badd(f"{DIT}:383", [1, 1], [1, HD], [1, HD])
rsh(f"{DIT}:387", [1, HD], [1, 1, HD])
rsh(f"{DIT}:390", [1, IMG, HD], [1, IMG, HD])
rec(
    "ttnn.layer_norm",
    f"{DIT}:395",
    ph,
    R,
    [T([1, IMG, HD])],
    {"epsilon": L(1e-6), "memory_config": M(), "compute_kernel_config": RED_K},
    [T([1, IMG, HD])],
    notes="no affine weight/bias",
)
bmul(f"{DIT}:403", [1, IMG, HD], [1, 1, HD], [1, IMG, HD])
rsh(f"{DIT}:406", [1, IMG, HD], [IMG, HD])
plain_mm(f"{DIT}:409", [IMG, HD], [64, HD], [IMG, 64], tb=True, ck=RED_K)
badd(f"{DIT}:419", [IMG, 64], [64], [IMG, 64])
rsh(f"{DIT}:426", [IMG, 64], [1, IMG, 64])
# unpatchify
rsh(f"{DIT}:806", [1, IMG, 64], [IMG, 64])
rsh(f"{DIT}:808", [IMG, 64], [1, 32, 32, 1, 2, 2, 16])
rec(
    "ttnn.permute",
    f"{DIT}:810",
    ph,
    R,
    [T([1, 32, 32, 1, 2, 2, 16]), L([6, 0, 3, 1, 4, 2, 5])],
    {"memory_config": M(), "pad_value": L(0.0)},
    [T([16, 1, 1, 32, 2, 32, 2])],
)
rsh(f"{DIT}:812", [16, 1, 1, 32, 2, 32, 2], [16, 1, 64, 64])

# ---- DIT setup (consteval + weight prep), runs once per model build ----
ph = "dit_setup"
for shp in (
    [1024, HD],
    [HD, 1024],
    [2560, HD],
    [HD, 2560],
    [128],
    [HD],
    [4 * HD],
    [4 * HD, 256],
    [1024],
    [256],
    [1024, 256],
    [256, 1024],
    [HD, 256],
    [HD, 64],
    [2560],
):
    rec(
        "ttnn.to_layout",
        f"{DCE}:15; {DCE}:20; {DCE}:26; {DCE}:32; {DCE}:38; {DCE}:44",
        ph,
        R,
        [T(shp, "BFLOAT16", "ROW_MAJOR"), LY("TILE"), L(None)],
        {"memory_config": M()},
        [T(shp)],
        notes="consteval: host weight -> to_device -> TILE (per-device TP shard shapes)",
    )
for shp in ([4 * HD, 256], [1024, 256], [256, 1024], [HD, 256], [HD, 64], [HD, 2560]):
    rec(
        "ttnn.permute",
        f"{DCE}:21",
        ph,
        R,
        [T(shp), L([1, 0])],
        {"memory_config": M(), "pad_value": L(0.0)},
        [T(shp[::-1])],
        notes="consteval transpose of Linear weights",
    )
for a, b, src in (([128], [1, 1, 1, 64, 2], 27), ([HD], [1, 1, HD], 33), ([HD], [1, HD], 39), ([2560], [1, 2560], 45)):
    rec("ttnn.reshape", f"{DCE}:{src}", ph, R, [T(a), L(b)], {"memory_config": M()}, [T(b)])
for shp, src in (([1024, HD], "165; 166; 169"), ([HD, 1024], "186"), ([2560, HD], "186"), ([HD, 2560], "186")):
    rec(
        "ttnn.permute",
        "; ".join(f"{DIT}:{s.strip()}" for s in src.split(";")),
        ph,
        R,
        [T(shp), L([1, 0])],
        {"memory_config": M()},
        [T(shp[::-1])],
        notes="init weight pre-transpose for minimal_matmul / fused QKV",
    )
rec(
    "ttnn.concat",
    f"{DIT}:172",
    ph,
    R,
    [{"k": "tlist", "v": [T([HD, 1024])] * 3}],
    {"dim": L(1), "memory_config": M()},
    [T([HD, 3072])],
    count="x34 blocks",
)

# =========================== VAE ===========================
R = [T_VAE, T_PIPE]
ph = "vae"
F32 = "FLOAT32"
BF = "BFLOAT16"


def vrec(op, src, args, kwargs, outs, **kw):
    rec(op, f"{VAE}:{src}" if isinstance(src, int) else src, ph, R, args, kwargs, outs, **kw)


vrec(
    "ttnn.to_layout",
    89,
    [T([1, 16, 64, 64], BF, "ROW_MAJOR"), LY("TILE"), L(None)],
    {"memory_config": L(None)},
    [T([1, 16, 64, 64])],
)


def perm(src, shp, p, dt=BF):
    out = [shp[i] for i in p]
    vrec("ttnn.permute", src, [T(shp, dt), L(p)], {"memory_config": M(), "pad_value": L(0.0)}, [T(out, dt)])


def vrsh(src, a, b, dt=BF):
    vrec("ttnn.reshape", src, [T(a, dt), L(b)], {"memory_config": M()}, [T(b, dt)])


perm(90, [1, 16, 64, 64], [0, 2, 3, 1])
vrsh(92, [1, 64, 64, 16], [1, 1, 4096, 16])


def conv(src, cin, cout, hw, abh, slc, k=3):
    pad = [1, 1, 1, 1] if k == 3 else [0, 0, 0, 0]
    vrec(
        "ttnn.conv2d",
        src,
        [],
        {
            "input_tensor": T([1, 1, hw * hw, cin]),
            "weight_tensor": {"k": "expr", "v": f"prepare_conv_weights(OIHW [{cout},{cin},{k},{k}]) device weight"},
            "device": L("<mesh_device>"),
            "in_channels": L(cin),
            "out_channels": L(cout),
            "batch_size": L(1),
            "input_height": L(hw),
            "input_width": L(hw),
            "kernel_size": L([k, k]),
            "stride": L([1, 1]),
            "padding": L(pad),
            "dilation": L([1, 1]),
            "groups": L(1),
            "bias_tensor": {"k": "expr", "v": f"prepare_conv_bias([{cout}]) device bias"},
            "conv_config": {
                "k": "cfg",
                "kind": "Conv2dConfig",
                "fields": {
                    "weights_dtype": "BFLOAT16",
                    "deallocate_activation": True,
                    "config_tensors_in_dram": True,
                    "act_block_h_override": abh,
                    "enable_kernel_stride_folding": False,
                },
            },
            "compute_config": L(None),
            "slice_config": {"k": "cfg", "kind": "Conv2dSliceConfig", "fields": {"slice_type": slc, "num_slices": 0}},
            "memory_config": M(),
        },
        [T([1, 1, hw * hw, cout])],
        conf="inferred",
        notes="input in 'conv format' [1,1,H*W,C] BF16 TILE DRAM; output conv format (layout/padding inferred); weights pre-prepared at init",
    )


def gn_core(C, hw, silu=True, src_base=207):
    cpg = C // 32
    sp = hw * hw
    g = [1, 32, cpg, sp]
    s1 = [1, 32, 1, 1]
    vrec(
        "ttnn.sum",
        f"{VAE}:207; {VAE}:215; {VAE}:384; {VAE}:392",
        [T(g, F32), L([2, 3]), L(True)],
        {"memory_config": M(), "compute_kernel_config": L(None)},
        [T(s1, F32)],
        notes="manual GroupNorm (32 groups) in fp32",
    )
    vrec(
        "ttnn.multiply",
        f"{VAE}:208; {VAE}:217; {VAE}:385; {VAE}:394",
        [T(s1, F32), T([1, 1, 1, 1], F32)],
        {"dtype": DT(F32), "memory_config": M()},
        [T(s1, F32)],
    )
    vrec(
        "ttnn.subtract",
        f"{VAE}:210; {VAE}:387",
        [T(g, F32), T(s1, F32)],
        {"dtype": DT(F32), "memory_config": M()},
        [T(g, F32)],
    )
    vrec(
        "ttnn.multiply",
        f"{VAE}:214; {VAE}:391",
        [T(g, F32), T(g, F32)],
        {"dtype": DT(F32), "memory_config": M()},
        [T(g, F32)],
    )
    vrec(
        "ttnn.add",
        f"{VAE}:219; {VAE}:396",
        [T(s1, F32), T([1, 1, 1, 1], F32)],
        {"dtype": DT(F32), "memory_config": M()},
        [T(s1, F32)],
    )
    vrec(
        "ttnn.rsqrt",
        f"{VAE}:221; {VAE}:398",
        [T(s1, F32)],
        {"fast_and_approximate_mode": L(False), "memory_config": M()},
        [T(s1, F32)],
    )
    vrec(
        "ttnn.multiply",
        f"{VAE}:224; {VAE}:401",
        [T(g, F32), T(s1, F32)],
        {"dtype": DT(F32), "memory_config": M()},
        [T(g, F32)],
    )
    vrec(
        "ttnn.multiply",
        f"{VAE}:228; {VAE}:405",
        [T(g, F32), T([1, 32, cpg, 1], F32)],
        {"dtype": DT(F32), "memory_config": M()},
        [T(g, F32)],
    )
    vrec(
        "ttnn.add",
        f"{VAE}:230; {VAE}:412",
        [T(g, F32), T([1, 32, cpg, 1], F32)],
        {"dtype": DT(F32), "memory_config": M()},
        [T(g, F32)],
    )
    if silu:
        vrec("ttnn.silu", 233, [T(g, F32)], {"memory_config": M()}, [T(g, F32)])
    vrec("ttnn.typecast", f"{VAE}:235; {VAE}:417", [T(g, F32), DT(BF)], {"memory_config": M()}, [T(g)])


def gn_to_conv(C, hw):
    vrsh(241, [1, 32, C // 32, hw * hw], [1, C, hw, hw])
    perm(243, [1, C, hw, hw], [0, 2, 3, 1])
    vrsh(245, [1, hw, hw, C], [1, 1, hw * hw, C])


def gn_from_conv(C, hw):
    vrec("ttnn.typecast", 256, [T([1, 1, hw * hw, C]), DT(F32)], {"memory_config": M()}, [T([1, 1, hw * hw, C], F32)])
    vrsh(257, [1, 1, hw * hw, C], [1, hw, hw, C], F32)
    perm(259, [1, hw, hw, C], [0, 3, 1, 2], F32)
    vrsh(261, [1, C, hw, hw], [1, 32, C // 32, hw * hw], F32)
    gn_core(C, hw)
    gn_to_conv(C, hw)


def gn_from_nchw(C, hw, silu=True):
    vrec(
        "ttnn.typecast",
        f"{VAE}:274; {VAE}:380",
        [T([1, C, hw, hw]), DT(F32)],
        {"memory_config": M()},
        [T([1, C, hw, hw], F32)],
    )
    vrsh(f"{VAE}:275; {VAE}:381", [1, C, hw, hw], [1, 32, C // 32, hw * hw], F32)
    gn_core(C, hw, silu)
    if silu:
        gn_to_conv(C, hw)


def resnet(cin, cout, hw, abh, s1, s2, shortcut=False, convfmt=False):
    if shortcut:
        conv(300, cin, cout, hw, 0, "Conv2dL1Full", k=1)
    if shortcut or convfmt:
        gn_from_conv(cin, hw)
    else:
        gn_from_nchw(cin, hw)
    conv(176, cin, cout, hw, abh, s1)
    gn_from_conv(cout, hw)
    conv(176, cout, cout, hw, abh, s2)
    if shortcut or convfmt:
        vrec(
            "ttnn.add",
            347,
            [T([1, 1, hw * hw, cout]), T([1, 1, hw * hw, cout])],
            {"dtype": DT(BF), "memory_config": M()},
            [T([1, 1, hw * hw, cout])],
        )
        vrsh(351, [1, 1, hw * hw, cout], [1, hw, hw, cout])
        perm(353, [1, hw, hw, cout], [0, 3, 1, 2])
    else:
        vrsh(356, [1, 1, hw * hw, cout], [1, hw, hw, cout])
        perm(358, [1, hw, hw, cout], [0, 3, 1, 2])
        vrec(
            "ttnn.add",
            360,
            [T([1, cout, hw, hw]), T([1, cout, hw, hw])],
            {"dtype": DT(BF), "memory_config": M()},
            [T([1, cout, hw, hw])],
        )
    vrec(
        "ttnn.divide",
        f"{VAE}:365; {VAE}:486",
        [T([1, cout, hw, hw]), T([1, 1, 1, 1])],
        {"dtype": DT(BF), "memory_config": M()},
        [T([1, cout, hw, hw])],
        notes="divide-by-ones (traced-graph artifact)",
    )


def upsample(C, H, abh, slc):
    Ho = 2 * H
    perm(521, [1, C, H, H], [0, 1, 3, 2])
    vrsh(524, [1, C, H, H], [C * H, H])
    vrec("ttnn.divide", 527, [T([C * H, H]), T([1, 1])], {"dtype": DT(BF), "memory_config": M()}, [T([C * H, H])])
    mmkw = {
        "transpose_a": L(False),
        "transpose_b": L(False),
        "memory_config": M(),
        "dtype": DT(BF),
        "program_config": L(None),
        "activation": L(None),
        "compute_kernel_config": L(None),
    }
    vrec(
        "ttnn.matmul",
        532,
        [T([C * H, H]), T([H, Ho])],
        mmkw,
        [T([C * H, Ho])],
        notes="nearest-neighbour upsample as one-hot matmul",
    )
    vrsh(545, [C * H, Ho], [1, C, H, Ho])
    perm(548, [1, C, H, Ho], [0, 1, 3, 2])
    vrsh(551, [1, C, Ho, H], [C * Ho, H])
    vrec("ttnn.matmul", 554, [T([C * Ho, H]), T([H, Ho])], mmkw, [T([C * Ho, Ho])])
    vrsh(567, [C * Ho, Ho], [1, C, Ho, Ho])
    perm(570, [1, C, Ho, Ho], [0, 2, 3, 1])
    vrsh(572, [1, Ho, Ho, C], [1, 1, Ho * Ho, C])
    conv(176, C, C, Ho, abh, slc)


def attn():
    C, hw = 512, 64
    sp = hw * hw
    gn_from_nchw(C, hw, silu=False)
    vrsh(420, [1, 32, 16, sp], [1, C, sp])
    perm(422, [1, C, sp], [0, 2, 1])
    vrsh(424, [1, sp, C], [sp, C])
    lkw = {
        "bias": T([C]),
        "transpose_a": L(False),
        "transpose_b": L(True),
        "memory_config": M(),
        "dtype": DT(BF),
        "program_config": L(None),
        "activation": L(None),
        "compute_kernel_config": L(None),
    }
    vrec("ttnn.linear", f"{VAE}:494; {VAE}:461", [T([sp, C]), T([C, C])], lkw, [T([sp, C])], count="x4 (q,k,v,out)")
    vrec("ttnn.typecast", f"{VAE}:508; {VAE}:453", [T([sp, C]), DT(F32)], {"memory_config": M()}, [T([sp, C], F32)])
    vrsh(510, [sp, C], [1, 1, sp, C], F32)
    vrec(
        "ttnn.typecast",
        f"{VAE}:432; {VAE}:434; {VAE}:436",
        [T([1, 1, sp, C], F32), DT(BF)],
        {"memory_config": M()},
        [T([1, 1, sp, C])],
    )
    vrec(
        "ttnn.transformer.scaled_dot_product_attention",
        439,
        [T([1, 1, sp, C])] * 3,
        {
            "attn_mask": L(None),
            "is_causal": L(False),
            "scale": L(0.04419417679309845),
            "sliding_window_size": L(None),
            "memory_config": M(),
        },
        [T([1, 1, sp, C])],
        notes="single-head attention, head_dim 512, seq 4096",
    )
    vrec("ttnn.typecast", 453, [T([1, 1, sp, C]), DT(F32)], {"memory_config": M()}, [T([1, 1, sp, C], F32)])
    vrec("ttnn.typecast", 455, [T([1, 1, sp, C], F32), DT(BF)], {"memory_config": M()}, [T([1, 1, sp, C])])
    vrsh(459, [1, 1, sp, C], [sp, C])
    vrsh(475, [sp, C], [1, sp, C])
    perm(477, [1, sp, C], [0, 2, 1])
    vrsh(479, [1, C, sp], [1, C, hw, hw])
    vrec(
        "ttnn.add",
        482,
        [T([1, C, hw, hw]), T([1, C, hw, hw])],
        {"dtype": DT(BF), "memory_config": M()},
        [T([1, C, hw, hw])],
    )
    vrec(
        "ttnn.divide",
        486,
        [T([1, C, hw, hw]), T([1, 1, 1, 1])],
        {"dtype": DT(BF), "memory_config": M()},
        [T([1, C, hw, hw])],
    )


conv(94, 16, 512, 64, 0, "Conv2dL1Full")
L1F, DSW = "Conv2dL1Full", "Conv2dDRAMSliceWidth"
resnet(512, 512, 64, 0, L1F, L1F, convfmt=True)
attn()
resnet(512, 512, 64, 0, L1F, L1F)
upsample(512, 64, 1024, L1F)
resnet(512, 512, 128, 1024, L1F, L1F, convfmt=True)
resnet(512, 512, 128, 1024, L1F, L1F)
upsample(512, 128, 1024, DSW)
resnet(512, 256, 256, 1024, DSW, L1F, shortcut=True)
resnet(256, 256, 256, 1024, L1F, L1F)
upsample(256, 256, 1024, DSW)
resnet(256, 128, 512, 1024, DSW, DSW, shortcut=True)
resnet(128, 128, 512, 1024, DSW, DSW)
gn_from_nchw(128, 512)
conv(165, 128, 3, 512, 192, DSW)
vrsh(167, [1, 1, 512 * 512, 3], [1, 512, 512, 3])
perm(169, [1, 512, 512, 3], [0, 3, 1, 2])

# ---- VAE setup ----
ph = "vae_setup"


def srec(op, src, args, kwargs, outs, **kw):
    rec(op, "; ".join(f"{VCE}:{x.strip()}" for x in str(src).split(";")), ph, R, args, kwargs, outs, **kw)


def sperm(src, shp, p, dt=BF):
    srec(
        "ttnn.permute",
        src,
        [T(shp, dt), L(p)],
        {"memory_config": M(), "pad_value": L(0.0)},
        [T([shp[i] for i in p], dt)],
    )


def srsh(src, a, b, dt=BF):
    srec("ttnn.reshape", src, [T(a, dt), L(b)], {"memory_config": M()}, [T(b, dt)])


for C in (512, 256, 128, 3):
    rec(
        "ttnn.to_layout",
        f"{VCE}:88; {VCE}:135; {VCE}:158",
        ph,
        R,
        [T([C], BF, "ROW_MAJOR"), LY("TILE"), L(None)],
        {"memory_config": L(None)},
        [T([C])],
    )
    srsh(89, [C], [1, C, 1, 1])
    sperm(91, [1, C, 1, 1], [0, 2, 3, 1])
    srec(
        "ttnn.to_layout",
        93,
        [T([1, 1, 1, C]), LY("ROW_MAJOR"), L(None)],
        {"memory_config": L(None)},
        [T([1, 1, 1, C], BF, "ROW_MAJOR")],
    )
for C in (512, 256, 128):
    srsh(136, [C], [1, C, 1, 1])
    sperm(138, [1, C, 1, 1], [0, 2, 3, 1])
    srec("ttnn.typecast", 140, [T([1, 1, 1, C]), DT(F32)], {"memory_config": M()}, [T([1, 1, 1, C], F32)])
    sperm(142, [1, 1, 1, C], [0, 3, 1, 2], F32)
    srsh(144, [1, C, 1, 1], [1, 32, C // 32, 1], F32)
srsh(159, [512], [1, 512, 1])
sperm(161, [1, 512, 1], [0, 2, 1])
srsh(163, [1, 1, 512], [1, 512])
srec("ttnn.typecast", 165, [T([1, 512]), DT(F32)], {"memory_config": M()}, [T([1, 512], F32)])
srsh(167, [1, 512], [1, 1, 512], F32)
sperm(169, [1, 1, 512], [0, 2, 1], F32)
srsh(171, [1, 512, 1], [1, 32, 16, 1], F32)
for dt in (F32, BF):
    srec(
        "ttnn.full",
        "199" if dt == BF else "181",
        [],
        {
            "shape": L([]),
            "fill_value": L(1.0 if dt == BF else 0.5),
            "dtype": DT(dt),
            "layout": LY("TILE"),
            "device": L("<mesh_device>"),
            "memory_config": M(),
        },
        [T([], dt)],
        conf="inferred",
        notes="0-d scalar constants (gn eps / 1/N / ones)",
    )
    srsh("189; 207", [], [1, 1, 1, 1], dt)
srsh(208, [], [1, 1])
for i, o in ((64, 128), (128, 256), (256, 512)):
    srec("ttnn.floor", 239, [T([o], F32)], {"memory_config": M()}, [T([o], F32)])
    srec("ttnn.typecast", 241, [T([o], F32), DT("INT32")], {"memory_config": M()}, [T([o], "INT32")])
    srsh(244, [o], [o, 1], "INT32")
    sperm(247, [o, 1], [1, 0], "INT32")
    srsh(250, [i], [1, i], "INT32")
    sperm(252, [1, i], [1, 0], "INT32")
    srec(
        "ttnn.eq",
        256,
        [T([1, o], "INT32"), T([i, 1], "INT32")],
        {"dtype": DT(BF), "memory_config": M()},
        [T([i, o])],
        notes="one-hot nearest upsample matrix",
    )

SKIPPED = [
    {
        "op": "ttnn.prepare_conv_weights / ttnn.prepare_conv_bias",
        "source": "models/demos/z_image_turbo/tt/vae/consteval.py:36; models/demos/z_image_turbo/tt/vae/consteval.py:97",
        "reason": "VAE init-time conv weight/bias preparation (weight-format transform, host-side helper); device prologue ops of prepare_conv_bias ARE recorded under vae_setup",
    },
    {
        "op": "ttnn.Tensor(list, shape, dtype, TILE, device)",
        "source": "models/demos/z_image_turbo/tt/vae/consteval.py:220-237",
        "reason": "tensor construction from host data (from_torch-like)",
    },
    {
        "op": "ttnn.begin_trace_capture / end_trace_capture / execute_trace / copy_host_to_device_tensor / get_device_tensors / get_memory_view / synchronize_device",
        "source": "models/demos/z_image_turbo/tt/z_image_turbo.py",
        "reason": "trace/infra/host-copy; traced replays repeat the same TE/DIT/VAE op records",
    },
    {
        "op": "ttnn.create_global_semaphore / ttnn.allocate_tensor_on_device",
        "source": "models/tt_dit/parallel/manager.py:84-126,192-267",
        "reason": "CCLManager semaphores and persistent ping-pong buffer allocation",
    },
    {
        "op": "from_torch / to_torch / from_device / to_device / deallocate",
        "source": "all",
        "reason": "excluded by brief (to_device in consteval helpers precedes recorded to_layout)",
    },
]
NOTES = (
    "Mesh: all 4 tests parametrize mesh_device (1,4) (pipeline via ZImageTurbo.DEFAULT_MESH_SHAPE) with FABRIC_1D on bh_quietbox_2 -> [1,4], BH. "
    "Covered (all run in CI, no skip gates): test_text_encoder_vs_pytorch, test_dit_vs_pytorch, test_vae_vs_pytorch, test_z_image_turbo_pipeline (warmup: compile TE/DIT/VAE + trace capture + 8 traced DIT steps + traced VAE, then a second traced generate). "
    "Text encoder = Qwen3 (36L, H 2560, 32/8 heads, hd 128, ffn 9728), TP=4 (8 q heads / 2 kv heads per device), seq_len fixed 128 (tokenizer pads to max_length), manual GQA attention (slice+concat expand, matmul/softmax), rotary_embedding, ttnn.reduce_scatter+ttnn.all_gather Ring for TP all-reduce. "
    "DIT = Z-Image transformer (dim 3840, 30 heads padded to 32 -> 8/dev, mlp 10240 -> 2560/dev; 2 noise_refiner blocks @1024 img tokens, 2 context_refiner @128 cap tokens, 30 joint layers @1152); minimal_matmul/minimal_matmul_split, SDPA (auto program config), CCLManager reduce_scatter_minimal_async + all_gather_async (Ring, 1 link, persistent buffers). "
    "VAE = AutoencoderKL decoder fully replicated on each device (no CCL), manual fp32 GroupNorm, conv2d DRAM interleaved with Conv2dL1Full/Conv2dDRAMSliceWidth slice configs, one-hot matmul upsample. "
    "Setup phases (dit_setup / vae_setup) are init-time consteval device ops executed once per model build (test_dit, test_vae, pipeline). "
    "Assumptions: BH compute grid 11x10 for MinimalMatmulConfig (no swept table entries for these (M,K,N) on any BH grid -> default 8x8x8 blocks, subblock 2x2, so only the grid field depends on this); "
    "Qwen3 vocab 151936; RoPE F-axis table length = diffusers default axes_lens[0]=1024 (HF config not available offline; only affects the embedding weight row count); concatenate_heads output rank inferred; conv2d weight/bias shapes left symbolic (prepared formats). "
    "All shapes are per-device; text-encoder/DIT weights are TP shards, everything else replicated."
)

# ---------------- finalize ----------------
records = []
for k in order:
    r = recs[k]
    out = {
        "op": r["op"],
        "source": "; ".join(r["_src"]),
        "reached_from": r["reached_from"],
        "models": r["models"],
        "phase": "/".join(r["_ph"]),
        "mesh": r["mesh"],
        "multi_device": r["multi_device"],
    }
    if "ccl" in r:
        out["ccl"] = r["ccl"]
    out.update({"args": r["args"], "kwargs": r["kwargs"], "outs": r["outs"]})
    if r["_cnt"]:
        out["count_hint"] = "; ".join(r["_cnt"])
    out["confidence"] = r["confidence"]
    out["notes"] = " | ".join(r["_notes"])
    records.append(out)
json.dump(
    {"cluster": "z_image_turbo", "records": records, "skipped": SKIPPED, "notes": NOTES}, open(OUT, "w"), indent=1
)
print(len(records))
from collections import Counter

print(sorted(Counter(r["op"] for r in records).items()))
print(Counter(r["confidence"] for r in records))
