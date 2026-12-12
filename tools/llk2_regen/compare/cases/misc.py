# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for the k-misc group (run wan22_t2v_qb2-20261211-2106): the real ttnn ops of 22 small traced
compute-kernel variants, A = TT_LLK2 unset (1.0), B = TT_LLK2=1 (2.0), same device inputs.

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/misc.py:<case> --out r.json
       timing.py kernel --case tools/llk2_regen/compare/cases/misc.py:<case> --out t.json
       python3 misc.py list            (every case: name, kernels.json id, traced or reduced shape)

Case names: <group>_<id8>_<shape tag>. "t<i>" is the i-th traced per-device shape of that variant (kernels.json),
"r" a reduced shape of the same variant id (ttsim; the program hash and the kernel id do not depend on the row
count). "neg_*" cases launch B with a deliberately different input (env MISC_NEG=1 on B) and must fail.

Groups:
  ln    layernorm.cpp: ttnn.experimental.dit_rms_norm_unary_fused (the Wan VAE RMSNorm, gamma, fused silu or none),
        tile or row-major input, the traced compute configs (norm: HiFi4 fp32 Dest; out: the op's default, approx,
        16-bit Dest; attention: HiFi4 fp32 Dest, packer L1 acc).
        layernorm_large_tensor.cpp (ln_148d2b7e): the text encoder's T5RMSNorm, Float32 x, bf16 gamma, W = 4096.
  un    eltwise_sfpu_metal2.cpp: ttnn.fill (row-major bf16), ttnn.clamp (bf16), ttnn.silu / sin / cos (Float32).
  lerp  ternary_sfpu_col_scalar_bcast_ttt.cpp: ttnn.lerp(uncond, cond, w) in Float32 with a one-element w (the CFG mix).
  sm    attention/compute/softmax.cpp: ttnn.softmax(Float32 scores, dim=-1, HiFi4 fp32 Dest) (the text encoder).
  mm    bmm_large_block_zm_fused_bias_activation_metal2.cpp: the DiT's Float32 ttnn.linear with bias (1D in0 multicast,
        whose storage-only cores also run mcast_tail_reservation.cpp) and the text encoder's bf16 batched ttnn.matmul.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from cmp_inputs import generate  # noqa: E402

try:
    import ttnn  # noqa: E402
except ImportError:  # `python3 misc.py list` works without ttnn
    ttnn = None

NEG_ENV = "MISC_NEG"


def _neg():
    return os.environ.get(NEG_ENV) == "1"


def _to_dev(t, device, dtype, layout):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _case(launch, meta, outputs_from=None):
    def run():
        out = launch()
        t = ttnn.to_torch(out)
        ttnn.deallocate(out)
        return t

    return {"run": run, "launch": launch, "meta": meta}


def _ckc(fidelity="HiFi4", fp32=True, l1_acc=False, approx=False):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=getattr(ttnn.MathFidelity, fidelity),
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=l1_acc,
    )


# ---------------------------------------------------------------------------------------------------------------------
# layernorm.cpp (dit_rms_norm_unary_fused)
# ---------------------------------------------------------------------------------------------------------------------

# id -> (row_major, config, silu, traced shapes, reduced shape)
LN = {
    "9ccc0c3e": (
        True,
        "norm",
        True,
        [[1, 1, 30, 52, 384], [1, 2, 60, 104, 384], [1, 1, 60, 104, 384]],
        [1, 1, 3, 52, 384],
    ),
    "823e49aa": (
        False,
        "norm",
        True,
        [[1, 1, 30, 52, 384], [1, 2, 60, 104, 384], [1, 1, 60, 104, 384]],
        [1, 1, 3, 52, 384],
    ),
    "a8ea7e8a": (
        False,
        "norm",
        True,
        [[1, 4, 120, 208, 192], [1, 2, 60, 104, 192], [1, 1, 120, 208, 192], [1, 1, 60, 104, 192]],
        [1, 1, 2, 104, 192],
    ),
    "b538192a": (True, "norm", True, [[1, 4, 240, 416, 96], [1, 1, 240, 416, 96]], [1, 1, 1, 416, 96]),
    "e10b5c06": (False, "norm", True, [[1, 4, 240, 416, 96], [1, 1, 240, 416, 96]], [1, 1, 1, 416, 96]),
    "c3b5e0e6": (True, "norm", True, [[1, 4, 120, 208, 192], [1, 1, 120, 208, 192]], [1, 1, 2, 104, 192]),
    "f576afb0": (False, "default", True, [[1, 4, 240, 416, 96], [1, 1, 240, 416, 96]], [1, 1, 1, 416, 96]),
    "c23a3819": (False, "attn", False, [[1, 6240, 384]], [1, 288, 384]),
}


SPECIALS = ["nan", "inf", "-inf", "-zero", "denorm"]


def _ln(device, seed, id8, shape, neg=False, std=1.5, mean=0.3, special=None):
    row_major, cfg, silu, _, _ = LN[id8]
    c = shape[-1]
    xs = {"shape": shape, "dist": "normal", "params": {"mean": mean, "std": std}}
    if special:
        xs["special"] = special
    x = generate(xs, seed, 0)
    w = generate({"shape": [1, c], "dist": "normal", "params": {"mean": 1.0, "std": 0.2}}, seed, 1)
    layout = ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT
    xd = _to_dev(x, device, ttnn.bfloat16, layout)
    wd = _to_dev(w, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    wd_neg = _to_dev(w * 1.05, device, ttnn.bfloat16, ttnn.TILE_LAYOUT) if neg else None
    ckc = {"norm": _ckc(fp32=True, l1_acc=False), "attn": _ckc(fp32=True, l1_acc=True), "default": None}[cfg]
    act = ttnn.UnaryOpType.SILU if silu else None

    def launch():
        weight = wd_neg if (neg and _neg()) else wd
        kwargs = {"weight": weight, "bias": None, "epsilon": 1e-12, "activation": act}
        if ckc is not None:
            kwargs["compute_kernel_config"] = ckc
        return ttnn.experimental.dit_rms_norm_unary_fused(xd, **kwargs)

    return _case(
        launch,
        {
            "op": "LayerNormDeviceOperation",
            "kernel": f"k:layer_norm_layernorm_{id8}",
            "shapes": [shape, [1, c]],
            "layout": "ROW_MAJOR" if row_major else "TILE",
            "config": cfg,
            "silu": silu,
            "x_mean_std": [mean, std],
            "special": special,
            "neg_env": NEG_ENV if neg else None,
        },
    )


# layernorm_large_tensor.cpp: the text encoder's T5RMSNorm (Float32 x, bf16 gamma, HiFi4 fp32 Dest, packer L1 acc),
# rows of 4096 too wide for the resident kernel.
LN_LARGE = {"148d2b7e": ([[1, 512, 4096]], [1, 32, 4096])}


def _ln_large(device, seed, id8, shape, neg=False, std=2.0, special=None):
    c = shape[-1]
    xs = {"shape": shape, "dist": "normal", "params": {"mean": 0.0, "std": std}}
    if special:
        xs["special"] = special
    x = generate(xs, seed, 0)
    w = generate({"shape": [1, c], "dist": "normal", "params": {"mean": 1.0, "std": 0.2}}, seed, 1)
    xd = _to_dev(x, device, ttnn.float32, ttnn.TILE_LAYOUT)
    wd = _to_dev(w, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    wd_neg = _to_dev(w * 1.05, device, ttnn.bfloat16, ttnn.TILE_LAYOUT) if neg else None
    ckc = _ckc(fp32=True, l1_acc=True)

    def launch():
        weight = wd_neg if (neg and _neg()) else wd
        return ttnn.experimental.dit_rms_norm_unary_fused(
            xd, weight=weight, bias=None, epsilon=1e-6, compute_kernel_config=ckc, activation=None
        )

    return _case(
        launch,
        {
            "op": "LayerNormDeviceOperation",
            "kernel": f"k:layer_norm_layernorm_large_tensor_{id8}",
            "shapes": [shape, [1, c]],
            "x_std": std,
            "special": special,
            "neg_env": NEG_ENV if neg else None,
        },
    )


# ---------------------------------------------------------------------------------------------------------------------
# eltwise_sfpu_metal2.cpp (unary)
# ---------------------------------------------------------------------------------------------------------------------

UN = {
    "2b28b85e": (
        "fill",
        [
            [1, 3, 32, 54, 32],
            [1, 3, 32, 54, 384],
            [1, 1, 62, 106, 384],
            [1, 3, 62, 106, 192],
            [1, 3, 62, 106, 384],
            [1, 1, 122, 210, 384],
            [1, 3, 122, 210, 192],
            [1, 1, 242, 418, 192],
            [1, 3, 242, 418, 96],
            [1, 2, 62, 106, 384],
            [1, 4, 62, 106, 192],
            [1, 4, 62, 106, 384],
            [1, 4, 122, 210, 384],
            [1, 6, 122, 210, 192],
            [1, 4, 242, 418, 192],
            [1, 6, 242, 418, 96],
        ],
        [1, 3, 32, 54, 32],
    ),
    "c41854d2": ("clamp", [[1, 3, 81, 240, 416]], [1, 3, 2, 64, 416]),
    "bafbef7c": ("silu", [[1, 1, 1, 5120], [1, 1, 1, 2560]], [1, 1, 1, 5120]),
    "b5d241b3": ("sin", [[1, 1, 1, 128]], [1, 1, 1, 128]),
    "8f512b2b": ("cos", [[1, 1, 1, 128]], [1, 1, 1, 128]),
}


def _un(device, seed, id8, shape, neg=False, special=None, fill=0.0):
    op, _, _ = UN[id8]
    if op == "fill":
        x = generate({"shape": shape, "dist": "activation"}, seed, 0)
        xd = _to_dev(x, device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

        def launch():
            return ttnn.fill(xd, 0.75 if (neg and _neg()) else fill)

    elif op == "clamp":
        xs = {"shape": shape, "dist": "normal", "params": {"std": 1.2}}
        if special:
            xs["special"] = special
        x = generate(xs, seed, 0)
        xd = _to_dev(x, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)

        def launch():
            return ttnn.clamp(xd, min=-1.0, max=0.9 if (neg and _neg()) else 1.0)

    else:
        # Timestep embeddings: silu of the projected embedding; sin / cos of timestep * frequencies (up to ~1000).
        dist = {
            "silu": {"dist": "normal", "params": {"std": 3.0}},
            "sin": {"dist": "uniform", "params": {"lo": -1000.0, "hi": 1000.0}},
        }
        spec = dict(dist.get(op, dist["sin"]))
        spec["shape"] = shape
        if special:
            spec["special"] = special
        x = generate(spec, seed, 0)
        xd = _to_dev(x, device, ttnn.float32, ttnn.TILE_LAYOUT)
        xd_neg = _to_dev(x * 1.01, device, ttnn.float32, ttnn.TILE_LAYOUT) if neg else None
        fn = {"silu": ttnn.silu, "sin": ttnn.sin, "cos": ttnn.cos}[op]

        def launch():
            return fn(xd_neg if (neg and _neg()) else xd)

    return _case(
        launch,
        {
            "op": "UnaryDeviceOperation",
            "kernel": f"k:unary_eltwise_sfpu_metal2_{id8}",
            "unary": op,
            "shapes": [shape],
            "special": special,
            "fill": fill if op == "fill" else None,
            "neg_env": NEG_ENV if neg else None,
        },
    )


# ---------------------------------------------------------------------------------------------------------------------
# ternary_sfpu_col_scalar_bcast_ttt.cpp (lerp)
# ---------------------------------------------------------------------------------------------------------------------

LERP = {"8d5c378a": ([[1, 1, 16384, 64]], [1, 1, 1024, 64])}


def _lerp(device, seed, id8, shape, neg=False, w=5.0, special=None):
    sa = {"shape": shape, "dist": "activation"}
    sb = {"shape": shape, "dist": "activation"}
    if special:
        sa["special"] = sb["special"] = special
    a = _to_dev(generate(sa, seed, 0), device, ttnn.float32, ttnn.TILE_LAYOUT)
    b = _to_dev(generate(sb, seed, 1), device, ttnn.float32, ttnn.TILE_LAYOUT)
    wt = _to_dev(torch.full([1, 1, 1, 1], w), device, ttnn.float32, ttnn.TILE_LAYOUT)
    wt_neg = _to_dev(torch.full([1, 1, 1, 1], w * 1.01), device, ttnn.float32, ttnn.TILE_LAYOUT) if neg else None

    def launch():
        return ttnn.lerp(a, b, wt_neg if (neg and _neg()) else wt)

    return _case(
        launch,
        {
            "op": "TernaryDeviceOperation",
            "kernel": f"k:ternary_ternary_sfpu_col_scalar_bcast_ttt_{id8}",
            "shapes": [shape, shape, [1, 1, 1, 1]],
            "weight": w,
            "special": special,
            "neg_env": NEG_ENV if neg else None,
        },
    )


# ---------------------------------------------------------------------------------------------------------------------
# softmax.cpp (attention softmax, the text encoder's Float32 scores)
# ---------------------------------------------------------------------------------------------------------------------

SM = {"e91694fd": ([[1, 32, 512, 512]], [1, 1, 64, 512])}


def _sm(device, seed, id8, shape, neg=False, special=None):
    # Attention scores plus the relative position bias, typecast to Float32 (model_t5.py).
    xs = {"shape": shape, "dist": "normal", "params": {"mean": 0.0, "std": 4.0}}
    if special:
        xs["special"] = special
    x = generate(xs, seed, 0)
    xd = _to_dev(x, device, ttnn.float32, ttnn.TILE_LAYOUT)
    xd_neg = _to_dev(x * 1.01, device, ttnn.float32, ttnn.TILE_LAYOUT) if neg else None
    ckc = _ckc(fidelity="HiFi4", fp32=True, l1_acc=False, approx=False)

    def launch():
        return ttnn.softmax(xd_neg if (neg and _neg()) else xd, dim=-1, compute_kernel_config=ckc)

    return _case(
        launch,
        {
            "op": "SoftmaxDeviceOperation",
            "kernel": f"k:softmax_softmax_{id8}",
            "shapes": [shape],
            "special": special,
            "neg_env": NEG_ENV if neg else None,
        },
    )


# ---------------------------------------------------------------------------------------------------------------------
# bmm_large_block_zm_fused_bias_activation_metal2.cpp (matmul; also runs mcast_tail_reservation.cpp on the 1D
# multicast factory's storage-only cores)
# ---------------------------------------------------------------------------------------------------------------------

# DiT Float32 linears with a bias (the timestep embedder and projection, ttnn.linear with a 1D in0-multicast program
# config, models/tt_dit/layers/linear.py _linear): id -> (K, N traced, N reduced, in0_block_w, per_core_N, out_subblock_w)
MM_DIT = {
    "3bfb4bd3": (2560, 30720, 288, 1, 9, 3),
    "73ad9215": (256, 5120, 256, 8, 2, 2),
    "c023b136": (5120, 2560, 128, 16, 1, 1),
}
# Text encoder attention matmuls, bf16, ttnn.matmul defaults (model_t5.py): id -> (in0 shape, in1 shape, reduced)
MM_TE = {
    "5c494407": ([1, 32, 512, 64], [1, 32, 64, 512], ([1, 32, 512, 64], [1, 32, 64, 512])),
    "ac1d5ada": ([1, 32, 512, 512], [1, 32, 512, 64], ([1, 32, 512, 512], [1, 32, 512, 64])),
}


def _mm_dit(device, seed, id8, n, neg=False):
    k, _, _, in0_block_w, per_core_n, sub_w = MM_DIT[id8]
    x = generate({"shape": [1, 1, 1, k], "dist": "normal", "params": {"std": 1.0}}, seed, 0)
    w = generate({"shape": [k, n], "dist": "normal", "params": {"std": 1.0 / k**0.5}}, seed, 1)
    b = generate({"shape": [1, n], "dist": "normal", "params": {"std": 0.1}}, seed, 2)
    xd = _to_dev(x, device, ttnn.float32, ttnn.TILE_LAYOUT)
    wd = _to_dev(w, device, ttnn.float32, ttnn.TILE_LAYOUT)
    bd = _to_dev(b, device, ttnn.float32, ttnn.TILE_LAYOUT)
    wd_neg = _to_dev(w * 1.02, device, ttnn.float32, ttnn.TILE_LAYOUT) if neg else None
    ckc = _ckc(fidelity="HiFi4", fp32=True, l1_acc=True, approx=False)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=sub_w,
        per_core_M=1,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )

    def launch():
        weight = wd_neg if (neg and _neg()) else wd
        return ttnn.linear(xd, weight, bias=bd, program_config=pc, compute_kernel_config=ckc)

    return _case(
        launch,
        {
            "op": "MatmulDeviceOperation",
            "kernel": f"k:matmul_bmm_large_block_zm_fused_bias_activation_metal2_{id8}",
            "shapes": [[1, 1, 1, k], [k, n], [1, n]],
            "program_config": {"in0_block_w": in0_block_w, "per_core_N": per_core_n, "out_subblock_w": sub_w},
            "neg_env": NEG_ENV if neg else None,
        },
    )


def _mm_te(device, seed, id8, a_shape, b_shape, neg=False):
    a = generate({"shape": a_shape, "dist": "normal", "params": {"std": 1.0}}, seed, 0)
    b = generate({"shape": b_shape, "dist": "normal", "params": {"std": 1.0 / a_shape[-1] ** 0.5}}, seed, 1)
    ad = _to_dev(a, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    bd = _to_dev(b, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    bd_neg = _to_dev(b * 1.02, device, ttnn.bfloat16, ttnn.TILE_LAYOUT) if neg else None

    def launch():
        return ttnn.matmul(ad, bd_neg if (neg and _neg()) else bd)

    return _case(
        launch,
        {
            "op": "MatmulDeviceOperation",
            "kernel": f"k:matmul_bmm_large_block_zm_fused_bias_activation_metal2_{id8}",
            "shapes": [a_shape, b_shape],
            "neg_env": NEG_ENV if neg else None,
        },
    )


# ---------------------------------------------------------------------------------------------------------------------
# Case registry: every (group, id, shape) as a module-level function.
# ---------------------------------------------------------------------------------------------------------------------

CASES = {}


def _register(name, fn, kernel, shape, traced):
    CASES[name] = (kernel, shape, traced)
    globals()[name] = fn


for _id, (_rm, _cfg, _silu, _traced, _red) in LN.items():
    for _i, _s in enumerate(_traced):
        _register(
            f"ln_{_id}_t{_i}",
            (lambda i, s: lambda d, seed: _ln(d, seed, i, s))(_id, _s),
            f"layer_norm_layernorm_{_id}",
            _s,
            True,
        )
    _register(
        f"ln_{_id}_r",
        (lambda i, s: lambda d, seed: _ln(d, seed, i, s))(_id, _red),
        f"layer_norm_layernorm_{_id}",
        _red,
        False,
    )
for _id, (_traced, _red) in LN_LARGE.items():
    for _i, _s in enumerate(_traced):
        _register(
            f"ln_{_id}_t{_i}",
            (lambda i, s: lambda d, seed: _ln_large(d, seed, i, s))(_id, _s),
            f"layer_norm_layernorm_large_tensor_{_id}",
            _s,
            True,
        )
    _register(
        f"ln_{_id}_r",
        (lambda i, s: lambda d, seed: _ln_large(d, seed, i, s))(_id, _red),
        f"layer_norm_layernorm_large_tensor_{_id}",
        _red,
        False,
    )
_register(
    "neg_ln_large",
    lambda d, seed: _ln_large(d, seed, "148d2b7e", LN_LARGE["148d2b7e"][1], neg=True),
    "layer_norm_layernorm_large_tensor_148d2b7e",
    LN_LARGE["148d2b7e"][1],
    False,
)
_register(
    "neg_ln",
    lambda d, seed: _ln(d, seed, "823e49aa", LN["823e49aa"][4], neg=True),
    "layer_norm_layernorm_823e49aa",
    LN["823e49aa"][4],
    False,
)

for _id, (_op, _traced, _red) in UN.items():
    for _i, _s in enumerate(_traced):
        _register(
            f"un_{_id}_t{_i}",
            (lambda i, s: lambda d, seed: _un(d, seed, i, s))(_id, _s),
            f"unary_eltwise_sfpu_metal2_{_id}",
            _s,
            True,
        )
    _register(
        f"un_{_id}_r",
        (lambda i, s: lambda d, seed: _un(d, seed, i, s))(_id, _red),
        f"unary_eltwise_sfpu_metal2_{_id}",
        _red,
        False,
    )
for _id in UN:
    _register(
        f"neg_un_{_id}",
        (lambda i: lambda d, seed: _un(d, seed, i, UN[i][2], neg=True))(_id),
        f"unary_eltwise_sfpu_metal2_{_id}",
        UN[_id][2],
        False,
    )

for _id, (_traced, _red) in LERP.items():
    for _i, _s in enumerate(_traced):
        _register(
            f"lerp_{_id}_t{_i}",
            (lambda i, s: lambda d, seed: _lerp(d, seed, i, s))(_id, _s),
            f"ternary_ternary_sfpu_col_scalar_bcast_ttt_{_id}",
            _s,
            True,
        )
    _register(
        f"lerp_{_id}_r",
        (lambda i, s: lambda d, seed: _lerp(d, seed, i, s))(_id, _red),
        f"ternary_ternary_sfpu_col_scalar_bcast_ttt_{_id}",
        _red,
        False,
    )
_register(
    "lerp_8d5c378a_unit",
    lambda d, seed: _lerp(d, seed, "8d5c378a", LERP["8d5c378a"][1], w=0.3),
    "ternary_ternary_sfpu_col_scalar_bcast_ttt_8d5c378a",
    LERP["8d5c378a"][1],
    False,
)
_register(
    "lerp_8d5c378a_specials",
    lambda d, seed: _lerp(
        d,
        seed,
        "8d5c378a",
        LERP["8d5c378a"][1],
        special={"fraction": 0.005, "values": ["zero", "-zero", "denorm", "inf", "-inf", "nan"]},
    ),
    "ternary_ternary_sfpu_col_scalar_bcast_ttt_8d5c378a",
    LERP["8d5c378a"][1],
    False,
)
_register(
    "neg_lerp",
    lambda d, seed: _lerp(d, seed, "8d5c378a", LERP["8d5c378a"][1], neg=True),
    "ternary_ternary_sfpu_col_scalar_bcast_ttt_8d5c378a",
    LERP["8d5c378a"][1],
    False,
)

for _id, (_traced, _red) in SM.items():
    for _i, _s in enumerate(_traced):
        _register(
            f"sm_{_id}_t{_i}",
            (lambda i, s: lambda d, seed: _sm(d, seed, i, s))(_id, _s),
            f"softmax_softmax_{_id}",
            _s,
            True,
        )
    _register(
        f"sm_{_id}_r",
        (lambda i, s: lambda d, seed: _sm(d, seed, i, s))(_id, _red),
        f"softmax_softmax_{_id}",
        _red,
        False,
    )
_register(
    "neg_sm",
    lambda d, seed: _sm(d, seed, "e91694fd", SM["e91694fd"][1], neg=True),
    "softmax_softmax_e91694fd",
    SM["e91694fd"][1],
    False,
)

_MMK = "matmul_bmm_large_block_zm_fused_bias_activation_metal2_"
for _id, (_k, _n, _nr, *_rest) in MM_DIT.items():
    _register(
        f"mm_{_id}_t0", (lambda i, n: lambda d, seed: _mm_dit(d, seed, i, n))(_id, _n), _MMK + _id, [_k, _n], True
    )
    _register(
        f"mm_{_id}_r", (lambda i, n: lambda d, seed: _mm_dit(d, seed, i, n))(_id, _nr), _MMK + _id, [_k, _nr], False
    )
# 13 output cores on a 12- or 11-wide grid: the in0 multicast rectangle's second row has idle cores, which run
# mcast_tail_reservation.cpp (the traced N = 30720 shape does the same with 107 cores)
_register(
    "mm_tail_r",
    lambda d, seed: _mm_dit(d, seed, "3bfb4bd3", 13 * 9 * 32),
    "matmul_mcast_tail_reservation_eec1acaf",
    [2560, 13 * 9 * 32],
    False,
)
_register(
    "neg_mm_dit",
    lambda d, seed: _mm_dit(d, seed, "3bfb4bd3", MM_DIT["3bfb4bd3"][2], neg=True),
    _MMK + "3bfb4bd3",
    [2560, 288],
    False,
)
for _id, (_a, _b, (_ar, _br)) in MM_TE.items():
    _register(
        f"mm_{_id}_t0", (lambda i, a, b: lambda d, seed: _mm_te(d, seed, i, a, b))(_id, _a, _b), _MMK + _id, _a, True
    )
    _register(
        f"mm_{_id}_r", (lambda i, a, b: lambda d, seed: _mm_te(d, seed, i, a, b))(_id, _ar, _br), _MMK + _id, _ar, False
    )
_register(
    "neg_mm_te",
    lambda d, seed: _mm_te(d, seed, "5c494407", *MM_TE["5c494407"][2], neg=True),
    _MMK + "5c494407",
    MM_TE["5c494407"][2][0],
    False,
)


# ---------------------------------------------------------------------------------------------------------------------
# Review follow-up cases (reduced shapes, ttsim): eps made observable, special values, a nonzero fill, and kernel-side
# negative controls. "negk_*" cases build B's 2.0 kernel with a test-only define (misc_kernel_run.sh appends it to
# SFPI_EXTRA_FLAGS on B, in a fresh JIT cache) that changes its arithmetic; they must not be bit-exact.
# ---------------------------------------------------------------------------------------------------------------------

_SPECIAL = {"fraction": 0.002, "values": SPECIALS}
# Low-variance rows: |x| ~ 1e-6 makes mean(x^2) ~ 1e-12 ~ eps (layernorm.cpp cases use eps 1e-12); for the
# large-tensor kernel |x| ~ 1e-3 against eps 1e-6. A skipped or misread eps add changes the result by ~30%.
for _id in ("9ccc0c3e", "823e49aa", "f576afb0", "c23a3819"):
    _register(
        f"ln_{_id}_loweps",
        (lambda i: lambda d, seed: _ln(d, seed, i, LN[i][4], std=1e-6, mean=0.0))(_id),
        f"layer_norm_layernorm_{_id}",
        LN[_id][4],
        False,
    )
    _register(
        f"ln_{_id}_specials",
        (lambda i: lambda d, seed: _ln(d, seed, i, LN[i][4], special=_SPECIAL))(_id),
        f"layer_norm_layernorm_{_id}",
        LN[_id][4],
        False,
    )
_register(
    "ln_148d2b7e_loweps",
    lambda d, seed: _ln_large(d, seed, "148d2b7e", LN_LARGE["148d2b7e"][1], std=1e-3),
    "layer_norm_layernorm_large_tensor_148d2b7e",
    LN_LARGE["148d2b7e"][1],
    False,
)
_register(
    "ln_148d2b7e_specials",
    lambda d, seed: _ln_large(d, seed, "148d2b7e", LN_LARGE["148d2b7e"][1], special=_SPECIAL),
    "layer_norm_layernorm_large_tensor_148d2b7e",
    LN_LARGE["148d2b7e"][1],
    False,
)
for _id in ("c41854d2", "bafbef7c", "b5d241b3", "8f512b2b"):
    _register(
        f"un_{_id}_specials",
        (lambda i: lambda d, seed: _un(d, seed, i, UN[i][2], special={"fraction": 0.05, "values": SPECIALS}))(_id),
        f"unary_eltwise_sfpu_metal2_{_id}",
        UN[_id][2],
        False,
    )
_register(
    "un_2b28b85e_fillneg",
    lambda d, seed: _un(d, seed, "2b28b85e", UN["2b28b85e"][2], fill=-0.75),
    "unary_eltwise_sfpu_metal2_2b28b85e",
    UN["2b28b85e"][2],
    False,
)
# Rows with -inf and +inf (and NaN, -0, denormals) among the scores.
_register(
    "sm_e91694fd_specials",
    lambda d, seed: _sm(d, seed, "e91694fd", SM["e91694fd"][1], special=_SPECIAL),
    "softmax_softmax_e91694fd",
    SM["e91694fd"][1],
    False,
)
# Kernel-side negative controls: B = 2.0 built with LLK2_TEST_DROP_EPS (layernorm.cpp: eps not added; seen only by the
# low-variance case) and LLK2_TEST_FOLD_ORDER (softmax.cpp: the row sum's tile groups folded in reverse; a rounding-
# level change inside every tolerance, caught by the bit-exact verdict).
NEGK_DEFINES = {"negk_ln_eps": "LLK2_TEST_DROP_EPS", "negk_sm_fold": "LLK2_TEST_FOLD_ORDER"}
_register(
    "negk_ln_eps",
    lambda d, seed: _ln(d, seed, "823e49aa", LN["823e49aa"][4], std=1e-6, mean=0.0),
    "layer_norm_layernorm_823e49aa",
    LN["823e49aa"][4],
    False,
)
_register(
    "negk_sm_fold",
    lambda d, seed: _sm(d, seed, "e91694fd", SM["e91694fd"][1]),
    "softmax_softmax_e91694fd",
    SM["e91694fd"][1],
    False,
)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        for n, (k, s, t) in CASES.items():
            print(f"{n}\t{k}\t{'x'.join(map(str, s))}\t{'traced' if t else 'reduced'}")
    else:
        print(__doc__)
