# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Native parity (Refinement 8): ttnn.conv2d and gen_conv2d with the same arguments.

Values (PCC against torch and against the native op), output shape / dtype / layout and the return forms,
for raw / returned / native-prepared weights, host / DRAM / L1-sharded / flattened / 4-D inputs, and the
refusals. Divergence checked as recorded: the output honors output_layout (native DRAM path: TILE always).
Every output is [1, 1, N*H_out*W_out, C_out] (flat TILE output: Refinements 8a / 8b).
"""

import sys

import pytest
import torch

import ttnn
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.gen_conv2d import gen_conv2d

op_mod = sys.modules["ttnn.operations.gen_conv2d.gen_conv2d"]

pytestmark = pytest.mark.use_module_device({"l1_small_size": 16384})

_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.bfloat8_b: torch.bfloat16}


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def _to_nhwc(t, N, Ho, Wo, Co):
    return ttnn.to_torch(t).float().reshape(N, Ho, Wo, -1)[..., :Co]


_SHARDED = ("height", "width", "block", "block_col", "height_col")

# Fused activations (Refinement 10): conv_config.activation -> the torch reference.
_ACTS = {
    "relu": (ttnn.UnaryOpType.RELU, torch.relu),
    "silu": (ttnn.UnaryOpType.SILU, torch.nn.functional.silu),
    "gelu": (ttnn.UnaryOpType.GELU, torch.nn.functional.gelu),
    "sigmoid": (ttnn.UnaryOpType.SIGMOID, torch.sigmoid),
    "tanh": (ttnn.UnaryOpType.TANH, torch.tanh),
    "sqrt": (ttnn.UnaryOpType.SQRT, torch.sqrt),
    "relu6": (ttnn.UnaryOpType.RELU6, lambda y: torch.clamp(y, 0, 6)),
    "hardsigmoid": (ttnn.UnaryOpType.HARDSIGMOID, torch.nn.functional.hardsigmoid),
    "exp": (ttnn.UnaryOpType.EXP, torch.exp),
    "abs": (ttnn.UnaryOpType.ABS, torch.abs),
    "gelu_tanh": (ttnn.UnaryOpType.GELU_TANH, lambda y: torch.nn.functional.gelu(y, approximate="tanh")),
}


def _shard_cfg(placement, N, H, W, C):
    col = placement.endswith("_col")  # COL_MAJOR shard orientation (Refinement 10)
    placement = placement.removesuffix("_col")
    strategy = {
        "height": ttnn.ShardStrategy.HEIGHT,
        "width": ttnn.ShardStrategy.WIDTH,
        "block": ttnn.ShardStrategy.BLOCK,
    }[placement]
    grid = {"height": ttnn.CoreGrid(y=1, x=4), "width": ttnn.CoreGrid(y=1, x=2), "block": ttnn.CoreGrid(y=2, x=2)}
    if col and placement == "height":
        grid["height"] = ttnn.CoreGrid(y=2, x=2)
    if col and placement == "block":
        grid["block"] = ttnn.CoreGrid(y=4, x=2)  # COL_MAJOR: pixel-row shards along x, channel slices along y
    return ttnn.create_sharded_memory_config(
        (1, 1, N * H * W, C),
        core_grid=grid[placement],
        strategy=strategy,
        orientation=ttnn.ShardOrientation.COL_MAJOR if col else ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )


def _make_input(device, x, placement, layout, dtype, flat):
    N, H, W, C = x.shape
    src = x.reshape(1, 1, N * H * W, C) if (flat or placement in _SHARDED) else x
    if placement == "host":
        return ttnn.from_torch(src, dtype, layout=layout)
    if placement == "l1":  # L1 interleaved (Refinement 10)
        return ttnn.from_torch(src, dtype, layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    t = ttnn.from_torch(src, dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if placement in _SHARDED:
        t = ttnn.to_memory_config(t, _shard_cfg(placement, N, H, W, C))
    return t


def _run(
    device,
    *,
    N=1,
    H=16,
    W=16,
    Ci=32,
    Co=64,
    k=3,
    s=1,
    p=1,
    groups=1,
    placement="dram",
    in_layout=ttnn.ROW_MAJOR_LAYOUT,
    in_dtype=ttnn.bfloat16,
    flat=False,
    raw_dtype=ttnn.bfloat16,
    weights_dtype=None,
    weight_form="raw",
    bias=True,
    config_none=False,
    relu=False,
    act=None,
    out_layout=ttnn.TILE_LAYOUT,
    out_dtype=None,
    compute="native",
    return_output_dim=True,
    return_weights_and_bias=True,
    per_pixel=False,
):
    torch.manual_seed(0)
    x = torch.randn(N, H, W, Ci).to(_TORCH[in_dtype])
    w = torch.randn(Co, Ci // groups, k, k)
    b = torch.randn(1, 1, 1, Co) if bias else None
    ref = torch.nn.functional.conv2d(
        x.float().permute(0, 3, 1, 2), w, b.reshape(-1) if bias else None, stride=s, padding=p, groups=groups
    ).permute(0, 2, 3, 1)
    act = "relu" if relu else act
    if act is not None:
        ref = _ACTS[act][1](ref)
    Ho, Wo = ref.shape[1], ref.shape[2]

    tw = ttnn.from_torch(w, raw_dtype)
    tb = ttnn.from_torch(b, raw_dtype) if bias else None
    conv_config = None
    if not config_none:
        conv_config = ttnn.Conv2dConfig(
            weights_dtype=weights_dtype,
            output_layout=out_layout,
            activation=ttnn.UnaryWithParam(_ACTS[act][0]) if act is not None else None,
        )
    compute_config = (
        ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        if compute == "native"
        else (
            # float32 with a 16-bit DEST config (the native default's fp32_dest_acc_en; Refinement 10)
            ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4)
            if compute == "dest16"
            else None
        )
    )
    kwargs = dict(
        device=device,
        in_channels=Ci,
        out_channels=Co,
        batch_size=N,
        input_height=H,
        input_width=W,
        kernel_size=(k, k),
        stride=(s, s),
        padding=(p, p),
        groups=groups,
        dtype=out_dtype,
        conv_config=conv_config,
        compute_config=compute_config,
        return_output_dim=return_output_dim,
        return_weights_and_bias=return_weights_and_bias,
    )

    def inputs():
        return _make_input(device, x, placement, in_layout, in_dtype, flat)

    def weights(inp):
        if weight_form != "native_prepared":
            return tw, tb
        mem = inp.memory_config() if ttnn.is_tensor_storage_on_device(inp) else ttnn.DRAM_MEMORY_CONFIG
        common = dict(
            input_memory_config=mem,
            input_layout=inp.layout,
            in_channels=Ci,
            out_channels=Co,
            batch_size=N,
            input_height=H,
            input_width=W,
            kernel_size=(k, k),
            stride=(s, s),
            padding=(p, p),
            dilation=(1, 1),
            groups=groups,
            device=device,
            input_dtype=in_dtype,
            output_dtype=out_dtype,
            conv_config=conv_config,
            compute_config=compute_config,
        )
        pw = ttnn.prepare_conv_weights(weight_tensor=tw, weights_format="OIHW", has_bias=bias, **common)
        pb = ttnn.prepare_conv_bias(bias_tensor=tb, **common) if bias else None
        return pw, pb

    nat_in = inputs()
    nw, nb = weights(nat_in)
    native = ttnn.conv2d(input_tensor=nat_in, weight_tensor=nw, bias_tensor=nb, **kwargs)
    our_in = inputs()
    ow, ob = weights(our_in)
    ours = gen_conv2d(input_tensor=our_in, weight_tensor=ow, bias_tensor=ob, **kwargs)

    if weight_form == "op_prepared":
        # Pass the op's returned weights back (run_twice): taken as is, never prepared again.
        _, _, (rw, rb) = ours
        calls = []
        real = op_mod.prepare_conv2d_weights
        op_mod.prepare_conv2d_weights = lambda *a, **kw: calls.append(1) or real(*a, **kw)
        try:
            ours = gen_conv2d(input_tensor=our_in, weight_tensor=rw, bias_tensor=rb, **kwargs)
        finally:
            op_mod.prepare_conv2d_weights = real
        assert not calls, "op-prepared weight was prepared a second time"
        assert ours[2][0] is rw

    # Return forms
    def split(r):
        if not return_output_dim and not return_weights_and_bias:
            assert isinstance(r, ttnn.Tensor)
            return r, None, None
        assert isinstance(r, tuple) and len(r) == 1 + return_output_dim + return_weights_and_bias
        return r[0], (tuple(r[1]) if return_output_dim else None), (r[-1] if return_weights_and_bias else None)

    n_out, n_hw, _ = split(native)
    o_out, o_hw, o_wb = split(ours)
    if return_output_dim:
        assert o_hw == tuple(n_hw) == (Ho, Wo)
    if return_weights_and_bias:
        assert ttnn.is_tensor_storage_on_device(o_wb[0]) and (o_wb[1] is not None) == bias

    exp_dtype = out_dtype if out_dtype is not None else in_dtype
    exp_layout = ttnn.TILE_LAYOUT if config_none else out_layout
    assert o_out.dtype == n_out.dtype == exp_dtype
    assert o_out.layout == exp_layout
    assert list(o_out.shape) == list(n_out.shape) == [1, 1, N * Ho * Wo, Co]

    got = _to_nhwc(o_out, N, Ho, Wo, Co)
    nat = _to_nhwc(n_out, N, Ho, Wo, Co)
    bar = 0.98 if ttnn.bfloat8_b in (in_dtype, weights_dtype, out_dtype) else 0.99
    if act == "sqrt":  # negative conv outputs: torch NaN, device inf (native too); compare clear of zero
        keep = (ref > 0.1) & torch.isfinite(got) & torch.isfinite(nat)
        assert keep.float().mean() > 0.3
        got, nat, ref = got[keep], nat[keep], ref[keep]
    assert _pcc(got, ref) >= bar, _pcc(got, ref)
    assert _pcc(got, nat) >= bar, _pcc(got, nat)
    if per_pixel:  # every output pixel (a lost / misplaced row of a shared boundary tile shows here)
        d = (got.float() - ref.float()).reshape(-1, Co).norm(dim=1)
        rn = ref.float().reshape(-1, Co).norm(dim=1) + 1e-3 * ref.float().norm() / (N * Ho * Wo) ** 0.5
        worst = (d / rn).max().item()
        assert worst < 0.1, f"pixel {(d / rn).argmax().item()} rel err {worst}"
    return ow, ob


@pytest.mark.parametrize("raw_dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("weights_dtype", [None, ttnn.bfloat8_b], ids=["wd_none", "wd_bf8"])
def test_raw_weights(device, raw_dtype, weights_dtype):
    _run(device, raw_dtype=raw_dtype, weights_dtype=weights_dtype)


def test_op_prepared_passed_back(device):
    _run(device, weight_form="op_prepared")


@pytest.mark.parametrize(
    "placement, Ci, groups, H",
    [
        ("dram", 32, 1, 16),
        ("height", 32, 1, 16),
        ("width", 128, 1, 8),
        ("block", 64, 1, 16),
        ("dram", 32, 2, 16),
        ("dram", 16, 1, 16),
        ("dram", 48, 1, 16),
    ],
    ids=["interleaved", "height", "width", "block", "groups2", "cin16", "cin48"],
)
def test_native_prepared(device, placement, Ci, groups, H):
    # ttnn.prepare_conv_bias needs conv_config.weights_dtype set (models set it)
    ow, _ = _run(
        device,
        placement=placement,
        Ci=Ci,
        H=H,
        W=H,
        groups=groups,
        weights_dtype=ttnn.bfloat16,
        weight_form="native_prepared",
    )
    print(f"native_prepared[{placement}, Ci={Ci}, groups={groups}]: read in place = {op_mod._OP_PREPARED.in_place(ow)}")


@pytest.mark.parametrize("placement", ["height", "block"])  # native prepare_conv_weights refuses bf8 on DRAM
def test_native_prepared_bf8(device, placement):
    Ci = 64 if placement == "block" else 32
    _run(device, placement=placement, Ci=Ci, weights_dtype=ttnn.bfloat8_b, weight_form="native_prepared")


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("relu", [False, True], ids=["none", "relu"])
def test_bias_relu(device, bias, relu):
    _run(device, bias=bias, relu=relu)


def test_config_none_compute_none(device):
    _run(device, config_none=True, compute=None)


@pytest.mark.parametrize("out_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["out_rm", "out_tile"])
@pytest.mark.parametrize("W", [16, 32], ids=["w16", "w32"])
def test_output_layout(device, out_layout, W):
    _run(device, N=2, H=8, W=W, out_layout=out_layout)


@pytest.mark.parametrize(
    "placement, flat, in_layout",
    [
        ("host", False, ttnn.ROW_MAJOR_LAYOUT),
        ("host", False, ttnn.TILE_LAYOUT),
        ("dram", False, ttnn.ROW_MAJOR_LAYOUT),
        ("dram", True, ttnn.ROW_MAJOR_LAYOUT),
        ("dram", False, ttnn.TILE_LAYOUT),
        ("dram", True, ttnn.TILE_LAYOUT),
        ("height", True, ttnn.ROW_MAJOR_LAYOUT),
    ],
    ids=["host_rm", "host_tile", "dram_4d_rm", "dram_flat_rm", "dram_4d_tile", "dram_flat_tile", "height_rm"],
)
def test_inputs(device, placement, flat, in_layout):
    _run(device, N=2, H=8, W=32, placement=placement, flat=flat, in_layout=in_layout)


# Refinement 8a: flattened TILE tensors whose tiles pack pixels of consecutive rows (W % 32 != 0), read and
# written through the flat tile maps (W 16 / 48 / 20, stride 2, N 2, a height-sharded flat input). w20_n2:
# H_out*W_out % 32 != 0 with N 2 keeps the 4-D output (output tiles would be shared by two images).
@pytest.mark.parametrize(
    "N, H, W, s, placement",
    [
        (2, 8, 16, 1, "dram"),
        (1, 8, 48, 1, "dram"),
        (2, 6, 20, 1, "dram"),
        (2, 8, 48, 2, "dram"),
        (1, 12, 20, 2, "dram"),
        (2, 8, 16, 1, "height"),
    ],
    ids=["w16_n2", "w48", "w20_n2", "w48_s2_n2", "w20_s2", "w16_n2_height"],
)
@pytest.mark.parametrize("out_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["out_rm", "out_tile"])
def test_flat_tile_unaligned(device, N, H, W, s, placement, out_layout):
    _run(
        device,
        N=N,
        H=H,
        W=W,
        s=s,
        placement=placement,
        flat=True,
        in_layout=ttnn.TILE_LAYOUT,
        out_layout=out_layout,
        per_pixel=True,
    )


# Refinement 8b: flat TILE output whose images start mid-tile (N > 1, H_out*W_out % 32 != 0). Blocks start at
# matmul row lead = flat start % 32 and the tile at each block / image boundary is written by row range from two
# blocks (often two cores). 7x7 N 8 (bf8, bf16, fp32 out), 14x14 N 4 with C_out 96 (several n-blocks), 5x5 N 3.
@pytest.mark.parametrize(
    "N, H, W, Ci, Co, in_layout, out_dtype",
    [
        (8, 7, 7, 64, 64, ttnn.TILE_LAYOUT, ttnn.bfloat8_b),
        (8, 7, 7, 64, 64, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        (8, 7, 7, 32, 64, ttnn.TILE_LAYOUT, ttnn.float32),
        (4, 14, 14, 32, 96, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        (3, 5, 5, 32, 32, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat8_b),
    ],
    ids=["7x7_n8_bf8", "7x7_n8_rm_in", "7x7_n8_fp32", "14x14_n4_co96", "5x5_n3_bf8"],
)
def test_flat_tile_mid_tile_images(device, N, H, W, Ci, Co, in_layout, out_dtype):
    _run(
        device,
        N=N,
        H=H,
        W=W,
        Ci=Ci,
        Co=Co,
        flat=True,
        in_layout=in_layout,
        out_layout=ttnn.TILE_LAYOUT,
        out_dtype=out_dtype,
        per_pixel=True,
    )


@pytest.mark.parametrize("rod, rwb", [(False, False), (True, False), (False, True), (True, True)])
def test_return_forms(device, rod, rwb):
    _run(device, return_output_dim=rod, return_weights_and_bias=rwb)


def test_refuses_other_activation(device, expect_error):
    x = ttnn.from_torch(torch.randn(1, 8, 8, 32), ttnn.bfloat16)
    w = ttnn.from_torch(torch.randn(32, 32, 3, 3), ttnn.bfloat16)
    cc = ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.HARDSWISH))
    with expect_error(UnsupportedAxisValue, "activation"):
        gen_conv2d(
            input_tensor=x,
            weight_tensor=w,
            device=device,
            in_channels=32,
            out_channels=32,
            batch_size=1,
            input_height=8,
            input_width=8,
            kernel_size=(3, 3),
            padding=(1, 1),
            conv_config=cc,
        )


@pytest.mark.parametrize(
    "override, message",
    [
        ({"in_channels": 0}, r"in_channels \(0\) and out_channels \(32\) must be greater than 0"),
        ({"out_channels": 0}, r"in_channels \(32\) and out_channels \(0\) must be greater than 0"),
        ({"batch_size": 0}, "batch_size must be greater than 0"),
        ({"kernel_size": (0, 3)}, r"kernel_size must be greater than 0, got \(0, 3\)"),
        ({"stride": (1, 0)}, r"stride must be greater than 0, got \(1, 0\)"),
        ({"groups": 0}, "groups must be greater than 0"),
        ({"conv_config": ttnn.Conv2dConfig(act_block_w_div=0)}, "act_block_w_div must be greater than 0"),
        (
            {"conv_config": ttnn.Conv2dConfig(act_block_h_override=16)},
            r"act_block_h_override \(16\) must be a multiple of 32",
        ),
    ],
    ids=["in_channels", "out_channels", "batch_size", "kernel_size", "stride", "groups", "abw_div", "abh"],
)
def test_native_zero_param_errors(device, expect_error, override, message):
    x = ttnn.from_torch(torch.randn(1, 1, 64, 32), dtype=ttnn.bfloat16, device=device)
    w = ttnn.from_torch(torch.randn(32, 32, 3, 3), dtype=ttnn.bfloat16)
    kw = dict(
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=8,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
    )
    kw.update(override)
    with expect_error(RuntimeError, message):
        gen_conv2d(input_tensor=x, weight_tensor=w, **kw)


def test_deallocate_activation(device):
    x = ttnn.from_torch(torch.randn(1, 8, 32, 32), ttnn.bfloat16, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = ttnn.from_torch(torch.randn(32, 32, 3, 3), ttnn.bfloat16)
    out = gen_conv2d(
        input_tensor=x,
        weight_tensor=w,
        device=device,
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=32,
        kernel_size=(3, 3),
        padding=(1, 1),
        conv_config=ttnn.Conv2dConfig(deallocate_activation=True),
    )
    assert x.is_allocated()  # a DRAM input stays allocated (native: "no effect if input tensor is in DRAM")
    assert list(out.shape) == [1, 1, 256, 32]


# Refinement 10: the native parity gaps tt-metal's own conv2d tests found.
@pytest.mark.parametrize("act", ["silu", "gelu", "sigmoid", "tanh", "sqrt"])
@pytest.mark.parametrize(
    "out_layout, placement, Ci, H",
    [
        (ttnn.TILE_LAYOUT, "dram", 32, 16),
        (ttnn.ROW_MAJOR_LAYOUT, "dram", 32, 16),
        (ttnn.ROW_MAJOR_LAYOUT, "height", 32, 16),
        (ttnn.TILE_LAYOUT, "block", 64, 16),
    ],
    ids=["tile_dram", "rm_dram", "rm_height", "tile_block"],
)
def test_activations(device, act, out_layout, placement, Ci, H):
    _run(device, act=act, out_layout=out_layout, placement=placement, Ci=Ci, H=H, W=H)


# The other activations the native op takes (probed): same SFPU mechanism. exp on small values (scaled input).
@pytest.mark.parametrize("act", ["relu6", "hardsigmoid", "exp", "abs", "gelu_tanh"])
@pytest.mark.parametrize("out_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["out_rm", "out_tile"])
def test_activations_more(device, act, out_layout):
    _run(device, act=act, out_layout=out_layout, Ci=32, H=16, W=16, k=1, p=0, bias=False)


@pytest.mark.parametrize("out_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["out_rm", "out_tile"])
def test_fp32_dest16(device, out_layout):
    """float32 activations with a 16-bit DEST config: run as given (the native op does)."""
    _run(device, in_dtype=ttnn.float32, raw_dtype=ttnn.float32, compute="dest16", out_layout=out_layout)


@pytest.mark.parametrize("placement, Ci", [("block_col", 64), ("l1", 32)])  # native refuses HEIGHT COL_MAJOR
def test_col_major_and_l1_inputs(device, placement, Ci):
    _run(device, N=1, H=16, W=16, placement=placement, Ci=Ci)


@pytest.mark.parametrize("placement", ["dram", "height"])
def test_deallocate_activation_l1_only(device, placement):
    """deallocate_activation frees an L1 (sharded) input; a DRAM input stays allocated (native op)."""
    t = torch.randn(1, 8, 32, 32)
    x = _make_input(device, t, placement, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, False)
    w = ttnn.from_torch(torch.randn(32, 32, 3, 3), ttnn.bfloat16)
    gen_conv2d(
        input_tensor=x,
        weight_tensor=w,
        device=device,
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=32,
        kernel_size=(3, 3),
        padding=(1, 1),
        conv_config=ttnn.Conv2dConfig(deallocate_activation=True),
    )
    assert x.is_allocated() == (placement == "dram")


# Item 4: shapes whose smallest whole-row window did not fit L1 (patchify folds, stride 16 on wide channels):
# they plan through the narrow-block fallback (one output row, part of its width).
@pytest.mark.parametrize(
    "H, W, Ci, Co, k",
    [(224, 224, 3, 32, 32), (224, 224, 320, 32, 16), (80, 80, 320, 64, 3)],
    ids=["fold_k32_c3", "fold_k16_c320", "s16_c320"],
)
def test_l1_narrow_fallback(device, H, W, Ci, Co, k):
    s = 16 if k == 3 else k
    _run(device, H=H, W=W, Ci=Ci, Co=Co, k=k, s=s, p=0, in_layout=ttnn.TILE_LAYOUT, per_pixel=True)


@pytest.mark.parametrize("W, bw", [(32, 2), (32, 5), (20, 1), (20, 5)])
def test_narrow_blocks_forced(device, monkeypatch, W, bw):
    """Narrow blocks narrower than a tile share output tiles with their neighbours (W 32: the 4-D tile map
    is the flat map); each block stores only its own rows (lead map)."""
    import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd

    monkeypatch.setenv(pd.FORCE_NARROW_ENV, "1")
    monkeypatch.setattr(pd, "_narrow_widths", lambda g, out_tiled: [min(bw, g.W_out)])
    _run(device, N=2, H=8, W=W, Ci=64, in_layout=ttnn.TILE_LAYOUT, per_pixel=True)
