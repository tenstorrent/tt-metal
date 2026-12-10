# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the tests of matmul share: the torch reference of a product and of an activation applied to it, the accuracy a
result must reach, and how the tests build operands, sharded memory configs, program configs and compute configs,
run the op's program with choices of its plan pinned, and read a result back."""

import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul.axes import CONFIG_CLASSES, product_shape
from ttnn.operations.generated.matmul.matmul_program_artifacts import create_program_artifacts


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}


# ---------------------------------------------------------------------------
# The torch reference
# ---------------------------------------------------------------------------


def _alt_complex_rotate90(x):
    """Neighbours along the last dimension are (real, imaginary) pairs; each pair is turned a quarter:
    (re, im) -> (-im, re)."""
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack([-pairs[..., 1], pairs[..., 0]], dim=-1).flatten(-2)


def _xielu(x, alpha_p=0.8, alpha_n=0.8, beta=0.5, eps=-1e-6):
    positive = alpha_p * x * x + beta * x
    negative = alpha_n * torch.expm1(torch.minimum(x, torch.full_like(x, eps))) - alpha_n * x + beta * x
    return torch.where(x > 0, positive, negative)


_F = torch.nn.functional

# The activations the op applies to a product, by the name `activation=` takes: name -> (the function, in float64;
# the PCC a product with that activation must reach). The limits are the ones tt-metal's own matmul tests ask: 0.999
# of the three the Quasar matmul's tests fuse (relu, gelu, silu), the general matmul's per-activation thresholds of
# the next seven, and 0.99 of the rest, which no test of tt-metal's applies to a product.
ACTIVATIONS = {
    "relu": (torch.relu, 0.999),
    "gelu": (_F.gelu, 0.999),
    "silu": (_F.silu, 0.999),
    "relu6": (_F.relu6, 0.99446),
    "tanh": (torch.tanh, 0.98959),
    "sigmoid": (torch.sigmoid, 0.99332),
    "hardsigmoid": (_F.hardsigmoid, 0.99361),
    "hardtanh": (lambda x: _F.hardtanh(x, -1.0, 1.0), 0.98739),
    "selu": (_F.selu, 0.99808),
    "softplus": (lambda x: _F.softplus(x, beta=1.0, threshold=20.0), 0.99802),
    "gelu_approx": (_F.gelu, 0.99),  # the same function, by the fast approximation
    "gelu_tanh": (lambda x: _F.gelu(x, approximate="tanh"), 0.99),
    "sigmoid_approx": (torch.sigmoid, 0.99),  # the same function, by the fast approximation
    "exp": (torch.exp, 0.99),
    "sin": (torch.sin, 0.99),
    "cos": (torch.cos, 0.99),
    "cosh": (torch.cosh, 0.99),
    "sinh": (torch.sinh, 0.99),
    "abs": (torch.abs, 0.99),
    "sign": (torch.sign, 0.99),
    "square": (torch.square, 0.99),
    "xielu": (_xielu, 0.99),  # alpha_p = alpha_n = 0.8
    "alt_complex_rotate90": (_alt_complex_rotate90, 0.99),  # N must be even
    "hardmish": (lambda x: x * torch.clamp(x * 0.5 + 1.0, min=0.0, max=1.0), 0.99),
    "mish": (_F.mish, 0.99),
    "mish_approx": (_F.mish, 0.99),  # the same function, by the fast approximation
}


def reference(a, b, transpose_a=False, transpose_b=False, activation=None):
    """`torch.matmul` in float64 of two host tensors, each transposed over its last two dimensions where the call
    says, then the activation of that name; as float32."""
    a = a.double().transpose(-2, -1) if transpose_a and a.dim() >= 2 else a.double()
    b = b.double().transpose(-2, -1) if transpose_b and b.dim() >= 2 else b.double()
    out = torch.matmul(a, b)
    if activation is not None:
        out = ACTIVATIONS[activation][0](out)
    return out.float()


def as_stored(values, dtype):
    """`values` as a tile-layout tensor of `dtype` holds them. A block format (the MX types) has no torch dtype: its
    values are rounded through a host tensor of that dtype."""
    if dtype in TORCH_DTYPE:
        return values.to(TORCH_DTYPE[dtype])
    return ttnn.to_torch(ttnn.from_torch(values, dtype=dtype, layout=ttnn.TILE_LAYOUT))


# ---------------------------------------------------------------------------
# The accuracy a result must reach
# ---------------------------------------------------------------------------

# The PCC a product must reach, by a dtype of the call: what tt-metal's own matmul tests ask of each format (of
# bfloat16, the lowest they ask, at K = 4096 with a 16-bit accumulator).
PCC = {
    ttnn.float32: 0.999,
    ttnn.bfloat16: 0.998,
    ttnn.bfloat8_b: 0.999,
    ttnn.mxfp8_e4m3: 0.995,
    ttnn.mxfp8_e5m2: 0.995,
    ttnn.mxfp6_e2m3: 0.995,
    ttnn.mxfp6_e3m2: 0.99,
    ttnn.mxfp4: 0.98,
    ttnn.mxint8: 0.995,
    ttnn.mxint4: 0.98,
    ttnn.mxint2: 0.90,
}


def pcc_limit(dtype_a, dtype_b, output_dtype=None, activation=None):
    """The PCC a call must reach: the loosest of the limits of its two operands' dtypes and of its result's (the
    first operand's when `dtype` names none), and of its activation's."""
    limits = [PCC[dtype_a], PCC[dtype_b], PCC[output_dtype if output_dtype is not None else dtype_a]]
    if activation is not None:
        limits.append(ACTIVATIONS[activation][1])
    return min(limits)


def relative_rms(got, expected):
    """The RMS of the error over the spread of the reference's elements."""
    got, expected = got.double(), expected.double()
    return float((got - expected).pow(2).mean().sqrt() / expected.std())


def check(got, expected, pcc=PCC[ttnn.bfloat16], rms=None):
    """A result against its reference (two host tensors): the reference's shape, no NaN or infinity, at least this
    PCC and, when `rms` is given, at most this relative RMS."""
    assert list(got.shape) == list(expected.shape), (list(got.shape), list(expected.shape))
    assert torch.isfinite(got).all(), "NaN or Inf in the result"
    assert_with_pcc(expected, got, pcc)
    if rms is not None:
        assert relative_rms(got, expected) <= rms, relative_rms(got, expected)


# ---------------------------------------------------------------------------
# Building a call
# ---------------------------------------------------------------------------


def compute_config(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi4):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=math_fidelity, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=False
    )


HIFI4 = compute_config()  # a 16-bit accumulator (DEST)
HIFI4_FP32 = compute_config(fp32_dest_acc_en=True)  # a 32-bit accumulator


def put(values, device, dtype=ttnn.bfloat16, memory_config=None, layout=ttnn.TILE_LAYOUT, pad_value=None):
    """A host tensor on the device. `pad_value` fills the padding of its last tiles (zero when None)."""
    return ttnn.from_torch(
        values, dtype=dtype, layout=layout, device=device, memory_config=memory_config, pad_value=pad_value
    )


def random_operands(device, a_shape, b_shape, seed=0, pad_value=None):
    """Two standard-normal bfloat16 operands in tile layout, interleaved in DRAM: (a and b on the host, a and b on the
    device)."""
    torch.manual_seed(seed)
    ta, tb = torch.randn(a_shape, dtype=torch.bfloat16), torch.randn(b_shape, dtype=torch.bfloat16)
    return ta, tb, put(ta, device, pad_value=pad_value), put(tb, device, pad_value=pad_value)


def sharded_memory_config(strategy, shard_shape, cores):
    """An L1 memory config of shards of `shard_shape` (rows, columns), dealt to the cores in row-major order.
    `cores` is (across, down), a rectangle of cores from core (0, 0), or a number of cores, taken row by row from
    core (0, 0) over Quasar's 8 x 4 grid."""
    if isinstance(cores, tuple):
        across, down = cores
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
    else:
        grid = ttnn.num_cores_to_corerangeset(cores, ttnn.CoreCoord(8, 4), row_wise=True)
    return ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=grid,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def quasar_config_classes():
    """The module that holds the Quasar matmul's own program config classes (they are not `ttnn.<name>`), or None
    in a build without it."""
    home = ttnn
    for part in ("_ttnn", "operations", "experimental", "quasar"):
        home = getattr(home, part, None)
    return home


def program_config_class(family):
    """tt-metal's program config class of a family ("unified", "1d", "2d", "reuse", "dram_sharded",
    "batched_dram_sharded"): the Quasar matmul's where it has one, else the general matmul's."""
    name = CONFIG_CLASSES[family]
    for home in (quasar_config_classes(), ttnn):
        if getattr(home, name, None) is not None:
            return getattr(home, name)
    raise AttributeError(f"this build has no {name}")


def program_config(family, **fields):
    """A program config of `family` with these fields. `compute_with_storage_grid_size` may be written
    (across, down), and `fused_activation` by its name."""
    fields = dict(fields)
    if isinstance(fields.get("fused_activation"), str):
        fields["fused_activation"] = ttnn.UnaryWithParam(getattr(ttnn.UnaryOpType, fields["fused_activation"].upper()))
    if isinstance(fields.get("compute_with_storage_grid_size"), tuple):
        fields["compute_with_storage_grid_size"] = ttnn.CoreCoord(*fields["compute_with_storage_grid_size"])
    return program_config_class(family)(**fields)


# ---------------------------------------------------------------------------
# Running the op's program with choices of its plan pinned, and reading a result back
# ---------------------------------------------------------------------------


def allocate(device, shape, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG, layout=ttnn.TILE_LAYOUT):
    """An uninitialised tensor on the device: the result tensor a pinned program writes."""
    return ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(ttnn.Shape(list(shape)), dtype, layout, memory_config), device
    )


def allocate_result(a, b, transpose_a=False, transpose_b=False, **where):
    """The result tensor of the product of two device tensors (`allocate`'s keywords say what it is)."""
    shape = product_shape(tuple(a.shape), tuple(b.shape), transpose_a, transpose_b)
    return allocate(a.device(), shape, **where)


def run_program(a, b, out, config=HIFI4, **knobs):
    """The op's program for these operands, written into `out`, with choices of its plan pinned by `knobs`: the
    keyword arguments of `create_program_artifacts` that the public entry point leaves to the op (the thread plan,
    the unit, the K-chunk, the regime, ...). Returns `out` as the program leaves it."""
    spec, run_args, indices = create_program_artifacts(a, b, out, config, **knobs)
    return _generic_op([a, b, out], spec, run_args, indices)


def read(tensor):
    """A device tensor's values on the host, as float32."""
    return ttnn.to_torch(tensor).float()


def read_untilized(tensor):
    """A device tensor's values after tt-metal's own untilize of it on the device (`ttnn.to_layout` to row-major): a
    program of tt-metal's that runs after the op's in the same device session."""
    return ttnn.to_torch(ttnn.from_device(ttnn.to_layout(tensor, ttnn.ROW_MAJOR_LAYOUT))).float()
