# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every element of three eltwise headers of the kernel library, built and run on a Metal 2.0 ProgramSpec.

The headers are eltwise/unary/scalar.hpp, eltwise/unary/activations.hpp and eltwise/binary/sfpu/minmax.hpp. Each
case builds one eltwise chain (copy the input tile(s) into DEST, the element, pack D0) in
kernels/eltwise_headers/header_element.cpp and checks the values against torch. A header that does not compile on
an architecture fails every case of that header there with "build failed".

On Quasar, which has no UInt32 data format, the BinaryMaxUint32 / BinaryMinUint32 cases check instead that a kernel
naming the element does not build. On the Quasar simulator the Dropout case is built and not run (the simulator does
not model the PRNG), and the int32 max/min cases are expected to fail (see INT32_MAX_MIN_ON_QUASAR_SIM).

The program is a ProgramSpec, not the ProgramDescriptor of the other kernel_lib tests, so the cases also run on
Quasar, which refuses Metal 1 kernels. It is modelled on exp_program() in
tests/ttnn/unit_tests/operations/debug/test_generic_op_program_spec.py, on one core.
"""

import dataclasses
import math
import os
import pathlib
import struct
from typing import Callable

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc, assert_with_ulp

E = ttnn.experimental

KERNELS = pathlib.Path(__file__).parent / "kernels" / "eltwise_headers"
UNARY_KERNELS = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels"
LIB = "ttnn/cpp/ttnn/kernel_lib/eltwise"
SCALAR = f"{LIB}/unary/scalar.hpp"
ACTIVATIONS = f"{LIB}/unary/activations.hpp"
MINMAX = f"{LIB}/binary/sfpu/minmax.hpp"

SHAPE = (1, 1, 64, 64)  # four tiles
INT_MAX = 2**31 - 1


def bits(value):
    """A float as the uint32 literal the SFPU calls take (its fp32 bit pattern)."""
    return f"{struct.unpack('<I', struct.pack('<f', value))[0]:#x}u"


def is_quasar():
    return "quasar" in ttnn.get_arch_name()


@dataclasses.dataclass
class Case:
    header: str
    elements: str  # CKL_ELEMENTS
    golden: Callable  # golden(a, b) on float32 (or int64) tensors
    check: str = "approx"  # "equal", "ulp" (2 bf16 ULPs), "approx" (PCC and a loose closeness bound), "dropout"
    dtype: str = "bfloat16"  # "bfloat16", "int32", "uint32"
    second_input: Callable = None  # D1 operand: True for an independent random b, a callable for b = second_input(a)
    away_from_zero: bool = False  # keep |a| >= 0.5, for the elements that divide by a
    bh_wh_only: bool = False
    pcc: float = 0.999  # for "approx"
    atol: float = 0.05  # for "approx"


DROPOUT_PROB = 0.25
DROPOUT_SCALE = 1.0 / (1.0 - DROPOUT_PROB)
SELU_SCALE = 1.0507009873554805
SELU_ALPHA = 1.6732632423543772
F = torch.nn.functional

CASES = {
    # eltwise/unary/scalar.hpp
    "threshold": Case(
        SCALAR, f"Threshold<>{{{bits(0.5)}, {bits(-2.0)}}}", lambda a, b: F.threshold(a, 0.5, -2.0), "equal"
    ),
    "clamp": Case(SCALAR, f"Clamp<>{{{bits(-0.5)}, {bits(1.5)}}}", lambda a, b: a.clamp(-0.5, 1.5), "equal"),
    "add_unary": Case(SCALAR, f"AddUnary<>{{{bits(0.75)}}}", lambda a, b: a + 0.75, "ulp"),
    "sub_unary": Case(SCALAR, f"SubUnary<>{{{bits(0.75)}}}", lambda a, b: a - 0.75, "ulp"),
    "mul_unary": Case(SCALAR, f"MulUnary<>{{{bits(2.0)}}}", lambda a, b: a * 2.0, "equal"),
    # div_unary_tile multiplies by the reciprocal of the divisor, which the caller passes (as ttnn's host code does).
    "div_unary": Case(SCALAR, f"DivUnary<>{{{bits(1.0 / 3.0)}}}", lambda a, b: a / 3.0, "ulp"),
    "rsub_unary": Case(SCALAR, f"RsubUnary<>{{{bits(1.5)}}}", lambda a, b: 1.5 - a, "ulp"),
    "rdiv_unary": Case(SCALAR, f"RdivUnary<>{{{bits(2.0)}}}", lambda a, b: 2.0 / a, away_from_zero=True),
    "dropout": Case(
        SCALAR,
        f"Dropout<>{{{int(INT_MAX * DROPOUT_PROB)}u, {bits(DROPOUT_SCALE)}, 1234u}}",
        lambda a, b: a * DROPOUT_SCALE,
        "dropout",
    ),
    # eltwise/unary/activations.hpp
    "relu": Case(ACTIVATIONS, "Relu<>{}", lambda a, b: torch.relu(a), "equal"),
    "sigmoid": Case(ACTIVATIONS, "Sigmoid<>{}", lambda a, b: torch.sigmoid(a)),
    # On Blackhole / Wormhole Approx::Fast is a three-segment LUT (ckernel_sfpu_sigmoid_appx.h) that is 1 from x = 2 on,
    # 0.119 off sigmoid(2); Quasar ignores the flag and computes the accurate sigmoid.
    "sigmoid_fast_bf16": Case(
        ACTIVATIONS,
        "Sigmoid<Dst::D0, Approx::Fast, SigmoidPrecision::Bf16>{}",
        lambda a, b: torch.sigmoid(a),
        pcc=0.99,
        atol=0.125,
    ),
    "tanh": Case(ACTIVATIONS, "Tanh<>{}", lambda a, b: torch.tanh(a)),
    "gelu": Case(ACTIVATIONS, "Gelu<>{}", lambda a, b: F.gelu(a)),
    "silu": Case(ACTIVATIONS, "Silu<>{}", lambda a, b: F.silu(a)),
    "tanh_derivative": Case(ACTIVATIONS, "TanhDerivative<>{}", lambda a, b: 1 - torch.tanh(a) ** 2),
    "tanh_derivative_fast": Case(ACTIVATIONS, "TanhDerivative<Approx::Fast>{}", lambda a, b: 1 - torch.tanh(a) ** 2),
    "gelu_derivative": Case(
        ACTIVATIONS,
        "GeluDerivative<>{}",
        lambda a, b: 0.5 * (1 + torch.erf(a / math.sqrt(2))) + a * torch.exp(-0.5 * a * a) / math.sqrt(2 * math.pi),
    ),
    "gelu_derivative_fast": Case(
        ACTIVATIONS,
        "GeluDerivative<Approx::Fast>{}",
        lambda a, b: 0.5 * (1 + torch.erf(a / math.sqrt(2))) + a * torch.exp(-0.5 * a * a) / math.sqrt(2 * math.pi),
    ),
    # Logsigmoid reads x from D0 and exp(-x) from D1.
    "logsigmoid": Case(
        ACTIVATIONS,
        "Logsigmoid<>{}",
        lambda a, b: F.logsigmoid(a),
        second_input=lambda a: torch.exp(-a),
    ),
    "hardsigmoid": Case(ACTIVATIONS, "Hardsigmoid<>{}", lambda a, b: F.hardsigmoid(a)),
    "softsign": Case(ACTIVATIONS, "Softsign<>{}", lambda a, b: F.softsign(a)),
    "hardmish": Case(ACTIVATIONS, "Hardmish<>{}", lambda a, b: a * (a + 2).clamp(0, 2) / 2),
    "hardtanh": Case(ACTIVATIONS, f"Hardtanh<>{{{bits(-1.0)}, {bits(1.0)}}}", lambda a, b: F.hardtanh(a), "equal"),
    "elu": Case(ACTIVATIONS, f"Elu<>{{{bits(1.0)}}}", lambda a, b: F.elu(a, 1.0)),
    "selu": Case(
        ACTIVATIONS,
        f"Selu<>{{{bits(SELU_SCALE)}, {bits(SELU_ALPHA)}}}",
        lambda a, b: SELU_SCALE * torch.where(a > 0, a, SELU_ALPHA * (torch.exp(a) - 1)),
    ),
    "softplus": Case(
        ACTIVATIONS, f"Softplus<>{{{bits(1.0)}, {bits(1.0)}, {bits(20.0)}}}", lambda a, b: F.softplus(a, 1.0, 20.0)
    ),
    "prelu": Case(ACTIVATIONS, f"Prelu<>{{{bits(0.25)}}}", lambda a, b: torch.where(a >= 0, a, 0.25 * a), "equal"),
    "leaky_relu": Case(ACTIVATIONS, f"LeakyRelu<>{{{bits(0.01)}}}", lambda a, b: F.leaky_relu(a, 0.01)),
    # eltwise/binary/sfpu/minmax.hpp: D0 = op(D0, D1).
    "binary_max": Case(MINMAX, "BinaryMax<>{}", lambda a, b: torch.maximum(a, b), "equal", second_input=True),
    "binary_min": Case(MINMAX, "BinaryMin<>{}", lambda a, b: torch.minimum(a, b), "equal", second_input=True),
    "binary_max_int32": Case(
        MINMAX, "BinaryMaxInt32<>{}", lambda a, b: torch.maximum(a, b), "equal", "int32", second_input=True
    ),
    "binary_min_int32": Case(
        MINMAX, "BinaryMinInt32<>{}", lambda a, b: torch.minimum(a, b), "equal", "int32", second_input=True
    ),
    "binary_max_uint32": Case(
        MINMAX,
        "BinaryMaxUint32<>{}",
        lambda a, b: torch.maximum(a, b),
        "equal",
        "uint32",
        second_input=True,
        bh_wh_only=True,
    ),
    "binary_min_uint32": Case(
        MINMAX,
        "BinaryMinUint32<>{}",
        lambda a, b: torch.minimum(a, b),
        "equal",
        "uint32",
        second_input=True,
        bh_wh_only=True,
    ),
}

TTNN_DTYPES = {"bfloat16": ttnn.bfloat16, "int32": ttnn.int32, "uint32": ttnn.uint32}


def make_inputs(case, seed):
    """(a, b) as torch tensors in the case's dtype; b is None for a one-operand element."""
    torch.manual_seed(seed)
    if case.dtype == "int32":
        # The whole int32 range, so the sign of the operands matters.
        a = torch.randint(-(2**31), 2**31 - 1, SHAPE, dtype=torch.int64)
        b = torch.randint(-(2**31), 2**31 - 1, SHAPE, dtype=torch.int64)
        return a, b
    if case.dtype == "uint32":
        a = torch.randint(0, 2**31 - 1, SHAPE, dtype=torch.int64)
        b = torch.randint(0, 2**31 - 1, SHAPE, dtype=torch.int64)
        return a, b
    a = (torch.randn(SHAPE) * 3).to(torch.bfloat16).float()
    if case.away_from_zero:
        a = torch.where(a < 0, a - 0.5, a + 0.5).to(torch.bfloat16).float()
    if case.second_input is True:
        b = (torch.randn(SHAPE) * 3).to(torch.bfloat16).float()
    elif case.second_input is not None:
        b = case.second_input(a).to(torch.bfloat16).float()
    else:
        b = None
    return a, b


def to_device(tensor, dtype, device):
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.int32
    if dtype == "uint32":
        torch_dtype = torch.int64
    return ttnn.from_torch(
        tensor.to(torch_dtype),
        dtype=TTNN_DTYPES[dtype],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def header_program(case, inputs, output):
    """(spec, run_args) for output = chain(inputs) on core (0, 0), one tile at a time."""
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    num_tiles = output.volume() // (32 * 32)
    two = len(inputs) == 2
    wide = case.dtype != "bfloat16"

    defines = {"CKL_HEADER": f'"{case.header}"', "CKL_ELEMENTS": case.elements}
    unpack_modes = {}
    if two:
        defines["CKL_SECOND_INPUT"] = "1"
    if wide:
        # 32-bit integers go to DEST unchanged only through UnpackToDest into a 32-bit DEST; the chain's operand
        # reconfig asserts on a buffer read that way on Quasar, so it is off for these cases.
        defines["CKL_NO_RECONFIG"] = "1"
        unpack_modes = {name: E.UnpackMode.UnpackToDest for name in (("in", "in_b") if two else ("in",))}

    dm_schema = E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_pages", "start_id"])
    if two:
        reader = E.KernelSpec(
            unique_id="reader",
            source=str(KERNELS / "reader_two_inputs.cpp"),
            dfb_bindings=[E.producer_of("in", "in"), E.producer_of("in_b", "in_b")],
            tensor_bindings=[
                E.TensorBinding(tensor_parameter_name="input", accessor_name="src"),
                E.TensorBinding(tensor_parameter_name="input_b", accessor_name="src_b"),
            ],
            runtime_arg_schema=dm_schema,
            hw_config=E.create_reader_datamovement_config(),
        )
    else:
        reader = E.KernelSpec(
            unique_id="reader",
            source=f"{UNARY_KERNELS}/dataflow/reader_unary_interleaved_start_id_metal2.cpp",
            dfb_bindings=[E.producer_of("in", "in")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="src")],
            runtime_arg_schema=dm_schema,
            hw_config=E.create_reader_datamovement_config(),
        )
    compute_dfbs = [E.consumer_of("in", "in")]
    if two:
        compute_dfbs.append(E.consumer_of("in_b", "in_b"))
    compute_dfbs.append(E.producer_of("out", "out"))
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "header_element.cpp"),
        compiler_options=E.KernelSpec.CompilerOptions(defines=defines),
        dfb_bindings=compute_dfbs,
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_tiles"]),
        # The fidelity is set explicitly: ttsim aborts a bfloat16 kernel left at the default (HiFi4) on Quasar.
        hw_config=E.ComputeHardwareConfig(
            fpu_math_fidelity=ttnn.MathFidelity.LoFi, enable_32_bit_dest=wide, unpack_modes=unpack_modes
        ),
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=f"{UNARY_KERNELS}/dataflow/writer_unary_interleaved_start_id_metal2.cpp",
        dfb_bindings=[E.consumer_of("out", "out")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="dst")],
        runtime_arg_schema=dm_schema,
        hw_config=E.create_writer_datamovement_config(),
    )

    dtype = inputs[0].dtype
    dfb_names = ["in", "in_b", "out"] if two else ["in", "out"]
    tensors = {"input": inputs[0], "output": output}
    if two:
        tensors["input_b"] = inputs[1]
    spec = E.ProgramSpec(
        name="kernel_lib_header_element",
        kernels=[reader, compute, writer],
        dataflow_buffers=[
            E.DataflowBufferSpec(
                unique_id=name, entry_size=ttnn.tile_size(dtype), num_entries=2, data_format_metadata=dtype
            )
            for name in dfb_names
        ],
        tensor_parameters=[E.TensorParameter(unique_id=name, spec=t.spec) for name, t in tensors.items()],
        work_units=[E.WorkUnitSpec(name="element", kernels=["reader", "compute", "writer"], target_nodes=cores)],
    )
    dm_args = {"num_pages": {core: num_tiles}, "start_id": {core: 0}}
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="reader", runtime_arg_values=dm_args),
            E.KernelRunArgs(kernel="compute", runtime_arg_values={"num_tiles": {core: num_tiles}}),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args),
        ],
        tensor_args=tensors,
    )
    return spec, run_args


def assert_equal(expected, actual):
    mismatch = expected != actual
    if mismatch.any():
        idx = mismatch.nonzero()[:8].tolist()
        pairs = [(i, expected[tuple(i)].item(), actual[tuple(i)].item()) for i in idx]
        pytest.fail(
            f"{int(mismatch.sum())} of {expected.numel()} elements differ; first (index, expected, actual): {pairs}"
        )


def check(case, a, b, actual):
    if case.dtype != "bfloat16":
        if case.dtype == "uint32":
            actual = actual.to(torch.int64) & 0xFFFFFFFF
        assert_equal(case.golden(a, b), actual.to(torch.int64))
        return
    golden = case.golden(a, b)
    actual = actual.float()
    if case.check == "equal":
        assert_equal(golden.to(torch.bfloat16).float(), actual)
    elif case.check == "ulp":
        assert_with_ulp(
            expected_result=golden.to(torch.bfloat16), actual_result=actual.to(torch.bfloat16), ulp_threshold=2
        )
    elif case.check == "approx":
        # PCC alone does not see a scale error; the closeness bound catches one without asking for an exact LLK.
        assert_with_pcc(golden, actual, case.pcc)
        torch.testing.assert_close(actual, golden, rtol=0.05, atol=case.atol)
    elif case.check == "dropout":
        # Each element is dropped to 0 or kept and scaled; about DROPOUT_PROB of them are dropped.
        kept = actual != 0
        torch.testing.assert_close(actual[kept], golden[kept].to(torch.bfloat16).float(), rtol=0.01, atol=0.0)
        dropped = float((~kept & (a != 0)).sum()) / float((a != 0).sum())
        assert 0.15 < dropped < 0.35, f"dropped fraction {dropped:.3f}, expected about {DROPOUT_PROB}"
    else:
        raise ValueError(case.check)


# Seen on ttsim v1.18.0: binary_{max,min}_int32_tile return the other operand in exactly the lanes where both operands
# are negative, and are right everywhere else; the float BinaryMax / BinaryMin are right in those lanes. The library
# element only forwards to the compute API, so this is below it: the Quasar LLK's correction swap for (negative,
# negative) lanes (ckernel_sfpu_binary_max_min.h) against the simulator's SFPSWAP compare. Strict, so a fix shows;
# only a value mismatch (pytest.fail) counts, so a build failure still fails.
INT32_MAX_MIN_ON_QUASAR_SIM = "Quasar simulator: int32 max/min return the other operand where both are negative"


def on_quasar_simulator():
    return is_quasar() and bool(os.environ.get("TT_METAL_SIMULATOR"))


@pytest.mark.parametrize("name", list(CASES))
def test_header_element(device, expect_error, request, name):
    case = CASES[name]
    if case.dtype == "int32" and on_quasar_simulator():
        request.applymarker(
            pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason=INT32_MAX_MIN_ON_QUASAR_SIM)
        )
    if case.bh_wh_only and is_quasar():
        # The element is left out on Quasar, so a kernel that names it does not build; the header's other elements do.
        # The tensors are int32 here: Quasar refuses a uint32 dataflow buffer before anything is compiled.
        case = dataclasses.replace(case, dtype="int32")
        element = case.elements.split("<")[0]
        a, b = make_inputs(case, seed=0)
        inputs = [to_device(a, case.dtype, device), to_device(b, case.dtype, device)]
        output = ttnn.allocate_tensor_on_device(inputs[0].spec, device)
        with expect_error(RuntimeError, f"build failed(.|\\n)*'{element}' was not declared"):
            E.prepare_generic_op([*inputs, output], *header_program(case, inputs, output))
        return
    a, b = make_inputs(case, seed=sum(map(ord, name)))
    inputs = [to_device(a, case.dtype, device)]
    if b is not None:
        inputs.append(to_device(b, case.dtype, device))
    output = ttnn.allocate_tensor_on_device(inputs[0].spec, device)
    spec, run_args = header_program(case, inputs, output)
    if case.check == "dropout" and on_quasar_simulator():
        # The Quasar simulator does not model the PRNG that dropout seeds ("UnsupportedFunctionality: tensix_cfg_wr32:
        # reg=82: the PRNG is out of scope", ttsim v1.18.0), so the element is built but not run there.
        E.prepare_generic_op([*inputs, output], spec, run_args)
        pytest.skip("built only: the Quasar simulator does not model the PRNG")
    result = E.generic_op([*inputs, output], spec, run_args)
    check(case, a, b, ttnn.to_torch(result))
