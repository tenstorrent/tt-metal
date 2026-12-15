# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The CKL_ELTWISE_CHAIN_SKIP_COMPUTE profiling knob on Quasar, through Metal 2.0 ProgramSpec programs.

Quasar orders a tile-counter POP or PUSH after its WAIT only across a real unpack or pack on that thread
(TEN-4746 / #48552). The simulator stops on a PUSH_TILES that follows its WAIT_FREE with no pack between them
(ttsim v1.15.0 and later), and under --dev the LLK TDMA guard stops the core on a pop or push with no unpack or pack
since its wait. With the knob on, the chain must still put a no-op unpack or pack wherever the real build unpacks or
packs.

Each call site in ttnn/cpp/ttnn/kernel_lib/tests/eltwise/chain/quasar/skip_compute.cpp runs twice:
  - knob off: the result equals the torch reference, which shows the call site is a working chain;
  - knob on: the program completes (no "Simulator cycle timeout", no simulator abort, no rv32_ecall_ebreak under
    --dev) and the result does not match the reference, so compute really was skipped. This is the assertion of
    tests/ttnn/unit_tests/kernel_lib/test_chain_skip_compute.py, the ProgramDescriptor version for WH/BH.

Every cell draws its own inputs, so a result some earlier program left in L1 cannot match this cell's reference.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_ulp, comp_pcc

E = ttnn.experimental

SKIP_KERNEL = "ttnn/cpp/ttnn/kernel_lib/tests/eltwise/chain/quasar/skip_compute.cpp"
MUL_KERNELS = Path(__file__).parents[2] / "operations" / "debug" / "kernels" / "program_spec_mul"
UNARY_KERNELS = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow"
TILE_BYTES = 2 * 32 * 32  # one bfloat16 tile
SKIP_DEFINE = {"CKL_ELTWISE_CHAIN_SKIP_COMPUTE": "1"}


@pytest.fixture(autouse=True)
def require_quasar(device):
    if "quasar" not in ttnn.get_arch_name():
        pytest.skip(
            "Quasar only: the WH/BH knob is covered by tests/ttnn/unit_tests/kernel_lib/test_chain_skip_compute.py"
        )


@dataclass
class Shape:
    """The chain's iteration grid and the buffer sizes the case needs."""

    rows: int
    cols: int
    output_tiles: int
    input_entries: int = 2
    output_entries: int = 2

    @property
    def input_tiles(self):
        return self.rows * self.cols


@dataclass
class Case:
    define: str
    binary: bool  # two inputs (in_a, in_b) through the mul reader, else one (in_a) through the unary reader
    compile_time_args: dict = field(default_factory=dict)
    compute_ring_acc: bool = False  # the compute kernel's own ring acc (produced and consumed there)


def program(case, shape, tensors, out, *, skip, mode=0):
    """(spec, run_args) for the case on core (0, 0)."""
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    defines = {case.define: "1", **(SKIP_DEFINE if skip else {})}

    ring_entries = {"in_a": shape.input_entries, "out": shape.output_entries}
    compute_dfbs = [E.consumer_of("in_a", "in_a"), E.producer_of("out", "out")]
    if case.binary:
        ring_entries["in_b"] = shape.input_entries
        compute_dfbs.append(E.consumer_of("in_b", "in_b"))
        reader = E.KernelSpec(
            unique_id="reader",
            source=str(MUL_KERNELS / "reader.cpp"),
            hw_config=E.create_reader_datamovement_config(),
            dfb_bindings=[E.producer_of("in_a", "in_a"), E.producer_of("in_b", "in_b")],
            tensor_bindings=[
                E.TensorBinding(tensor_parameter_name="a", accessor_name="a"),
                E.TensorBinding(tensor_parameter_name="b", accessor_name="b"),
            ],
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_tiles", "start_id"]),
        )
        writer = E.KernelSpec(
            unique_id="writer",
            source=str(MUL_KERNELS / "writer.cpp"),
            hw_config=E.create_writer_datamovement_config(),
            dfb_bindings=[E.consumer_of("out", "out")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="out")],
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_tiles", "start_id"]),
        )
        reader_args = {"num_tiles": {core: shape.input_tiles}, "start_id": {core: 0}}
        writer_args = {"num_tiles": {core: shape.output_tiles}, "start_id": {core: 0}}
    else:
        reader = E.KernelSpec(
            unique_id="reader",
            source=f"{UNARY_KERNELS}/reader_unary_interleaved_start_id_metal2.cpp",
            hw_config=E.create_reader_datamovement_config(),
            dfb_bindings=[E.producer_of("in_a", "in")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="a", accessor_name="src")],
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_pages", "start_id"]),
        )
        writer = E.KernelSpec(
            unique_id="writer",
            source=f"{UNARY_KERNELS}/writer_unary_interleaved_start_id_metal2.cpp",
            hw_config=E.create_writer_datamovement_config(),
            dfb_bindings=[E.consumer_of("out", "out")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="dst")],
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_pages", "start_id"]),
        )
        reader_args = {"num_pages": {core: shape.input_tiles}, "start_id": {core: 0}}
        writer_args = {"num_pages": {core: shape.output_tiles}, "start_id": {core: 0}}
    if case.compute_ring_acc:
        ring_entries["acc"] = 1
        compute_dfbs += [E.producer_of("acc", "acc"), E.consumer_of("acc", "acc")]

    compute = E.KernelSpec(
        unique_id="compute",
        source=SKIP_KERNEL,
        hw_config=E.ComputeHardwareConfig(),
        compiler_options=E.KernelSpec.CompilerOptions(defines=defines),
        compile_time_args=case.compile_time_args,
        dfb_bindings=compute_dfbs,
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["rows", "cols", "mode"]),
    )
    tensor_names = ("a", "b", "out") if case.binary else ("a", "out")
    spec = E.ProgramSpec(
        name="chain_skip_compute",
        kernels=[reader, compute, writer],
        dataflow_buffers=[
            E.DataflowBufferSpec(
                unique_id=name, entry_size=TILE_BYTES, num_entries=entries, data_format_metadata=ttnn.bfloat16
            )
            for name, entries in ring_entries.items()
        ],
        tensor_parameters=[
            E.TensorParameter(unique_id=name, spec=tensor.spec) for name, tensor in zip(tensor_names, [*tensors, out])
        ],
        work_units=[E.WorkUnitSpec(name="chain", kernels=["reader", "compute", "writer"], target_nodes=cores)],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="reader", runtime_arg_values=reader_args),
            E.KernelRunArgs(
                kernel="compute",
                runtime_arg_values={"rows": {core: shape.rows}, "cols": {core: shape.cols}, "mode": {core: mode}},
            ),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=writer_args),
        ],
        tensor_args=dict(zip(tensor_names, [*tensors, out])),
    )
    return spec, run_args


def make_input(device, tiles, seed, scale=1.0):
    torch.manual_seed(seed)
    torch_input = (torch.randn([1, 1, 32, 32 * tiles]) * scale).to(torch.bfloat16)
    return torch_input, ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def run(device, case, shape, *, skip, seed, mode=0, scale=1.0):
    """Runs the case; returns its torch inputs (float32) and its output (float32)."""
    torch_inputs, tensors = [], []
    for k in range(2 if case.binary else 1):
        torch_input, tensor = make_input(device, shape.input_tiles, seed + k, scale)
        torch_inputs.append(torch_input.to(torch.float32))
        tensors.append(tensor)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 32 * shape.output_tiles]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    spec, run_args = program(case, shape, tensors, out, skip=skip, mode=mode)
    result = E.generic_op([*tensors, out], spec, run_args)
    return torch_inputs, ttnn.to_torch(result).to(torch.float32)


def check(golden, output, *, skip, exact):
    if skip:
        matches, message = comp_pcc(golden, output, 0.99)
        assert not matches, f"Skip output matched the reference ({message}); compute was not elided"
    elif exact:
        assert_with_ulp(
            expected_result=golden.to(torch.bfloat16), actual_result=output.to(torch.bfloat16), ulp_threshold=2
        )
    else:
        matches, message = comp_pcc(golden, output, 0.999)
        assert matches, message


SKIP_IDS = ["knob-off", "knob-on"]
STREAMING = {
    "stream": (Case("CASE_STREAM", binary=True), lambda n: Shape(1, n, n)),
    "staged": (Case("CASE_STAGED", binary=True), lambda n: Shape(1, n, n, input_entries=n, output_entries=n)),
    "caller": (Case("CASE_CALLER", binary=True), lambda n: Shape(1, n, n)),
}


@pytest.mark.parametrize("skip", [False, True], ids=SKIP_IDS)
@pytest.mark.parametrize("n", [8, 32])
@pytest.mark.parametrize("lifecycle", list(STREAMING))
def test_binary_mul(device, lifecycle, n, skip):
    """out = a * b, with the inputs and the output streamed per tile, staged, or managed by the caller."""
    case, shape_of = STREAMING[lifecycle]
    (a, b), output = run(
        device, case, shape_of(n), skip=skip, seed=1000 * list(STREAMING).index(lifecycle) + 2 * n + skip
    )
    check(a * b, output, skip=skip, exact=True)


@pytest.mark.parametrize("skip", [False, True], ids=SKIP_IDS)
@pytest.mark.parametrize("n", [8, 32])
def test_unary_exp(device, n, skip):
    """out = exp(a): CopyTile, Exp, PackTile."""
    (a,), output = run(device, Case("CASE_UNARY", binary=False), Shape(1, n, n), skip=skip, seed=4000 + 2 * n + skip)
    check(torch.exp(a), output, skip=skip, exact=False)


@pytest.mark.parametrize("skip", [False, True], ids=SKIP_IDS)
@pytest.mark.parametrize("n", [8, 32])
def test_runtime_branch(device, n, skip):
    """out = -(a * b): a runtime_if holding caller-managed BinaryFpu readers, then a DEST-only runtime_if."""
    (a, b), output = run(device, Case("CASE_BRANCH", binary=True), Shape(1, n, n), skip=skip, seed=5000 + 2 * n + skip)
    check(-(a * b), output, skip=skip, exact=True)


@pytest.mark.parametrize("skip", [False, True], ids=SKIP_IDS)
@pytest.mark.parametrize("caller_managed", [False, True], ids=["managed", "caller-managed"])
@pytest.mark.parametrize("whole_shape", [False, True], ids=["per-row", "whole-shape"])
def test_dest_accumulation(device, whole_shape, caller_managed, skip):
    """out = the sum of a + b over each row of a 3 x 8 grid (or over the whole grid), accumulated in DEST."""
    rows, cols = 3, 8
    output_tiles = 1 if whole_shape else rows
    case = Case(
        "CASE_DEST_ACC",
        binary=True,
        compile_time_args={"whole_shape": int(whole_shape), "caller_managed": int(caller_managed)},
    )
    shape = Shape(rows, cols, output_tiles, input_entries=rows * cols, output_entries=max(output_tiles, 2))
    seed = 6000 + 100 * whole_shape + 10 * caller_managed + skip
    (a, b), output = run(device, case, shape, skip=skip, seed=seed)
    tiles = (a + b).reshape(1, 1, 32, rows, cols, 32).sum(dim=4)  # [1, 1, 32, rows, 32]
    golden = tiles.sum(dim=3) if whole_shape else tiles.reshape(1, 1, 32, rows * 32)
    check(golden, output, skip=skip, exact=False)


@pytest.mark.parametrize("skip", [False, True], ids=SKIP_IDS)
@pytest.mark.parametrize("n", [8, 32])
def test_l1_accumulation(device, n, skip):
    """out = the sum of the tiles of a, packed with L1 accumulation into the compute kernel's own ring acc."""
    case = Case("CASE_L1_ACC", binary=False, compute_ring_acc=True)
    (a,), output = run(device, case, Shape(1, n, 1), skip=skip, seed=7000 + 2 * n + skip, scale=0.125)
    check(a.reshape(1, 1, 32, n, 32).sum(dim=3), output, skip=skip, exact=False)
