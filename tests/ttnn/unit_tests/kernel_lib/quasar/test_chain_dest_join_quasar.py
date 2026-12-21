# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""eltwise_chain joining a DEST window the kernel acquired, through Metal 2.0 ProgramSpec programs.

DestWindow::Join leaves the window to the caller: the chain only computes in it. DestWindow::JoinAndPack computes,
then commits, packs and releases the window. Joined, tile k of the chain's walk lives in DEST slot k, so a kernel can
leave its own products in DEST (a matmul, a copy) and hand them to a chain, or let a chain fill DEST before its own op
(a bias preload). The compute kernel is ttnn/cpp/ttnn/kernel_lib/tests/eltwise/chain/quasar/dest_join.cpp:
  - test_matmul_activation, test_matmul_subblock and test_matmul_twice: the Metal 2.0 bmm kernels of test_matmul in
    tests/ttnn/unit_tests/operations/debug/test_generic_op_program_spec.py, with the compute kernel's commit, pack and
    release replaced by a JoinAndPack chain. A sub-block puts several output tiles in one window, so a chain that
    used block-relative slots would pack the wrong tiles.
  - test_bias_preload: Join(UnaryBcast<Row>), the kernel's matmul on top, then JoinAndPack(PackTile with
    PackRelu::Zero).
  - test_combine_partials: the kernel's matmul, then JoinAndPack(DestReuseBinary<Add, DEST_TO_SRCA>, PackTile), with a
    16-bit and a 32-bit DEST at HiFi2 (a 32-bit DEST at HiFi3/4 stops ttsim on DEST reuse; see the rms_norm notes).
  - test_copy_join: the kernel's copy_tile, then Join(Exp) and the kernel's own pack, or JoinAndPack(Exp, PackTile).
  - test_copy_join_skip_compute: the same with CKL_ELTWISE_CHAIN_SKIP_COMPUTE. The joined chains keep the caller's
    window and their DFB handshakes (on Quasar a no-op pack between each reserve and push), so the program completes,
    and the result is not exp(a).
The window sizes reach the DEST capacity of each sync mode: 8 tiles with a double-buffered (half-sync) 16-bit DEST,
16 single-buffered, 4 with a double-buffered 32-bit DEST.

The file is arch-neutral and also runs on Blackhole. The WH/BH ProgramDescriptor cases and the compile-failure cases
are in tests/ttnn/unit_tests/kernel_lib/test_chain_dest_join.py.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import comp_pcc

E = ttnn.experimental

KERNEL = "ttnn/cpp/ttnn/kernel_lib/tests/eltwise/chain/quasar/dest_join.cpp"
READER_3 = "ttnn/cpp/ttnn/kernel_lib/tests/eltwise/chain/quasar/reader_3.cpp"
MATMUL_KERNELS = "ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow"
UNARY_KERNELS = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow"
TILE_BYTES = 2 * 32 * 32  # one bfloat16 tile

ACTIVATIONS = {
    "relu": ("ACT_RELU", torch.relu),
    "gelu": ("ACT_GELU", torch.nn.functional.gelu),
    "silu": ("ACT_SILU", torch.nn.functional.silu),
}


def core_range():
    core = ttnn.CoreCoord(0, 0)
    return core, ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])


def tensor(device, shape, seed, scale=1.0):
    torch.manual_seed(seed)
    host = (torch.randn(shape) * scale).to(torch.bfloat16)
    return host.to(torch.float32), ttnn.from_torch(
        host, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def output(device, shape):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def compute_spec(define, compile_time_args, dfb_names, *, double_buffer=True, fp32_dest=False, fidelity=None):
    """The compute KernelSpec; define lists the preprocessor names to set to 1."""
    hw = dict(double_buffer_dest=double_buffer, enable_32_bit_dest=fp32_dest)
    if fidelity is not None:
        hw["fpu_math_fidelity"] = fidelity
    return E.KernelSpec(
        unique_id="compute",
        source=KERNEL,
        hw_config=E.ComputeHardwareConfig(**hw),
        compiler_options=E.KernelSpec.CompilerOptions(defines={d: "1" for d in define}),
        compile_time_args=compile_time_args,
        dfb_bindings=[E.consumer_of(name, name) for name in dfb_names] + [E.producer_of("out", "out")],
    )


def build(name, kernels, dfb_entries, tensors):
    """ProgramSpec on core (0, 0) for the reader, compute and writer kernels, with one bf16 DFB per entry."""
    _, cores = core_range()
    return E.ProgramSpec(
        name=name,
        kernels=kernels,
        dataflow_buffers=[
            E.DataflowBufferSpec(
                unique_id=dfb, entry_size=TILE_BYTES, num_entries=n, data_format_metadata=ttnn.bfloat16
            )
            for dfb, n in dfb_entries.items()
        ],
        tensor_parameters=[E.TensorParameter(unique_id=t, spec=value.spec) for t, value in tensors.items()],
        work_units=[E.WorkUnitSpec(name="join", kernels=[k.unique_id for k in kernels], target_nodes=cores)],
    )


# ---------------------------------------------------------------------------------------------------------------------
# Matmul: bmm_metal2.cpp with a JoinAndPack chain for its commit / pack / release.
# ---------------------------------------------------------------------------------------------------------------------
def matmul_program(a, b, out, *, Mt, Kt, Nt, sub_h, block, act, double_buffer=True, fp32_dest=False):
    core, _ = core_range()
    reader = E.KernelSpec(
        unique_id="reader",
        source=f"{MATMUL_KERNELS}/reader_bmm_8bank_output_tiles_partitioned_metal2.cpp",
        dfb_bindings=[E.producer_of("in0", "in0"), E.producer_of("in1", "in1")],
        tensor_bindings=[
            E.TensorBinding(tensor_parameter_name="in0", accessor_name="in0"),
            E.TensorBinding(tensor_parameter_name="in1", accessor_name="in1"),
        ],
        compile_time_args={"in0_last_ktile_w": 0, "in0_last_ktile_h": 0},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["output_tile_start_id", "num_output_tiles"],
            common_runtime_arg_names=["Mt", "Kt", "Nt", "MtKt", "KtNt", "batch", "bcast_B", "MtNt"],
        ),
        hw_config=E.create_reader_datamovement_config(disable_dfb_implicit_sync_for_all=True),
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=f"{MATMUL_KERNELS}/writer_unary_interleaved_start_id.cpp",
        dfb_bindings=[E.consumer_of("out", "out")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_pages", "start_id"]),
        hw_config=E.create_writer_datamovement_config(disable_dfb_implicit_sync_for_all=True),
    )
    compute = compute_spec(
        ["CASE_MATMUL", ACTIVATIONS[act][0]],
        {"Mt": Mt, "Kt": Kt, "Nt": Nt, "sub_h": sub_h, "block": block},
        ["in0", "in1"],
        double_buffer=double_buffer,
        fp32_dest=fp32_dest,
    )
    tensors = {"in0": a, "in1": b, "output": out}
    window = sub_h * Nt
    spec = build("dest_join_matmul", [reader, compute, writer], {"in0": 2, "in1": 2, "out": max(window, 2)}, tensors)
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="reader",
                runtime_arg_values={"output_tile_start_id": {core: 0}, "num_output_tiles": {core: Mt * Nt}},
                common_runtime_arg_values={
                    "Mt": Mt,
                    "Kt": Kt,
                    "Nt": Nt,
                    "MtKt": Mt * Kt,
                    "KtNt": Kt * Nt,
                    "batch": 1,
                    "bcast_B": 0,
                    "MtNt": Mt * Nt,
                },
            ),
            E.KernelRunArgs(kernel="writer", runtime_arg_values={"num_pages": {core: Mt * Nt}, "start_id": {core: 0}}),
        ],
        tensor_args=tensors,
    )
    return spec, run_args


def run_matmul(device, *, Mt, Kt, Nt, sub_h, block, act, seed, double_buffer=True, fp32_dest=False):
    torch_a, a = tensor(device, (1, 1, Mt * 32, Kt * 32), seed)
    torch_b, b = tensor(device, (1, 1, Kt * 32, Nt * 32), seed + 1)
    out = output(device, (1, 1, Mt * 32, Nt * 32))
    spec, run_args = matmul_program(
        a,
        b,
        out,
        Mt=Mt,
        Kt=Kt,
        Nt=Nt,
        sub_h=sub_h,
        block=block,
        act=act,
        double_buffer=double_buffer,
        fp32_dest=fp32_dest,
    )
    result = E.generic_op([a, b, out], spec, run_args)
    return ACTIVATIONS[act][1](torch_a @ torch_b), result


def assert_pcc(golden, result, pcc=0.999):
    actual = ttnn.to_torch(result).to(torch.float32) if isinstance(result, ttnn.Tensor) else result
    matches, message = comp_pcc(golden, actual, pcc)
    assert matches, message


@pytest.mark.parametrize("act", list(ACTIVATIONS))
def test_matmul_activation(device, act):
    """act(a @ b), [64 x 64] @ [64 x 64]: one output row of two tiles per window, accumulated over Kt = 2."""
    golden, result = run_matmul(
        device, Mt=2, Kt=2, Nt=2, sub_h=1, block=1, act=act, seed=100 + list(ACTIVATIONS).index(act)
    )
    assert_pcc(golden, result)


SUBBLOCKS = [
    # sub_h, Nt, block, double_buffer, fp32_dest: the window is sub_h * Nt tiles.
    pytest.param(2, 2, 1, True, False, id="2x2-block1-half"),
    pytest.param(2, 2, 4, True, False, id="2x2-block4-half"),
    pytest.param(2, 2, 2, True, True, id="2x2-block2-half-fp32"),
    pytest.param(2, 4, 2, True, False, id="2x4-block2-half"),
    pytest.param(2, 4, 3, False, False, id="2x4-block3-full"),
    pytest.param(4, 4, 4, False, False, id="4x4-block4-full"),
]


@pytest.mark.parametrize("sub_h, Nt, block, double_buffer, fp32_dest", SUBBLOCKS)
def test_matmul_subblock(device, sub_h, Nt, block, double_buffer, fp32_dest):
    """relu(a @ b) in two output sub-blocks of sub_h x Nt tiles, each one DEST window, over Kt = 2."""
    golden, result = run_matmul(
        device,
        Mt=2 * sub_h,
        Kt=2,
        Nt=Nt,
        sub_h=sub_h,
        block=block,
        act="relu",
        seed=200 + 10 * sub_h + Nt + block + 3 * fp32_dest,
        double_buffer=double_buffer,
        fp32_dest=fp32_dest,
    )
    assert_pcc(golden, result)


def test_matmul_twice(device):
    """The relu matmul twice in one device session with new inputs, then ttnn.to_layout on the second output."""
    golden, result = run_matmul(device, Mt=2, Kt=2, Nt=2, sub_h=2, block=2, act="relu", seed=300)
    assert_pcc(golden, result)
    golden, result = run_matmul(device, Mt=2, Kt=2, Nt=2, sub_h=2, block=2, act="relu", seed=310)
    row_major = ttnn.to_layout(result, ttnn.ROW_MAJOR_LAYOUT)
    assert_pcc(golden, ttnn.to_torch(row_major).to(torch.float32))


# ---------------------------------------------------------------------------------------------------------------------
# One 32x32 matmul per tile (K = 1) with a third input: the bias preload and the partials combine.
# ---------------------------------------------------------------------------------------------------------------------
def run_three_input(device, case, *, num_tiles, group, seed, fp32_dest=False, fidelity=None):
    core, _ = core_range()
    shape = (1, 1, 32, 32 * num_tiles)
    (torch_a, a), (torch_w, w), (torch_c, c) = (tensor(device, shape, seed + k) for k in range(3))
    out = output(device, shape)
    reader = E.KernelSpec(
        unique_id="reader",
        source=READER_3,
        hw_config=E.create_reader_datamovement_config(),
        dfb_bindings=[E.producer_of(n, n) for n in ("in0", "in1", "in2")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name=t, accessor_name=t) for t in ("a", "b", "c")],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_tiles", "start_id"]),
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=f"{UNARY_KERNELS}/writer_unary_interleaved_start_id_metal2.cpp",
        hw_config=E.create_writer_datamovement_config(),
        dfb_bindings=[E.consumer_of("out", "out")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="dst")],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_pages", "start_id"]),
    )
    compute = compute_spec(
        [case],
        {"num_tiles": num_tiles, "group": group},
        ["in0", "in1", "in2"],
        fp32_dest=fp32_dest,
        fidelity=fidelity,
    )
    tensors = {"a": a, "b": w, "c": c, "out": out}
    entries = max(group, 2)
    spec = build(
        "dest_join_three_input",
        [reader, compute, writer],
        {"in0": entries, "in1": entries, "in2": entries, "out": entries},
        tensors,
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="reader", runtime_arg_values={"num_tiles": {core: num_tiles}, "start_id": {core: 0}}
            ),
            E.KernelRunArgs(
                kernel="writer", runtime_arg_values={"num_pages": {core: num_tiles}, "start_id": {core: 0}}
            ),
        ],
        tensor_args=tensors,
    )
    result = E.generic_op([a, w, c, out], spec, run_args)

    def tiles(t):  # [1, 1, 32, 32 n] -> [n, 32, 32]
        return t.reshape(32, num_tiles, 32).permute(1, 0, 2)

    def untile(t):
        return t.permute(1, 0, 2).reshape(shape)

    return tiles(torch_a), tiles(torch_w), tiles(torch_c), untile, result


@pytest.mark.parametrize("group", [1, 4])
def test_bias_preload(device, group):
    """relu(a @ w + bias's first row) per tile: Join(UnaryBcast<Row>), the kernel's matmul, JoinAndPack(PackRelu)."""
    a, w, bias, untile, result = run_three_input(device, "CASE_BIAS", num_tiles=8, group=group, seed=400 + group)
    golden = untile(torch.relu(a @ w + bias[:, :1, :].expand_as(bias)))
    assert_pcc(golden, result)


@pytest.mark.parametrize("fp32_dest", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("group", [1, 4])
def test_combine_partials(device, group, fp32_dest):
    """a @ w + p per tile at HiFi2: the kernel's matmul, then JoinAndPack(DestReuseBinary<Add, DEST_TO_SRCA>)."""
    a, w, p, untile, result = run_three_input(
        device,
        "CASE_PARTIALS",
        num_tiles=8,
        group=group,
        seed=500 + group + 10 * fp32_dest,
        fp32_dest=fp32_dest,
        fidelity=ttnn.MathFidelity.HiFi2,
    )
    assert_pcc(untile(a @ w + p), result)


# ---------------------------------------------------------------------------------------------------------------------
# copy_tile into the window, then Join(Exp) + the kernel's pack, or JoinAndPack(Exp, PackTile).
# ---------------------------------------------------------------------------------------------------------------------
COPY_CASES = [
    # group, join_and_pack, double_buffer
    pytest.param(1, 0, True, id="join-group1"),
    pytest.param(8, 0, True, id="join-group8-half"),
    pytest.param(16, 0, False, id="join-group16-full"),
    pytest.param(1, 1, True, id="joinandpack-group1"),
    pytest.param(8, 1, True, id="joinandpack-group8-half"),
    pytest.param(16, 1, False, id="joinandpack-group16-full"),
]


def run_copy(device, *, group, join_and_pack, double_buffer, seed, skip=False):
    """exp(a) over 16 tiles, group tiles per window. Returns a (float32) and the result."""
    core, _ = core_range()
    num_tiles = 16
    shape = (1, 1, 32, 32 * num_tiles)
    torch_a, a = tensor(device, shape, seed, scale=0.5)
    out = output(device, shape)
    reader = E.KernelSpec(
        unique_id="reader",
        source=f"{UNARY_KERNELS}/reader_unary_interleaved_start_id_metal2.cpp",
        hw_config=E.create_reader_datamovement_config(),
        dfb_bindings=[E.producer_of("in0", "in")],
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
    compute = compute_spec(
        ["CASE_COPY"] + (["CKL_ELTWISE_CHAIN_SKIP_COMPUTE"] if skip else []),
        {"num_tiles": num_tiles, "group": group, "join_and_pack": join_and_pack},
        ["in0"],
        double_buffer=double_buffer,
    )
    tensors = {"a": a, "out": out}
    entries = max(group, 2)
    spec = build("dest_join_copy", [reader, compute, writer], {"in0": entries, "out": entries}, tensors)
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="reader", runtime_arg_values={"num_pages": {core: num_tiles}, "start_id": {core: 0}}
            ),
            E.KernelRunArgs(
                kernel="writer", runtime_arg_values={"num_pages": {core: num_tiles}, "start_id": {core: 0}}
            ),
        ],
        tensor_args=tensors,
    )
    return torch_a, E.generic_op([a, out], spec, run_args)


@pytest.mark.parametrize("group, join_and_pack, double_buffer", COPY_CASES)
def test_copy_join(device, group, join_and_pack, double_buffer):
    """exp(a) over 16 tiles, group tiles per window."""
    a, result = run_copy(
        device,
        group=group,
        join_and_pack=join_and_pack,
        double_buffer=double_buffer,
        seed=600 + group + 50 * join_and_pack,
    )
    assert_pcc(torch.exp(a), result)


@pytest.mark.parametrize("join_and_pack", [0, 1], ids=["join", "joinandpack"])
def test_copy_join_skip_compute(device, join_and_pack):
    """With the skip-compute knob the joined chains complete, and their compute and pack are skipped."""
    a, result = run_copy(
        device, group=8, join_and_pack=join_and_pack, double_buffer=True, seed=700 + join_and_pack, skip=True
    )
    matches, message = comp_pcc(torch.exp(a), ttnn.to_torch(result).to(torch.float32), 0.99)
    assert not matches, f"Skip output matched exp(a) ({message}); the chain's compute was not skipped"
