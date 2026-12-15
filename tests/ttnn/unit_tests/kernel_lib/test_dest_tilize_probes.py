# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Quasar probes A-E for a tilize that stops in DEST and an untilize that starts from DEST.

Each probe is one raw compute kernel in kernels/dest_tilize_probes/, run through a Metal 2.0 ProgramSpec on one
cluster (modelled on exp_program() in tests/ttnn/unit_tests/operations/debug/test_generic_op_program_spec.py), and
checked bit for bit against torch: every probe only moves bf16 data, so nothing may change a value.

Row-major data travels as one page per tile-row: a [H, Wd] tensor is handed to the device as [H/32, 32*Wd], the same
bytes, so one page is one ring entry of 32 rows and the readers and writers use implicit sync, one page per entry.

    A  to-DEST tilize, 8 tiles under one loan at dst_base 0, then 4 at dst_base 4, in two sections
    B  SrcA tilize route with block = full / 2; block = full is the control
    C  today's tilize_block with UnpackToDest on another ring, bf16 into a 32-bit DEST; without is the control
    D  pack_untilize_dest into one entry per tile-row on STRIDED rings with C = 4 (one and two column blocks)
    E  pack_tile to a second ring after pack_untilize_uninit + pack_init (without pack_init is the control)

Quasar ttsim only. Run one node id at a time when a case may hang or abort the simulator.
"""

import os
import pathlib

import pytest
import torch

import ttnn

E = ttnn.experimental
KERNELS = pathlib.Path(__file__).parent / "kernels" / "dest_tilize_probes"
TILE = 32
TILE_BYTES = 2 * TILE * TILE  # one bfloat16 tile
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
SENTINEL = -1234.0  # what an output page holds when nothing wrote it


@pytest.fixture(autouse=True)
def quasar_only(device):
    if ttnn.get_arch_name() != "quasar":
        pytest.skip("Quasar-only probes")


# ---------------------------------------------------------------------------------------------- host-side helpers


def one_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def per_core(value):
    return {ttnn.CoreCoord(0, 0): value}


def tiles_of(x):
    """[H, Wd] -> [H/32, Wd/32, 32, 32]: tile (r, c)."""
    h, w = x.shape
    return x.reshape(h // TILE, TILE, w // TILE, TILE).permute(0, 2, 1, 3)


def tile_row_pages(device, x, dtype=ttnn.bfloat16):
    """A row-major [H, Wd] tensor on the device as one page per tile-row (32 rows)."""
    h, w = x.shape
    return ttnn.from_torch(
        x.reshape(h // TILE, TILE * w),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def tile_pages(device, x):
    return ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def sentinel_tiles(device, n, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        torch.full((1, n, TILE, TILE), SENTINEL, dtype=TORCH_DTYPE[dtype]),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def sentinel_tile_rows(device, rows, width_tiles):
    return tile_row_pages(device, torch.full((rows * TILE, width_tiles * TILE), SENTINEL, dtype=torch.bfloat16))


def read_tiles(t):
    """A [1, n, 32, 32] tiled output as [n, 32, 32]."""
    return ttnn.to_torch(t).reshape(-1, TILE, TILE)


def read_tile_rows(t, width_tiles):
    """A one-page-per-tile-row output back as row-major [H, W*32]."""
    return ttnn.to_torch(t).reshape(-1, width_tiles * TILE)


def ring(name, entry_size, num_entries, fmt=ttnn.bfloat16):
    return E.DataflowBufferSpec(
        unique_id=name, entry_size=entry_size, num_entries=num_entries, data_format_metadata=fmt
    )


def reader(uid, ring_name, tensor_name, pages_per_unit, threads=1):
    return E.KernelSpec(
        unique_id=uid,
        source=str(KERNELS / "reader.cpp"),
        hw_config=E.create_reader_datamovement_config(),
        dfb_bindings=[E.producer_of(ring_name, "in")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name=tensor_name, accessor_name="src")],
        compile_time_args={"pages_per_unit": pages_per_unit, "compute_threads": threads},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units"]),
    )


def writer(uid, ring_name, tensor_name, pages_per_unit, threads=1):
    return E.KernelSpec(
        unique_id=uid,
        source=str(KERNELS / "writer.cpp"),
        hw_config=E.create_writer_datamovement_config(),
        dfb_bindings=[E.consumer_of(ring_name, "out")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name=tensor_name, accessor_name="dst")],
        compile_time_args={"pages_per_unit": pages_per_unit, "compute_threads": threads},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units"]),
    )


def run(name, tensors, kernels, rings, units):
    """Build and run the program on one cluster. units: {data-movement kernel id: units it moves}."""
    spec = E.ProgramSpec(
        name=name,
        kernels=kernels,
        dataflow_buffers=rings,
        tensor_parameters=[E.TensorParameter(unique_id=n, spec=t.spec) for n, t in tensors.items()],
        work_units=[E.WorkUnitSpec(name=name, kernels=[k.unique_id for k in kernels], target_nodes=one_core())],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel=uid, runtime_arg_values={"num_units": per_core(n)}) for uid, n in units.items()
        ],
        tensor_args=tensors,
    )
    E.generic_op(list(tensors.values()), spec, run_args)


def describe_tiles(got, expected, sources):
    """One word per output tile: ok, or what it holds instead (which input tile, the sentinel, zeros, or other)."""
    words = []
    for i, (g, e) in enumerate(zip(got, expected)):
        if torch.equal(g, e):
            words.append(f"{i}:ok")
            continue
        hit = next((k for k, s in sources.items() if torch.equal(g, s)), None)
        if hit is not None:
            words.append(f"{i}:=in{hit}")
        elif torch.all(g == SENTINEL):
            words.append(f"{i}:unwritten")
        elif torch.all(g == 0):
            words.append(f"{i}:zeros")
        else:
            eq = (g == e).float()
            faces = [eq[r : r + 16, c : c + 16].mean().item() for r in (0, 16) for c in (0, 16)]
            rows = eq.mean(dim=1)
            ulps = ""
            if g.dtype == torch.bfloat16:
                d = (g.view(torch.int16).int() - e.view(torch.int16).int()).abs()
                ulps = f" max {int(d.max())} bf16 ulp, {(d <= 1).float().mean().item():.0%} within 1 ulp;"
            words.append(
                f"{i}:other({eq.mean().item():.0%} equal;{ulps} by face {'/'.join(f'{f:.0%}' for f in faces)};"
                f" whole rows equal {int((rows == 1).sum())}/32, even cols {eq[:, 0::2].mean().item():.0%},"
                f" odd cols {eq[:, 1::2].mean().item():.0%})"
            )
    return " ".join(words)


def source_tiles(x):
    t = tiles_of(x)
    return {(r, c): t[r, c] for r in range(t.shape[0]) for c in range(t.shape[1])}


def assert_tiles(got, expected, x):
    assert torch.equal(got, expected), describe_tiles(got, expected, source_tiles(x))


def assert_rows(got, expected, x):
    """Row-major outputs: compare as tiles so a failure names the input tile each 32x32 block holds."""
    g, e = tiles_of(got).reshape(-1, TILE, TILE), tiles_of(expected).reshape(-1, TILE, TILE)
    assert torch.equal(got, expected), describe_tiles(g, e, source_tiles(x))


# ---------------------------------------------------------------------------------------------------- the probes


A_CASES = {
    # id: (dtype, 32-bit DEST, W, B1, B2, C2, D2). Half sync: a section holds 8 tiles (16-bit DEST) or 4 (32-bit).
    "bf16_dest16": (ttnn.bfloat16, False, 8, 8, 4, 1, 4),
    "fp32_dest32": (ttnn.float32, True, 4, 4, 2, 1, 2),
}


@pytest.mark.parametrize("case", list(A_CASES), ids=list(A_CASES))
def test_probe_a_to_dest_multi_tile_runs(device, case):
    """A: B1 tiles at dst_base 0 in bank 0, then B2 tiles (column block C2 of the next tile-row) at dst_base D2 in
    bank 1, each one MOP run under one loan."""
    dtype, dest32, W, B1, B2, C2, D2 = A_CASES[case]
    tile_bytes = TILE * TILE * (4 if dtype == ttnn.float32 else 2)
    torch.manual_seed(0)
    x = torch.randn(2 * TILE, W * TILE).to(TORCH_DTYPE[dtype])
    xin, out = tile_row_pages(device, x, dtype), sentinel_tiles(device, B1 + B2, dtype)
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "probe_a_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(
            enable_32_bit_dest=dest32, double_buffer_dest=True, unpack_modes={"in": E.UnpackMode.UnpackToDest}
        ),
        dfb_bindings=[E.consumer_of("in", "in"), E.producer_of("out", "out")],
        compile_time_args={"row_width_tiles": W, "block1": B1, "block2": B2, "block_c_index2": C2, "dst_base2": D2},
    )
    run(
        "probe_a",
        {"x": xin, "out": out},
        [reader("reader", "in", "x", 1), compute, writer("writer", "out", "out", 1)],
        [ring("in", W * tile_bytes, 2, dtype), ring("out", tile_bytes, B1, dtype)],
        {"reader": 2, "writer": B1 + B2},
    )
    t = tiles_of(x)
    expected = torch.cat([t[0, 0:B1], t[1, C2 * B2 : C2 * B2 + B2]])
    assert_tiles(read_tiles(out), expected, x)


A2_CASES = {
    # id: (dtype, 32-bit DEST, W, block). The to-DEST route, W / B loans in one section, blocks in reverse column order.
    "bf16_dest16_two_loans": (ttnn.bfloat16, False, 8, 4),
    "bf16_dest16_four_loans": (ttnn.bfloat16, False, 8, 2),
    "fp32_dest32_two_loans": (ttnn.float32, True, 4, 2),
}


@pytest.mark.parametrize("case", list(A2_CASES), ids=list(A2_CASES))
def test_probe_a2_to_dest_loans_per_section(device, case):
    """A2: several to-DEST tilize runs fill one section at different dst_base values, two tile-rows (banks 0, 1)."""
    dtype, dest32, W, block = A2_CASES[case]
    rows = 2
    tile_bytes = TILE * TILE * (4 if dtype == ttnn.float32 else 2)
    torch.manual_seed(5)
    x = torch.randn(rows * TILE, W * TILE).to(TORCH_DTYPE[dtype])
    xin, out = tile_row_pages(device, x, dtype), sentinel_tiles(device, rows * W, dtype)
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "probe_b_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(
            enable_32_bit_dest=dest32, double_buffer_dest=True, unpack_modes={"in": E.UnpackMode.UnpackToDest}
        ),
        compiler_options=E.KernelSpec.CompilerOptions(defines={"TO_DEST": "1"}),
        dfb_bindings=[E.consumer_of("in", "in"), E.producer_of("out", "out")],
        compile_time_args={"row_width_tiles": W, "block": block, "tile_rows": rows},
    )
    run(
        "probe_a2",
        {"x": xin, "out": out},
        [reader("reader", "in", "x", 1), compute, writer("writer", "out", "out", 1)],
        [ring("in", W * tile_bytes, 2, dtype), ring("out", tile_bytes, W, dtype)],
        {"reader": rows, "writer": rows * W},
    )
    t = tiles_of(x)
    nblocks = W // block
    order = [c for k in range(nblocks) for c in range((nblocks - 1 - k) * block, (nblocks - k) * block)]
    expected = torch.stack([t[r, c] for r in range(rows) for c in order])
    assert_tiles(read_tiles(out), expected, x)


B_CASES = {
    # id: (W, block, 32-bit DEST, an UnpackToDest ring elsewhere in the kernel). bf16 input throughout.
    "dest16_block_full": (8, 8, False, False),
    "dest16_block_half": (8, 4, False, False),
    "dest32_block_half": (4, 2, True, False),
    # The route that avoids probe C's mismatch: UnpackToDestEn is on, but this bf16 operand does not fit a 32-bit DEST,
    # so unpack and math both take SrcA (math through operand_fits_unpack_to_dest, unpack through the probe's init).
    "dest32_block_half_utd_elsewhere": (4, 2, True, True),
}


@pytest.mark.parametrize("case", list(B_CASES), ids=list(B_CASES))
def test_probe_b_srca_narrow_block(device, case):
    """B: SrcA route, blocks of `block` tiles tilized in reverse column order into one section per tile-row."""
    W, block, dest32, other_ring = B_CASES[case]
    rows = 2
    torch.manual_seed(1)
    x = torch.randn(rows * TILE, W * TILE).to(torch.bfloat16)
    xin, out = tile_row_pages(device, x), sentinel_tiles(device, rows * W)
    bindings = [E.consumer_of("in", "in"), E.producer_of("out", "out")]
    rings = [ring("in", W * TILE_BYTES, 2), ring("out", TILE_BYTES, W)]
    modes = {}
    if other_ring:
        bindings += [E.producer_of("other", "other"), E.consumer_of("other", "other")]
        rings.append(ring("other", 2 * TILE_BYTES, 2, ttnn.float32))
        modes = {"other": E.UnpackMode.UnpackToDest}
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "probe_b_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(enable_32_bit_dest=dest32, double_buffer_dest=True, unpack_modes=modes),
        dfb_bindings=bindings,
        compile_time_args={"row_width_tiles": W, "block": block, "tile_rows": rows},
    )
    run(
        "probe_b",
        {"x": xin, "out": out},
        [reader("reader", "in", "x", 1), compute, writer("writer", "out", "out", 1)],
        rings,
        {"reader": rows, "writer": rows * W},
    )
    t = tiles_of(x)
    nblocks = W // block
    order = [c for k in range(nblocks) for c in range((nblocks - 1 - k) * block, (nblocks - k) * block)]
    expected = torch.stack([t[r, c] for r in range(rows) for c in order])
    assert_tiles(read_tiles(out), expected, x)


C_CASES = {
    # id: (an UnpackToDest ring elsewhere in the kernel, math forced onto the to-DEST route)
    "control": (False, False),
    "unpack_to_dest_elsewhere": (True, False),
    # Diagnostic: the same, with tilize_block's math datacopy forced to the unpacker's route (a no-op).
    "unpack_to_dest_elsewhere_math_forced_to_dest": (True, True),
}


C_MARKS = {
    # Hangs on ttsim v1.18.0: math waits for a SrcA tile the to-DEST unpacker never sends. Neither the ttsim watchdog
    # nor a pytest timeout ends it (the DM harts keep polling; the host holds the GIL in generic_op), so it runs only
    # when asked, by node id, under an external time bound.
    "unpack_to_dest_elsewhere": pytest.mark.skipif(
        not os.environ.get("DEST_TILIZE_PROBE_HANG"), reason="hangs (probe C); set DEST_TILIZE_PROBE_HANG=1 to run it"
    ),
    # bf16 through UNP_DEST into a 32-bit DEST: bank-0 tiles within 1 bf16 ulp, bank-1 tiles zeros.
    "unpack_to_dest_elsewhere_math_forced_to_dest": pytest.mark.xfail(strict=True, reason="wrong values (probe C)"),
}


@pytest.mark.parametrize("case", [pytest.param(c, marks=C_MARKS.get(c, ()), id=c) for c in C_CASES])
def test_probe_c_tilize_block_route_mismatch(device, case):
    """C: tilize_block of a bf16 ring into a 32-bit DEST, with and without an UnpackToDest ring in the kernel."""
    other_ring, force_math = C_CASES[case]
    W, rows = 4, 2
    torch.manual_seed(2)
    x = torch.randn(rows * TILE, W * TILE).to(torch.bfloat16)
    xin, out = tile_row_pages(device, x), sentinel_tiles(device, rows * W)
    bindings = [E.consumer_of("in", "in"), E.producer_of("out", "out")]
    rings = [ring("in", W * TILE_BYTES, 2), ring("out", TILE_BYTES, W)]
    modes = {}
    if other_ring:
        # A float32 ring the kernel owns (produced and consumed here) and never touches: only its mode matters.
        bindings += [E.producer_of("other", "other"), E.consumer_of("other", "other")]
        rings.append(ring("other", 2 * TILE_BYTES, 2, ttnn.float32))
        modes = {"other": E.UnpackMode.UnpackToDest}
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "probe_c_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(enable_32_bit_dest=True, double_buffer_dest=True, unpack_modes=modes),
        compiler_options=E.KernelSpec.CompilerOptions(defines={"FORCE_MATH_TO_DEST_ROUTE": "1"} if force_math else {}),
        dfb_bindings=bindings,
        compile_time_args={"row_width_tiles": W, "tile_rows": rows},
    )
    run(
        "probe_c",
        {"x": xin, "out": out},
        [reader("reader", "in", "x", 1), compute, writer("writer", "out", "out", 1)],
        rings,
        {"reader": rows, "writer": rows * W},
    )
    assert_tiles(read_tiles(out), tiles_of(x).reshape(-1, TILE, TILE), x)


@pytest.mark.parametrize("block", [4, 2], ids=["one_block", "two_blocks"])
@pytest.mark.parametrize("threads", [4, 1], ids=["C4", "C1"])
def test_probe_d_untilize_tile_row_entry(device, threads, block):
    """D: pack_untilize_dest into one ring entry per tile-row, W = 4, 8 tile-rows dealt to `threads` NEOs."""
    W, rows = 4, 8
    rounds = rows // threads
    torch.manual_seed(3)
    x = torch.randn(rows * TILE, W * TILE).to(torch.bfloat16)
    xin, out = tile_pages(device, x), sentinel_tile_rows(device, rows, W)
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "probe_d_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(enable_32_bit_dest=False, double_buffer_dest=True),
        num_threads=threads,
        dfb_bindings=[E.consumer_of("in", "in"), E.producer_of("out", "out")],
        compile_time_args={"row_width_tiles": W, "block": block, "rounds": rounds},
    )
    run(
        "probe_d",
        {"x": xin, "out": out},
        [reader("reader", "in", "x", W, threads), compute, writer("writer", "out", "out", 1, threads)],
        # capacity per NEO: W tiles in, two tile-row entries out
        [ring("in", TILE_BYTES, W * threads), ring("out", W * TILE_BYTES, 2 * threads)],
        {"reader": rows, "writer": rows},
    )
    assert_rows(read_tile_rows(out, W), x, x)


@pytest.mark.parametrize(
    "pack_init",
    [
        pytest.param(True, id="uninit_and_pack_init"),
        # The control: the tile pack keeps out_rm's descriptor; out_tiled is never written. Under --dev an LLK assert
        # (ebreak) ends it instead, which xfail cannot catch.
        pytest.param(False, id="uninit_only", marks=pytest.mark.xfail(strict=True, reason="no pack_init: wrong ring")),
    ],
)
def test_probe_e_pack_tile_after_untilize(device, pack_init):
    """E: from one DEST section, untilize W tiles into out_rm, then pack_tile them into out_tiled."""
    W, rows = 4, 2
    torch.manual_seed(4)
    x = torch.randn(rows * TILE, W * TILE).to(torch.bfloat16)
    xin = tile_pages(device, x)
    out_rm, out_tiled = sentinel_tile_rows(device, rows, W), sentinel_tiles(device, rows * W)
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "probe_e_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(enable_32_bit_dest=False, double_buffer_dest=True),
        compiler_options=E.KernelSpec.CompilerOptions(defines={"WITH_PACK_INIT": "1"} if pack_init else {}),
        dfb_bindings=[
            E.consumer_of("in", "in"),
            E.producer_of("out_rm", "out_rm"),
            E.producer_of("out_tiled", "out_tiled"),
        ],
        compile_time_args={"row_width_tiles": W, "tile_rows": rows},
    )
    run(
        "probe_e",
        {"x": xin, "out_rm": out_rm, "out_tiled": out_tiled},
        [
            reader("reader", "in", "x", W),
            compute,
            writer("writer_rm", "out_rm", "out_rm", 1),
            writer("writer_tiled", "out_tiled", "out_tiled", 1),
        ],
        [ring("in", TILE_BYTES, W), ring("out_rm", W * TILE_BYTES, 2), ring("out_tiled", TILE_BYTES, W)],
        {"reader": rows, "writer_rm": rows, "writer_tiled": rows * W},
    )
    got_rm, got_tiled = read_tile_rows(out_rm, W), read_tiles(out_tiled)
    rm_ok, tiled_ok = torch.equal(got_rm, x), torch.equal(got_tiled, tiles_of(x).reshape(-1, TILE, TILE))
    sources = source_tiles(x)
    report = (
        f"out_rm: {describe_tiles(tiles_of(got_rm).reshape(-1, TILE, TILE), tiles_of(x).reshape(-1, TILE, TILE), sources)}"
        f" | out_tiled: {describe_tiles(got_tiled, tiles_of(x).reshape(-1, TILE, TILE), sources)}"
    )
    assert rm_ok and tiled_ok, report
