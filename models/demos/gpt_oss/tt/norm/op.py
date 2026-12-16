# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.rms_norm's block-squared interleaved plan as the model's own ttnn.experimental.generic_op op (ProgramSpec form).

Host-side port of one plan of ttnn's interleaved layernorm factory (ttnn/cpp/ttnn/operations/normalization/layernorm/
device/layernorm_op_multi_core.cpp: select_plan and create_program_artifacts, tt-metal b9507206 plus d3a9cb6254),
running copies of its kernels from ./kernels. The plan: an RMS norm whose full-width circular buffers do not fit the
free L1 (ttnn then streams the row: the large-tensor kernels read every row twice) keeps the single-read kernel
(compute/layernorm.cpp) with a block-sized x^2 buffer and a one-tile FP32 accumulator (LN_RMS_BLOCK_SQ: x^2 and its
row sum block by block, the large-tensor kernel's reduction order). gpt-oss hits this in prefill once a batch-1 DFlash
runner holds resident L1 below ttnn.rms_norm's full-width buffers (rms_norm.RMSNorm.set_small,
dflash/batched.py use_small_hidden_norm: TILE-layout weights).

Switch: TT_LN_RMS_BLOCKSQ=1 (read once per process, default off; the serving spec's name for the ttnn change this
replaces). rms_norm() below is a drop-in for ttnn.rms_norm: with the switch on and a call that ttnn's select_plan
would put on the streaming plan with the block-squared one fitting (blocksq_plan), it runs the model-local program;
every other call goes to ttnn.rms_norm unchanged.

Only this plan is ported, and _build asserts it: RMS norm, TILE input (32 x 32 tiles; bf16, fp32 or bf8), interleaved
input and output, no residual, no bias, weight absent or TILE layout, default (non-Welford) program config, output dtype
= input dtype.

The decision reads the allocator's free L1 exactly as the C++ does (ttnn::operations::core::usable_program_l1_capacity:
lowest occupied L1 address above the CB base, capped at the L1 bank size, 95%), after the output is allocated (ttnn
creates the output before it hashes the program), so the model-local op and ttnn's patched factory take the same calls.

Caching: the program depends only on the call's tensor specs, compute config and epsilon (see _key), never on buffer
addresses: tensors are bound by name (TensorAccessor), so a call sets ProgramRunArgs.tensor_args only. _PROGRAMS maps
the key to its ProgramSpec and ProgramRunArgs; generic_op keys its own program cache on the spec's hash.
"""

import os
import struct
from pathlib import Path
from types import SimpleNamespace

import ttnn

E = ttnn.experimental

SWITCH = "TT_LN_RMS_BLOCKSQ"

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
READER_KERNEL = str(KERNEL_DIR / "reader_unary_interleaved_ln.cpp")
WRITER_KERNEL = str(KERNEL_DIR / "writer_unary_interleaved_start_id_blocked.cpp")
COMPUTE_KERNEL = str(KERNEL_DIR / "layernorm.cpp")

TILE = 32
# tt::tile_size of each supported data format (32 x 32 tiles)
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}
BF16_TILE_BYTES = TILE_BYTES[ttnn.bfloat16]
PROGRAM_L1_USAGE_PERCENT = 95  # program_cache_l1.hpp kProgramL1UsagePercent

# the factory's fixed buffer depths (create_program_artifacts: im4_t, im1_t / in2_t / in3_t / im2_t)
FINAL_INTERMEDIATE_TILES = 8  # ex2pe
SCALER_TILES = 2
EPSILON_TILES = 2
VARIANCE_TILES = 2  # ex2

_switch = None
# key (_key) -> SimpleNamespace(spec, run_args, plan)
_PROGRAMS = {}
# device id -> (CB base address, L1 bank size, worker L1 size)
_L1_INFO = {}


def enabled():
    """TT_LN_RMS_BLOCKSQ=1, read once per process as the C++ static does (first character '1')."""
    global _switch
    if _switch is None:
        _switch = os.environ.get(SWITCH, "")[:1] == "1"
    return _switch


def _volume(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _round_up(a, b):
    return -(-a // b) * b


def _compute_args(compute_kernel_config):
    """(math_fidelity, math_approx_mode, fp32_dest_acc_en, dst_full_sync_en) of the call. With none given, ttnn.rms_norm
    takes layernorm_default_compute_config (HiFi4, exact, FP32 accumulation; the HiFi4 / approximate / BF16 fallback
    is only for ROW_MAJOR affine tensors, which never reach this plan)."""
    if compute_kernel_config is None:
        return ttnn.MathFidelity.HiFi4, False, True, False
    c = compute_kernel_config
    return c.math_fidelity, bool(c.math_approx_mode), bool(c.fp32_dest_acc_en), bool(c.dst_full_sync_en)


def usable_l1(device):
    """ttnn::operations::core::usable_program_l1_capacity(device) (program_cache_l1.hpp): the free span from the CB
    base to the lowest occupied L1 address, capped at the L1 bank size, 95% of it."""
    key = device.id()
    info = _L1_INFO.get(key)
    if info is None:
        d = ttnn._ttnn.reports.get_device_info(device)
        info = (d.address_at_first_l1_cb_buffer, d.l1_bank_size, d.worker_l1_size)
        _L1_INFO[key] = info
    base, bank, worker_l1 = info
    lowest = device.lowest_occupied_compute_l1_address()
    if lowest is None:
        # C++: l1_size_per_core(); the span past the base exceeds the bank size with either, so the cap decides
        lowest = worker_l1
    span = lowest - base if lowest > base else 0
    return min(span, bank) * PROGRAM_L1_USAGE_PERCENT // 100


def _eligible(x, weight, bias, residual_input_tensor, program_config, out_mem):
    """The C++ gate of the block-squared plan that does not depend on L1: RMS norm, no residual (pre-add), tiled input,
    non-Welford (default program config), no ROW_MAJOR affine; plus what this port supports (interleaved input and
    output, no bias, 32 x 32 tiles, bf16 / fp32 / bf8 input)."""
    if bias is not None or residual_input_tensor is not None or program_config is not None:
        return False
    if x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or x.dtype not in TILE_BYTES:
        return False
    if x.storage_type() != ttnn.StorageType.DEVICE:
        return False
    if out_mem.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    if weight is not None and (weight.layout != ttnn.TILE_LAYOUT or weight.dtype not in TILE_BYTES):
        return False
    tile = x.tile.tile_shape
    return tuple(tile) == (TILE, TILE)


def _footprint(plan, blocksq):
    """LayerNormCbFootprint.total() of the non-streaming RMS plan (no residual, tile reduction): full-width x^2
    buffer, or (blocksq) a 2-block one plus the one-tile accumulator."""
    p = plan
    squared = 2 * p.block_size if blocksq else p.wbt
    return (
        p.wbt * p.in_tile  # input
        + 2 * p.block_size * p.out_tile  # output
        + squared * p.interm_tile  # x^2
        + (p.wbt * p.gamma_tile if p.has_gamma else 0)  # gamma
        + (2 * p.block_size * p.interm_tile if p.has_gamma else 0)  # gamma intermediate (fusion)
        + FINAL_INTERMEDIATE_TILES * p.interm_tile  # ex2pe
        + SCALER_TILES * BF16_TILE_BYTES
        + EPSILON_TILES * BF16_TILE_BYTES
        + VARIANCE_TILES * p.interm_tile  # ex2
        + (p.interm_tile if blocksq else 0)  # accumulate
    )


def blocksq_plan(x, weight, compute_kernel_config):
    """The block-squared plan of this call, or None where ttnn's select_plan (TT_LN_RMS_BLOCKSQ=1) would not take it:
    full-width buffers fit the free L1 (ttnn keeps its ordinary single-read plan), or the block-squared buffers do not
    (ttnn streams). Assumes _eligible. Reads the live free L1 (usable_l1)."""
    plan = _plan_base(x, weight, compute_kernel_config)
    if plan is None:
        return None
    # squared_tiles < width_block_tiles marks the plan (a row of at most 2 blocks streams anyway)
    if not 2 * plan.block_size < plan.wbt:
        return None
    l1 = usable_l1(x.device())
    plan.usable_l1 = l1
    plan.full_bytes = _footprint(plan, blocksq=False)
    plan.blocksq_bytes = _footprint(plan, blocksq=True)
    if plan.full_bytes < l1:  # tile_fits: ttnn's ordinary plan
        return None
    if not plan.blocksq_bytes < l1:  # ttnn's streaming plan (or its L1 error)
        return None
    return plan


def rms_norm(
    input_tensor,
    *,
    epsilon=1e-12,
    weight=None,
    bias=None,
    residual_input_tensor=None,
    memory_config=None,
    program_config=None,
    compute_kernel_config=None,
):
    """ttnn.rms_norm, with the calls that TT_LN_RMS_BLOCKSQ=1 puts on the block-squared plan run by the model-local
    program (module doc). Every other call is ttnn.rms_norm with the same arguments."""

    def fallback():
        return ttnn.rms_norm(
            input_tensor,
            epsilon=epsilon,
            weight=weight,
            bias=bias,
            residual_input_tensor=residual_input_tensor,
            memory_config=memory_config,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
        )

    if not enabled():
        return fallback()
    out_mem = memory_config if memory_config is not None else input_tensor.memory_config()
    if not _eligible(input_tensor, weight, bias, residual_input_tensor, program_config, out_mem):
        return fallback()
    # ttnn allocates the output before it plans (an L1 output lowers the free L1); a DRAM output does not change it
    in_l1 = out_mem.buffer_type != ttnn.BufferType.DRAM
    out = _allocate_output(input_tensor, out_mem) if in_l1 else None
    plan = blocksq_plan(input_tensor, weight, compute_kernel_config)
    if plan is None:
        if out is not None:
            out.deallocate(True)
        return fallback()
    if out is None:
        out = _allocate_output(input_tensor, out_mem)
    return run(input_tensor, weight, out, epsilon, compute_kernel_config, plan=plan)


def _allocate_output(x, out_mem):
    """LayerNormDeviceOperation::create_output_tensors (interleaved): the input's logical shape and dtype, TILE."""
    return ttnn.empty.function(
        list(x.shape), dtype=x.dtype, layout=ttnn.TILE_LAYOUT, device=x.device(), memory_config=out_mem
    )


def _key(x, weight, out, eps_bits, plan):
    device = x.device()
    grid = device.compute_with_storage_grid_size()

    def tkey(t):
        mc = t.memory_config()
        return (tuple(t.shape), tuple(t.padded_shape), t.dtype, t.layout, mc.buffer_type, mc.memory_layout)

    return (
        (device.id(), grid.x, grid.y),
        tkey(x),
        tkey(weight) if weight is not None else None,
        tkey(out),
        (plan.fidelity, plan.approx, plan.fp32, plan.dst_full_sync),
        eps_bits,
    )


def run(x, weight, out, epsilon, compute_kernel_config=None, plan=None):
    """Run the block-squared program on x (and weight) into the preallocated out. plan: blocksq_plan's (None: build
    it from the compute config without consulting L1, for tests that run the plan whatever the free L1)."""
    assert _eligible(x, weight, None, None, None, out.memory_config()), "not the ported configuration (module doc)"
    if plan is None:
        plan = _plan_unchecked(x, weight, compute_kernel_config)
    eps_bits = struct.unpack("<I", struct.pack("<f", epsilon))[0]  # the C++ float eps, bit-cast
    key = _key(x, weight, out, eps_bits, plan)
    entry = _PROGRAMS.get(key)
    if entry is None:
        entry = _build(x, weight, out, eps_bits, plan)
        _PROGRAMS[key] = entry
    io = [x, out] if weight is None else [x, weight, out]
    args = {"input": x, "output": out}
    if weight is not None:
        args["weight"] = weight
    entry.run_args.tensor_args = args
    try:
        E.generic_op(io, entry.spec, entry.run_args)
    finally:
        entry.run_args.tensor_args = {}  # (the cache keeps no tensor alive)
    return out


def _plan_base(x, weight, compute_kernel_config):
    """The plan's sizes and formats from the call (select_plan's arithmetic), or None for an empty tensor."""
    fidelity, approx, fp32, dst_full_sync = _compute_args(compute_kernel_config)
    padded = list(x.padded_shape)
    hp, wp = padded[-2], padded[-1]
    if hp == 0 or wp == 0 or wp // TILE == 0:
        return None
    block_size = 4 if fp32 else 8  # the factory's block size: half the Dest tiles with FP32 accumulation
    interm = ttnn.float32 if fp32 else ttnn.bfloat16
    wt = wp // TILE
    plan = SimpleNamespace(
        fidelity=fidelity,
        approx=approx,
        fp32=fp32,
        dst_full_sync=dst_full_sync,
        block_size=block_size,
        Wt=wt,
        W=list(x.shape)[-1],
        num_tile_rows=_volume(padded) // (hp * wp) * (hp // TILE),
        wbt=_round_up(wt, block_size),
        in_dtype=x.dtype,
        in_tile=TILE_BYTES[x.dtype],
        out_tile=TILE_BYTES[x.dtype],
        interm=interm,
        interm_tile=TILE_BYTES[interm],
        has_gamma=weight is not None,
        gamma_dtype=weight.dtype if weight is not None else ttnn.bfloat16,
        gamma_tile=TILE_BYTES[weight.dtype] if weight is not None else BF16_TILE_BYTES,
    )
    return plan if plan.num_tile_rows > 0 else None


def _plan_unchecked(x, weight, compute_kernel_config):
    p = _plan_base(x, weight, compute_kernel_config)
    assert p is not None, "empty input"
    assert 2 * p.block_size < p.wbt, f"width {p.Wt} tiles: a row of at most 2 blocks has no block-squared plan"
    return p


def _validate(x, weight, out, plan):
    """LayerNormDeviceOperation::validate_on_program_cache_miss for the ported configuration."""
    assert x.layout == ttnn.TILE_LAYOUT, "input must be TILE"
    assert tuple(x.tile.tile_shape) == (TILE, TILE), "input tiles must be 32 x 32"
    assert x.dtype in TILE_BYTES, f"input dtype must be bf16, fp32 or bf8, got {x.dtype}"
    assert x.is_allocated(), "input must be allocated on the device"
    assert not x.is_sharded(), "only an interleaved input is ported"
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, "only an interleaved output"
    assert out.dtype == x.dtype and out.layout == ttnn.TILE_LAYOUT, "output must be TILE with the input's dtype"
    assert list(out.shape) == list(x.shape), "output must have the input's shape"
    if weight is not None:
        assert weight.layout == ttnn.TILE_LAYOUT, "only a TILE-layout weight is ported (ROW_MAJOR never takes the plan)"
        assert tuple(weight.tile.tile_shape) == (TILE, TILE), "weight tiles must be 32 x 32"
        assert (
            list(weight.padded_shape)[-1] == list(x.padded_shape)[-1] and list(weight.shape)[-1] >= list(x.shape)[-1]
        ), "input and weight padded widths must match, weight logical width >= input's"
        assert list(weight.padded_shape)[-2] == TILE, "weight height must be one tile"
        assert weight.is_allocated(), "weight must be allocated on the device"
    for name, n in (("in", plan.wbt), ("out", 2 * plan.block_size), ("xmm2", 2 * plan.block_size)):
        assert n % plan.block_size == 0, f"buffer {name} ({n}) must be a multiple of block_size {plan.block_size}"


def _build(x, weight, out, eps_bits, plan):
    """LayerNormMultiCoreProgramFactory::create_program_artifacts for the block-squared RMS plan."""
    _validate(x, weight, out, plan)
    p = plan
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    requested = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    num_cores, all_cores, group_1, group_2, rows_1, rows_2 = ttnn.split_work_to_cores(requested, p.num_tile_rows, True)
    float32_reduction = p.fp32  # fp32_dest_acc_en && !legacy_reduction (default program config)

    # dataflow buffers, in the factory's order
    def dfb(name, entries, entry_size, dtype):
        return E.DataflowBufferSpec(
            unique_id=name, entry_size=entry_size, num_entries=entries, data_format_metadata=dtype
        )

    acc_dtype = ttnn.float32 if float32_reduction else p.interm
    dfbs = [
        dfb("in", p.wbt, p.in_tile, p.in_dtype),
        dfb("out", 2 * p.block_size, p.out_tile, p.in_dtype),
        dfb("scaler", SCALER_TILES, BF16_TILE_BYTES, ttnn.bfloat16),
        dfb("eps", EPSILON_TILES, BF16_TILE_BYTES, ttnn.bfloat16),
        dfb("ex2", VARIANCE_TILES, p.interm_tile, p.interm),
        dfb("xmm2", 2 * p.block_size, p.interm_tile, p.interm),
        dfb("ex2pe", FINAL_INTERMEDIATE_TILES, p.interm_tile, p.interm),
        dfb("accumulate", 1, TILE_BYTES[acc_dtype], acc_dtype),
    ]
    if p.has_gamma:
        dfbs.append(dfb("fusion", 2 * p.block_size, p.interm_tile, p.interm))
        dfbs.append(dfb("gamma", p.wbt, p.gamma_tile, p.gamma_dtype))
    dfb_dtype = {d.unique_id: d.data_format_metadata for d in dfbs}

    P, C = E.DFBEndpointType.PRODUCER, E.DFBEndpointType.CONSUMER

    def bind(name, accessor, role):
        return E.DFBBinding(dfb_spec_name=name, accessor_name=accessor, endpoint_type=role)

    def self_loop(name):
        return [bind(name, name, P), bind(name, name, C)]

    def tensor(param, accessor):
        return E.TensorBinding(tensor_parameter_name=param, accessor_name=accessor)

    rms_defines = {"RMSNORM": "1"}
    if p.has_gamma:
        rms_defines["FUSE_GAMMA"] = "1"

    reader_dfbs = [bind("in", "in", P), bind("eps", "eps", P), bind("scaler", "scaler", P)]
    reader_tensors = [tensor("input", "src")]
    if p.has_gamma:
        reader_dfbs.append(bind("gamma", "gamma", P))
        reader_tensors.append(tensor("weight", "gamma"))
    reader = E.KernelSpec(
        unique_id="reader",
        source=READER_KERNEL,
        hw_config=E.create_reader_datamovement_config(),
        compiler_options=E.KernelSpec.CompilerOptions(defines=dict(rms_defines)),
        dfb_bindings=reader_dfbs,
        tensor_bindings=reader_tensors,
        compile_time_args={"block_size": p.block_size, "W": p.W},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["NCHt", "Wt", "reader_start", "eps"]),
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=WRITER_KERNEL,
        hw_config=E.create_writer_datamovement_config(),
        dfb_bindings=[bind("out", "out", C)],
        tensor_bindings=[tensor("output", "dst")],
        compile_time_args={"block_size": p.block_size},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["Wt", "num_tile_rows", "writer_start"]),
    )

    compute_dfbs = [bind("in", "in", C), bind("out", "out", P), bind("eps", "eps", C)]
    compute_dfbs += self_loop("ex2") + self_loop("ex2pe")
    compute_dfbs += [bind("scaler", "scaler", C)] + self_loop("xmm2")
    if p.has_gamma:
        compute_dfbs += [bind("gamma", "gamma", C)] + self_loop("fusion")
    compute_dfbs += self_loop("accumulate")
    # unpack modes: the accumulator unpacks to Dest (FP32 reduction, not Quasar); with 32-bit Dest every other FP32
    # buffer compute consumes is pinned to UnpackToSrc
    unpack = {}
    if float32_reduction:
        unpack["accumulate"] = E.UnpackMode.UnpackToDest
    if p.fp32:
        for b in compute_dfbs:
            if b.endpoint_type == C and dfb_dtype[b.dfb_spec_name] == ttnn.float32 and b.dfb_spec_name not in unpack:
                unpack[b.dfb_spec_name] = E.UnpackMode.UnpackToSrc
    compute = E.KernelSpec(
        unique_id="compute",
        source=COMPUTE_KERNEL,
        # (to_compute_hardware_config: double_buffer_dest = !dst_full_sync_en, approximate SFPU from math_approx_mode)
        hw_config=E.ComputeHardwareConfig(
            fpu_math_fidelity=p.fidelity,
            sfpu_precision_mode=E.Precision.Approximate if p.approx else E.Precision.Precise,
            enable_32_bit_dest=p.fp32,
            double_buffer_dest=not p.dst_full_sync,
            unpack_modes=unpack,
            config_1xx=E.ComputeHardwareConfig.Compute1XXConfig(),
        ),
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={**rms_defines, "LN_RMS_BLOCK_SQ": "1"}, opt_level=E.KernelBuildOptLevel.O3
        ),
        dfb_bindings=compute_dfbs,
        compile_time_args={
            "Wt": p.Wt,
            "block_size": p.block_size,
            "do_gamma": int(p.has_gamma),
            "do_beta": 0,
            "fp32_dest_acc_en": int(p.fp32),
            "W": p.W,
            "tile_width": TILE,
            "float32_reduction": int(float32_reduction),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["NCHt"]),
    )

    params = [E.TensorParameter(unique_id="input", spec=x.spec), E.TensorParameter(unique_id="output", spec=out.spec)]
    if p.has_gamma:
        params.append(E.TensorParameter(unique_id="weight", spec=weight.spec))
    spec = E.ProgramSpec(
        name="gpt_oss_rms_norm_blocksq",
        kernels=[reader, writer, compute],
        dataflow_buffers=dfbs,
        tensor_parameters=params,
        work_units=[E.WorkUnitSpec(name="main", kernels=["reader", "writer", "compute"], target_nodes=all_cores)],
    )

    # per-core work: tile rows in corerange_to_cores(all_cores, num_cores, row_wise) order, group 1 then group 2 sizes
    in_group_1 = {(c.x, c.y) for c in ttnn.corerange_to_cores(group_1, None, True)}
    in_group_2 = {(c.x, c.y) for c in ttnn.corerange_to_cores(group_2, None, True)}
    rargs = {n: {} for n in ("NCHt", "Wt", "reader_start", "eps")}
    wargs = {n: {} for n in ("Wt", "num_tile_rows", "writer_start")}
    cargs = {"NCHt": {}}
    cores = []
    curr_row = 0
    for core in ttnn.corerange_to_cores(all_cores, num_cores, True):
        xy = (core.x, core.y)
        if xy in in_group_1:
            n = rows_1
        elif xy in in_group_2:
            n = rows_2
        else:
            raise AssertionError(f"core {xy} not in the work split's groups")
        c = ttnn.CoreCoord(core.x, core.y)
        rargs["NCHt"][c] = n
        rargs["Wt"][c] = p.Wt
        rargs["reader_start"][c] = curr_row  # the merged reader takes a tile-row index
        rargs["eps"][c] = eps_bits
        wargs["Wt"][c] = p.Wt
        wargs["num_tile_rows"][c] = n
        wargs["writer_start"][c] = curr_row * p.Wt  # the tile writer takes a flat tile offset
        cargs["NCHt"][c] = n
        cores.append((xy, curr_row, n))
        curr_row += n
    assert curr_row == p.num_tile_rows, f"work split covers {curr_row} of {p.num_tile_rows} tile rows"
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="reader", runtime_arg_values=rargs),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=wargs),
            E.KernelRunArgs(kernel="compute", runtime_arg_values=cargs),
        ]
    )
    return SimpleNamespace(spec=spec, run_args=run_args, plan=plan, cores=cores)
