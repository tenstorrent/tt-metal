# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_FUSE_SWIGLU_GLUE=1 (default OFF): the SwiGLU glue of the column-TP shared expert as ONE program (``ttnn.generic_op``).

Stock (tt/shared_expert_tp.py ``forward``), 3 programs between the two linears:
    g, u = gu[..., :ic], gu[..., ic:]                                       # 2 x slice
    act = ttnn.multiply(g, u, input_tensor_a_activations=[MINIMUM L, SILU],
                        input_tensor_b_activations=[MINIMUM L, MAXIMUM -L], dtype=bf16)
Fused: the reader reads the gate / up tiles straight from gu (the slices become addressing), the compute kernel repeats the stock
binary_ng SFPU path tile by tile (each activated operand packed to a bf16 CB, then both copied to DST and multiplied on the SFPU,
UnpackToDestFp32 on CBs 0 / 1 / 3 / 4, HiFi4, no fp32 DST), the writer writes act. Bit-identical to the stock chain.
Kernels: tt/decfuse_kernels/sg_{reader,compute,writer}.cpp (the ttsim bench kernels of case swiglu_glue).

On the decode path when T > 8 (tt/layer.py sends T <= 8 to SkinnyShared): B=8 k=5 (T=12), B=16 (T=16 / 24), and the drafter's shared
expert (DSV41_DRAFT_SHARED_TP=1, tt/mtp.py).
"""

import os
import struct

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decfuse_kernels")
TILE = 32
TILE_BYTES = 2048  # one bf16 tile
NUM_CBS = 64  # host NUM_CIRCULAR_BUFFERS: length of the unpack-to-dest mode list
CB_G, CB_U, CB_OUT, CB_GA, CB_UA = (
    0,
    1,
    2,
    3,
    4,
)  # the stock binary_ng indices: pre-LHS, pre-RHS, out, post-LHS, post-RHS
MAX_CORES = 9  # one output tile per core at T <= 32 (ic = 288: 9 tile columns)
_TAG = 0xD5A


def enabled():
    return os.environ.get("DSV41_FUSE_SWIGLU_GLUE", "0") == "1"


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def plan(T, ic, max_cores=MAX_CORES):
    """(half_w, n_out, [(first tile, tiles) per core]): output tiles of act [.., T, ic] split over at most ``max_cores`` cores."""
    assert ic % TILE == 0 and T >= 1
    half_w = ic // TILE
    n_out = -(-T // TILE) * half_w
    n_cores = max(1, min(max_cores, n_out))
    base, extra = divmod(n_out, n_cores)
    per, start = [], 0
    for i in range(n_cores):
        n = base + (1 if i < extra else 0)
        per.append((start, n))
        start += n
    assert start == n_out
    return half_w, n_out, per


def gate_tile(o, half_w):
    """gu tile id of the gate half for output tile o (tile row o // half_w, column o % half_w); the up tile is this + half_w."""
    return (o // half_w) * 2 * half_w + (o % half_w)


def applies(gu, ic, out_dtype):
    """the fused program covers the stock call exactly: bf16 gu [1, 1, T, 2*ic] TILE interleaved DRAM, bf16 output."""
    try:
        shp = [int(s) for s in gu.shape]
        mc = gu.memory_config()
        return (
            len(shp) == 4
            and shp[0] == 1
            and shp[1] == 1
            and shp[3] == 2 * ic
            and ic % TILE == 0
            and gu.dtype == ttnn.bfloat16
            and out_dtype == ttnn.bfloat16
            and gu.layout == ttnn.TILE_LAYOUT
            and mc.buffer_type == ttnn.BufferType.DRAM
            and not mc.is_sharded()
        )
    except Exception:  # noqa: BLE001 (anything unexpected: stock path)
        return False


def _cores(grid_x, n, base=0):
    """n cores in row-major order as at most two rectangles (few core ranges keep the launch cheap); ``base``: first core index
    (not 0: any core set, from tt/fzd.py)."""
    if base:
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

        cores = [((base + i) % grid_x, (base + i) // grid_x) for i in range(n)]
        return cores, _merged_set(cores)
    cores = [(i % grid_x, i // grid_x) for i in range(n)]
    full, rem = divmod(n, grid_x)
    ranges = []
    if full:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, full - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
    return cores, ttnn.CoreRangeSet(ranges)


def _kernel(name, core_set, ct, rt, cfg):
    return ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, name),  # absolute path: never resolved against the CWD
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        defines=[],
        runtime_args=rt,
        config=cfg,
    )


def swiglu_glue(gu, ic, limit):
    """gu [1, 1, T, 2*ic] bf16 TILE DRAM (the gate | up linear output) -> act [1, 1, T, ic] bf16 TILE DRAM."""
    io, prog, out = swiglu_glue_desc(gu, ic, limit)
    ttnn.generic_op(io, prog)
    return out


def swiglu_glue_ncores(T, ic):
    return len(plan(T, ic)[2])


def swiglu_glue_desc(gu, ic, limit, core_base=0):
    """swiglu_glue as (io tensors, ProgramDescriptor, out) without running it; ``core_base``: index of its first core in the row-major grid."""
    mesh = gu.device()
    T = int(gu.shape[2])
    half_w, n_out, per = plan(T, ic)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, ic]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    grid = mesh.compute_with_storage_grid_size()
    cores, core_set = _cores(grid.x, len(per), core_base)
    # one RuntimeArgs object per kernel (a shared object writes out of bounds for kernels on other core groups)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (x, y), (start, n) in zip(cores, per):
        # buffer addresses are runtime args: a captured trace keeps the addresses of its own allocations
        rd[x][y] = [gu.buffer_address(), n, start]
        wr[x][y] = [out.buffer_address(), n, start]
        cp[x][y] = [n]
    acc_gu = list(ttnn.TensorAccessorArgs(gu).get_compile_time_args())
    acc_out = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    ct_rd = [CB_G, CB_U, half_w] + acc_gu
    ct_wr = [CB_OUT] + acc_out
    ct_cp = [CB_G, CB_U, CB_OUT, CB_GA, CB_UA, f32_bits(limit), f32_bits(-limit)]
    reader = _kernel("sg_reader.cpp", core_set, ct_rd, rd, ttnn.ReaderConfigDescriptor())
    writer = _kernel("sg_writer.cpp", core_set, ct_wr, wr, ttnn.WriterConfigDescriptor())
    # the stock op's compute settings for bf16 operands: HiFi4, fp32_dest_acc_en off, math_approx_mode off (descriptor defaults),
    # UnpackToDestFp32 on the four CBs the stock SFPU path marks (binary_ng_program_factory.cpp: is_sfpu_op branch)
    cfg = ttnn.ComputeConfigDescriptor()
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for idx in (CB_G, CB_U, CB_GA, CB_UA):
        modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = _kernel("sg_compute.cpp", core_set, ct_cp, cp, cfg)
    # CB plan per core: 5 CBs x 2 bf16 pages = 20 KiB (streaming, double-buffered); no persistent L1, no semaphores
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * TILE_BYTES,
            core_ranges=core_set,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=TILE_BYTES)
            ],
        )
        for i in (CB_G, CB_U, CB_OUT, CB_GA, CB_UA)
    ]
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    # every program input except runtime-arg VALUES (re-applied from this descriptor on a cache hit): compile-time args (tile
    # geometry, accessors, limit bits) and the core split
    prog.custom_program_hash = (_TAG << 40) | (
        hash((tuple(ct_rd), tuple(ct_wr), tuple(ct_cp), n_out, len(per), grid.x, *((core_base,) if core_base else ())))
        & ((1 << 40) - 1)
    )
    return [gu, out], prog, out
