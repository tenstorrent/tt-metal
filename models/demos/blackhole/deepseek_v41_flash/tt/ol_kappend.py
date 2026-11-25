# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_KAPPEND=1 (default OFF): the 2n ``paged_update_cache`` calls of ``SpecPaged*.append_key_block`` (KEYROWS path) as ONE program (port of the Hy4 B32 key-append kernel, tt/ol_kernels/ka_*.cpp)."""
import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _hash
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set
from models.demos.blackhole.deepseek_v41_flash.tt.ol_idx import KDIR, _kern


def enabled():
    return os.environ.get("DSV41_KAPPEND", "0") == "1"


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def kappend_ok(kjs, k_cache, k_head, ents, ents_head, U, n):
    return (
        len(kjs) == n
        and len(ents) == n
        and len(ents_head) == n
        and U <= 8
        and all(int(kj.shape[1]) == U for kj in kjs)
        and k_cache.dtype == ttnn.bfloat8_b
        and k_head.dtype == ttnn.bfloat8_b
        and k_cache.layout == ttnn.TILE_LAYOUT
        and k_head.layout == ttnn.TILE_LAYOUT
        and int(k_cache.shape[0]) == U
        and int(k_head.shape[0]) == U
        and int(k_cache.shape[-1]) == 128
        and int(k_head.shape[-1]) == 128
        and all(e.dtype == ttnn.int32 and e.layout == ttnn.ROW_MAJOR_LAYOUT for e in list(ents) + list(ents_head))
    )


def key_append(kjs, k_cache, k_head, ents, ents_head, U, n):
    """The 2n ``paged_update_cache`` of ``append_key_block`` (k_cache with ``ents[j]``, k_head with ``ents_head[j]``, block index j = 0..n-1, update tile = ``kjs[j]`` [1,U,1,128] bf16 L1
    height-sharded, index -1 = skip) as ONE program, two cores per user (k_cache / k_head in parallel; the key row is read from the user's update-tile shard): read-modify-write of the bfp8 tile row (4 tiles) with the stock untilize /
    tilize helpers, in order (bit-identical to the stock calls). The slabs are updated in place."""
    assert kappend_ok(kjs, k_cache, k_head, ents, ents_head, U, n)
    ucores = ttnn.corerange_to_cores(
        ttnn.num_cores_to_corerangeset(U, ttnn.CoreCoord(8, 8), row_wise=True), row_wise=True
    )
    assert all(int(c.y) == 0 for c in ucores[:U])
    cset = _merged_set([(int(c.x), y) for c in ucores[:U] for y in (0, 1)])  # row 0: k_cache, row 1: k_head
    md = k_cache.device()
    TB_IN, TB_C = 2048, 1088
    bf, b8, u32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint32

    def cb(i, dt, page, npg):
        return ttnn.CBDescriptor(
            total_size=page * npg,
            core_ranges=cset,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)],
        )

    ut = ttnn.CBDescriptor(
        total_size=TB_IN * 4,
        core_ranges=cset,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=1, data_format=bf, page_size=TB_IN),
            ttnn.CBFormatDescriptor(buffer_index=2, data_format=bf, page_size=TB_IN),
        ],
    )
    # 0 cache tiles, 1 / 2 untilized block (aliased), 3 out, 4 done, 5 meta, 6 misc
    cbs = [cb(0, b8, TB_C, 4), ut, cb(3, b8, TB_C, 4), cb(4, u32, 16, 2), cb(5, u32, 16, 2), cb(6, u32, 320, 1)]
    tpu_c = int(k_cache.shape[-2]) // 32 * 4
    tpu_h = int(k_head.shape[-2]) // 32 * 4
    idxs = list(ents) + list(ents_head)
    steps = n
    rt = ttnn.RuntimeArgs()
    reader = _kern(
        f"{KDIR}/ka_reader.cpp",
        cset,
        [0, 1, 2, 4, 5, 6, U, n, TB_C, tpu_c, tpu_h] + _acc(k_cache) + _acc(k_head) + _acc(idxs[0]),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [k_cache.buffer_address(), k_head.buffer_address()]
        + [kj.buffer_address() for kj in kjs]
        + sum(
            [[p.x, p.y] for p in (md.worker_core_from_logical_core(ttnn.CoreCoord(int(c.x), 0)) for c in ucores[:U])],
            [],
        )
        + [e.buffer_address() for e in idxs],
    )
    writer = _kern(
        f"{KDIR}/ka_writer.cpp",
        cset,
        [3, 4, 5, steps, TB_C] + _acc(k_cache) + _acc(k_head),
        rt,
        ttnn.WriterConfigDescriptor(),
        [k_cache.buffer_address(), k_head.buffer_address()],
    )
    compute = _kern(
        f"{KDIR}/ka_compute.cpp",
        cset,
        [0, 1, 2, 3, steps],
        rt,
        ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False
        ),
        [],
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(
        0x0A4,
        os.environ.get("DSV41_OL_ZONES", "0"),
        U,
        n,
        tpu_c,
        tpu_h,
        tuple(_acc(k_cache)),
        tuple(_acc(k_head)),
        tuple(_acc(idxs[0])),
    )
    ttnn.generic_op(list(kjs) + idxs + [k_cache, k_head], prog)
