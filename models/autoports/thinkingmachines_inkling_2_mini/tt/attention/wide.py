# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Parallel 32-query by 128-key attention and cache initialization."""

import ttnn

from ..layer import buffer, kernel
from ..rectangles import cover


def launch(
    mesh,
    x,
    coeff,
    raw,
    pages,
    kv,
    profiles,
    out,
    start,
    valid,
    full,
    audit=False,
    grouped=False,
    profile=False,
    fixed=False,
    dynamic=False,
    poly_exp=False,
    low_wo=None,
    low_gate=False,
    fp16_kv=False,
    precise_history=False,
    dense=False,
    sfpu_exp=False,
    sfpu_cast=False,
    sfpu_shift=False,
    low_rel=False,
    paired=False,
    sfpu_accum=False,
    sfpu_masked=False,
    resident=False,
    shared_pages=False,
    fused_exp=False,
    native_pack=False,
    stable_pv=False,
    row_softmax=False,
    twin_pv=False,
    wide_four=False,
    wide_block_k=False,
    packed=False,
    split_pages=False,
    fresh=False,
    bias_tiles=False,
    float_attn=False,
    capture=None,
    direct=(),
    float_options=(),
    precise_tau=False,
    half_wo=False,
    byte_kv=False,
    byte_reference=False,
    ninth_bit=False,
    offset_kv=False,
    byte_options=(),
    byte_workspace=None,
):
    if packed and not (dynamic and fixed and start == 0 and valid <= 2048):
        raise ValueError("Packed prompts require dynamic fixed-order attention")
    share_tiled = "share" in float_options
    grouped = grouped or shared_pages or share_tiled
    coords = [ttnn.CoreCoord(i % 11, i // 11) for i in range(96)]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(coords[0], coords[87]), ttnn.CoreRange(coords[88], coords[95])])
    xy = [(p.x, p.y) for p in (mesh.worker_core_from_logical_core(c) for c in coords)]
    routes = cover(xy)
    multicast = [xy[0][0] | (xy[0][1] << 8), len(routes), *(int.from_bytes(bytes(r), "little") for r in routes)]
    cfg = ttnn.ComputeConfigDescriptor(
        fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    cfg.enable_trisc2_rvv = True
    if sfpu_cast or sfpu_shift or "cast" in float_options or "tile" in float_options:
        cfg.dst_full_sync_en = True
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in () if fixed else range(16, 21):
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
        ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
    )
    cfg.unpack_to_dest_mode = vector(modes) if vector else modes

    if (audit or profile) and out.shape[-2] < 2 * ((valid + 31) // 32) * 32:
        raise ValueError("Audit requires double the output rows")

    float_ring = raw.dtype == ttnn.float32
    output_tensors = [out] if low_wo is None else [out, low_wo]

    if capture is not None:
        output_tensors.append(capture)

    scratch = [] if byte_workspace is None else [byte_workspace]

    def stage(name, config, tensors):
        args = [t.buffer_address() for t in tensors]
        if dynamic and name == "reader":
            # Keep the dynamic width at slot 10 and put the optional
            # workspace after it, at slot 11.
            args.insert(6, pages.shape[-1])
        if name == "writer":
            args.extend(multicast)
        runtime = []
        for i, c in enumerate(coords):
            peers = []
            if name == "reader" and grouped:
                first = i // 3 * 3
                peers = [x | (y << 8) for x, y in xy[first : first + 3]]
            runtime.append((c, [i, start, valid, int(full), *args, *peers]))
        flags = [("INKLING_ROW_STATS", "1")] if audit else []
        if fixed:
            flags.append(("INKLING_FIXED_SPLITS", "1"))
        if low_wo is not None:
            flags.append(("INKLING_LOW_WO", "1"))
        if fused_exp:
            flags.append(("INK_FUSED_EXP", "1"))
        if native_pack:
            flags.append(("INK_NATIVE_PACK", "1"))
        if stable_pv:
            flags.append(("INK_STABLE_PV", "1"))
        if row_softmax:
            flags.append(("INK_ROW_SOFTMAX", "1"))
        if twin_pv:
            flags.append(("INK_TWIN_PV", "1"))
        if wide_four:
            flags.append(("INK_WIDE_FOUR", "1"))
        if wide_block_k:
            flags.append(("INK_WIDE_BLOCK_K", "1"))
        if fresh:
            flags.append(("INK_FRESH_ATTN", "1"))
        if bias_tiles:
            flags.append(("INK_BIAS_TILES", "1"))
        if resident:
            flags.append(("INK_RESIDENT_ATTN", "1"))
        if share_tiled:
            flags.append(("INK_SHARE_TILED", "1"))
        if shared_pages or share_tiled:
            flags.append(("INK_SHARED_PAGES", "1"))
        if split_pages:
            flags.append(("INK_SPLIT_PAGES", "1"))
        if sfpu_cast:
            flags.append(("INKLING_SFPU_CAST", "1"))
        if sfpu_masked:
            flags.append(("INKLING_SFPU_MASKED", "1"))
        if sfpu_accum:
            flags.append(("INKLING_SFPU_ACCUM", "1"))
        if sfpu_shift:
            flags.append(("INKLING_SFPU_SHIFT", "1"))
        if low_rel:
            flags.append(("INK_LOW_REL", "1"))
        if capture is not None:
            flags.append(("INK_CAPTURE_CONTEXT", "1"))
            for op in direct:
                flags.append(("INK_RVV_" + op, "1"))
        if precise_tau:
            flags.append(("INK_PRECISE_TAU", "1"))
        if "merge32" in float_options:
            flags.append(("INK_MERGE32", "1"))
        if "merge64" in float_options:
            flags.append(("INK_MERGE64", "1"))
        if "native" in float_options:
            flags.append(("INK_NATIVE_PAIR", "1"))
        if "staged" in float_options:
            flags.append(("INK_SPLIT_PV", "1"))
        if "defer" in float_options:
            flags.append(("INK_DEFER_STATS", "1"))
        if "scaled" in float_options:
            flags.append(("INK_ROW_SCALE", "1"))
        if "coeff" in float_options:
            flags.append(("INK_CONST_EXP8", "1"))
        if "keep" in float_options:
            flags.append(("INK_KEEP_STRIPE", "1"))
        if "clocks" in float_options:
            flags.append(("INK_PAGE_CLOCKS", "1"))
        if "ahead_pv" in float_options:
            flags.append(("INK_PREFETCH_PLANES", "1"))
        for word in ("word4", "word8", "lane4"):
            if word in float_options:
                flags.append(("INK_" + word.upper(), "1"))
        if "cache_triples" in float_options:
            flags.append(("INK_CACHE_TRIPLES", "1"))
        if "cache_rows" in float_options:
            flags.append(("INK_WIDE_CACHE_ROWS", "1"))
        if "early_query" in float_options:
            flags.append(("INK_EARLY_QUERY", "1"))
        if "vector_update" in float_options:
            flags.append(("INK_VECTOR_UPDATE", "1"))
        if "mass" in float_options:
            flags.append(("INK_QUERY_MASS", "1"))
        if "early_gate" in float_options:
            flags.append(("INK_EARLY_GATE", "1"))
        if "edge4" in float_options:
            flags.append(("INK_EDGE4_PV", "1"))
        if "edge" in float_options:
            flags.append(("INK_EDGE_PV", "1"))
        if "three" in float_options:
            flags.append(("INK_THREE_PV", "1"))
        if "stride" in float_options:
            flags.append(("INK_STRIDE_PV", "1"))
        if "row" in float_options:
            flags.extend((("INK_CONTROL_ROW", "1"), ("INK_ROW_SOFTMAX", "1")))
        if "tile" in float_options:
            flags.extend((("INK_TILE_FLOAT", "1"), ("INK_TWIN_PV", "1")))
        if "bias" in float_options:
            flags.append(("INK_BIAS_TILES", "1"))
        if "cross" in float_options:
            flags.append(("INK_CROSS_PAGES", "1"))
        if "fold" in float_options:
            flags.append(("INK_WIDE_FOUR", "1"))
        if "cache" in float_options:
            flags.append(("INK_CACHE_PLANES", "1"))
        if "rel" in float_options:
            flags.append(("INK_CACHE_REL", "1"))
        if "mop" in float_options:
            flags.append(("INK_TYPED_PLANES", "1"))
        if "ahead" in float_options:
            flags.append(("INK_AHEAD_KV", "1"))
        if "aligned" in float_options:
            flags.extend((("INK_HALF_RNE", "1"), ("INK_ALIGNED_HALF_RNE", "1")))
        if "exp8" in float_options:
            flags.append(("INK_FLOAT_EXP8", "1"))
        if "cast" in float_options:
            flags.append(("INK_FLOAT_CASTS", "1"))
        if "store" in float_options:
            flags.append(("INK_STORE_PLANES", "1"))
        if half_wo:
            flags.append(("INK_HALF_WO", "1"))
        if scratch:
            flags.append(("INK_KV_WINDOW", "1"))
            if "once" in float_options:
                flags.append(("INK_SINGLE_WINDOW", "1"))
        if byte_kv:
            flags.append(("INK_BYTE_KV", "1"))
        if "wide" in byte_options:
            flags.append(("INK_WIDE_BYTES", "1"))
        if "pipe" in byte_options:
            flags.append(("INK_PIPE_BYTES", "1"))
        if offset_kv:
            flags.append(("INK_OFFSET_KV", "1"))
        if ninth_bit:
            flags.append(("INK_NINTH_BIT", "1"))
        if byte_reference:
            flags.append(("INK_BYTE_REFERENCE", "1"))
        if float_attn:
            flags.append(("INK_FLOAT_ATTN", "1"))
        if paired:
            flags.append(("INK_PAIRED_ATTN", "1"))
        if sfpu_exp:
            flags.append(("INKLING_SFPU_EXP", "1"))
        if dense:
            flags.append(("INKLING_DENSE_PAGES", "1"))
        if fp16_kv:
            flags.append(("INKLING_FP16_KV", "1"))
        if precise_history:
            flags.append(("INK_PRECISE_HISTORY", "1"))
        if float_ring:
            flags.append(("INK_FLOAT_RING", "1"))
        if low_gate:
            flags.append(("INKLING_LOW_GATE", "1"))
        if poly_exp:
            flags.append(("INKLING_POLY_EXP", "1"))
        if packed:
            flags.append(("INK_PACK_PROMPTS", "1"))
        if dynamic:
            flags.append(("INKLING_DYNAMIC", "1"))
        if profile:
            flags.append(("INKLING_PROFILE", "1"))
        if grouped and name == "reader":
            flags.append(("INKLING_GROUPED", "1"))
        return kernel(
            f"../attention/wide_{name}.cpp",
            cores,
            tensors,
            config,
            runtime,
            defines=flags,
        )

    f32 = ttnn.float32
    b16 = ttnn.bfloat16
    buffers = [
        (ttnn.uint32, 10 if float_ring else 9),
        (f32, 18 if float_ring else 12),
        (b16, 10 + 4 * paired + 4 * float_ring),
        (f32, 11),
        (b16, 4),
        (b16, 1),
        (b16, 32),
        (f32, 32),
        (b16, 40),
        (f32, 1),
        (b16, 32),
        (b16, 32),
        (b16, 1),
        (f32, 4),
        (f32, 1),
        (f32, 1),
        (f32, 1),
        (f32, 1),
        (f32, 4),
        (f32, 4),
        (f32, 1),
        (b16, 4),
    ]
    if fixed:
        if audit:
            raise ValueError("Row diagnostics use running softmax statistics from the streaming path")
        buffers[8] = (b16, 4)
        if paired:
            buffers[4] = (b16, 8)
            buffers[8] = (b16, 8)
        if sfpu_cast:
            buffers[19] = (f32, 1)
        if "cast" in float_options or "tile" in float_options:
            buffers[19] = (f32, 5)
        if low_wo is not None:
            buffers[21] = (b16, 8)
    if "ahead" in float_options:
        # K slots become available at QK. With two V slots the reader can
        # load both terms of the next KV page before PV releases this one.
        buffers[11] = (b16, 64)
    if audit or profile:
        buffers.append((b16, 2))
    if profile:
        buffers.append((b16, 1))
    cbs = [
        buffer(cores, i, dtype, n)
        for i, (dtype, n) in enumerate(buffers)
        if not fixed
        or i not in (14, 15, 16, 17, 19, 20)
        or ((sfpu_exp or "exp8" in float_options) and i == 19)
        or ((sfpu_shift or "tile" in float_options) and i == 14)
    ]
    if fixed:
        cbs.append(buffer(cores, 24, f32, 131))
    if dynamic:
        cbs.append(buffer(cores, 25, ttnn.uint32, 1))
    if "edge" in float_options:
        # Cross-page attention copies the entire learned bias into
        # ordered storage before the first softmax. Query and relative
        # planes use CB58. CB27 retires in full before the next task.
        assert buffers[7] == (f32, 32)
        cbs[7] = ttnn.CBDescriptor(
            total_size=32 * 4096,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=7, data_format=f32, page_size=4096),
                ttnn.CBFormatDescriptor(buffer_index=27, data_format=b16, page_size=2048),
            ],
        )
    if "ahead" in float_options:
        # Cache construction finishes before attention reads the first
        # query. Reuse the 72 KiB projection input for query planes.
        assert buffers[1] == (f32, 18)
        cbs[1] = ttnn.CBDescriptor(
            total_size=18 * 4096,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=1, data_format=f32, page_size=4096),
                ttnn.CBFormatDescriptor(buffer_index=58, data_format=b16, page_size=2048),
            ],
        )
    elif "cache" in float_options:
        cbs.append(buffer(cores, 58, b16, 32))
    if float_attn:
        cbs.append(buffer(cores, 59, b16, 16 if "double" in float_options else 8))
    if capture is not None:
        cbs.append(buffer(cores, 26, f32, 4))
    desc = ttnn.ProgramDescriptor(
        kernels=[
            stage("reader", ttnn.ReaderConfigDescriptor(), [x, coeff, raw, pages, kv, profiles, *scratch]),
            stage("writer", ttnn.WriterConfigDescriptor(), [raw, kv, *output_tensors, *scratch]),
            stage("compute", cfg, []),
        ],
        cbs=cbs,
        semaphores=[
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0)
            for i in range(4 if split_pages or (share_tiled and scratch) else 3 if grouped or scratch else 2)
        ],
    )
    ttnn.generic_op([x, coeff, raw, pages, kv, profiles, *output_tensors, *scratch], desc)
    return out
