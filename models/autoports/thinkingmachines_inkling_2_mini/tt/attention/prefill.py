# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-program attention over contiguous rows of the TP4 prefill projections."""

import ttnn

from ..layer import buffer, kernel, workers
from ..rectangles import cover
from .buffers import attention_buffers


def run(
    mesh,
    x,
    coeff,
    raw,
    pages,
    kv,
    profiles,
    out,
    *,
    start,
    valid_rows,
    full,
    wide=False,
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
    """Update this layer's K/V cache and ring, then return the gated BF16 output.

    x is a tiled FP32 [padded_rows, 2240] tensor per rank in projection column order.
    out is tiled BF16 [padded_rows, 768] per rank. Supply a one-row page table.
    start is the absolute position of the first input. The program consumes valid_rows
    contiguous tokens and zeros any padding through the end of the last 32-row tile.

    With dynamic=True, use wide=True, fixed=True and grouped=False. Supply start=0
    and valid_rows=padded_rows for capture. Reserve 16 extra entries after the
    aligned page table. Before replay set pages[0,-2:] to [start, valid_rows],
    where padded_rows-32 < valid_rows <= padded_rows.
    Optionally pass a distinct tiled BF16 low_wo tensor matching out in fixed
    mode. The second tensor receives the BF16 remainder of the WO input.

    With paired=True, pass a KV tensor with eight [128,128] BF16 matrices
    per physical page (four high and four low). With byte_kv=True and
    float_attn=True use six matrices per page instead. The last two
    contain one correction byte for each high element. Each user of this cache
    must agree on the paired mode. The raw ring and page table are unchanged.
    Supplying a float32 raw ring selects lossless convolution history. Keep
    the same [12 * physical_pages, 128] row-major shape.
    Optional byte_workspace is a distinct BF16 TILE [1024,128,128] buffer
    shared between serialized visits. Dynamic global, complete
    512-row waves with the tiled crossing path expand up to 256 logical
    pages into it at a time. Packed cold prompts always fit a single
    such window. With "once", expand the complete sliding range once
    and use the same approach on global calls ending by 32768. Other
    calls keep the existing byte reader.
    """
    float_ring = raw.dtype == ttnn.float32
    if float_ring and (raw.layout != ttnn.ROW_MAJOR_LAYOUT or raw.shape[-1] != 128):
        raise ValueError("Expected a row-major FP32 ring with 128 channels")
    rows = ((valid_rows + 31) // 32) * 32
    if start < 0 or valid_rows <= 0 or start + valid_rows > 1048576:
        raise ValueError((start, valid_rows))
    if x.shape[-1] != 2240 or out.shape[-1] != 768 or min(x.shape[-2], out.shape[-2]) < rows:
        raise ValueError((x.shape, out.shape, rows))
    if pages.shape[-1] % 8 or pages.shape[-1] * 128 < start + valid_rows:
        raise ValueError(pages.shape)
    if float_options and not (
        float_attn
        and wide
        and dense
        and not direct
        and ("cast" not in float_options or "exp8" in float_options)
        and ("cache" in float_options or not set(float_options).intersection({"ahead", "rel"}))
        and ("tile" not in float_options or {"store", "exp8", "cache"}.issubset(float_options))
        and ("bias" not in float_options or "tile" in float_options)
        and ("cross" not in float_options or {"tile", "bias"}.issubset(float_options))
        and ("native" not in float_options or "cast" in float_options)
        and (not {"staged", "defer"}.intersection(float_options) or {"cross", "cast"}.issubset(float_options))
        and (not {"scaled", "coeff"}.intersection(float_options) or {"row", "cross"}.issubset(float_options))
        and ("keep" not in float_options or "defer" in float_options)
        and ("clocks" not in float_options or (profile and "defer" in float_options))
        and ("ahead_pv" not in float_options or {"cross", "cast", "double"}.issubset(float_options))
        and (
            not {"word4", "word8", "lane4"}.intersection(float_options)
            or (
                "ahead_pv" in float_options
                and "staged" not in float_options
                and len({"word4", "word8"}.intersection(float_options)) <= 1
                and len({"merge32", "merge64", "lane4"}.intersection(float_options)) <= 1
            )
        )
        and (
            "stride" not in float_options
            or (
                {"ahead_pv", "cache", "rel"}.issubset(float_options)
                and not {"lane4", "merge32", "merge64"}.intersection(float_options)
            )
        )
        and (
            "three" not in float_options
            or ({"row", "defer", "ahead_pv"}.issubset(float_options) and "staged" not in float_options)
        )
        and (
            "edge" not in float_options
            or ({"three", "cross", "bias", "cache", "rel"}.issubset(float_options) and "stride" not in float_options)
        )
        and ("edge4" not in float_options or "edge" in float_options)
        and (
            "share" not in float_options
            or (
                dynamic and paired and "cross" in float_options and not grouped and not shared_pages and not split_pages
            )
        )
        and ("mass" not in float_options or {"defer", "fold", "cross", "store"}.issubset(float_options))
        and (
            "vector_update" not in float_options
            or ({"defer", "cross", "store"}.issubset(float_options) and "keep" not in float_options)
        )
        and ("early_gate" not in float_options or "cross" in float_options)
        and ("row" not in float_options or {"tile", "cast"}.issubset(float_options))
        and not {"merge32", "merge64"}.issubset(float_options)
        and set(float_options).issubset(
            {
                "cache",
                "aligned",
                "exp8",
                "store",
                "cast",
                "rel",
                "mop",
                "ahead",
                "double",
                "tile",
                "bias",
                "fold",
                "cross",
                "merge32",
                "merge64",
                "row",
                "native",
                "staged",
                "defer",
                "scaled",
                "coeff",
                "keep",
                "clocks",
                "ahead_pv",
                "word4",
                "word8",
                "lane4",
                "stride",
                "three",
                "edge",
                "mass",
                "vector_update",
                "once",
                "share",
                "cache_rows",
                "cache_triples",
                "early_query",
                "early_gate",
                "edge4",
            }
        )
    ):
        raise ValueError(
            "Wide control variants require the paired precision path, dense pages and ordinary matrix products"
        )
    if direct and (capture is None or not set(direct).issubset({"QK", "PV"})):
        raise ValueError("Direct products require QK or PV with a captured context")
    if capture is not None and not (
        wide
        and float_attn
        and capture.dtype == ttnn.float32
        and valid_rows % 32 == 0
        and capture.layout == ttnn.TILE_LAYOUT
        and tuple(capture.shape)[-2:] == tuple(out.shape)[-2:]
    ):
        raise ValueError("Capture requires an aligned wide control and a matching FP32 output")
    if half_wo and not (wide and float_attn and low_wo is not None):
        raise ValueError("Scaled gated output requires paired wide attention")
    if byte_workspace is not None and not byte_kv:
        raise ValueError("Temporary expansion applies only to byte corrections")
    if byte_workspace is not None:
        enabled = (
            wide
            and dynamic
            and (full or "once" in float_options)
            and (not packed or rows <= 2048)
            and capture is None
            and "cross" in float_options
        )
        if not enabled or rows % 512 or rows > 16384:
            byte_workspace = None
        elif (
            tuple(byte_workspace.shape) != (1024, 128, 128)
            or byte_workspace.layout != ttnn.TILE_LAYOUT
            or byte_workspace.dtype != ttnn.bfloat16
            or any(
                byte_workspace.buffer_address() == t.buffer_address()
                for t in (x, coeff, raw, pages, kv, profiles, out, low_wo)
                if t is not None
            )
        ):
            raise ValueError("Expected separate BF16 TILE [1024,128,128] temporary storage")
    if byte_options and not (byte_kv and wide and set(byte_options).issubset({"pipe", "wide"})):
        raise ValueError("Select compact wide attention for byte options")
    if (ninth_bit or offset_kv) and not (byte_kv or byte_reference):
        raise ValueError("The selected correction format requires a byte cache or its expanded reference")
    if byte_kv or byte_reference:
        if not float_attn or (byte_kv and byte_reference) or direct:
            raise ValueError("Compact cache and its expanded reference require paired precision GEMMs")
        if tuple(kv.shape)[-2:] != (128, 128) or kv.shape[-3] % (6 if byte_kv else 8):
            raise ValueError("Unexpected page geometry for byte corrections")
    if float_attn:
        if sfpu_exp or not all(
            (fixed, paired, fp16_kv, precise_history, float_ring, low_rel, low_gate, low_wo is not None, poly_exp)
        ):
            raise ValueError(
                "Precision control requires paired scaled half inputs, FP32 history, all low terms and RVV exp"
            )
    if paired and (not fixed or not fp16_kv or sfpu_cast or sfpu_shift or sfpu_masked):
        raise ValueError("Paired QK/PV requires fixed FP16-KV mode without SFPU shifting, casting or masked pages")
    if fused_exp and not resident:
        raise ValueError("Fused exponential requires resident global attention")
    if native_pack and not sfpu_cast:
        raise ValueError("Native rounding requires probability casting")
    if stable_pv and not sfpu_accum:
        raise ValueError("Stable PV requires SFPU stripe accumulation")
    if twin_pv and not sfpu_accum:
        raise ValueError("Dual PV updates require SFPU stripe accumulation")
    if wide_block_k and not resident:
        raise ValueError("The four-step QK and PV blocks require resident scores")
    if wide_four and not sfpu_accum:
        raise ValueError("The four-column fold requires SFPU stripe accumulation")
    if row_softmax and not fused_exp:
        raise ValueError("The row softmax requires fused exponential")
    if resident and not (sfpu_accum and sfpu_cast and sfpu_shift):
        raise ValueError("Resident scores require SFPU accumulation, shifting and casting")
    if shared_pages and not (wide and fixed and dynamic and not paired and not grouped):
        raise ValueError("Shared pages require the dynamic, unpaired fixed wide schedule")
    if fresh and not (row_softmax and resident):
        raise ValueError("Fresh stripes require resident row softmax")
    if bias_tiles and not fresh:
        raise ValueError("Retiled bias requires fresh stripes")
    if split_pages and not shared_pages:
        raise ValueError("Split K and V transfers require shared pages")
    if sfpu_accum and not sfpu_shift:
        raise ValueError("SFPU accumulation requires SFPU score shifting")
    if sfpu_masked and not sfpu_exp:
        raise ValueError("Masked SFPU pages require SFPU exponentiation")
    if (sfpu_cast or sfpu_shift) and not sfpu_exp:
        raise ValueError("SFPU probability casting and score shifting require SFPU exponentiation")
    if sfpu_exp and not dense:
        raise ValueError("SFPU exponent requires dense pages")
    if dense and not (wide and fixed and fp16_kv and poly_exp):
        raise ValueError("Dense pages require FP16-A, polynomial exponential and fixed wide mode")
    if fp16_kv and not fixed:
        raise ValueError("Scaled FP16-A cache requires the fixed attention schedule")
    if low_gate and not fixed:
        raise ValueError("Gate correction requires the fixed attention schedule")
    if low_wo is not None:
        if (
            not fixed
            or tuple(low_wo.shape) != tuple(out.shape)
            or low_wo.dtype != ttnn.bfloat16
            or low_wo.layout != ttnn.TILE_LAYOUT
            or low_wo.buffer_address() == out.buffer_address()
        ):
            raise ValueError("The WO residual needs fixed mode and a separate matching BF16 tiled output")
    if dynamic:
        if not wide or not fixed or grouped or pages.shape[-2] != 1 or pages.dtype != ttnn.int32:
            raise ValueError("Dynamic attention requires ungrouped fixed wide mode and one int32 control row")
        if (pages.shape[-1] - 16) * 128 < start + valid_rows:
            raise ValueError(pages.shape)
        start, valid_rows = 0, rows
    if wide:
        from .wide import launch

        return launch(
            mesh,
            x,
            coeff,
            raw,
            pages,
            kv,
            profiles,
            out,
            start,
            valid_rows,
            full,
            audit,
            grouped,
            profile,
            fixed,
            dynamic,
            poly_exp,
            low_wo,
            low_gate,
            fp16_kv,
            precise_history,
            dense,
            sfpu_exp,
            sfpu_cast,
            sfpu_shift,
            low_rel,
            paired,
            sfpu_accum,
            sfpu_masked,
            resident,
            shared_pages,
            fused_exp,
            native_pack,
            stable_pv,
            row_softmax,
            twin_pv,
            wide_four,
            wide_block_k,
            packed=packed,
            split_pages=split_pages,
            fresh=fresh,
            bias_tiles=bias_tiles,
            float_attn=float_attn,
            capture=capture,
            direct=direct,
            float_options=float_options,
            precise_tau=precise_tau,
            half_wo=half_wo,
            byte_kv=byte_kv,
            byte_reference=byte_reference,
            ninth_bit=ninth_bit,
            offset_kv=offset_kv,
            byte_options=byte_options,
            byte_workspace=byte_workspace,
        )
    coords, cores = workers(72)
    xy = [p.x | (p.y << 8) for p in (mesh.worker_core_from_logical_core(c) for c in coords)]
    cfg = ttnn.ComputeConfigDescriptor(
        fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    cfg.enable_trisc2_rvv = True

    output_tensors = [out] if low_wo is None else [out, low_wo]

    def stage(name, config, tensors):
        args = [t.buffer_address() for t in tensors]
        if tensors:
            args.extend(xy)
            if name == "writer":
                routes = cover([(n & 255, n >> 8) for n in xy])
                args.append(len(routes))
                args.extend(int.from_bytes(bytes(r), "little") for r in routes)
        runtime = [(c, [i, start, valid_rows, int(full), *args]) for i, c in enumerate(coords)]
        return kernel(
            f"../attention/prefill_{name}.cpp",
            cores,
            tensors,
            config,
            runtime,
            defines=([("INKLING_FIXED_SPLITS", "1")] if fixed else [])
            + ([("INKLING_POLY_EXP", "1")] if poly_exp else [])
            + ([("INKLING_LOW_WO", "1")] if low_wo is not None else [])
            + ([("INKLING_LOW_GATE", "1")] if low_gate else [])
            + ([("INK_LOW_REL", "1")] if low_rel else [])
            + ([("INK_FLOAT_ATTN", "1")] if float_attn else [])
            + ([("INK_BYTE_KV", "1")] if byte_kv else [])
            + ([("INK_BYTE_REFERENCE", "1")] if byte_reference else [])
            + ([("INK_NINTH_BIT", "1")] if ninth_bit else [])
            + ([("INK_OFFSET_KV", "1")] if offset_kv else [])
            + ([("INK_PRECISE_TAU", "1")] if precise_tau else [])
            + ([("INK_PAIRED_ATTN", "1")] if paired else [])
            + ([("INKLING_FP16_KV", "1")] if fp16_kv else [])
            + ([("INK_PRECISE_HISTORY", "1")] if precise_history else [])
            + ([("INK_FLOAT_RING", "1")] if float_ring else []),
        )

    desc = ttnn.ProgramDescriptor(
        kernels=[
            stage("reader", ttnn.ReaderConfigDescriptor(), [x, coeff, raw, pages, kv, profiles]),
            stage("writer", ttnn.WriterConfigDescriptor(), [raw, kv, *output_tensors]),
            stage("compute", cfg, []),
        ],
        cbs=[
            buffer(cores, 16, ttnn.float32, 1),
            *attention_buffers(cores, fixed=fixed, paired=paired, float_ring=float_ring),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in (0, 1)],
    )
    ttnn.generic_op([x, coeff, raw, pages, kv, profiles, *output_tensors], desc)
    return out
