# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""32-token state-space duality scan for TP4 Cascade prompts."""

import os
from pathlib import Path


def readout_mask():
    return int(os.getenv("CASCADE_SCAN_READOUT", "3"))


def scan_buffers(length, compact):
    fp = {10: 4, 11: 4, 16: 2, 17: 2, 18: 3, 25: 2, 29: 4, 30: 4, 31: 1}
    bf = {4: 81, 12: 3, 13: 7, 14: 1, 15: 48, 19: 1, 20: 1, 21: 32, 22: 1, 23: 1, 24: 2, 26: 4, 27: 1, 28: 4, 33: 1}
    if compact:
        # Two input columns per worker, double buffered with their lags.
        bf.update({4: 4, 12: 6})
    if length == 128:
        bf[9] = 1
    return fp, bf


def run(
    mesh,
    projected,
    output,
    aux,
    metadata,
    length,
    *,
    read_noc0=True,
    compact=True,
    timing=None,
    broadcast_prefix=True,
    split_norm=None,
    lookahead=None,
    wide_carry=False,
    gather_pipeline=None,
    fold_norm=None,
    defer_write=None,
    push_bc=None,
    pair_carry=None,
    packed_start=None,
    share_decay=None,
    scan_overlap=0,
    scan_release=None,
    folded=None,
    paired_output=False,
):
    """Process length physical rows with [slot, start, tail, restore, save, rows] metadata.

    In the final block tail in 1..31 masks the remaining rows from the
    recurrent state and convolution history. Other values mean 32 valid
    rows. Supply ordinary token embeddings in padded rows and ignore
    their outputs. Positive restore and save fields are 1-based indices
    in the state allocation. Positive restore supplies the input state
    when start > 0. A positive save duplicates the updated state without
    changing the live destination. A positive rows field specifies a
    local multiple-of-32 snapshot boundary before the last block.
    Otherwise snapshot the final state. Reserve both slots at model load.
    For T128 and default CASCADE_LONG_TAILS=1 at T256/512/1024,
    metadata[6]==1 selects a full live count (1..length)
    in metadata[2]. Only ceil(count/32) blocks update the cache. Omitted
    blocks repeat the final output block and must be ignored.
    """
    import ttnn

    from .mamba import face_bits, face_k
    from .projection_planes import clipped_planes

    wide = aux[2].dtype == ttnn.float32
    # FP32 Dst alone does not select the higher degree Blackhole softplus.
    high_dt = wide and os.getenv("CASCADE_MAMBA_SOFTPLUS", "1") == "1"
    row_dt = wide and os.getenv("CASCADE_SCAN_DT_ROW", "1") == "1"
    clip = wide and os.getenv("CASCADE_SCAN_CLIP", "1") == "1"
    bits = face_bits() if wide else 0
    grids = int(os.getenv("CASCADE_SCAN_FACE", "7")) if wide else 0
    fast = int(os.getenv("CASCADE_SCAN_FAST", "1")) if grids else 0
    paired = int(os.getenv("CASCADE_SCAN_PAIRED_BITS", "5")) if grids else 0
    if fast not in range(8) or (fast & 1 and face_k() != 8) or paired not in range(7):
        raise ValueError("Expected speed mask 0..7 (bit zero requires K8) and paired grid bits in 0..6")
    readout = readout_mask() if wide else 0
    if readout and (readout not in (1, 2, 3, 7) or not row_dt or not grids & 1 or face_k() != 8):
        raise ValueError("Readout needs mask 1..3 or 7, causal dt on W and a K8 W grid")
    output_bits = int(os.getenv("CASCADE_SCAN_OUTPUT_BITS", "0")) if wide else 0
    dense = paired_output and clipped_planes()
    if dense:
        output_bits = 6
    if output_bits and (output_bits not in range(3, 7) or not grids or face_k() != 8):
        raise ValueError("Wide SSD output grid needs a K8 scan and 3..6 fraction bits")
    state_bits = int(os.getenv("CASCADE_SCAN_STATE_BITS", "5")) if wide else 0
    if state_bits and (state_bits not in range(3, 7) or not grids & 2 or face_k() != 8):
        raise ValueError("Temporal K8 state grid needs mask bit 1 and 3..6 fraction bits")
    if grids not in range(8) or (grids and not bits):
        raise ValueError("SSD operand mask accepts 0..7 with nonzero CASCADE_FACE_SPLIT_BITS")
    if wide:
        if projected.dtype != ttnn.float32 or output.shape[-1] != 2048 or output.dtype != ttnn.bfloat16:
            raise ValueError("Wide scan requires FP32 projections and two BF16 output planes")
        compact = True
        speed = int(os.getenv("CASCADE_WIDE_SCAN", "2"))
        if speed not in (0, 1, 2):
            raise ValueError("Wide SSD accepts 0,1,2")
        split_norm = lookahead = gather_pipeline = defer_write = bool(speed)
        fold_norm = wide_carry = False
        push_bc = int(bool(speed))
        share_decay = 2 if speed else 0
        scan_release = 8 if speed == 2 and length >= 128 else 0
        pair_carry = bool(speed)
        scan_overlap = 0
    if split_norm is None:
        split_norm = compact and broadcast_prefix and os.getenv("CASCADE_FAST_SCAN", "1") == "1"
    if gather_pipeline is None:
        gather_pipeline = split_norm and broadcast_prefix
    if fold_norm is None:
        fold_norm = split_norm and gather_pipeline
    if defer_write is None:
        defer_write = split_norm and gather_pipeline
    if push_bc is None:
        push_bc = int(defer_write and gather_pipeline and compact)
    if defer_write and not split_norm:
        raise ValueError("Overlapping SSD writes requires dedicated normalization workers")
    if push_bc not in (0, 1, 2) or (push_bc and not (split_norm and gather_pipeline)):
        raise ValueError("Early B and C pushes require a pipelined split scan and mode 1 or 2")
    if pair_carry is None:
        pair_carry = bool(push_bc) and not wide_carry
    if pair_carry and wide_carry:
        raise ValueError("Choose either full or half Dst carry")
    if lookahead is None:
        lookahead = split_norm and compact and (length == 128 or defer_write)
    if lookahead and not (split_norm and compact):
        raise ValueError("Convolution lookahead requires compact tiles and dedicated normalization workers")
    if gather_pipeline and not broadcast_prefix:
        raise ValueError("Overlapping dt gather requires multicast prefix")
    if length <= 0 or length % 32:
        raise ValueError("The SSD scan requires a positive number of 32-token tiles")
    if len(aux) != 4:
        raise ValueError("Expected decode-compatible Mamba auxiliary tensors")
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 9))])

    def xy(x, y):
        c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        return c.x + c.y * 256

    can_share = lookahead and gather_pipeline and push_bc == 1 and compact
    if share_decay is None:
        # The split scanner leaves 16 helpers available, one per head.
        share_decay = int(os.getenv("CASCADE_SCAN_DECAY", "2")) if can_share else 0
    if share_decay and not (share_decay in (1, 2) and can_share):
        raise ValueError("Shared decay requires compact pipelined scan with unicast B/C and convolution lookahead")
    if scan_release is None:
        # With multiple time blocks, send the next X, B, C and dt
        # during this readout. Alternate the readout and carry inputs
        # so that only the first block requires two grid barriers.
        pipeline_capable = length >= 128 and share_decay == 2 and pair_carry and defer_write and not scan_overlap
        scan_release = int(os.getenv("CASCADE_SCAN_RELEASE", "8")) if pipeline_capable else 0
    counted = length == 128 or (length in (256, 512, 1024) and os.getenv("CASCADE_LONG_TAILS", "1") == "1")
    if scan_overlap and not (scan_overlap in (1, 2, 3) and share_decay == 2 and pair_carry and defer_write):
        raise ValueError("Scan overlap requires shared decay matrix, paired carry and deferred writes")
    if scan_release and not (
        scan_release in range(1, 14) and share_decay == 2 and defer_write and lookahead and push_bc == 1
    ):
        raise ValueError("Early convolution release requires shared scan and producer-side B/C delivery")
    pipeline = scan_release >= 8
    if scan_release >= 4 and scan_overlap:
        raise ValueError("Sending the next B and C requires the first barrier to witness all previous carries")
    fp, bf = scan_buffers(length, compact)
    if scan_release >= 6:
        fp[17] *= 2
    if pipeline:
        bf[20] *= 2
    if scan_release >= 10:
        bf[21] *= 2
    if scan_overlap & 1 or pipeline:
        bf[26] *= 2
    if scan_overlap & 2:
        fp.update({37: 2, 38: 1})
    if counted:
        bf[9] = 1
    if push_bc:
        bf[15] *= 2
    if wide:
        # No rounding of the shared input, X/B/C or recurrent readout.
        # CB40..49 hold five pairs of BF16 high/low FPU operands.
        for cb in (4, 12, 14, 15, 20, 21, 22, 26, 33):
            fp[cb] = bf.pop(cb)
        del bf[28]
        bf[27] = 2
        if readout & 2:
            bf[55] = 1
        if readout & 4:
            bf[56] = 1
        bf.update({i: 4 if i < 44 else 1 for i in range(40, 50)})
    if timing is not None:
        bf[36] = 1
    inputs = [projected]
    if folded is not None:
        ids, tables = folded
        assert wide and len(tables) == 64 and 54 not in bf and 54 not in fp
        bf[54] = 1
        inputs = [ids, *tables]
    cbs = []
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb, count in (bf | fp).items():
        size = 4096 if cb in fp else 2048
        fmt = ttnn.float32 if cb in fp else ttnn.bfloat16
        if cb in fp:
            modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        desc = ttnn.CBFormatDescriptor(buffer_index=cb, data_format=fmt, page_size=size)
        cbs.append(ttnn.CBDescriptor(total_size=count * size, core_ranges=cores, format_descriptors=[desc]))
    flags = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(3 if share_decay == 2 else 2)]
    # Each independent segment has its own metadata and cache state.
    # Output blocks are 32 tiles, a whole number of eight-bank stripes.
    # Projected blocks are 81 tiles, so the reader must offset page IDs.
    first_tile = 0
    if packed_start is not None:
        if packed_start < 0 or packed_start % 128 or length != 128:
            raise ValueError("Expected an aligned 128-token segment")
        if packed_start + length > min(projected.shape[-2], output.shape[-2]):
            raise ValueError("Packed scan outside its allocation")
        first_tile = packed_start // 32
    args = [
        length // 32,
        projected.buffer_address(),
        output.buffer_address() + first_tile * (output.shape[-1] // 256) * 2048,
        first_tile * 81,
        0,
        xy(0, 0),
        xy(9, 9),
        metadata.buffer_address(),
        *([0] * 6),
        timing.buffer_address() if timing is not None else 0,
        *(x.buffer_address() for x in aux),
    ]
    if folded is not None:
        assert len(args) == 19 and (first_tile + length // 32) <= ids.shape[0]
        args.extend(t.buffer_address() for t in inputs)
    runtime = ttnn.RuntimeArgs()
    for i in range(100):
        runtime[i % 10][i // 10] = [i, *args]
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        dst_full_sync_en=wide_carry,
    )
    cfg.unpack_to_dest_mode = modes
    kernels = []
    for name, config in [
        (
            "reader",
            ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0 if read_noc0 else ttnn.NOC.NOC_1
            ),
        ),
        (
            "writer",
            ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1 if read_noc0 else ttnn.NOC.NOC_0
            ),
        ),
        ("compute", cfg),
    ]:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).parent / "kernels" / f"mamba_scan_{name}.cpp"),
                core_ranges=cores,
                defines=[("BATCH_SIZE", "1")]
                + ([("FOLDED_INPUT", "1")] if folded is not None and name == "reader" else [])
                + ([("MAMBA", "1")] if name == "writer" else [])
                + ([("SCAN_ROW_OFFSET", "1")] if name == "reader" and packed_start is not None else [])
                + ([("MAMBA_WIDE", "1")] if wide else [])
                + ([("SCAN_FACE", str(grids))] if grids else [])
                + ([("SCAN_DT_ROW", "1")] if row_dt and name != "reader" else [])
                + ([("SCAN_CLIP", "1")] if clip and grids and name == "compute" else [])
                + ([("INP_FLOAT32", "1")] if high_dt and name == "compute" else [])
                + ([("SCAN_FAST", str(fast))] if fast else [])
                + ([("SCAN_PAIRED_BITS", str(paired))] if paired else [])
                + ([("SCAN_STATE_BITS", str(state_bits))] if state_bits else [])
                + ([("SCAN_READOUT", str(readout))] if readout else [])
                + ([("CLIP_DENSE", "1")] if dense else [])
                + ([("SCAN_OUTPUT_BITS", str(output_bits))] if output_bits else [])
                + ([("FACE_SPLIT_BITS", str(bits)), ("FACE_SPLIT_K", str(face_k()))] if bits else [])
                + ([("COMPACT_SCAN", "1")] if compact else [])
                + ([("SPLIT_SCAN_NORM", "1")] if split_norm else [])
                + ([("LOOKAHEAD_CONV", "1")] if lookahead else [])
                + ([("PAIR_CARRY", "1")] if pair_carry else [])
                + ([("EARLY_DECAY", "1")] if scan_overlap & 1 or scan_release == 9 else [])
                + ([("PIPE_SCAN", "1")] if pipeline else [])
                + ([("PUSH_Y", str((scan_release - 9) * 4))] if scan_release >= 10 else [])
                + ([("EARLY_GATE", "1")] if scan_overlap & 2 else [])
                + ([("EARLY_BC", "1")] if scan_release & 5 or pipeline else [])
                + ([("EARLY_X", "1")] if scan_release in (2, 3) or pipeline else [])
                + ([("ADVANCE_BC", "40" if scan_release in (5, 7) else "32")] if scan_release >= 4 else [])
                + ([("ADVANCE_DT", "1")] if scan_release >= 6 else [])
                + ([("SHARE_SCAN_DECAY", str(share_decay))] if share_decay else [])
                + ([("WIDE_CARRY", "1")] if wide_carry else [])
                + ([("GATHER_PIPELINE", "1")] if gather_pipeline else [])
                + ([("DEFER_SCAN_WRITE", "1")] if defer_write else [])
                + ([("PUSH_SCAN_BC", str(push_bc))] if push_bc else [])
                + ([("SCAN_NORM_GROUP", "1")] if fold_norm else [])
                + ([("PREFIX_BROADCAST", "1")] if broadcast_prefix else [])
                + ([("COUNTED_SCAN", str(length))] if counted else [])
                + ([("STAGE_TIMES", "1")] if timing is not None else []),
                compile_time_args=[xy(i, i) for i in range(10)] if name == "writer" else [],
                runtime_args=runtime,
                config=config,
            )
        )
    desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=flags)
    ttnn.generic_op([*inputs, metadata, *aux] + ([timing] if timing is not None else []) + [output], desc)
    return output
