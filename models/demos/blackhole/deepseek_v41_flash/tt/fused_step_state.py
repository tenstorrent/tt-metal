# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_FUSE_STEP_STATE=1 (default OFF): ``DSV41PagedStepState.build`` (tt/paged_attention.py) as ONE data-movement program per layer kind.

Stock: ~9 (window kind) / ~47 (ratio 1 / 2 kinds with the indexer) tiny programs per kind and round: typecasts / reshapes / to_layouts of the
positions, two or four ``ttnn.embedding`` of the compact [P, 64] rope tables (tt/rope_compact.py), one concat + reshape + to_layout per
full-width rope tensor (or cmp_fuse.rope_full with DSV41_ROPE_FULL_FUSE), ``ttnn.neg``, the entry / valid-count arithmetic.
Fused (tt/decfuse_kernels/ss_build.cpp, the ttsim bench kernel of case step_state): one dataflow kernel per core, no compute kernel.
Every core reads the positions, derives idx / gi / ent / nu / vmax / valid with integer maths on its RISC-V (exact: ratio 0 / 1 / 2,
positions < 2^24), gathers the 128 B cos / sin rows of the positions from the compact tables and writes its share of the output pages
(constant tiles from L1 templates, rope tile columns from the gathered rows). Bit-identical to the stock build, including stock
``ttnn.neg``'s +0.0 for the zero columns of nSh.

Covers the compact replicated tables only (DSV41_ROPE_COMPACT=1, DSV41_ROPE_SHARD=0: the rel8 production setting); anything else, T > 32,
or a position tensor in another layout falls back to the stock build (logged once per reason).
Trace-safe: positions come from the device tensor; runtime args carry buffer addresses and page ranges only.
DSV41_FUSE_STEP_STATE=2 keeps the outputs per step-state object and rewrites only the position-dependent pages after the first build
(same values; for consumers that only read the step-state tensors, which is every consumer in this tree).
"""

import os

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decfuse_kernels")
HEAD_DIM, INDEX_DIM, ROPE_DIM = 512, 128, 64
BF16_ONE, BF16_ZERO = 0x3F80, 0x0000
CB_SCRATCH = 0
# scratch CB of ss_build.cpp: pos + rope rows (2 sets x 2 tables x 32 x 128 B) + tile templates / build buffers
SCRATCH_BYTES = 40 * 1024
K_ROPE_USER, K_ROPE_ROWS, K_ENT, K_VALID, K_NVALID = 0, 1, 2, 3, 4
_TAG = 0xD55
_LOGGED = set()


def enabled():
    return os.environ.get("DSV41_FUSE_STEP_STATE", "0") in ("1", "2")


def persistent():
    """DSV41_FUSE_STEP_STATE=2: the outputs are persistent per step-state object; the first build writes every page, later builds only
    the pages that depend on the positions (two rope tile columns per rope output, ent, valid, nvalid): ~5x fewer page writes."""
    return os.environ.get("DSV41_FUSE_STEP_STATE", "0") == "2"


def n_cores_default():
    return int(os.environ.get("DSV41_FUSE_STEP_STATE_CORES", "64"))


def _log_once(key, msg):
    if key not in _LOGGED:
        _LOGGED.add(key)
        print(f"DSV41_FUSE_STEP_STATE: {msg}", flush=True)


def outputs(T, ratio, with_indexer, per_user_valid):
    """[(st key, kind, width tiles, constant bf16 bits, table 0 = C / 1 = S, negate, position set 0 = idx / 1 = gi)] in the order the
    kernel walks them; the keys are the ones ``DSV41PagedStepState.build`` returns."""
    o = [
        ("Ch", K_ROPE_USER, HEAD_DIM // 32, BF16_ONE, 0, 0, 0),
        ("Sh", K_ROPE_USER, HEAD_DIM // 32, BF16_ZERO, 1, 0, 0),
        ("nSh", K_ROPE_USER, HEAD_DIM // 32, BF16_ZERO, 1, 1, 0),  # stock ttnn.neg writes +0.0 for a zero
    ]
    if ratio:
        o += [
            ("Cg", K_ROPE_ROWS, HEAD_DIM // 32, BF16_ONE, 0, 0, 1),
            ("Sg", K_ROPE_ROWS, HEAD_DIM // 32, BF16_ZERO, 1, 0, 1),
        ]
        if with_indexer:
            o += [
                ("C", K_ROPE_USER, INDEX_DIM // 32, BF16_ONE, 0, 0, 0),
                ("S", K_ROPE_USER, INDEX_DIM // 32, BF16_ZERO, 1, 0, 0),
                ("iCg", K_ROPE_ROWS, INDEX_DIM // 32, BF16_ONE, 0, 0, 1),
                ("iSg", K_ROPE_ROWS, INDEX_DIM // 32, BF16_ZERO, 1, 0, 1),
                ("ent", K_ENT, 0, 0, 0, 0, 0),
                ("valid", K_VALID, 0, 0, 0, 0, 0),
            ]
            if per_user_valid:
                o.append(("nvalid", K_NVALID, 0, 0, 0, 0, 0))
    return o


def out_spec(T, name):
    """(shape, dtype, layout) of each output: the stock build's."""
    bf, tile, rm = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    return {
        "Ch": ([1, T, 1, HEAD_DIM], bf, tile),
        "Sh": ([1, T, 1, HEAD_DIM], bf, tile),
        "nSh": ([1, T, 1, HEAD_DIM], bf, tile),
        "Cg": ([1, 1, T, HEAD_DIM], bf, tile),
        "Sg": ([1, 1, T, HEAD_DIM], bf, tile),
        "C": ([T, 1, 1, INDEX_DIM], bf, tile),
        "S": ([T, 1, 1, INDEX_DIM], bf, tile),
        "iCg": ([1, 1, T, INDEX_DIM], bf, tile),
        "iSg": ([1, 1, T, INDEX_DIM], bf, tile),
        "ent": ([T], ttnn.int32, rm),
        "valid": ([1, 1, 1, 1], ttnn.uint32, rm),
        "nvalid": ([T, 1, 1, 1], ttnn.float32, tile),
    }[name]


def pages(kind, T, wt, rope_only=False):
    """pages the kernel walks for one output (rope_only: the last two tile columns of the rope outputs)."""
    if rope_only and kind in (K_ROPE_USER, K_ROPE_ROWS):
        return 2 * T if kind == K_ROPE_USER else 2
    return {K_ROPE_USER: T * wt, K_ROPE_ROWS: wt, K_ENT: 1, K_VALID: 1, K_NVALID: T}[kind]


def split(total, n_cores):
    """[(first page, pages)] per core; every core gets work."""
    n = max(1, min(n_cores, total))
    base, extra = divmod(total, n)
    per, first = [], 0
    for i in range(n):
        c = base + (1 if i < extra else 0)
        per.append((first, c))
        first += c
    assert first == total
    return per


def _dram_interleaved(t):
    mc = t.memory_config()
    return mc.buffer_type == ttnn.BufferType.DRAM and not mc.is_sharded()


def _reason(ss, pos):
    """None when the fused build covers this step state and position tensor, else why not."""
    rope = getattr(ss, "rope", None)
    if rope is None:
        return "full-width rope tables (DSV41_ROPE_COMPACT=0)"
    if getattr(rope, "sharded", False):
        return "position-sharded rope tables (DSV41_ROPE_SHARD)"
    T = int(ss.T)
    if not 1 <= T <= 32:
        return f"T={T} (one tile row of users only)"
    if ss.ratio not in (0, 1, 2):
        return f"ratio {ss.ratio}"
    if [int(s) for s in pos.shape] != [T] or pos.dtype != ttnn.int32 or pos.layout != ttnn.ROW_MAJOR_LAYOUT:
        return f"pos {list(pos.shape)} {pos.dtype} {pos.layout}"
    if not _dram_interleaved(pos):
        return "pos not interleaved DRAM"
    if pos.buffer_num_pages() != 1:  # (the spec decoder's reshape of the ctrl column gives one page of T x int32)
        return f"pos with {pos.buffer_num_pages()} pages"
    for n in ("C", "S"):
        t = rope.t[n]
        if (
            t.dtype != ttnn.bfloat16
            or t.layout != ttnn.ROW_MAJOR_LAYOUT
            or int(t.shape[-1]) != ROPE_DIM
            or not _dram_interleaved(t)
        ):
            return f"rope table {n} {list(t.shape)} {t.dtype}"
    return None


def build(ss, pos, n_cores=None):
    """``DSV41PagedStepState.build(pos)`` as one program; returns the same dict, or None (stock build) when not covered."""
    why = _reason(ss, pos)
    if why is not None:
        _log_once(why, f"stock build ({why})")
        return None
    T, r = int(ss.T), int(ss.ratio)
    mesh = pos.device()
    outs = outputs(T, r, ss.with_indexer, ss.per_user_valid)
    key = (T, r, ss.with_indexer, ss.per_user_valid)
    keep = getattr(ss, "_fss_bufs", None) if persistent() else None
    rope_only = keep is not None and keep.get("key") == key
    if rope_only:
        tens = keep["tens"]  # written in full by an earlier build: only the position-dependent pages change
    else:
        tens = {}
        for name, *_ in outs:
            shp, dt, lay = out_spec(T, name)
            tens[name] = ttnn.allocate_tensor_on_device(ttnn.Shape(shp), dt, lay, mesh, ttnn.DRAM_MEMORY_CONFIG)
        if persistent():
            # (allocated by the eager compile pass of the runner, before any trace capture; held here for the object's lifetime)
            ss._fss_bufs = {"key": key, "tens": tens}
    desc, total = [], 0
    for name, kind, wt, cbits, table, neg, pset in outs:
        t = tens[name]
        desc += [t.buffer_address(), t.buffer_page_size(), kind, wt, cbits, table, neg, pset]
        total += pages(kind, T, wt, rope_only)
    grid = mesh.compute_with_storage_grid_size()
    per = split(total, min(n_cores or n_cores_default(), grid.x * grid.y))
    cores = [(i % grid.x, i // grid.x) for i in range(len(per))]
    full_rows, rem = divmod(len(per), grid.x)
    ranges = []
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full_rows - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    core_set = ttnn.CoreRangeSet(ranges)
    C, S = ss.rope.t["C"], ss.rope.t["S"]
    rt = ttnn.RuntimeArgs()
    for (x, y), (first, cnt) in zip(cores, per):
        rt[x][y] = [pos.buffer_address(), C.buffer_address(), S.buffer_address(), first, cnt] + desc
    log2r = {0: 0, 1: 0, 2: 1}[r]
    ct = [T, r, log2r, len(outs), CB_SCRATCH, C.buffer_page_size(), SCRATCH_BYTES, 1 if rope_only else 0]
    kd = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "ss_build.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        defines=[],
        runtime_args=rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=SCRATCH_BYTES,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_SCRATCH, data_format=ttnn.uint32, page_size=SCRATCH_BYTES)
        ],
    )
    prog = ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[cb])
    # program inputs other than runtime-arg VALUES (addresses, page ranges and the output descriptors are re-applied from this
    # descriptor on a cache hit): the compile-time args (T, ratio, outputs, rope-only) and the core split
    prog.custom_program_hash = (_TAG << 40) | (hash((tuple(ct), len(per), grid.x, total)) & ((1 << 40) - 1))
    ttnn.generic_op([pos, C, S] + [tens[n] for n, *_ in outs], prog)
    st = {"pos": pos}
    st.update(tens)
    return st
