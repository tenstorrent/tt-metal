# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which launches of a decode pass's trace the dispatcher must hold back until the program BEFORE has ended.

A Tensix core keeps the kernel binaries, runtime arguments and buffer configs of the programs it has been sent in a
ring of its L1 (the kernel config buffer: 70,688 B by default on Blackhole, tt_metal/llrt/hal/tt-1xx/blackhole/
bh_hal_tensix.cpp; a program's binaries take the bytes of its LARGEST kernel group: tt_metal/impl/program/dispatch.cpp
finalize_kernel_bins). When a trace is recorded the host lays the ring out for the whole trace
(tt_metal/impl/dispatch/simple_trace_allocator.cpp): a program's binaries stay where they are while the ring has
room, and a later launch of the same program then sends no binaries at all; when the ring has no room, a launch's
binaries go over those of another program and the launch is recorded with a stall: the dispatcher writes nothing of
it (or nothing but its runtime arguments) before the workers of the program whose bytes it overwrites have all
ended. When that is the program directly before, the whole launch is in series with the pass (measured on the
board, test_step_map.py BOUNDS: 24 us from the F of an MLP program to the next P1's first instruction against 5 us
without the stall); otherwise the dispatcher writes it while the program before runs and only the go signal waits.

    HY4_MOCK=1 HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file>          (mock only: nothing runs)

What it does: builds the DecodeModel on the mock, launches its step program by program (the mock compiles each),
finds every kernel's binaries in the JIT cache (the variants compiled while the program was prepared: their generated
headers are rewritten by the compile; a variant is shared by every tree whose source and arguments are the same, so
another tree's job at the same moment can add a variant of the same kernel name), adds up each core's kernels (the
largest variant of a kernel name the program compiled: an upper bound when two variants of one source differ in
size), sizes the program's entry as the host does, and replays the host's layout of the trace (RegionAllocator and
trace_stalls below: the host's code statement by statement) for the mesh's ring and for longer ones. Lines start
with HY4_RING.

HY4_RING_BYTES: the ring's size in the replay (default: the mesh's, 70,688 B + HY4_RING_EXTRA). HY4_RING_EXTRA=<bytes>:
the mesh is opened with a ring that much longer (ring_extra below; the step's programs must then still fit their
buffers in the shorter worker L1: the mock checks it). HY4_RING_TIMING=1: the timing build of both halves (the build
test_step_map.py measures).
"""

import os
import struct
import time
from pathlib import Path

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import DEFAULT_RING, DEFAULT_WORKER_L1, ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD

# (the ring's place and default size on Blackhole: fused/model/program.py; a test opens the mesh with the DEFAULT ring
# unless HY4_RING_EXTRA says otherwise)
EXTRA = int(os.environ.get("HY4_RING_EXTRA", "0"))
RING = int(os.environ.get("HY4_RING_BYTES", str(DEFAULT_RING + EXTRA)))


def ring_extra(monkeypatch, extra=EXTRA):
    """HY4_RING_EXTRA=<bytes>: DecodeModel.open opens the mesh with a kernel config ring that many bytes longer (the
    worker L1, every core's allocatable L1, is that much shorter: ttnn.open_mesh_device(worker_l1_size=)). Returns the
    bytes."""
    assert extra >= 0 and extra % 64 == 0, extra
    # (always: DecodeModel.open gives the longer ring by default (decode_model.ring_worker_l1) and keeps a caller's
    # own value; without this the default case, extra 0, would open with the longer ring under the default's label)
    from models.experimental.hy4_preview.tt import prefill_bridge as pb

    real = pb.device_params
    monkeypatch.setattr(
        pb, "device_params", lambda *a, **k: dict(real(*a, **k), worker_l1_size=DEFAULT_WORKER_L1 - extra)
    )
    return extra


class TimedStack(Stack):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **dict(kwargs, timing=True))


def packed_bytes(elf: Path) -> int:
    """The bytes of an ELF's loadable segments (ll_api::memory::get_packed_size: what a launch writes)."""
    raw = elf.read_bytes()
    assert raw[:5] == b"\x7fELF\x01", elf
    (phoff,) = struct.unpack_from("<I", raw, 0x1C)
    phentsize, phnum = struct.unpack_from("<HH", raw, 0x2A)
    total = 0
    for i in range(phnum):
        p_type, _, _, _, filesz = struct.unpack_from("<IIIII", raw, phoff + i * phentsize)
        if p_type == 1:
            total += -(-filesz // 4) * 4
    return total


class Cache:
    """The JIT cache's kernels: the packed bytes of the binaries of each kernel of a program, by the kernel's
    signature (source, processors, compile-time arguments, defines: what its build is keyed by).

    A program's prepare compiles the kernels it is the first to use; their variants' generated headers are rewritten
    then. A signature that is new with a program and the one variant of that kernel name that was written during its
    prepare belong together; several new signatures of one name in one program get the largest of the variants
    written (an upper bound); a signature seen before keeps its size."""

    def __init__(self):
        roots = sorted(Path(os.environ["TT_METAL_CACHE"]).glob("tt-metal-cache*/kernels"))
        assert roots, "no JIT cache"
        self.roots = roots
        self.variant = {}  # (name, variant) -> {processor: bytes}
        self.taken = set()  # variants that belong to a signature
        self.size = {}  # signature -> {processor: bytes}
        self.loose = 0  # signatures sized by an upper bound

    @staticmethod
    def signature(kernel):
        named = getattr(kernel, "named_compile_time_args", None) or []
        return (
            Path(str(kernel.kernel_source)).stem,
            tuple(processors(kernel)),
            tuple(int(v) for v in kernel.compile_time_args),
            tuple(sorted((str(k), str(v)) for k, v in kernel.defines)),
            tuple(sorted((str(k), int(v)) for k, v in (named.items() if hasattr(named, "items") else named))),
        )

    def _written(self, name, since_ns):
        out = []
        for root in self.roots:
            d = root / name
            if not d.is_dir():
                continue
            for variant in d.iterdir():
                try:
                    if (variant / "chlkc_descriptors.h").stat().st_mtime_ns < since_ns:
                        continue
                except OSError:
                    continue
                key = (name, variant.name)
                if key in self.taken:
                    continue
                if key not in self.variant:
                    self.variant[key] = {
                        p.name: packed_bytes(p / f"{p.name}.elf")
                        for p in variant.iterdir()
                        if p.is_dir() and (p / f"{p.name}.elf").exists()
                    }
                out.append(key)
        return out

    def attribute(self, kernels, since_ns):
        """Size every signature of ``kernels`` that is new. Returns (new signatures, of them sized by a bound)."""
        new = {}
        for kernel in kernels:
            sig = self.signature(kernel)
            if sig not in self.size:
                new.setdefault((sig[0], sig[1]), set()).add(sig)
        loose = 0
        for (name, procs), sigs in new.items():
            written = [k for k in self._written(name, since_ns) if set(procs) <= set(self.variant[k])]
            assert written, f"no binary of {name} {procs} was written while its program was prepared"
            exact = len(sigs) == 1 and len(written) == 1
            for sig in sigs:
                self.size[sig] = {p: max(self.variant[k][p] for k in written) for p in procs}
            self.taken.update(written)
            loose += 0 if exact else len(sigs)
        self.loose += loose
        return sum(len(v) for v in new.values()), loose

    def bytes(self, kernel):
        return sum(-(-v // 16) * 16 for v in self.size[self.signature(kernel)].values())


def processors(kernel):
    cfg = kernel.config
    if isinstance(cfg, ttnn.ComputeConfigDescriptor):
        return ["trisc0", "trisc1", "trisc2"]
    if isinstance(cfg, ttnn.WriterConfigDescriptor):
        return ["brisc"]
    if isinstance(cfg, ttnn.ReaderConfigDescriptor):
        return ["ncrisc"]
    return ["brisc" if cfg.processor == ttnn.DataMovementProcessor.RISCV_0 else "ncrisc"]


def program_entry(desc, mesh_shape, cache):
    """The program's entry in the ring as the host sizes it (dispatch.cpp finalize_rt_args / finalize_sems /
    finalize_cbs / finalize_kernel_bins, each the largest over the kernel groups, a kernel group being the cores with
    the same kernels), the largest over the chips' programs: (bytes, {"rta", "sems", "cbs", "text"} of that chip,
    the chip, the core with the largest binaries and its kernels, the number of kernel groups of the root's program)."""
    rows, cols = mesh_shape
    worst = (0, None, None, None, None)
    groups_root = None
    up = lambda v: -(-v // 16) * 16
    for coord in [(r, c) for r in range(rows) for c in range(cols)]:
        mc = ttnn.MeshCoordinate(*coord)
        try:
            prog = desc[ttnn.MeshCoordinateRange(mc, mc)]
        except Exception:
            continue
        per_core = {}
        for kernel in prog.kernels:
            name = Path(str(kernel.kernel_source)).stem
            size = cache.bytes(kernel)
            for core in ttnn.corerange_to_cores(kernel.core_ranges):
                try:
                    args = len(kernel.runtime_args[core.x][core.y])
                except Exception:
                    args = 0
                per_core.setdefault((core.x, core.y), []).append((name + ":" + processors(kernel)[0], size, args))
        groups = {}
        for core, ks in per_core.items():
            groups.setdefault(tuple(n for n, _, _ in ks), []).append(core)
        rta = text = 0
        text_core = None
        for names, cores in groups.items():
            n_k = len(names)
            g_rta = up(sum(4 * max(per_core[c][i][2] for c in cores) for i in range(n_k)))
            g_text = sum(per_core[cores[0]][i][1] for i in range(n_k))
            rta = max(rta, g_rta)
            if g_text > text:
                text, text_core = g_text, cores[0]
        cbs = max([int(f.buffer_index) + 1 for cb in prog.cbs for f in cb.format_descriptors], default=0)
        parts = {"rta": rta, "sems": 16 * len(prog.semaphores), "cbs": 16 * cbs, "text": text}
        total = sum(parts.values())
        if coord == (0, 0):
            groups_root = len(groups)
            if (
                os.environ.get("HY4_RING_GROUPS") == "1"
            ):  # (the root's kernel groups, largest first: what a pad acts on)
                rows_ = sorted(
                    (
                        (sum(s for _, s, _ in per_core[cores[0]]), cores[0], len(cores), names)
                        for names, cores in groups.items()
                    ),
                    reverse=True,
                )[:5]
                logger.info(
                    f"HY4_RING root groups (text B, a core, cores, kernels): {rows_}; rta {rta} sems {parts['sems']} cbs {parts['cbs']}"
                )
                # (the groups a pad of this line's acts on: the site's, and the one the riding site fetch is in)
                site = max((r[0] for r in rows_ if any(n.startswith("ihc_site:") for n in r[3])), default=None)
                fetch = max(
                    (
                        sum(s for _, s, _ in per_core[cores[0]])
                        for names, cores in groups.items()
                        if "site_fetch:brisc" in names
                    ),
                    default=None,
                )
                logger.info(
                    f"HY4_RING root pads: largest group {rows_[0][0]} B; the site's group {site}; the largest group with site_fetch {fetch}"
                )
        if total > worst[0]:
            worst = (total, parts, coord, text_core, [(n, s) for n, s, _ in per_core[text_core]])
    return worst, groups_root


class RegionAllocator:
    """tt_metal/impl/dispatch/simple_trace_allocator.cpp SimpleTraceAllocator::RegionAllocator, statement by statement:
    the ring of one core type while a trace is laid out. ``next_use``: per trace index the index at which that node's
    binary is used next (None: never again)."""

    STALL_HISTORY = 8  # dev_msgs::launch_msg_buffer_num_entries
    WRITE_AHEAD = 7

    def __init__(self, size, next_use):
        self.size, self.next_use = size, next_use
        self.regions = {}  # addr -> [trace_idx, data_type, size, program]
        self.where = {}  # program -> addr of its binary

    def allocate(self, size, idx, data_type, program, top_down):
        """(sync index or None, address or None)."""
        if size == 0:
            return None, 0
        if top_down and size > self.size:
            return None, None
        best = [None, float("inf"), None]  # addr, cost, sync
        dead = set()
        order = sorted(self.regions)

        def evaluate(addr):
            cost, sync = 0.0, None
            for start in order:
                trace_idx, kind, rsize, _ = self.regions[start]
                if start >= addr + size:
                    break
                if addr < start + rsize and start < addr + size:
                    if trace_idx == idx:
                        return False
                    nxt = self.next_use[trace_idx] if kind == 1 else None
                    if nxt is not None:
                        cost += 1e9 if nxt == idx else rsize * 1.0 / (nxt - idx)
                    elif idx - trace_idx > self.STALL_HISTORY:
                        dead.add(start)
                    sync = trace_idx if sync is None else max(sync, trace_idx)
            if sync is not None and idx - sync < self.WRITE_AHEAD:
                cost += 1e8 * (1 << (self.WRITE_AHEAD - (idx - sync)))
            if cost < best[1]:
                best[:] = [addr, cost, sync]
            return cost == 0

        if top_down:
            top = self.size - size
            if not evaluate(top):
                for start in reversed(order):
                    if start < size:
                        break
                    if start - size == top:
                        continue
                    if evaluate(start - size):
                        break
        else:
            addr, k = 0, 0
            while addr + size <= self.size:
                if evaluate(addr) or k == len(order):
                    break
                addr = order[k] + self.regions[order[k]][2]
                k += 1
        for start in dead:
            region = self.regions.pop(start)
            if region[1] == 1:
                self.where.pop(region[3], None)
        if best[0] is None:
            return None, None
        for start in [a for a, r in self.regions.items() if best[0] < a + r[2] and a < best[0] + size]:
            region = self.regions.pop(start)
            if region[1] == 1:
                self.where.pop(region[3], None)
        self.regions[best[0]] = [idx, data_type, size, program]
        return best[2], best[0]


def trace_stalls(programs, ring_bytes):
    """SimpleTraceAllocator::allocate_trace_programs_on_subdevice for one sub-device and the Tensix ring: ``programs``
    [(program identity, non-binary bytes, binary bytes)] in the trace's order. Per launch: (k or None, first, sent):
    the launch is recorded with a stall on the program k launches back (None: no stall, or the trace's first);
    first: the stall is before anything of the launch is written (False: before its binaries and launch messages
    only); sent: its kernel binaries are written again at this launch (False: still in the ring from an earlier one)."""
    n = len(programs)
    next_use, seen = [None] * n, {}
    for i in range(n - 1, -1, -1):
        next_use[i] = seen.get(programs[i][0])
        seen[programs[i][0]] = i
    ring = RegionAllocator(ring_bytes, next_use)
    merge = lambda a, b: b if a is None else (a if b is None else max(a, b))
    out, last_stall, window = [], None, []
    for i, (program, nonbinary, binary) in enumerate(programs):
        nb_sync, addr = ring.allocate(nonbinary, i, 0, program, True)
        assert addr is not None
        b_sync, cached = None, True
        if binary:
            at = ring.where.get(program)
            if at is not None:
                ring.regions[at][0] = i
            else:
                cached = False
                top_down = next_use[i] is None
                sync, at = ring.allocate(binary, i, 1, program, top_down)
                if at is None:
                    ring.regions.clear()
                    ring.where.clear()
                    ring.allocate(nonbinary, i, 0, program, True)
                    sync, at = ring.allocate(binary, i, 1, program, top_down)
                    assert at is not None and window, f"program {program}: {binary} B of binaries do not fit the ring"
                    b_sync, nb_sync = merge(b_sync, window[-1]), merge(nb_sync, window[-1])
                else:
                    b_sync = merge(sync, b_sync)
                ring.where[program] = at
        if len(window) >= 7:
            b_sync = merge(b_sync, window[0])
        stall = None
        need_nb = nb_sync is not None and (last_stall is None or nb_sync > last_stall)
        need_b = b_sync is not None and (last_stall is None or b_sync > last_stall)
        if i and (need_nb or need_b):
            combined = merge(nb_sync, b_sync)
            stall = (i - combined, need_nb)
            last_stall = combined
        out.append((stall[0] if stall else None, stall[1] if stall else False, not cached))
        window.append(i)
        if len(window) > 7:
            window.pop(0)
    return out


def identity(name, st):
    """What makes two launches of the step the same program (one entry of binaries in the ring): P1 and P2 are one
    program a program set (shared / full-indexer; P1 without the resident site, a step's first, is another), the MLP
    program one a kind (MoE / dense), the scan, the merge, the cut, IN and HEAD one each."""
    kind = name.split("[")[0]
    if "[" not in name:
        return (kind,)
    state = next(s for s in st.layers if str(s.key) == name.split("[")[1][:-1])
    if kind == "p1":
        return (kind, state.full, state is st.layers[0])
    if kind == "p2":
        return (kind, state.full)
    if kind == "mlp":
        return (kind, state.mlp.dense)
    return (kind,)


@pytest.mark.timeout(0)
def test_launch_ring(monkeypatch):
    assert is_mock(), "mock only: HY4_MOCK=1"
    if os.environ.get("HY4_RING_TIMING") == "1":
        monkeypatch.setattr(DM, "Stack", TimedStack)
    ring_extra(monkeypatch)
    cache = Cache()
    seen = []  # (name, entry bytes, where, kernels, groups on the root, buffers)
    real = ttnn.experimental.prepare_generic_op
    state = {"names": None}

    def wrapped(io, desc):
        t0 = time.time_ns() - 2_000_000
        out = real(io, desc)
        if state["names"] is None:
            return out
        kernels = []
        rows, cols = tuple(model.mesh.shape)
        for coord in [(r, c) for r in range(rows) for c in range(cols)]:
            mc = ttnn.MeshCoordinate(*coord)
            try:
                prog = desc[ttnn.MeshCoordinateRange(mc, mc)]
            except Exception:
                continue
            kernels += list(prog.kernels)
        fresh, loose = cache.attribute(kernels, t0)
        (total, parts, coord, core, ks), groups = program_entry(desc, (rows, cols), cache)
        seen.append((state["names"].pop(0), total, parts, coord, core, ks, groups, fresh, loose))
        return out

    model = DM.DecodeModel.open(layers=TD.LAYERS, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT)
    try:
        monkeypatch.setattr(ttnn.experimental, "prepare_generic_op", wrapped)
        st = model.st
        view = ttnn.get_memory_view(model.mesh, ttnn.BufferType.L1)
        l1 = (view.total_bytes_per_bank, view.total_bytes_allocated_per_bank)
        model.programs = st.step_programs(first_post=True, last_post=False)
        ins = ["IN", "INb"] if getattr(model.ein, "sharded", False) else ["IN"]  # (the sharded table: two programs)
        state["names"] = ins + [name for name, _, _ in model.programs] + ["HEAD"]
        model._inputs([1] * ROWS, [0] * ROWS)
        model._launch()
        assert not state["names"], state["names"]
        ids = {name: identity(name, st) for name in ins + ["HEAD"] + [n for n, _, _ in model.programs]}
        full78 = [n for n in range(78) if DM.PP.is_full(n)]
    finally:
        model.close()
    label = f"launch ring [{TD.LAYERS} layers, experts {TD.SPLIT}, ring {RING} B]"
    # (a program's sizes: those of its first launch, the one whose kernels were compiled)
    size_of = {}
    for name, _, parts, *_ in seen:
        size_of.setdefault(ids[name], (parts["rta"] + parts["sems"] + parts["cbs"], parts["text"]))
    launches = [(ids[name], *size_of[ids[name]]) for name, *_ in seen]
    kinds = {}
    for name, total, parts, coord, core, ks, groups, fresh, n_k in seen:
        kind = name.split("[")[0]
        if (kind, total) in kinds:
            continue
        kinds[(kind, total)] = True
        logger.info(
            f"HY4_RING {label} PROGRAM {name}: entry {total} B = {parts} (chip {coord}; the largest binaries on core "
            f"{core}: " + ", ".join(f"{n} {s}" for n, s in ks) + f"); {groups} kernel groups on the root; {fresh} "
            f"kernels new with it, {n_k} of them sized by an upper bound"
        )
    logger.info(
        f"HY4_RING {label}: the mesh opened with the ring {DEFAULT_RING + EXTRA} B ({EXTRA} B more than the default); "
        f"a core's allocatable L1 {l1[0]} B, tensors {l1[1]} B; every program of the step was prepared (its buffers "
        f"fit behind the tensors)"
    )
    distinct = {}
    for pid, _, binary in launches:
        distinct[pid] = binary
    logger.info(
        f"HY4_RING {label}: {len(distinct)} programs in {len(launches)} launches; their binaries together "
        f"{sum(distinct.values())} B, their runtime arguments and buffer configs {sorted({nb for _, nb, _ in launches})} "
        f"B a launch"
    )
    for ring in sorted({RING, DEFAULT_RING} | {DEFAULT_RING + k * 8192 for k in (1, 2, 3, 4, 6, 8, 12, 16, 24)}):
        got = trace_stalls(launches, ring)
        direct = [seen[i][0] for i, g in enumerate(got) if g[0] == 1]
        by_kind = {}
        for name in direct:
            by_kind[name.split("[")[0]] = by_kind.get(name.split("[")[0], 0) + 1
        logger.info(
            f"HY4_RING {label} RING {ring} B: {len(launches)} launches, binaries written again at "
            f"{sum(1 for g in got if g[2])}, a stall on the program directly before at {len(direct)}: {by_kind}"
        )
        if ring in (RING, DEFAULT_RING):
            logger.info(
                f"HY4_RING {label} RING {ring} B, launch by launch (name:k = stalled until the program k launches "
                f"back has ended, * = before anything of it is written; + = its binaries are written again): "
                + " ".join(
                    f"{seen[i][0]}:{'-' if g[0] is None else str(g[0]) + ('*' if g[1] else '')}{'+' if g[2] else ''}"
                    for i, g in enumerate(got)
                )[:6000]
            )
    # ---- the traces test_step_map.py measures the boundaries in: a prefix of the step that ends with a layer's MLP
    # program, with its P1, with its P2. A trace is laid out for ITS programs (a binary that is not used again in the
    # trace goes to the top of the ring), so a prefix does not have the step's stalls: what the replay gives for the
    # LAST launch of each, next to the gap the board shows before that program.
    names = [name for name, *_ in seen]
    last = {}
    for kind in ("p1", "p2", "mlp"):
        for i, name in enumerate(names):
            if name.startswith(kind + "["):
                g = trace_stalls(launches[: i + 1], RING)[-1]
                last[name] = "-" if g[0] is None else f"{g[0]}{'*' if g[1] else ''}"
    logger.info(
        f"HY4_RING {label} RING {RING} B, the LAST launch of the trace that ends with it (test_step_map.py's prefixes "
        f"and BOUNDS traces; 1 = stalled on the program directly before): "
        + " ".join(f"{k}:{v}" for k, v in last.items())
    )
    # ---- the 78-layer step's trace from the same programs (the checkpoint's full-indexer layers; layer 0 dense)
    if TD.LAYERS != 78 and {("p1", False, False), ("p1", True, False), ("p1", True, True)} <= set(size_of):
        names, long = list(ins), [((n,), *size_of[(n,)]) for n in ins]
        for n in range(78):
            full = n in full78
            # (HY4_SEL_ONE=1: a full layer's scan, merge and cut are ONE program, "sel")
            sel = [("sel",)] if ("sel",) in size_of else [("scan",), ("merge",), ("cut",)]
            chain = [("p1", full, n == 0)] + (sel if full else [])
            chain += [("p2", full), ("mlp", n == 0)]
            for pid in chain:
                names.append(f"{pid[0]}[{n}]")
                long.append((pid, *size_of[pid]))
        names.append("HEAD")
        long.append((("HEAD",), *size_of[("HEAD",)]))
        for ring in sorted(
            {RING, DEFAULT_RING} | {DEFAULT_RING + k * 8192 for k in (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 15, 16, 24)}
        ):
            got = trace_stalls(long, ring)
            by_kind = {}
            for i, g in enumerate(got):
                if g[0] == 1:
                    kind = names[i].split("[")[0]
                    by_kind[kind] = by_kind.get(kind, 0) + 1
            # (the binaries' sizes here are upper bounds from the cache, and the layout is not monotonic in them:
            # the same replay with every program's binaries up to 1 KB smaller, 40 draws)
            import random

            rng = random.Random(1)
            draws = []
            for _ in range(40):
                # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
                # bearer:disable python_lang_weak_random
                shrink = {pid: 16 * rng.randrange(0, 65) for pid in size_of}
                jit = [(pid, nb, max(16, b - shrink[pid])) for pid, nb, b in long]
                draws.append(sum(1 for g in trace_stalls(jit, ring) if g[0] == 1))
            logger.info(
                f"HY4_RING {label} 78 LAYERS ({len(full78)} full-indexer) RING {ring} B: {len(long)} launches, "
                f"binaries written again at {sum(1 for g in got if g[2])}, a stall on the program directly before at "
                f"{sum(by_kind.values())}: {by_kind}; with the binaries 0 to 1,024 B smaller (40 draws): "
                f"min {min(draws)} median {sorted(draws)[20]} max {max(draws)}, {sum(1 for d in draws if d == 0)} draws without one"
            )
            if ring == DEFAULT_RING and os.environ.get("HY4_RING_EQUAL") == "1":
                # (goal50/p1b: the root's P1 (resident), P2 and MLP entries made equal by this build's switches and
                # pads: they then rotate through the ring's two places; the 512 B window and the tolerances are
                # the replay's own, scratchpad ringeq2.py)
                text = {pid: b for pid, _, b in long}
                p1s = sorted({text[pid] for pid in text if pid[0] == "p1" and not pid[2]})
                p2s = sorted({text[pid] for pid in text if pid[0] == "p2"})
                mlps = sorted({text[pid] for pid in text if pid[0] == "mlp"})
                S = max(mlps)
                logger.info(
                    f"HY4_RING {label} EQUAL ENTRIES: P1 (resident) {p1s}, P2 {p2s}, MLP {mlps} B of binaries; a stall on "
                    f"the program directly before at {sum(by_kind.values())} of {len(long)} launches"
                )
                assert (
                    24_928 <= S <= 25_440
                ), f"the MLP program's binaries {S} B: equal entries rotate from 24,928 to 25,440 B"
                assert all(S - 64 <= v <= S for v in p1s), f"P1 {p1s} against {S}"
                assert all(S - 384 <= v <= S for v in p2s), f"P2 {p2s} against {S}"
                assert sum(by_kind.values()) <= 5, by_kind
