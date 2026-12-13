# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B generator behind the vLLM adapter (tt/generator_vllm.py): the real device model.

    gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=ctx)        # weights: prefill (tt/prefill.py)
    cache = gen.allocate(per_layer_specs)                                  # DeviceState over vLLM's block pool,
                                                                           # DecodeStack (+ head) built and traced
    out = gen.prefill(tokens, start_pos, ends, page_table, slots, mamba_state, sampling)
    h = gen.decode(tokens, start_pos, page_table, sampling, reload_*, slot_remap)   # trace replay, non-blocking
    toks = gen.read(h)

State mapping (doc/SERVING.md "Generator"; host-side arithmetic in tt/gen_core.py):
  * slots: vLLM decode row i == state slot i == DeviceState slot i (GDN rows, QSA tail, PLE ring row, DecodeState
    row). slot_remap is applied by device page copies (GDN) and host read-modify-writes (PLE ring, QSA tail, rows).
  * QSA KV: vLLM block (1024 tokens) = 8 device blocks of 128 tokens; DeviceState.num_blocks = 8 x vLLM blocks;
    device block table bt[slot, 8 j + k] = 8 vblock[j] + k.
  * GDN state: lives in vLLM MambaSpec blocks between steps of a prefill and for prefix reuse, physically in the 1 MiB
    region of vLLM block b inside the kv tensor of the QSA layer whose attention spec shares the GDN layer's
    tensor_idx (vLLM never gives one block to attention and to a GDN group at once). Prefill reads start_blocks
    (block -> slot rows, then Prefill.import_gdn_state), writes checkpoint_blocks and windows (slot rows -> block).
    Decode runs on the slot rows only: no per-step state copies (vLLM keeps no state that decode reaches,
    prefix_cache_retention_interval 0).
  * PLE (layer 1): the n-gram context and the 9-row conv history at a block boundary are host data (Carry.ple_ctx /
    ple_conv), kept in a host dict keyed by the GDN group's block id.
"""

from __future__ import annotations

import math
import os
import re
import time

import torch
from loguru import logger

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.gen_core import decode_buckets  # noqa: F401  (re-export)
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ksrc

MF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COPY_KERNEL = os.path.join(MF, "kernels", "prefill", "qsa_pf_copy.cpp")
ARENA_PAGES = 2048  # 2 MiB per chip: ~25 pages per table (one per group / direction / remap set)
MULTI_KERNEL = os.path.join(MF, "kernels", "gen", "page_copy.cpp")
COPY_SCR = 1024 + 8 * 4096  # per RISC (qsa_pf_copy.cpp: table page + NBUF x UNIT_MAX)
QSA_LAYERS = tuple(range(3, 40, 4))
PF_BUCKETS = os.environ.get("QWEN4_PREFILL_BUCKETS", "1") == "1"  # 0: exact chunk lengths (bisect only; compiles per S)
# QWEN4_BT_SYNC=1 (default off; hang lead): before any block-table write, wait until every enqueued replay / copy has
# finished (ttnn.synchronize_device), so the host -> device write into bt cannot land while a replay still reads it
BT_SYNC = os.environ.get("QWEN4_BT_SYNC", "0") == "1"


def _pf_opts():
    """QWEN4_PREFILL_OPTS="route_dev=0,xp_rm=0": prefill Opts overrides (bisecting); ints / bools / strings"""
    out = {}
    for kv in filter(None, os.environ.get("QWEN4_PREFILL_OPTS", "").split(",")):
        k, v = kv.split("=")
        out[k] = int(v) if v.lstrip("-").isdigit() else v
        if out[k] in (0, 1) and k not in ("xp_mb", "moe_chunk"):
            out[k] = bool(out[k])
    return out


PLE_LAYER = 1
NOUT = 4  # decode output ring (async: step N's tokens survive step N + 1's submit)
# QWEN4_DECODE_ASYNC_READ=1 (default; 0 = the blocking read): decode() queues a non-blocking read of its output right behind the step (read_tokens waits
# on its event), so the read of step N does not queue behind step N + 1 (served 1 user: the host gap)
ASYNC_READ = os.environ.get("QWEN4_DECODE_ASYNC_READ", "1") == "1"
# QWEN4_QSA_STEP_GUARD=1 (default): before every decode replay, the exact host copy of QSA's batch-sum check
# (qsa_stage.qsa_step_fits = qsa_common.hpp Plan::make) on the rows' positions. Over the limit the device would cap the
# rows and return NaN for the whole step (silent garbage); instead raise QsaCapacityError. The start check bounds the
# tokens in flight by min(pool, B x max_len), which rows sharing prefix blocks exceed (each row counts its own tile rows)
STEP_GUARD = os.environ.get("QWEN4_QSA_STEP_GUARD", "1") == "1"


class QsaCapacityError(RuntimeError):
    """A decode step whose active rows' summed QSA tile rows exceed what the stack's QSA cores admit (NaN outputs)."""


def _l1_allocated(mesh) -> int:
    try:
        return int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank)
    except Exception:  # noqa: BLE001
        return -1


def _free_host_copies():
    """host RAM: every Matvec stage keeps its quantized weights on the host (wq, [K, N] fp32 per chip: only the mk
    tests' reference uses them; with the weight cache they are copies of zero placeholders) and its setup input (w;
    the LM head's fp32 vocab slices: 2 GB), ~11.6 GB per decode stack
    (probe_bucket_mem: B 8 stack 18 GB RSS, each bucket stack +13-18 GB; served max 32 with 6 stacks was OOM-killed).
    Dropped once a stack is built, then the freed heap is handed back to the OS. QWEN4_KEEP_HOST_WQ=1 keeps them."""
    if os.environ.get("QWEN4_KEEP_HOST_WQ", "0") == "1":
        return
    import ctypes
    import gc

    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec

    for o in gc.get_objects():
        if isinstance(o, Matvec):
            if getattr(o, "wq", None):
                o.wq = None
            if isinstance(getattr(o, "w", None), (list, tuple)):  # the setup's input (the LM head's: 2 GB fp32)
                o.w = None
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _layer_of(name: str) -> int:
    m = re.search(r"layers\.(\d+)\.", name)
    assert m, name
    return int(m.group(1))


def qsa_norm_weights(cache_dir: str) -> dict:
    """{QSA layer: qsa_ref.Weights} from the weight cache's small.pt (keys q_norm / k_norm / iq_norm / ik_norm)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R

    out = {}
    # + the MTP drafter's layer 40 when the cache holds it (QWEN4_SPEC=mtp: DeviceState layers 0..40)
    extra = (40,) if os.path.exists(os.path.join(cache_dir, "layer_40", "small.pt")) else ()
    for L in QSA_LAYERS + extra:
        q = torch.load(os.path.join(cache_dir, f"layer_{L:02d}", "small.pt"))["qsa"]
        out[L] = R.Weights(q["q_norm"], q["k_norm"], q["iq_norm"], q["ik_norm"])
    return out


def _alloc_bytes(mesh) -> tuple:
    """device bytes allocated per chip (DRAM, L1, L1_SMALL)"""
    out = []
    for bt in (ttnn.BufferType.DRAM, ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL):
        v = ttnn.get_memory_view(mesh, bt)
        out.append(int(v.num_banks) * int(v.total_bytes_allocated_per_bank))
    return tuple(out)


_REC_MAP = None


def _rec_map():
    """index map of gdn_layout.conv_to_records for one user: records [8 * 1152] flat positions `pos` take conv
    [2048, 3] flat (channel * 3 + step) entries `src`; every other record word is 0. Derived from conv_to_records itself
    (codes 1..6144, exact in fp32), so the gather equals it bitwise."""
    global _REC_MAP
    if _REC_MAP is None:
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import conv_to_records

        code = (torch.arange(2048 * 3, dtype=torch.float32) + 1).reshape(1, 2048, 3)
        rec = conv_to_records(code).reshape(-1)
        pos = torch.nonzero(rec > 0).reshape(-1)
        _REC_MAP = (pos, rec[pos].long() - 1, rec.numel())
    return _REC_MAP


def conv_to_records_fast(conv: torch.Tensor) -> torch.Tensor:
    """conv [N, 2048, 3] -> records [N, 8, 1152] fp32 (= conv_to_records per user)"""
    pos, src, n = _rec_map()
    flat = conv.float().reshape(conv.shape[0], -1)
    out = torch.zeros(conv.shape[0], n)
    out[:, pos] = flat[:, src]
    return out.reshape(conv.shape[0], 8, -1)


def records_to_conv_fast(rec: torch.Tensor) -> torch.Tensor:
    """records [N, 8 * 1152] -> conv [N, 2048, 3] (= records_to_conv per user, check=True: duplicated q / k records
    must agree, else raises)"""
    pos, src, n = _rec_map()
    r = rec.float().reshape(rec.shape[0], n)
    conv = torch.zeros(rec.shape[0], 2048 * 3)
    conv[:, src] = r[:, pos]
    if not torch.equal(conv[:, src], r[:, pos]):
        raise AssertionError("duplicated q/k record words disagree")
    return conv.reshape(rec.shape[0], 2048, 3)


class PrefillProf:
    """QWEN4_PREFILL_PROFILE=1 (measurement only): host timestamps of every step of one served prefill call, each
    step closed by a device sync so device time lands in the step that queued it. Inside Prefill.run the embed, every
    layer (GDN / QSA / PLE kinds summed) and the logits are wrapped the same way. One line per call:
    QWEN4_PREFILL_PROF {...} (ms per step, program-cache entries before / after)."""

    def __init__(self, gen):
        self.gen, self.mesh = gen, gen.mesh
        self.spans, self.t = {}, None
        self._wrap_pf(gen.pf)

    def start(self):
        ttnn.synchronize_device(self.mesh)
        self.spans, self.t0 = {}, time.time()
        self.pc0 = self.mesh.num_program_cache_entries()
        self.t = time.time()

    def mark(self, name):
        ttnn.synchronize_device(self.mesh)
        now = time.time()
        self.spans[name] = self.spans.get(name, 0.0) + (now - self.t) * 1e3
        self.t = now

    def done(self, **kw):
        import json

        ttnn.synchronize_device(self.mesh)
        total = (time.time() - self.t0) * 1e3
        r = {k: round(v, 2) for k, v in self.spans.items()}
        r.update(total_ms=round(total, 2), unaccounted_ms=round(total - sum(self.spans.values()), 2),
                 pc_before=self.pc0, pc_after=self.mesh.num_program_cache_entries(), **kw)  # fmt: skip
        logger.info("QWEN4_PREFILL_PROF " + json.dumps(r))

    def _wrap_pf(self, pf):
        prof = self

        def wrap(obj, name, label):
            fn = getattr(obj, name)

            def w(*a, **k):
                if prof.t is None:
                    return fn(*a, **k)
                prof.mark("pf_gap")  # host work in Prefill.run between the wrapped calls
                out = fn(*a, **k)
                lab = label(*a, **k) if callable(label) else label
                prof.mark(lab)
                return out

            setattr(obj, name, w)

        def layer_label(L, *a, **k):
            return "pf_qsa" if L in QSA_LAYERS else ("pf_ple_gdn" if L == PLE_LAYER else "pf_gdn")

        wrap(pf, "embed", "pf_embed")
        wrap(pf, "layer", layer_label)
        wrap(pf, "logits_last", "pf_logits")
        if getattr(pf, "qsa_ext", None) is not None and hasattr(pf.qsa_ext, "release"):
            wrap(pf.qsa_ext, "release", "pf_qsa_release")


class DramPeak:
    """QWEN4_DRAM_PEAK=1 (measurement only): a thread polls the DRAM allocator (mutex-guarded stats) and keeps the
    highest bytes allocated and the lowest largest-contiguous-free per chip from the warm-up on, so dram_plan can size
    the KV pool from measured headroom (tools/dram_measured.json) instead of a guessed reserve. Polls land between
    Python-level calls (the switch interval is lowered while it runs), so a buffer that lives only inside one C++ op
    is not seen: dram_plan keeps a margin for that."""

    def __init__(self, mesh, period_s: float = 0.0005):
        import sys
        import threading

        self.mesh, self.period = mesh, period_s
        self.peak, self.min_largest, self.n = 0, None, 0
        self._stop = threading.Event()
        self._sw = sys.getswitchinterval()
        sys.setswitchinterval(1e-4)
        self.sample()
        self.t = threading.Thread(target=self._run, daemon=True, name="qwen4-dram-peak")
        self.t.start()

    def sample(self):
        v = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
        nb = int(v.num_banks)
        alloc = nb * int(v.total_bytes_allocated_per_bank)
        largest = nb * int(v.largest_contiguous_bytes_free_per_bank)
        self.peak = max(self.peak, alloc)
        self.min_largest = largest if self.min_largest is None else min(self.min_largest, largest)
        self.n += 1
        return alloc, largest

    def _run(self):
        while not self._stop.wait(self.period):
            try:
                self.sample()
            except Exception:  # the mesh closing under the poller: stop quietly
                return

    def stop(self):
        import sys

        self._stop.set()
        self.t.join(timeout=2)
        sys.setswitchinterval(self._sw)

    def report(self) -> dict:
        v = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
        nb = int(v.num_banks)
        total = nb * int(v.total_bytes_per_bank)
        return dict(total_bytes=total, peak_alloc_bytes=self.peak, min_free_bytes=total - self.peak,
                    min_largest_free_bytes=self.min_largest, samples=self.n)  # fmt: skip


def _dram_gb(mesh) -> float:
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return round(v.num_banks * v.total_bytes_allocated_per_bank / 1e9, 3)


class PageCopier:
    """list-driven DRAM page copy between two interleaved tensors on every chip (kernels/prefill/qsa_pf_copy.cpp, the
    QSA prefill's copy kernel, used as is). Tables are uploaded once per distinct entry list (cached by key)."""

    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        # 16 cores (2 rows of 8): a state move is ~200 x 4 KiB pages, host runtime-arg work grows with the core count
        nx, ny = min(8, int(g.x)), 4
        self.cores = [ttnn.CoreCoord(x, y) for y in range(ny) for x in range(nx)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
        self.src_code = ksrc.inline_source(COPY_KERNEL)
        self.multi_code = None
        self.tables = {}
        # cached multi-copy tables live in ONE DRAM arena allocated here (before the decode trace is captured): a
        # table added later is a host -> device write into it, not a new buffer alive across trace replays
        self.arena_host = torch.zeros(ARENA_PAGES, 256, dtype=torch.int32)
        self.arena = ttnn.from_torch(self.arena_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                     device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        self.arena_next = 0

    def arena_table(self, key, ent: torch.Tensor):
        """cached 8-word table in the arena -> (arena, n, first page)"""
        if key in self.tables:
            return self.tables[key]
        n, w = ent.shape
        assert w == 8, w
        npg = max(1, (n + 31) // 32)
        if self.arena_next + npg > ARENA_PAGES:
            raise RuntimeError(f"copy-table arena full ({ARENA_PAGES} pages): raise ARENA_PAGES")
        t = torch.zeros(npg * 32, 8, dtype=torch.int64)
        t[:n] = ent
        t = torch.where(t >= (1 << 31), t - (1 << 32), t).to(torch.int32)
        p0 = self.arena_next
        self.arena_host[p0 : p0 + npg] = t.reshape(npg, 256)
        h = ttnn.from_torch(self.arena_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, self.arena)
        self.arena_next += npg
        self.tables[key] = (self.arena, n, p0)
        return self.tables[key]

    def table(self, key, ent: torch.Tensor):
        """key None: not cached (the caller deallocates)"""
        if key is not None and key in self.tables:
            return self.tables[key]
        n, w = ent.shape
        epp = 256 // w  # entries per 1 KiB page
        npg = max(1, (n + epp - 1) // epp)
        t = torch.zeros(npg * epp, w, dtype=torch.int64)
        t[:n] = ent
        t = torch.where(t >= (1 << 31), t - (1 << 32), t)
        h = ttnn.from_torch(t.reshape(npg, 256).to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        d = ttnn.to_device(h, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if key is None:
            return (d, n)
        if len(self.tables) > 4096:  # bounded: tables are tiny but keyed by (slot, block)
            for k in list(self.tables)[:1024]:
                ttnn.deallocate(self.tables.pop(k)[0])
        self.tables[key] = (d, n)
        return self.tables[key]

    def multi(self, tbl, base: list, keep=()):
        """kernels/gen/page_copy.cpp: one launch over a table of 8-word entries (any tensors; pages relative to the
        call's bases, gen_core.xfer_table). keep: tensors the table addresses (kept alive / listed as io)"""
        tdev, n, p0 = tbl
        if n == 0:
            return
        nr = 2 * len(self.cores)
        per = (n + nr - 1) // nr
        rts = []
        for risc in range(2):
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(self.cores):
                r = 2 * i + risc
                e0, e1 = min(n, r * per), min(n, (r + 1) * per)
                rt[c.x][c.y] = [tdev.buffer_address(), p0, e0, e1, risc * COPY_SCR] + [int(b) for b in base]
            rts.append(rt)
        if self.multi_code is None:
            self.multi_code = ksrc.inline_source(MULTI_KERNEL)
        cb = ttnn.CBDescriptor(total_size=2 * COPY_SCR, core_ranges=self.crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2 * COPY_SCR)])  # fmt: skip
        kd = lambda rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=self.multi_code, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.crs, compile_time_args=[], runtime_args=rt, defines=[], config=cfg)  # fmt: skip
        dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
        prog = ttnn.ProgramDescriptor(
            kernels=[kd(rts[0], dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default)),
                     kd(rts[1], dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default))],
            semaphores=[], cbs=[cb])  # fmt: skip
        ttnn.generic_op([tdev, keep[0] if keep else tdev], prog)

    def copy(self, src, dst, tbl, unit: int, src_page: int, dst_page: int):
        tdev, n = tbl
        if n == 0:
            return
        assert unit <= 4096 and unit % 16 == 0
        nr = 2 * len(self.cores)
        per = (n + nr - 1) // nr
        rts = []
        for risc in range(2):
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(self.cores):
                r = 2 * i + risc
                e0, e1 = min(n, r * per), min(n, (r + 1) * per)
                rt[c.x][c.y] = [src.buffer_address(), src_page, dst.buffer_address(), dst_page, unit,
                                tdev.buffer_address(), e0, e1, risc * COPY_SCR]  # fmt: skip
            rts.append(rt)
        cb = ttnn.CBDescriptor(total_size=2 * COPY_SCR, core_ranges=self.crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2 * COPY_SCR)])  # fmt: skip
        kd = lambda rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=self.src_code, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.crs, compile_time_args=[], runtime_args=rt, defines=[], config=cfg)  # fmt: skip
        dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
        prog = ttnn.ProgramDescriptor(
            kernels=[kd(rts[0], dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default)),
                     kd(rts[1], dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default))],
            semaphores=[], cbs=[cb])  # fmt: skip
        ttnn.generic_op([src, tdev, dst], prog)


SPEC_MAX_POS_DEFAULT = 491520  # QWEN4_SPEC_MAX_POS (_mtp_fill_plan): longer contexts decode plain (0: no limit)
ZERO_GROUP = 8  # blocks per zero_blocks table (fixed table shape)


class Qwen4Generator:
    def __init__(self, mesh, *, max_batch_size: int, max_seq_len: int, cache_dir: str | None = None,prefill_chunk: int = 8192, verbose: bool = True):  # fmt: skip
        from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF
        from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_weights as PW
        from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir

        assert 1 <= max_batch_size <= 32
        self.mesh, self.B, self.max_seq_len = mesh, max_batch_size, max_seq_len
        if os.environ.get("QWEN4_BUILD_CACHES", "0") == "1":  # served from a fresh host (CI): build missing caches
            from models.autoports.qwen_qwen4_35b_a3b.tt.ensure_caches import ensure_caches

            ensure_caches(mesh)
        self.cache_dir = cache_dir or os.environ.get("QWEN4_WEIGHT_CACHE") or default_dir("v1")
        self.prefill_chunk = prefill_chunk
        self.verbose = verbose
        self.PF = PF
        t0 = time.time()
        self.embed = torch.load(f"{PW.ROOT}/head/embed.pt").to(torch.bfloat16)  # [V, 2048] host (stream reloads)
        self.copier = PageCopier(mesh)
        self.state = self.ds = self.pf = None
        self.buckets = decode_buckets(max_batch_size)  # decode stacks (traces) by batch rows; self.B = the largest
        self.stacks = {}  # B -> DecodeStack (one resident in L1 at a time: self.ds; the others parked)
        self.l1_base = {}  # B -> L1 bytes allocated with that stack resident (after capture)
        self.ring_host = None  # [9, B, 8192] PLE ring rows of the slots the resident stack has no row for (_ring_read)
        self.hyst = int(os.environ.get("QWEN4_BUCKET_HYST", "32"))  # steps a smaller bucket must hold before going down
        self._down_n = 0
        self._last_nb = None
        self.dram_peak = None  # QWEN4_DRAM_PEAK=1: DramPeak from allocate() on
        self.prof = None  # QWEN4_PREFILL_PROFILE=1: PrefillProf (after allocate)
        self.book = GC.SamplingBook(32)
        self.pos = [-1] * 32  # host mirror of each slot's current position (advanced per replayed step)
        self.fresh = {}  # slot -> (end, (ctx0, ctx1)) of a final prefill not yet reloaded into a decode row
        self.idle_at = {}  # slot -> PLE ring counter when the slot's (continuing) request went idle
        # QWEN4_SPEC=mtp adaptive (QWEN4_SPEC_PF_SKIP, default 1): a prefill while another request is live skips the
        # MTP layer-40 KV fill (+10..25 % prefill time, which the partner's decode waits on). mtp_bad_blocks: vLLM
        # blocks whose MTP KV a skipped fill left stale; mtp_bad: slots whose request has such a block below its end,
        # never drafted for (lossless either way; a draft over stale MTP KV is only rarely accepted)
        self.mtp_bad, self.mtp_bad_blocks = set(), set()
        # slot -> (position, (ctx0, ctx1)): the n-gram context of a row the device rows cannot supply (speculative
        # decoding's plain steps after verifies, tt/spec_gen.py); unlike `fresh` it leaves the PLE ring bookkeeping alone
        self.ctx_hint = {}
        self.spec = None  # tt/spec_gen.SpecGen (QWEN4_SPEC_K > 0): speculative verify steps on chain stacks
        self.ple_store = {}  # vLLM block id -> (ple_ctx [2] long, ple_conv [8192, 9] fp32)
        self.ple_slot = {}  # state in the model: slot -> the PLE carry after the slot's last prefill chunk
        self.state_in_model = False  # set by allocate (no MambaSpec entries)
        self.out_bufs, self.out_i = [], 0
        self.timing = dict(prefill_rows=0, prefill_s=0.0, state_copy_s=0.0, decode_steps=0, remaps=0)
        self.load_s = time.time() - t0

    # ------------------------------------------------------------------------------------------------ allocation
    def allocate(self, per_layer_specs, is_mamba):
        """per_layer_specs: plugin allocate_kv_cache_per_layer entries in layer order (attention (shape, dtype, tidx),
        MambaSpec (shapes, dtypes, tidx)). Builds DeviceState over the vLLM block pool, the decode stack (+ head), the
        prefill and captures the decode trace."""
        from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack
        from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ple import PleTableView
        from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

        t0 = time.time()
        self.dram_peak = DramPeak(self.mesh) if os.environ.get("QWEN4_DRAM_PEAK", "0") == "1" else None
        self.dram_gb = dict(start=_dram_gb(self.mesh))  # allocated per chip after each part (calibrates dram_plan)
        per_layer_specs = list(per_layer_specs)
        # state in the model (a plugin without MambaSpec support, e.g. the agentic-models pin f6fe76b): the plugin
        # passes the attention layers only, in attention order; the GDN state lives in the DeviceState slot rows for the
        # whole request (no state blocks, so no prefix caching through vLLM)
        self.state_in_model = not any(is_mamba(e) for e in per_layer_specs)
        if self.state_in_model:
            # the pinned plugin's single-group path makes one spec per layer vLLM counts as attention: vLLM 0.32 counts
            # all 40 (it does not see the model as hybrid); the specs are uniform, keep the QSA layers' entries
            if len(per_layer_specs) == 40 and len({tuple(e[0]) for e in per_layer_specs}) == 1:
                per_layer_specs = [per_layer_specs[L] for L in QSA_LAYERS]
            assert len(per_layer_specs) == len(QSA_LAYERS), f"{len(per_layer_specs)} attention specs"
            attn = list(zip(QSA_LAYERS, per_layer_specs))
        else:
            attn = [(L, e) for L, e in enumerate(per_layer_specs) if not is_mamba(e)]
        assert [L for L, _ in attn] == list(QSA_LAYERS), f"attention layers {[L for L, _ in attn]}"
        nvb, _heads, block, _dim = (int(x) for x in attn[0][1][0])
        assert block == GC.VB, f"attention block {block} != {GC.VB}"
        self.num_vblocks = nvb
        self.tidx_qsa = {int(e[2]): L for L, e in attn}
        if self.state_in_model:
            # no GDN state blocks; the slot-remap cycle temporary (vLLM's null block 0) still needs one QSA kv tensor per
            # GDN layer of a copy set: the k-th GDN layer goes to the (k mod 10)-th QSA layer, as vLLM's grouping does
            gdn = [L for L in range(40) if L not in QSA_LAYERS]
            self.gdn_qsa = {L: QSA_LAYERS[k % len(QSA_LAYERS)] for k, L in enumerate(gdn)}
        else:
            self.gdn_qsa = {L: self.tidx_qsa[int(e[2])] for L, e in enumerate(per_layer_specs) if is_mamba(e)}
        from models.autoports.qwen_qwen4_35b_a3b.tt import spec_gen as SG
        from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM

        # QWEN4_SPEC=mtp: + the MTP drafter's layer 40 (its own QSA KV pool over the same blocks; spec_mtp.py)
        st_layers = range(41) if SM.spec_mode() == "mtp" and SG.spec_k() > 0 else range(40)
        if len(st_layers) == 41:  # the MTP caches a fresh host lacks (else KeyError 40 in DeviceState)
            SM.ensure_caches(self.mesh, self.cache_dir, log=logger.info)
        st = DeviceState(self.mesh, B=self.B, max_ctx=self.max_seq_len, num_blocks=GC.DEV_PER_VB * nvb,
                         qsa_weights=qsa_norm_weights(self.cache_dir), layers=st_layers,
                         gdn_rows=SG.gdn_rows_needed(self.B))  # fmt: skip
        st.bt.zero_()
        st.set_block_table(st.bt)
        st.set_positions([-1] * 32)
        st.ple_rings = [torch.zeros(9, 8192) for _ in range(self.B)]
        self.state = st
        self.zero_src = ttnn.from_torch(torch.zeros(1, 1, 32, 1024), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                        device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        # QSA tail remap scratch (QWEN4_TAIL_REMAP_DEV, default on: serve_chk_b8 / b16 ALL PASS): same shape / layout as a layer's tail [32, 512] fp32 row-major
        self.tail_tmp = ttnn.zeros([32, 128 * GC.TAIL_SLOTS], dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        t1 = time.time()
        self.dram_gb["state"] = _dram_gb(self.mesh)
        from models.autoports.qwen_qwen4_35b_a3b.tt import weight_cache as WC

        WC.share_uploads(True)  # one copy of every weight across the stack's two build passes (and future buckets)
        # QWEN4_DECODE_LAYERS=gdn: debug stack without the QSA layers (plumbing tests while QSA is blocked; output is
        # not coherent). No PosSync then: the host writes the position tensor per step.
        self.reduced = os.environ.get("QWEN4_DECODE_LAYERS", "all") == "gdn"
        dl = [L for L in range(40) if L not in QSA_LAYERS] if self.reduced else range(40)
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.abl import assert_off

        assert_off("generator")  # QMK_ABL_* / QMK_GR_ABL timing ablations give invalid output: never serve them
        if os.environ.get("QMK_PLE_DUMMY_ROWS"):
            raise RuntimeError("QMK_PLE_DUMMY_ROWS is test-only (zero n-gram table): never serve it")
        self.ds = DecodeStack(self.mesh, self.B, st, cache_dir=self.cache_dir, layers=dl, tiny=True,
                              probe=False, head=True, gdn_pos=True, verbose=self.verbose)  # fmt: skip
        self.ple = self.ds.ple_handle.ple
        self.stacks[self.B] = self.ds
        _free_host_copies()
        t2 = time.time()
        self.dram_gb["decode"] = _dram_gb(self.mesh)
        if len(self.buckets) > 1:
            self._build_buckets(dl)
            t2 = time.time()
        if SG.spec_k() > 0:  # speculative decoding: the chain stacks (B = U (K + 1)), parked
            self.spec = SG.SpecGen(self, SG.spec_k())
            self.spec.build(dl)
            t2 = time.time()
        # QSA batch-sum limit (qsa_common.hpp Plan::make): the active users' compressed-key tile rows, sum of
        # ceil(floor(n / 4) / 32), must fit MAXTR per score core (min NS over the active count); beyond it the step's
        # QSA outputs are NaN. The running context is bounded by min(KV pool, B x max_seq_len): refuse to start when
        # that bound can exceed the limit on the QSA cores the layers got (layer.py: 64 when the context needs them).
        # Every decode bucket's stack runs up to its B users (and every built bucket is one the server switches to):
        # checked per stack, all failures listed, raised (QWEN4_QSA_LIMIT_WARN=1: warn only, the pre-check behaviour of
        # B 2-7, for a config known to never fill the pool). Capacity per stack: qsa_max_tile_rows x 128 tokens
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import qsa_ctx_fits, qsa_max_tile_rows

        for b_, nc_ in ((2, 23), (4, 23), (7, 23), (8, 64), (1, 59)):  # gen_core's copy sizes the adapter's pool
            assert GC.qsa_max_tile_rows(b_, nc_) == qsa_max_tile_rows(b_, nc_), "gen_core.qsa_max_tile_rows drifted"

        over = []
        for bk, ds_ in sorted(self.stacks.items()):
            ctx_bound = min(nvb * GC.VB, bk * self.max_seq_len)
            qnc = [len(h.qsa.cores) for L, h in ds_.handles.items() if L in QSA_LAYERS]
            if qnc and not qsa_ctx_fits(bk, min(qnc), ctx_bound):
                cap = qsa_max_tile_rows(bk, min(qnc))
                over.append(f"B={bk} on {min(qnc)} QSA cores: up to {ctx_bound} context tokens in flight need "
                            f"{-(-ctx_bound // 128) + bk} tile rows > {cap} (~{(cap - bk) * 128} tokens)")  # fmt: skip
        # the plugin admits decode rows by gen_core.decode_context_token_limits (sizes from qsa_stack_cores): it must not
        # promise more than the stacks the layers got
        promised = GC.decode_context_token_limits(max(self.stacks)) if os.environ.get("QWEN4_DECODE_ADMIT", "1") != "0" else ()
        # a lone request is never held back by the limit (the plugin also refuses a one-row limit below max_model_len)
        if promised and promised[0] < self.max_seq_len:
            over.append(f"1 row admits {promised[0]} context tokens < max_seq_len {self.max_seq_len}")
        for n, lim in enumerate(promised, 1):
            bk = min(b for b in self.stacks if b >= n)
            qnc = [len(h.qsa.cores) for L, h in self.stacks[bk].handles.items() if L in QSA_LAYERS]
            if qnc and lim > (qsa_max_tile_rows(bk, min(qnc)) - bk) * 128:
                over.append(f"{n} rows on B={bk} ({min(qnc)} QSA cores): decode_context_token_limits promises {lim} "
                            f"tokens > {(qsa_max_tile_rows(bk, min(qnc)) - bk) * 128}")  # fmt: skip
        if over:
            msg = ("QSA batch-sum limit (QSA outputs NaN beyond it; lower max_model_len, the pool "
                   "(QWEN4_KV_POOL_TOKENS) or drop the bucket): " + "; ".join(over))  # fmt: skip
            if os.environ.get("QWEN4_QSA_LIMIT_WARN", "0") == "1":
                logger.warning(msg)
            else:
                raise ValueError(msg)
        xp = None
        # QWEN4_PREFILL_XP=loop: v0 per-expert ttnn matmuls (own expert copy; no L1-resident expert block: the experts
        # kernel's ~1.2 MB of static CBs clash with the decode stack's live L1 tensors, see SERVING.md 10)
        xp_mode = os.environ.get("QWEN4_PREFILL_XP", "kernel")
        if xp_mode == "kernel" and os.environ.get("QWEN4_PREFILL_XP_FROM_DECODE", "1") == "1":
            xp = {}
            for L, h in self.ds.handles.items():
                it = h.weights.man["items"]["moe_xp"]
                assert it["dtype"] == "BFLOAT8_B" and it["sig"].get("ks") == 2 and it["sig"].get("E") == 257, it
                assert it["mc"]["layout"] == "WIDTH_SHARDED" and it["mc"]["orient"] == "ROW_MAJOR", it["mc"]
                xp[L] = h.weights["moe_xp"]
        # GDN layers' dense prefill weights gathered from the decode tensors (tt/prefill_dense.py): in_proj / out_proj,
        # router, shared expert (bank slot 256); QWEN4_PREFILL_DENSE_FROM_DECODE=0 loads them from the prefill cache
        dense = None
        if xp is not None and os.environ.get("QWEN4_PREFILL_DENSE_FROM_DECODE", "1") == "1":
            dense = {}
            for L, h in self.ds.handles.items():
                if L in QSA_LAYERS:
                    continue
                for mv in (h.mv_in, h.mv_out, h.moe.router):
                    for a in ("tile_src", "shard_tiles", "kt", "nt", "wdtype", "wt"):
                        assert getattr(mv, a, None) is not None, (L, mv.name, a)
                r = h.moe.router
                assert r.wdtype == "bf16" and r.nt == 9, (L, r.wdtype, r.nt)
                assert h.moe.experts.wt.buffer_address() == xp[L].buffer_address(), L
                dense[L] = dict(mv_in=h.mv_in, mv_out=h.mv_out, router=r, bank=xp[L], bank_experts=257)
            # the last-token logits from the decode head's lm_head (tt/prefill.py head=True: no prefill copy)
            lm = self.ds.head.hd.lm
            for a in ("tile_src", "shard_tiles", "kt", "nt", "wdtype", "wt"):
                assert getattr(lm, a, None) is not None, ("lm_head", a)
            dense.setdefault(39, {})["lm_head"] = lm
            # QWEN4_PREFILL_DENSE_SKIP="router,lm_head": those parts load from the prefill cache instead. Default mv_in
            # (INTERIM, REPORT choices): the GDN in_proj gathered from the decode copy is wrong on the served stack
            # (P3000 top-1 283 vs 248044, p3k_dense); prefill keeps its own in_proj copy until the gather is fixed
            for k in filter(None, os.environ.get("QWEN4_PREFILL_DENSE_SKIP", "mv_in").split(",")):
                for d in dense.values():
                    d.pop(k, None)
                    if k == "bank":
                        d.pop("bank_experts", None)
        self.pf = self.PF.Prefill(self.mesh, qsa=QsaPrefill(self.mesh, st), ple_dev=PleTableView(self.ds.ple_table),
                                  xp_banks=xp, dense_src=dense, opts=self.PF.Opts(xp=xp_mode, **_pf_opts()),
                                  buckets=GC.PREFILL_BUCKETS if PF_BUCKETS else None)  # fmt: skip
        if self.spec is not None and self.spec.mtp is not None:
            # the MTP drafter's KV filled by every prefill chunk (spec_mtp.MtpPrefill; layer 40 in a chain stack)
            mds = next(iter(self.spec.stacks.values()))
            self.pf.after_layers = SM.MtpPrefill(self.mesh, st, mds, self.pf.o, emb=self.pf.emb)
            self.pf.after_layers.pf.qsa_ext.share_tables(self.pf.qsa_ext)  # no MTP table uploads after capture
        t3 = time.time()
        self.dram_gb["prefill"] = _dram_gb(self.mesh)
        for _ in range(NOUT):
            self.out_bufs.append(ttnn.from_torch(torch.zeros(32, 16, dtype=torch.int32), dtype=ttnn.uint32,
                                                 layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                                 memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                                 mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)))  # fmt: skip
        self.out_tbl = self.copier.table(None, torch.tensor([[r, 0, r, 0] for r in range(32)]))
        logger.info(f"Qwen4 DRAM allocated per chip (GB) after each part: {self.dram_gb}")
        self.prof = PrefillProf(self) if os.environ.get("QWEN4_PREFILL_PROFILE", "0") == "1" else None
        logger.info(f"Qwen4 generator: DeviceState {t1 - t0:.1f}s ({nvb} vLLM blocks = {GC.DEV_PER_VB * nvb} device "
                    f"blocks), decode stack {t2 - t1:.1f}s, prefill {t3 - t2:.1f}s")  # fmt: skip
        return self

    def _build_buckets(self, dl):
        """the smaller decode buckets' stacks (QWEN4_DECODE_BUCKETS), each built while every other stack is parked
        (only one stack is resident in L1); they share the DeviceState, the PLE n-gram table and (WC.share_uploads)
        every weight of the same layout. QWEN4_BUCKET_XL=1 (default): stacks of B <= 8 use the x_local GR W_down
        (QMK_GR_XL=1), the form the B 8 stack uses, so they load the same ng16x weights (no extra DRAM) and run the
        same W_down arithmetic"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack

        st = self.state
        rings = st.ple_rings
        xl = os.environ.get("QWEN4_BUCKET_XL", "1") == "1"
        top = self.ds
        logger.info(f"QWEN4_BUCKET_PLAIN_BELOW={int(os.environ.get('QWEN4_BUCKET_INVARIANT_MIN', '4'))}")
        # QWEN4_BUCKET_KEEP_SYNC=1 (old): the lanes' sync block stays resident, shared by every stack's programs; it broke
        # the B >= 16 stacks' restore (probe_park: B 16 park + restore FAIL with it, OK without). Default: every stack
        # parks its own sync blocks (saved and restored with their counters; far_sync gives a stack built while another
        # is parked a fresh block, restore_l1 keeps far_stage._SYNC pointing at live blocks)
        keep = os.environ.get("QWEN4_BUCKET_KEEP_SYNC", "0") == "1"
        top.keep_shared = keep
        top.park_arena = True
        top.park_l1()
        l1_0 = _l1_allocated(self.mesh)
        try:
            for bk in self.buckets[:-1]:
                t0 = time.time()
                # QWEN4_BUCKET_ENV="K=V,...": build-time switches for the smaller stacks only (e.g. QMK_XP_IDDEAL=1)
                extra = dict(kv.split("=", 1) for kv in os.environ.get("QWEN4_BUCKET_ENV", "").split(",") if "=" in kv)
                # QWEN4_BUCKET_INVARIANT_MIN=k (default 4): stacks below k are built plain (their own fastest sums; not
                # bitwise to the larger stacks). bk_plain (B 8 generator, one active row): invariance costs B 1 6.68 vs
                # 5.98 ms, B 2 7.42 vs 7.03, B 4 / 8 nothing (IDDEAL is their default anyway). User decision: evals are
                # the hard limit, so invariance stays only where it is free (1: every stack invariant, as before)
                inv_min = int(os.environ.get("QWEN4_BUCKET_INVARIANT_MIN", "4"))
                if os.environ.get("QWEN4_BUCKET_INVARIANT", "1") == "1" and bk >= inv_min:
                    # every row's sums in the order of the B >= 4 stacks (bk_t5: B 1 / 2 / 4 logits bitwise equal to
                    # B 8's): MoE experts dealt by id (IDDEAL, default for B > 1 only), GR / PLE glue at RB >= 4 and
                    # 4-row tiny tiles (RB < 4 folds lane groups in another order)
                    extra.setdefault("QMK_XP_IDDEAL", "1")
                    if bk < 4:
                        extra.setdefault("QMK_GLUE_RB_MIN", "4")
                        extra.setdefault("QMK_TINY_MIN", "4")
                if xl and bk <= 8:
                    extra.setdefault("QMK_GR_XL", "1")
                env_old = {k: os.environ.get(k) for k in extra}
                os.environ.update(extra)
                st.ple_rings = rings[:bk]  # DecodeStack's set_ring: one ring per row of the stack
                try:
                    ds = DecodeStack(self.mesh, bk, st, cache_dir=self.cache_dir, layers=dl, tiny=True, probe=False,
                                     head=True, gdn_pos=True, verbose=self.verbose, ple_table=top.ple_table)  # fmt: skip
                finally:
                    st.ple_rings = rings
                    for k, v in env_old.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                ds.keep_shared = keep
                ds.park_arena = True
                ds.park_l1()
                _free_host_copies()
                l1 = _l1_allocated(self.mesh)
                if l1 != l1_0:  # what the stack's build left in L1 beyond its parked tensors
                    logger.warning(f"Qwen4 decode bucket B={bk}: L1 allocated per bank {l1} after park, {l1_0} before "
                                   "its build")  # fmt: skip
                self.stacks[bk] = ds
                self.dram_gb[f"decode_b{bk}"] = _dram_gb(self.mesh)
                logger.info(f"Qwen4 decode bucket B={bk}: stack {time.time() - t0:.1f}s, DRAM per chip "
                            f"{self.dram_gb[f'decode_b{bk}']:.3f} GB")  # fmt: skip
        finally:
            top.restore_l1()
        # a stack's L1 tensors are freed when it is parked: no L1 tensor may belong to two stacks
        ids = {}
        for bk, ds in self.stacks.items():
            for t in ds.l1_tensors():
                other = ids.setdefault(id(t), bk)
                assert other == bk, f"L1 tensor {list(t.shape)} shared by the B={other} and B={bk} stacks"
        self.ring_host = torch.zeros(9, self.B, 8192)

    def _swap_resident(self, bk):
        """park the resident stack, restore stack bk (no state transfer: _switch does that)"""
        assert self.spec is None or self.spec.res is None, "plain bucket swap while a spec chain stack is resident"
        if self.ds is self.stacks[bk]:
            return
        self.ds.park_l1()
        self.stacks[bk].restore_l1()
        self.ds = self.stacks[bk]
        self.ple = self.ds.ple_handle.ple

    def _warm_one(self):
        self._reset_slot_rows_after_warmup()  # every row idle (POS -1): the warmup step changes no slot's state
        self.ds.run()
        # the per-step output copy (rows -> output ring) is a program too: compile it before the capture
        self.copier.copy(self.state.decode.t, self.out_bufs[0], self.out_tbl, 64, 64, 64)
        ttnn.synchronize_device(self.mesh)

    def _capture_one(self):
        self._warm_one()
        self.ds.capture()
        ttnn.synchronize_device(self.mesh)
        self.l1_base[self.ds.B] = _alloc_bytes(self.mesh)[1]
        try:
            v = ttnn.get_memory_view(self.mesh, ttnn.BufferType.TRACE)
            self.timing[f"trace_bytes_b{self.ds.B}"] = int(v.num_banks) * int(v.total_bytes_allocated_per_bank)
        except Exception as ex:  # noqa: BLE001
            self.timing[f"trace_bytes_b{self.ds.B}"] = f"n/a ({type(ex).__name__})"

    def capture(self):
        """run every decode program once (all rows inactive) and capture the step as one trace, per decode bucket
        (the largest last: it stays resident)"""
        self._finish_deferred()
        t0 = time.time()
        if os.environ.get("QWEN4_WARM_PREFILL", "1") == "1":
            self._warm_prefill()
        # extra programs the server runs inside a prefill (the device vision encoder's buckets): compiled here, with the
        # decode L1 parked as in a prefill, before any capture
        for hook in getattr(self, "pre_capture_hooks", ()):
            park = os.environ.get("QWEN4_PARK_L1", "1") == "1"
            if park:
                self.ds.park_l1()
            try:
                hook()
            finally:
                if park:
                    self.ds.restore_l1()
        # every bucket's programs compiled before ANY capture: a program compiled after a capture allocates its binary
        # buffers while that trace exists (the trace allocation tracker refuses the replay)
        for bk in self.buckets[:-1]:
            self._swap_resident(bk)
            self._warm_one()
        spec_stacks = self.spec.all_stacks() if self.spec is not None else []
        for sds in spec_stacks:
            self.spec._resident(sds)
            self._warm_one()
        if len(self.buckets) > 1 or spec_stacks:
            self._swap_resident(self.B)
            self._warm_one()
        if self.spec is not None and self.spec.mtp is not None and self.spec.mtp.dev:
            for sds in spec_stacks:  # M4a: every stack's fusion allocated + compiled before any capture
                if sds.mtp_head_dir:
                    self.spec._resident(sds)
                    self.spec.mtp.prepare_dev(self, sds)
        for sds in spec_stacks:
            t1 = time.time()
            self.spec._resident(sds)
            if sds.mtp_head_dir:  # the MTP drafter in the stack: replayed in segments (tt/decode.py capture_segments)
                self._warm_one()
                if self.spec.mtp is not None and self.spec.mtp.dev:  # M4a: the fusion ops' traces (spec_gen._Mtp)
                    self.spec.mtp.capture_dev(self, sds)
                sds.capture_segments()
                ttnn.synchronize_device(self.mesh)
            else:
                self._capture_one()
            logger.info(f"Qwen4 spec chain trace captured (B={sds.B}) in {time.time() - t1:.1f}s")
        for bk in self.buckets[:-1]:
            t1 = time.time()
            self._swap_resident(bk)
            self._capture_one()
            logger.info(f"Qwen4 decode trace captured (bucket B={bk}) in {time.time() - t1:.1f}s; "
                        f"trace bytes {self.timing.get(f'trace_bytes_b{bk}')}")  # fmt: skip
        self._swap_resident(self.B)
        self._capture_one()
        if len(self.buckets) > 1:
            logger.info(f"Qwen4 decode buckets {self.buckets}: L1 bytes resident per bucket {self.l1_base}; trace "
                        f"bytes {[self.timing.get(f'trace_bytes_b{b}') for b in self.buckets]}")  # fmt: skip
        self.alloc_base = _alloc_bytes(self.mesh)  # after the bucket warm-up + capture: the steady level
        if self.dram_peak is not None:
            self._dram_peak_log("warm")
        self.pc_base = self.mesh.num_program_cache_entries()
        self.alloc_prev, self.pc_prev = self.alloc_base, self.pc_base
        self._reset_slot_rows_after_warmup()
        logger.info(f"Qwen4 decode trace captured (B={self.B}) in {time.time() - t0:.1f}s")

    def _warm_prefill(self):
        """one prefill chunk before the decode trace is captured, so whatever the prefill keeps across calls (lazily
        built weights / scratch, its programs' global semaphores) is allocated BEFORE the trace (the trace allocation
        tracker reports any buffer allocated after a capture that is alive at a replay). Slot 0, block-table row 0 (all
        null-block pages); no GDN state written back, no admission."""
        t0 = time.time()
        park = os.environ.get("QWEN4_PARK_L1", "1") == "1"
        if park:
            self.ds.park_l1()
        try:
            memlog = os.environ.get("QWEN4_WARM_MEMLOG", "0") == "1"
            if memlog:
                logger.info(
                    f"QWEN4_WARM_MEMLOG before prefill warm (parked): DRAM {_alloc_bytes(self.mesh)[0] / 1e9:.3f} GB"
                )
            if PF_BUCKETS:
                self.pf.warm(slot=0)  # every bucket's programs
            if memlog:
                logger.info(f"QWEN4_WARM_MEMLOG after prefill warm: DRAM {_alloc_bytes(self.mesh)[0] / 1e9:.3f} GB")
            qp = self.pf.qsa_ext
            if qp is not None and hasattr(qp, "warm"):  # QSA programs per (row bucket, context bucket <= max_seq_len)
                t1 = time.time()
                qp.warm(QSA_LAYERS[0], 0, GC.PREFILL_BUCKETS, self.max_seq_len)  # slot 0's layer-3 QSA caches
                self.timing["qsa_warm_s"] = time.time() - t1
            # the state hand-off programs a real prefill runs (write / import of the carry's GDN state, the
            # one-launch slot <-> block copy): slot 0 -> null block 0 -> slot 0 (block 0 is the remap scratch region)
            carry, _ = self.pf.run(torch.randint(0, 1000, (GC.PREFILL_BUCKETS[0] - 1,)), slot=0,
                                   chunk=self.prefill_chunk, logits=False)  # fmt: skip
            self.write_gdn_state(0, carry)
            lset = self._gdn_layer_sets()[0]
            self._gdn_xfer(lset, 0, 0, to_block=True)
            self._gdn_xfer(lset, 0, 0, to_block=False)
            self.import_gdn_state(0, carry)
            carry.release()
            # vLLM's zero_kv_cache_blocks programs (before the first request; no request holds a block yet)
            self.zero_blocks([1])
            self._clear_tails([0])  # its program (QWEN4_CLEAR_TAIL_ON_ADMIT); slot 0 holds no request yet
            self._remap_tails_dev(list(range(32)))  # its programs (QWEN4_TAIL_REMAP_DEV); identity: no change
            ttnn.synchronize_device(self.mesh)
        finally:
            if park:
                self.ds.restore_l1()
        logger.info(f"Qwen4 prefill warmup (buckets {GC.PREFILL_BUCKETS}) {time.time() - t0:.1f}s")

    def _dram_peak_log(self, tag):
        """one line the measurement job reads (tools/dram_measured.json): pool as vLLM sized it, measured headroom"""
        import json

        from models.autoports.qwen_qwen4_35b_a3b.tt.gen_core import dram_variant

        r = self.dram_peak.report()
        r.update(tag=tag, slots=self.B, num_vblocks=self.num_vblocks, steady_bytes=_alloc_bytes(self.mesh)[0],
                 kv_bytes_per_token=GC.N_QSA * GC.KV_BYTES_PER_TOKEN_LAYER, dram_gb=self.dram_gb,
                 variant=dram_variant())  # fmt: skip
        logger.info("QWEN4_DRAM_PEAK " + json.dumps(r))

    def _reset_slot_rows_after_warmup(self):
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

        self.state.decode.set(HS.DecodeState.rows([0] * 32, [-1 & 0xFFFFFFFF] * 32, [(0, 0)] * 32, [0] * 32,
                                                  [0.0] * 32, [1] * 32, [1.0] * 32))  # fmt: skip

    def release(self):
        try:
            self._finish_deferred()
        except Exception as ex:  # noqa: BLE001
            logger.warning(f"release: deferred restore failed: {ex}")
        if getattr(self, "dram_peak", None) is not None:
            self._dram_peak_log("release")
            self.dram_peak.stop()
            self.dram_peak = None
        for ds in {id(d): d for d in list(self.stacks.values()) + [self.ds] if d is not None}.values():
            ds.release()

    # ------------------------------------------------------------------------------------------------ block ops
    def zero_blocks(self, block_ids):
        """vLLM blocks newly given to attention: zero their kv / kc regions in every QSA layer (a block that held GDN
        state bytes must not read as NaN / Inf), and forget any PLE state kept under them"""
        self._finish_deferred()
        ids = sorted({int(b) for b in block_ids if int(b) > 0})
        if not ids:
            return
        for b in ids:
            self.ple_store.pop(b, None)
        # groups of ZERO_GROUP blocks, each table padded to the full group by repeating its last block (zeroing a
        # page twice is a no-op): one table shape, so the copy programs are the warmed ones (_warm_prefill) for any
        # number of blocks (a variable table shape compiled new programs after the warm-up: serve_b16 05:44Z)
        G = ZERO_GROUP
        for g0 in range(0, len(ids), G):
            grp = ids[g0 : g0 + G]
            grp = grp + [grp[-1]] * (G - len(grp))
            ku = GC.KV_PAGE // GC.GROUPS_PER_PAGE  # (bfp8: 2 x 2304 B per 4608-B page; bf16: 4096)
            kv_ent = torch.tensor([[0, 0, b * GC.PAGES_PER_VB + k, o] for b in grp for k in range(GC.PAGES_PER_VB)
                                   for o in range(0, GC.KV_PAGE, ku)])  # fmt: skip
            kc_ent = torch.tensor([[0, 0, 32 * b + k, 0] for b in grp for k in range(32)])
            tkv = self.copier.table(None, kv_ent)
            tkc = self.copier.table(None, kc_ent)
            for L in QSA_LAYERS:
                t = self.state.qsa[L]
                self.copier.copy(self.zero_src, t["kv"], tkv, ku, 4096, GC.KV_PAGE)
                self.copier.copy(self.zero_src, t["kc"], tkc, 2048, 4096, 2048)
            ttnn.deallocate(tkv[0])
            ttnn.deallocate(tkc[0])

    def _gdn_xfer(self, layers, slot: int, block: int, to_block: bool):
        """GDN state of `layers` between DeviceState slot rows and vLLM block `block` (aliased in the kv tensors)"""
        self._finish_deferred()  # QWEN4_DEFER_RESTORE: touches the decode stack / its L1
        t0 = time.time()
        key = ("x", tuple(layers), to_block)
        if key not in self.copier.tables:
            q = [self.gdn_qsa[L] for L in layers]
            assert len(set(q)) == len(q), f"GDN layers {layers} share a kv tensor: one block region holds one layer"
            lay = []
            for L in layers:
                rec_t, s_t = self.state.gdn[L]
                lay.append((s_t.buffer_address(), rec_t.buffer_address(),
                            self.state.qsa[self.gdn_qsa[L]]["kv"].buffer_address()))  # fmt: skip
            self.copier.arena_table(key, GC.xfer_table(lay, to_block))
        self.copier.multi(self.copier.tables[key], GC.bases(slot_a=slot, block=block))
        self.timing["state_copy_s"] += time.time() - t0

    def _groups(self, mamba_state):
        """[(layers of group g, group state)]"""
        out = []
        for grp in mamba_state.groups:
            out.append(([_layer_of(n) for n in grp.layer_names], grp))
        return out

    # ------------------------------------------------------------------------------------------------ prefill
    def _set_bt_rows(self, rows: dict):
        """rows {slot: vLLM page-table row} -> DeviceState block table (one upload)"""
        st = self.state
        for s, pt_row in rows.items():
            st.bt[s] = GC.device_bt(torch.as_tensor(pt_row).reshape(1, -1), st.max_blocks, rows=1)[0]
        if BT_SYNC:
            ttnn.synchronize_device(self.mesh)
        st.set_block_table(st.bt)

    def prefill(self, tokens, starts, ends, page_table, slots, mamba_state, sampling, intermediate, mm=None):
        """rows i: tokens[i, starts[i]:ends[i]] at absolute positions into slot slots[i]. Returns per row the last-token
        logits [V] (host sampling, or None for intermediate chunks) or the sampled token (device sampling).
        mm: None, or per row None / the image-input dict of Prefill.run (QWEN4_VISION; adapter builds it) plus
        "delta" (the request's M-RoPE decode offset, kept for the slot when the row's prefill ends)."""
        self._finish_deferred()
        self._mm = mm
        PF = self.PF
        groups = self._groups(mamba_state) if mamba_state is not None else []
        ckpt_pos = getattr(mamba_state, "checkpoint_positions", None) if mamba_state is not None else None
        out, admits = [], []
        # a row starting at a group boundary (start % 4 == 0: a new request, a prefix-cache hit, or a continuation with
        # no partial group) has no valid QSA tail rows: clear the slot's tail, so rows the prefill does not write
        # ((start + S) % 4 of 4) do not keep the previous occupant's tokens (gen_slots16: history FAIL, served B=16
        # solo_repeat / batched==solo). QWEN4_CLEAR_TAIL_ON_ADMIT=1, opt-in until validated.
        if os.environ.get("QWEN4_CLEAR_TAIL_ON_ADMIT", "0") == "1":
            clr = sorted({int(sl) for s0, sl in zip(starts, slots) if int(s0) % 4 == 0})
            if clr:
                self._clear_tails(clr)
        # the decode stack's L1 tensors are parked for the prefill (the prefill kernels' static CBs overlap them);
        # QWEN4_PARK_L1=0 (with QWEN4_PREFILL_XP=loop) keeps them, for plumbing tests only
        park = os.environ.get("QWEN4_PARK_L1", "1") == "1"
        prof = self.prof
        if prof is not None:
            prof.start()
        # decode buckets: when the requests this prefill finishes take the running count past the resident stack, the
        # restore after the prefill brings up the larger stack instead (the up switch rides on the restore)
        up, up_carry = None, None
        spec_res = self.spec is not None and self.spec.res is not None  # a chain stack stays resident over it
        if park and len(self.buckets) > 1 and not spec_res and os.environ.get("QWEN4_BUCKET_PREFILL_UP", "1") == "1":
            live = {i for i in range(32) if self.pos[i] >= 0} | set(self.fresh)
            live |= {int(sl) for sl, im in zip(slots, intermediate) if not im}
            want = self._bucket_for(min(len(live), self.B))
            # QWEN4_BUCKET_PREFILL_DOWN=1 (default): a smaller bucket rides on the restore too (no hysteresis steps on
            # the larger stack: a lone request runs B 1 from its first step; the stacks are bitwise equal per row)
            down = os.environ.get("QWEN4_BUCKET_PREFILL_DOWN", "1") == "1" and want < self.ds.B
            if want > self.ds.B or down:
                up, up_carry = want, self._switch_begin()
        if park:
            self.timing["park_s"] = self.timing.get("park_s", 0.0) + self.ds.park_l1()
        if prof is not None:
            prof.mark("park")
        # QWEN4_DEFER_RESTORE=1: the restore / PLE ring admits / leak check run at the start of the next model call
        # (decode, prefill, zero_blocks, capture, release) instead of before this call returns: the first token goes
        # out ~9 ms earlier; the work itself is unchanged (same order, same programs)
        defer = park and os.environ.get("QWEN4_DEFER_RESTORE", "0") == "1"
        ok = False
        try:
            if mm:  # image input, device encoder (QWEN4_VENC=device): lazy rows are encoded here, with the L1 parked
                for m_ in mm:
                    if m_ is not None and callable(m_.get("img_emb")):
                        t1 = time.time()
                        m_["img_emb"] = m_["img_emb"]()
                        self.timing["venc_s"] = self.timing.get("venc_s", 0.0) + time.time() - t1
            mtp_skip = self._mtp_fill_plan(slots, ends)
            self._prefill_rows(tokens, starts, ends, page_table, slots, groups, ckpt_pos, sampling, intermediate,
                               out, admits)  # fmt: skip
            if mtp_skip is not None:
                self._mtp_fill_note(mtp_skip, starts, ends, page_table, slots)
            ok = True
        finally:
            self._mm = None
            if park and not (ok and defer):
                self._restore_after(up, up_carry)
        if ok and defer:
            self._deferred = (up, up_carry, admits)
            if prof is not None:
                prof.mark("deferred")
        else:
            if prof is not None:
                prof.mark("restore")
            self._admit_check(admits, prof)
        if prof is not None:
            prof.done(
                rows=len(starts),
                lens=[int(e) - int(s0) for s0, e in zip(starts, ends)],
                starts=[int(x) for x in starts],
            )
            prof.t = None
        return out

    def _mtp_fill_plan(self, slots, ends=()):
        """-> None (no MTP prefill hook) or whether this prefill skips the MTP KV fill: another request is live
        (decoding, or admitted and not yet reloaded) or the prefill batches several rows (QWEN4_SPEC_PF_SKIP=1), or a
        row's context passes QWEN4_SPEC_MAX_POS. A skipped fill marks the request mtp_bad: it never drafts and decodes
        on the plain stack, exactly as spec OFF. Long contexts: a verify's attention over the whole context costs
        more than the drafts save (p01t07 13-12: 1M context, verify 26..45 ms for <= 3 tokens vs 9.3 ms a plain
        token: 49 vs 107 tok/s). Spec ON vs plain, 1 request: 300K 166 / 130, 487K 149 / ~120, 678K 51 / ~115 tok/s:
        a cliff between 487K and 678K -> default 491520"""
        hook = getattr(getattr(self, "pf", None), "after_layers", None)
        if hook is None or not hasattr(hook, "skip"):
            return None
        mine = {int(x) for x in slots}
        partner = ({i for i in range(32) if self.pos[i] >= 0} | set(self.fresh)) - mine
        hook.skip = os.environ.get("QWEN4_SPEC_PF_SKIP", "1") == "1" and (bool(partner) or len(mine) > 1)
        max_pos = int(os.environ.get("QWEN4_SPEC_MAX_POS", str(SPEC_MAX_POS_DEFAULT)))
        if max_pos > 0 and any(int(e) > max_pos for e in ends):
            hook.skip = True
        return hook.skip

    def _mtp_fill_note(self, skipped, starts, ends, page_table, slots):
        """block / slot bookkeeping of the MTP KV after a prefill (see mtp_bad)"""
        pt = torch.as_tensor(page_table)
        for i, (s0, e, sl) in enumerate(zip(starts, ends, slots)):
            s0, e = int(s0), int(e)
            row = pt[i].tolist()
            ks = range(s0 // GC.VB, (e - 1) // GC.VB + 1) if e > s0 else range(0)
            for k in ks:
                if skipped:
                    self.mtp_bad_blocks.add(int(row[k]))
                elif s0 <= k * GC.VB:  # this fill wrote the block from its start
                    self.mtp_bad_blocks.discard(int(row[k]))
            bad = skipped or any(int(row[k]) in self.mtp_bad_blocks for k in range(0, (e - 1) // GC.VB + 1))
            (self.mtp_bad.add if bad else self.mtp_bad.discard)(int(sl))
        self.timing["mtp_pf_skip"] = self.timing.get("mtp_pf_skip", 0) + int(bool(skipped))

    def _restore_after(self, up, up_carry):
        """the parked decode stack back after a prefill (or the bucket's other stack, up)"""
        t0 = time.time()
        if up is not None:  # the larger bucket's stack instead of the parked one
            self.ds = self.stacks[up]
            self.ple = self.ds.ple_handle.ple
        try:
            self.ds.restore_l1()
        except RuntimeError:
            try:  # what holds the L1 (e.g. a cached CCL program's global semaphores in L1, not L1_SMALL)
                print("[generator] L1 after prefill:", ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1))
            except Exception as ex:  # noqa: BLE001
                print("[generator] get_memory_view failed:", ex)
            raise
        self.timing["restore_s"] = self.timing.get("restore_s", 0.0) + time.time() - t0
        if up is not None:
            self._switch_end(up_carry, True, t0)
            self._down_n = 0

    def _admit_check(self, admits, prof=None):
        for a in admits:  # the PLE ring rows live in the decode stack's L1: after the restore
            self._admit(*a)
        if prof is not None:
            prof.mark("admit_ring")
        self._after_prefill()
        if prof is not None:
            prof.mark("after_prefill_check")

    def _finish_deferred(self):
        """QWEN4_DEFER_RESTORE: the previous prefill's restore / admits / check, before anything else uses the stack"""
        d = getattr(self, "_deferred", None)
        if d is None:
            return
        self._deferred = None
        t0 = time.time()
        up, up_carry, admits = d
        self._restore_after(up, up_carry)
        self._admit_check(admits)
        self.timing["deferred_n"] = self.timing.get("deferred_n", 0) + 1
        self.timing["deferred_s"] = self.timing.get("deferred_s", 0.0) + time.time() - t0

    def _after_prefill(self):
        """(1) leak / compile check, per call: L1 allocated must equal the post-warm-up level exactly; no prefill may
        compile a program after the warm-up (every prefill shape, QSA context buckets included, is warmed), so a new
        program-cache entry fails; with no new entry DRAM / L1_SMALL must not grow (a per-call leak).
        QWEN4_STRICT_PREFILL_CHECK=0 (non-bucketed bisect runs only) logs new entries instead of failing. (2) No
        re-capture of the decode trace after a prefill (the interim re-capture was a bitwise no-op, gen_e2e11 /
        handoff3, and cost 64 ms of TTFT); QWEN4_RECAPTURE_AFTER_PREFILL=1 restores it, and a call that did compile
        always re-captures. Validated: gen_e2e_norecap (B=1 / 8, every case PASS, no post-warm-up compile)."""
        if self.ds is None or self.ds.tid is None:
            return
        ttnn.synchronize_device(self.mesh)
        dp = getattr(self, "dram_peak", None)
        if dp is not None and dp.peak > getattr(self, "_dram_peak_logged", 0):
            self._dram_peak_logged = dp.peak
            self._dram_peak_log("prefill")
        now = _alloc_bytes(self.mesh)
        pc = self.mesh.num_program_cache_entries()
        base, pc_base = self.alloc_base, self.pc_base
        prev, pc_prev = self.alloc_prev, self.pc_prev
        l1_base = self.l1_base.get(self.ds.B, base[1])  # the resident stack's level (decode buckets differ)
        if now[1] != l1_base:
            raise RuntimeError(f"L1 allocated changed across a prefill: {l1_base} -> {now[1]} bytes (must be equal)")
        grew = [n - p for n, p in zip(now, prev)]
        new = pc - pc_prev
        if (grew[0] > 0 or grew[2] > 0) and new <= 0:
            raise RuntimeError(
                f"device memory grew across a prefill with no new program-cache entry (a per-call leak): "
                f"(DRAM, L1, L1_SMALL bytes) {prev} -> {now}; program cache entries {pc_prev} -> {pc}"
            )
        strict = os.environ.get("QWEN4_STRICT_PREFILL_CHECK", "1") == "1"
        if new > 0 and strict:
            raise RuntimeError(
                f"a prefill compiled {new} new programs after the warm-up ({pc - pc_base} since warm-up; every "
                f"prefill shape must be a warmed bucket): (DRAM, L1, L1_SMALL bytes) {prev} -> {now}"
            )
        if new > 0:
            logger.info(
                f"Qwen4 prefill compiled {new} new programs ({pc - pc_base} since warm-up): DRAM +{grew[0]} B "
                f"({grew[0] // new} B/entry), L1_SMALL +{grew[2]} B; program-cache DRAM since warm-up "
                f"{(now[0] - base[0]) / 2**20:.1f} MiB"
            )
        self.alloc_prev, self.pc_prev = now, pc
        self.timing["pc_new"] = pc - pc_base
        self.timing["pc_dram_mib"] = (now[0] - base[0]) / 2**20
        if os.environ.get("QWEN4_RECAPTURE_AFTER_PREFILL", "0") == "1" or new > 0:
            t0 = time.time()
            self.ds.capture()
            ttnn.synchronize_device(self.mesh)
            self.timing["recaptures"] = self.timing.get("recaptures", 0) + 1
            self.timing["recapture_s"] = self.timing.get("recapture_s", 0.0) + time.time() - t0

    def _prefill_rows(self, tokens, starts, ends, page_table, slots, groups, ckpt_pos, sampling, intermediate, out,admits):  # fmt: skip
        PF = self.PF
        mk = self.prof.mark if self.prof is not None else (lambda name: None)
        for i, (s0, e, slot) in enumerate(zip(starts, ends, slots)):
            t0 = time.time()
            self._set_bt_rows({slot: page_table[i]})
            mk("set_bt_rows")
            carry = PF.Carry()
            carry.pos = s0
            if s0 > 0:
                for layers, grp in groups:
                    sb = int(grp.start_blocks[i])
                    if sb == 0:
                        raise RuntimeError(f"prefill row {i}: start_pos {s0} with no start block")
                    self._gdn_xfer(layers, slot, sb, to_block=False)
                    if PLE_LAYER in layers:
                        if sb not in self.ple_store:
                            raise RuntimeError(f"prefill row {i}: no PLE state kept for start block {sb}")
                        ctx, conv = self.ple_store[sb]
                        carry.ple_ctx, carry.ple_conv = ctx.clone(), conv.clone()
                if self.state_in_model:  # a continuing chunk: the slot rows hold its GDN state, ple_slot its PLE carry
                    if slot not in self.ple_slot:
                        raise RuntimeError(f"prefill row {i}: start_pos {s0} in slot {slot} with no earlier chunk")
                    ctx, conv = self.ple_slot[slot]
                    carry.ple_ctx, carry.ple_conv = ctx.clone(), conv.clone()
                mk("gdn_xfer_in")
                self.import_gdn_state(slot, carry)
                mk("import_gdn_state")
            ids = torch.as_tensor(tokens[i]).reshape(-1)[:e].to(torch.int64)
            cuts = [s0]
            p = int(ckpt_pos[i, 0]) if ckpt_pos is not None else 0
            if s0 < p < e:
                cuts.append(p)
            cuts.append(e)
            lg = None
            final = not intermediate[i]
            # QWEN4_PF_CKPT_ONE=1 (lever 2, opt-in, not bitwise vs the split): the checkpoint state at p comes from a
            # snapshot inside one device run (Prefill.snap_at) instead of a second run of the chunk's tail
            if len(cuts) == 3 and os.environ.get("QWEN4_PF_CKPT_ONE", "0") == "1":
                self.pf.snap_at, self.pf.snap_carry = p - s0, None
                mm_i = self._mm[i] if getattr(self, "_mm", None) else None
                carry, lg = self.pf.run(ids[s0:e], carry=carry, slot=slot, chunk=self.prefill_chunk, logits=final,
                                        mm=mm_i)  # fmt: skip
                mk("pf_run_tail")
                sc, self.pf.snap_carry = self.pf.snap_carry, None
                if sc is None:
                    raise RuntimeError(f"prefill row {i}: no checkpoint snapshot at {p} in [{s0}, {e})")
                self.write_gdn_state(slot, sc)
                for layers, grp in groups:
                    cb = int(grp.checkpoint_blocks[i, 0])
                    if cb:
                        self._gdn_xfer(layers, slot, cb, to_block=True)
                        if PLE_LAYER in layers:
                            self._keep_ple(cb, sc)
                sc.release()
                cuts = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                mm_i = self._mm[i] if getattr(self, "_mm", None) else None
                carry, lg = self.pf.run(ids[a:b], carry=carry, slot=slot, chunk=self.prefill_chunk,
                                        logits=final and b == e, mm=mm_i)  # fmt: skip
                mk("pf_run_tail")
                if b < e:  # prefill checkpoint at token count b
                    self.write_gdn_state(slot, carry)
                    for layers, grp in groups:
                        cb = int(grp.checkpoint_blocks[i, 0])
                        if cb:
                            self._gdn_xfer(layers, slot, cb, to_block=True)
                            if PLE_LAYER in layers:
                                self._keep_ple(cb, carry)
            self.write_gdn_state(slot, carry)
            mk("write_gdn_state")
            if self.state_in_model:
                if final:
                    self.ple_slot.pop(slot, None)
                elif carry.ple_conv is not None:
                    ctx = carry.ple_ctx if carry.ple_ctx is not None else torch.full((2,), GC.EOS_CTX, dtype=torch.long)
                    self.ple_slot[slot] = (ctx.clone(), carry.ple_conv.clone())
            for layers, grp in groups:
                wb = int(grp.windows[i, 0])
                if wb == 0:
                    raise RuntimeError(f"prefill row {i}: window block is the null block")
                self._gdn_xfer(layers, slot, wb, to_block=True)
                if PLE_LAYER in layers:
                    self._keep_ple(wb, carry)
            mk("gdn_xfer_out_keep_ple")
            carry.release()  # the carry's device GDN tensors: the state now lives in the slot rows / blocks
            if final:
                admits.append((slot, e, ids, carry))
                if hasattr(self.state, "set_rope_offsets"):  # image input: decode RoPE position = index + delta
                    ro = self.state.roff[0].tolist()
                    mm_i = self._mm[i] if getattr(self, "_mm", None) else None
                    ro[slot] = int(mm_i["delta"]) if mm_i is not None else 0
                    self.state.set_rope_offsets(ro)
                if sampling is not None:
                    sp = sampling
                    self.book.admit(slot, sp.temperature[i], sp.top_k[i], sp.top_p[i], sp.seed[i])
                    lg = GC.sample_device_rule(lg, self.book.temp[slot], self.book.top_k[slot],
                                               self.book.top_p[slot], self.book.seed[slot], e - 1)  # fmt: skip
                else:
                    self.book.admit(slot, 0.0, 1, 1.0, None)
            mk("sample")
            out.append(lg)
            self.timing["prefill_rows"] += 1
            self.timing["prefill_s"] += time.time() - t0

    # ------------------------------------------------------------------------------------------------ GDN hand-off
    def _read_chips_many(self, ts):
        """device tensors of equal row-major shape -> host [len(ts), NCHIP, numel] fp32: one device concat and one read
        per chip (not len(ts) x NCHIP reads); falls back to per-tensor reads if the concat is refused"""
        n = len(ts)
        try:
            flat = [ttnn.reshape(t, [1, int(math.prod(t.shape))]) for t in ts]
            big = ttnn.concat(flat, dim=0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            host = torch.stack([ttnn.to_torch(d).float().reshape(n, -1) for d in ttnn.get_device_tensors(big)], 1)
            ttnn.deallocate(big)
            return host
        except Exception as ex:  # noqa: BLE001
            if not getattr(self, "_concat_warned", False):
                logger.warning(f"GDN hand-off: device concat refused ({ex}); per-tensor reads")
                self._concat_warned = True
            return torch.stack([torch.stack([ttnn.to_torch(d).float().reshape(-1) for d in ttnn.get_device_tensors(t)])
                                for t in ts])  # fmt: skip

    def write_gdn_state(self, slot, carry):
        """= Prefill.write_gdn_state (the reference), batched: S by device copy as there; the conv hist of every layer
        read in one go, records built by an index gather (conv_to_records_fast), one upload per layer.
        QWEN4_GDN_XFER_FAST=0: the reference; QWEN4_GDN_XFER_CHECK=1: both, slot rows compared bitwise"""
        if os.environ.get("QWEN4_GDN_XFER_FAST", "1") != "1":
            return self.pf.write_gdn_state(self.state, slot, carry)
        Ls = list(carry.gdn)
        # QWEN4_GDN_XFER_DEV (default on since results/gxd1: XFER_CHECK equal on every hand-off, served write_gdn_state
        # 5.5 -> 0.8 ms; 0 reverts to the read-back + host gather + upload)
        if not (os.environ.get("QWEN4_GDN_XFER_DEV", "1") == "1" and self._gdn_rec_dev(slot, carry, Ls)):
            for L in Ls:
                ttnn.copy(carry.gdn[L]["S"], ttnn.narrow(self.state.gdn[L][1], 0, slot, 1))
            self._gdn_rec_host(slot, carry, Ls)
        if os.environ.get("QWEN4_GDN_XFER_CHECK", "0") == "1":
            rd_s = lambda: torch.stack(
                [
                    torch.stack(
                        [
                            ttnn.to_torch(d).float()
                            for d in ttnn.get_device_tensors(  # noqa: E731
                                ttnn.narrow(self.state.gdn[L][1], 0, slot, 1)
                            )
                        ]
                    )
                    for L in Ls
                ]
            )
            new = self._read_chips_many([ttnn.narrow(self.state.gdn[L][0], 0, 8 * slot, 8) for L in Ls])
            new_s = rd_s()
            self.pf.write_gdn_state(self.state, slot, carry)
            ref = self._read_chips_many([ttnn.narrow(self.state.gdn[L][0], 0, 8 * slot, 8) for L in Ls])
            if not torch.equal(new, ref):
                raise RuntimeError(f"GDN_XFER_CHECK write: records differ from the reference "
                                   f"({int((new != ref).sum())} words)")  # fmt: skip
            ref_s = rd_s()
            if not torch.equal(new_s, ref_s):
                raise RuntimeError(f"GDN_XFER_CHECK write: S differs from the reference "
                                   f"({int((new_s != ref_s).sum())} words)")  # fmt: skip
            self.timing["xfer_checks"] = self.timing.get("xfer_checks", 0) + 1

    def _gdn_rec_host(self, slot, carry, Ls):
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import NCHIP, up_shard

        host = self._read_chips_many([carry.gdn[L]["hist"] for L in Ls])  # [nL, NCHIP, 3 * 2048]
        conv = host.reshape(len(Ls) * NCHIP, 3, 2048).transpose(1, 2)  # [nL * NCHIP, 2048, 3]
        recs = conv_to_records_fast(conv).reshape(len(Ls), NCHIP * 8, -1)
        if os.environ.get("QWEN4_GDN_XFER_ONEUP", "1") == "1":  # one upload of every layer's records (chip-major)
            nL, W = len(Ls), recs.shape[-1]
            big = up_shard(self.mesh, recs.reshape(nL, NCHIP, 8, W).transpose(0, 1).reshape(NCHIP * nL * 8, W),
                           ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
            for i, L in enumerate(Ls):
                ttnn.copy(ttnn.narrow(big, 0, 8 * i, 8), ttnn.narrow(self.state.gdn[L][0], 0, 8 * slot, 8))
            ttnn.deallocate(big)
        else:
            for i, L in enumerate(Ls):
                ttnn.copy(up_shard(self.mesh, recs[i], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
                          ttnn.narrow(self.state.gdn[L][0], 0, 8 * slot, 8))  # fmt: skip

    def _gdn_rec_dev(self, slot, carry, Ls):
        """QWEN4_GDN_XFER_DEV: every layer's conv records built on the device from its hist (kernels/gen/gdn_rec.cpp, one
        core per layer, the conv_to_records map as a uint16 table): no read-back, no upload. False when a hist is not
        the expected bf16 [1, 3, 2048] ROW_MAJOR DRAM-interleaved tensor (the caller takes the host path)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt import pf_desc
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR, inline_source

        hs = [carry.gdn[L]["hist"] for L in Ls]
        for h in hs:
            if (h.dtype != ttnn.bfloat16 or h.layout != ttnn.ROW_MAJOR_LAYOUT or list(h.shape) != [1, 3, 2048]
                    or h.memory_config().buffer_type != ttnn.BufferType.DRAM or h.is_sharded()):  # fmt: skip
                return False
        dev_s = os.environ.get("QWEN4_GDN_XFER_DEV_S", "1") == "1"  # the S copies in the same program
        if dev_s:
            for L in Ls:
                a_, b_ = carry.gdn[L]["S"], self.state.gdn[L][1]
                for t_ in (a_, b_):
                    if (t_.dtype != ttnn.float32 or t_.layout != ttnn.TILE_LAYOUT or t_.is_sharded()
                            or t_.memory_config().buffer_type != ttnn.BufferType.DRAM):  # fmt: skip
                        dev_s = False
                if list(a_.shape) != [1] + list(b_.shape)[1:] or list(a_.shape)[-2:] != [128, 128]:
                    dev_s = False
        g = self.mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))][: len(Ls)]
        if len(cores) < len(Ls):
            return False
        if getattr(self, "_rec_tab", None) is None:
            pos, src, n = _rec_map()
            t = torch.full((n,), 0xFFFF, dtype=torch.int64)
            t[pos] = (src % 3) * 2048 + src // 3  # conv flat channel * 3 + step -> hist step * 2048 + channel
            w = (t[0::2] | (t[1::2] << 16)).to(torch.int64)
            w = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).reshape(1, -1)
            self._rec_tab = ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        tab = self._rec_tab
        recs = [self.state.gdn[L][0] for L in Ls]
        if dev_s:
            ss = [(int(carry.gdn[L]["S"].buffer_address()), int(self.state.gdn[L][1].buffer_address())) for L in Ls]
            ns = int(math.prod(carry.gdn[Ls[0]]["S"].shape)) // 1024 if Ls else 0
        else:
            ss, ns = [(0, 0)] * len(Ls), 0
        args = [(int(h.buffer_address()), int(r.buffer_address())) + s_ for h, r, s_ in zip(hs, recs, ss)]
        key = ("gdn_rec", id(self), int(tab.buffer_address()), slot, ns, tuple(args))

        def build():
            rt = ttnn.RuntimeArgs()
            for c, (ha, ra, sa, sd) in zip(cores, args):
                rt[c.x][c.y] = [ha, ra, int(tab.buffer_address()), slot, sa, sd, ns]
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            kd = ttnn.KernelDescriptor(
                kernel_source=inline_source(os.path.join(MODEL_DIR, "kernels", "gen", "gdn_rec.cpp")),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[],
                runtime_args=rt, common_runtime_args=[], defines=[],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                         noc=ttnn.NOC.RISCV_0_default))  # fmt: skip
            sz = 3 * 4096 + 8 * 1152 * 2 + 8 * 1152 * 4
            cbs = [ttnn.CBDescriptor(total_size=sz, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=sz)])]  # fmt: skip
            return ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs)

        io = hs + [tab] + ([carry.gdn[L]["S"] for L in Ls] + [self.state.gdn[L][1] for L in Ls] if dev_s else []) + recs
        ttnn.generic_op(io, pf_desc.get(key, build))
        if not dev_s:
            for L in Ls:
                ttnn.copy(carry.gdn[L]["S"], ttnn.narrow(self.state.gdn[L][1], 0, slot, 1))
        return True

    def import_gdn_state(self, slot, carry):
        """= Prefill.import_gdn_state (the reference), batched: S cloned on device as there; the slot's conv records of
        every layer read in one go, conv by an index gather (records_to_conv_fast, duplicate check kept), one hist upload
        per layer"""
        self._finish_deferred()  # QWEN4_DEFER_RESTORE: touches the decode stack / its L1
        if os.environ.get("QWEN4_GDN_XFER_FAST", "1") != "1":
            return self.pf.import_gdn_state(self.state, slot, carry)
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import DRAM, NCHIP, up_shard

        Ls = [L for L in self.state.gdn if L in self.pf.layers]
        if os.environ.get("QWEN4_GDN_IMP_DEV", "0") == "1" and self._gdn_imp_dev(slot, carry, Ls):
            Ls = []  # done on the device (kernels/gen/gdn_imp.cpp); the check below still runs
        host = self._read_chips_many([ttnn.narrow(self.state.gdn[L][0], 0, 8 * slot, 8) for L in Ls]) if Ls else None
        conv = records_to_conv_fast(host.reshape(len(Ls) * NCHIP, -1)) if Ls else None  # [nL * NCHIP, 2048, 3]
        hist = conv.transpose(1, 2).reshape(len(Ls), NCHIP, 3, 2048) if Ls else None
        for i, L in enumerate(Ls):
            S = ttnn.clone(ttnn.narrow(self.state.gdn[L][1], 0, slot, 1), memory_config=DRAM)
            carry.gdn[L] = dict(S=S, hist=up_shard(self.mesh, hist[i], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT))
        if os.environ.get("QWEN4_GDN_XFER_CHECK", "0") == "1":
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import Carry

            Ls = [L for L in self.state.gdn if L in self.pf.layers]
            ref = Carry()
            self.pf.import_gdn_state(self.state, slot, ref)
            a = self._read_chips_many([carry.gdn[L]["hist"] for L in Ls])
            b = self._read_chips_many([ref.gdn[L]["hist"] for L in Ls])
            sa = self._read_chips_many([carry.gdn[L]["S"] for L in Ls])
            sb = self._read_chips_many([ref.gdn[L]["S"] for L in Ls])
            ref.release()
            if not (torch.equal(a, b) and torch.equal(sa, sb)):
                raise RuntimeError("GDN_XFER_CHECK import: hist / S differ from the reference")
            self.timing["xfer_checks"] = self.timing.get("xfer_checks", 0) + 1

    def _gdn_imp_dev(self, slot, carry, Ls):
        """QWEN4_GDN_IMP_DEV: import_gdn_state on the device (kernels/gen/gdn_imp.cpp, one core per layer): S copied out
        of the slot, conv hist gathered from the slot's records (inverse of _rec_map, bf16 nearest even). False when the
        state tensors are not the expected DRAM-interleaved layouts (the caller takes the host path)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt import pf_desc
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR, inline_source
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import DRAM

        g = self.mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))][: len(Ls)]
        if len(cores) < len(Ls) or not Ls:
            return False
        for L in Ls:
            r_, s_ = self.state.gdn[L]
            if (r_.dtype != ttnn.float32 or r_.layout != ttnn.ROW_MAJOR_LAYOUT or list(r_.shape)[-1] != 1152
                    or s_.dtype != ttnn.float32 or s_.layout != ttnn.TILE_LAYOUT or list(s_.shape)[-2:] != [128, 128]
                    or r_.is_sharded() or s_.is_sharded() or r_.memory_config().buffer_type != ttnn.BufferType.DRAM
                    or s_.memory_config().buffer_type != ttnn.BufferType.DRAM):  # fmt: skip
                return False
        if getattr(self, "_imp_tab", None) is None:
            pos, src, n = _rec_map()
            t = torch.full((3 * 2048,), -1, dtype=torch.int64)
            t[
                (src % 3) * 2048 + src // 3
            ] = pos  # hist step * 2048 + channel <- a record word holding conv[channel, step]
            assert int(t.min()) >= 0 and int(t.max()) < 2**16
            w = (t[0::2] | (t[1::2] << 16)).to(torch.int64)
            w = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).reshape(1, -1)
            self._imp_tab = ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        tab = self._imp_tab
        ns = int(math.prod(list(self.state.gdn[Ls[0]][1].shape)[1:])) // 1024
        Ss = [ttnn.empty([1] + list(self.state.gdn[L][1].shape)[1:], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, DRAM)
              for L in Ls]  # fmt: skip
        hs = [ttnn.empty([1, 3, 2048], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM) for _ in Ls]
        args = [(int(self.state.gdn[L][0].buffer_address()), int(h.buffer_address()), int(self.state.gdn[L][1].buffer_address()),
                 int(S.buffer_address())) for L, h, S in zip(Ls, hs, Ss)]  # fmt: skip
        key = ("gdn_imp", id(self), int(tab.buffer_address()), slot, ns, tuple(args))

        def build():
            rt = ttnn.RuntimeArgs()
            for c, (ra, ha, sa, sd) in zip(cores, args):
                rt[c.x][c.y] = [ra, ha, int(tab.buffer_address()), slot, sa, sd, ns]
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            kd = ttnn.KernelDescriptor(
                kernel_source=inline_source(os.path.join(MODEL_DIR, "kernels", "gen", "gdn_imp.cpp")),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[],
                runtime_args=rt, common_runtime_args=[], defines=[],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                         noc=ttnn.NOC.RISCV_0_default))  # fmt: skip
            sz = max(16 * 4096, 8 * 4608 + 2 * 3 * 2048 * 2)
            cbs = [ttnn.CBDescriptor(total_size=sz, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=sz)])]  # fmt: skip
            return ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs)

        io = [self.state.gdn[L][0] for L in Ls] + [tab] + [self.state.gdn[L][1] for L in Ls] + Ss + hs
        ttnn.generic_op(io, pf_desc.get(key, build))
        for L, S, h in zip(Ls, Ss, hs):
            carry.gdn[L] = dict(S=S, hist=h)
        return True

    def _remap_tails_dev(self, remap):
        """slot i's QSA tail row <- old slot remap[i]'s, every QSA layer, by device page copies (row = page, 2048 B):
        tail -> scratch (all 32 rows), scratch -> tail (rows remapped); one table page each, programs warmed"""
        self._finish_deferred()  # QWEN4_DEFER_RESTORE: touches the decode stack / its L1
        if getattr(self, "_tail_id", None) is None:  # identity table, kept (allocated at the warm-up, before capture)
            self._tail_id = self.copier.table(None, torch.tensor([[r, 0, r, 0] for r in range(32)]))
        tid = self._tail_id
        tp = self.copier.table(None, torch.tensor([[int(j), 0, i, 0] for i, j in enumerate(remap)]))
        for L in QSA_LAYERS:
            tail = self.state.qsa[L]["tail"]
            R_ = GC.TAIL_ROW
            self.copier.copy(tail, self.tail_tmp, tid, R_, R_, R_)
            self.copier.copy(self.tail_tmp, tail, tp, R_, R_, R_)
        ttnn.deallocate(tp[0])

    def _clear_tails(self, slots):
        """zero the QSA tail rows of `slots` in every QSA layer: a device page copy from the zero source (tail
        [32, 512] fp32 row-major DRAM: page = one slot row, 2048 B); one table page for up to 64 slots, so one
        program (warmed in _warm_prefill). (A host read-modify-write here corrupted the batch: gen_tailfix mix.)"""
        self._finish_deferred()  # QWEN4_DEFER_RESTORE: touches the decode stack / its L1
        t0 = time.time()
        tbl = self.copier.table(None, torch.tensor([[0, 0, int(s_), 0] for s_ in slots]))
        for L in QSA_LAYERS:
            self.copier.copy(self.zero_src, self.state.qsa[L]["tail"], tbl, GC.TAIL_ROW, 4096, GC.TAIL_ROW)
        ttnn.deallocate(tbl[0])
        self.timing["tail_clear_s"] = self.timing.get("tail_clear_s", 0.0) + time.time() - t0

    def _keep_ple(self, block, carry):
        if carry.ple_conv is not None:
            ctx = carry.ple_ctx if carry.ple_ctx is not None else torch.full((2,), GC.EOS_CTX, dtype=torch.long)
            self.ple_store[block] = (ctx.clone(), carry.ple_conv.clone())

    def _admit(self, slot, end, ids, carry):
        """final prefill: the slot's PLE ring row from the carry (rotated onto the device counter); the decode row
        follows at the next decode reload (vLLM sends the sampled token at position `end`)"""
        self.fresh[slot] = (end, GC.ngram_ctx(ids, end))
        if self.spec is not None and self.spec.res is not None:  # chain stack resident: its ring is position-laid
            if carry.ple_conv is not None:
                self.spec.admitted(slot, end, carry.ple_conv, self.fresh[slot][1])
            self.pos[slot] = -1
            return
        if self.spec is not None:
            self.spec.released(slot)
        if carry.ple_conv is not None:
            self._ring_rmw({slot: carry.ple_conv})
        self.pos[slot] = -1  # inactive until the decode reload names it

    # ------------------------------------------------------------------------------------------------ PLE ring RMW
    def _ring_read(self):
        self._finish_deferred()  # QWEN4_DEFER_RESTORE: touches the decode stack / its L1
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS

        pl = self.ple
        lay = pl.stream.lay
        NG = lay.NG
        nb = self.ds.B
        ring = ttnn.to_torch(ttnn.get_device_tensors(pl.ring)[0]).float()
        dev = torch.stack([lay.from_flat(ring[k * NG : (k + 1) * NG], nb) for k in range(9)])  # [9, nb, 8192]
        if nb < self.B:  # decode buckets: the rows past the resident stack's are kept on the host (idle slots)
            full = self.ring_host.clone()
            full[:, :nb] = dev
            dev = full
        return dev, PS.read_step(pl)

    def _ring_write(self, dev):
        self._finish_deferred()  # QWEN4_DEFER_RESTORE: touches the decode stack / its L1
        pl = self.ple
        lay = pl.stream.lay
        nb = self.ds.B
        if nb < self.B or self.ring_host is not None:
            self.ring_host = dev.clone()
        host = torch.cat([lay.to_flat(dev[k][:nb]) for k in range(9)])
        h = ttnn.from_torch(host.contiguous(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, pl.ring)

    def _ring_rmw(self, users: dict | None = None, remap=None):
        """users {slot: conv_state [8192, 9] (hist k = time pos - 9 + k)}: device slot (c + k) % 9 of the user = hist k
        at counter c. remap: rows permuted first (slot i takes old slot j)"""
        self._finish_deferred()  # QWEN4_DEFER_RESTORE: touches the decode stack / its L1
        dev, c = self._ring_read()
        if remap is not None:
            dev = dev[:, torch.as_tensor([int(x) for x in remap])]
        for u, conv in (users or {}).items():
            for k in range(9):
                dev[(c + k) % 9, u] = conv[:, k].float()
        self._ring_write(dev)

    def _ring_idle(self, new_pos, nb):
        """idle rows keep their PLE ring rows while the batch-uniform counter advances (ple_sfpu masking): a continuing
        request that went idle at counter c0 and runs again at c1 gets its 9 rows rotated by c1 - c0"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS

        was = {i for i in range(32) if self.pos[i] >= 0}
        now = {i for i in range(nb) if new_pos[i] >= 0}
        if not (was - now) and not (now & set(self.idle_at)):
            return
        c = PS.read_step(self.ple)
        for s_ in was - now:
            self.idle_at[s_] = c
        rot = {}
        for s_ in now:
            if s_ in self.fresh:
                self.idle_at.pop(s_, None)
            elif s_ in self.idle_at:
                k = (c - self.idle_at.pop(s_)) % 9
                if k:
                    rot[s_] = k
        if rot:
            dev, c_ = self._ring_read()
            for s_, k in rot.items():
                dev[:, s_] = torch.roll(dev[:, s_], k, 0)  # new[(c0 + k') + k] = old[c0 + k']
            self._ring_write(dev)

    # ------------------------------------------------------------------------------------------------ decode
    def _gdn_layer_sets(self):
        """GDN layers grouped so that no two in a set share a kv tensor (a block region holds one layer per tensor)"""
        sets = []
        for L in self.gdn_qsa:
            for st_ in sets:
                if all(self.gdn_qsa[M] != self.gdn_qsa[L] for M in st_):
                    st_.append(L)
                    break
            else:
                sets.append([L])
        return sets

    def _remap(self, remap):
        """slot i takes old slot j's state: GDN rows (device page copies via the null block 0 region as the cycle
        temporary), QSA tails, PLE ring rows, decode rows, host mirrors"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QSA_LAYERS as QL

        t0 = time.time()
        remap = [int(x) for x in remap][:32]
        cycles = GC.remap_cycles(remap)
        if not cycles:
            return
        n = len(remap)
        # block 0's region holds ONE GDN layer per kv tensor: the cycle runs once per set of layers on distinct tensors
        for lset in self._gdn_layer_sets():
            for cyc in cycles:
                # temp <- first; first <- second; ...; last <- temp
                seq = [("tmp", cyc[0])] + [(cyc[k], cyc[k + 1]) for k in range(len(cyc) - 1)] + [(cyc[-1], "tmp")]
                for dst, src in seq:
                    if dst == "tmp":
                        self._gdn_xfer(lset, src, 0, to_block=True)
                    elif src == "tmp":
                        self._gdn_xfer(lset, dst, 0, to_block=False)
                    else:
                        key = ("xs", tuple(lset))
                        if key not in self.copier.tables:
                            lay = [(self.state.gdn[L][1].buffer_address(), self.state.gdn[L][0].buffer_address(), 0)
                                   for L in lset]  # fmt: skip
                            self.copier.arena_table(key, GC.xfer_table(lay, None))
                        self.copier.multi(self.copier.tables[key], GC.bases(slot_a=src, slot_b=dst))
        # QSA tails [32, 512] per layer
        if os.environ.get("QWEN4_TAIL_REMAP_DEV", "1") == "1":
            self._remap_tails_dev(remap)
        else:  # host RMW (suspected of corrupting device state: gen_tailfix)
            for L in QL:
                tails = self.state.read_qsa(L, "tail")
                new = []
                for t in tails:
                    t = t.reshape(32, -1).clone()
                    t[:n] = t[torch.as_tensor(remap)]
                    new.append(t)
                self.state.qsa_stage.write(self.state.qsa[L], "tail", new)
        if getattr(self, "ple", None) is not None:
            self._ring_rmw(remap=(remap + list(range(n, self.B)))[: self.B])
        rows = self.state.decode.get(0)
        rows[:n] = rows[torch.as_tensor(remap)]
        self.state.decode.set(rows)
        self.book.permute(remap)
        if hasattr(self.state, "set_rope_offsets"):  # image input: the per-slot M-RoPE offset moves with the slot
            ro = self.state.roff[0].tolist()
            self.state.set_rope_offsets([ro[j] for j in remap] + ro[n:])
        self.pos = [self.pos[j] for j in remap] + self.pos[n:]
        self.mtp_bad = {i for i, j in enumerate(remap) if j in self.mtp_bad} | {s_ for s_ in self.mtp_bad if s_ >= n}
        self.fresh = {i: self.fresh[j] for i, j in enumerate(remap) if j in self.fresh}
        self.idle_at = {i: self.idle_at[j] for i, j in enumerate(remap) if j in self.idle_at}
        if self.ple_slot:
            self.ple_slot = {i: self.ple_slot[j] for i, j in enumerate(remap) if j in self.ple_slot} | {
                s_: v for s_, v in self.ple_slot.items() if s_ >= n
            }
        self.timing["remaps"] += 1
        self.timing["state_copy_s"] += time.time() - t0

    def _bucket_for(self, nb):
        return next(b for b in self.buckets if b >= nb)

    def _bucket_step(self, nb, reload_inputs):
        """decode buckets: pick the stack for a step of nb rows (the plugin's bucket). Up: at once. Down: once nb has
        fit a smaller bucket for QWEN4_BUCKET_HYST consecutive steps (the switch costs a park + restore); meanwhile the
        resident stack runs with its rows past nb idle."""
        cur = self.ds.B
        want = self._bucket_for(nb)
        if not reload_inputs and self._last_nb is not None and nb != self._last_nb:
            # the plugin reloads on every batch change (decode_layout_changed), so this is not expected; the rows past
            # nb are made idle so a smaller stack never leaves a row running that the plugin no longer reads
            logger.warning(f"Qwen4 decode rows {self._last_nb} -> {nb} without reload_inputs")
            if nb < self._last_nb:
                from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

                ttnn.synchronize_device(self.mesh)
                rows = self.state.decode.get(0)
                rows[nb:, HS.S_POS] = 0xFFFFFFFF
                self.state.decode.set(rows)
                self.pos = self.pos[:nb] + [-1] * (len(self.pos) - nb)
        self._last_nb = nb
        if want > cur:
            self._switch(want, reload_inputs)
            self._down_n = 0
        elif want < cur:
            self._down_n += 1
            # QWEN4_BUCKET_DOWN_ON_RELOAD=1 (default): a batch change (the plugin reloads the inputs) that fits a smaller
            # bucket switches at once; the hysteresis only holds steady steps. The prefill-time down switch cannot see
            # finished requests (their slots keep a position until reused): served speed_b1 at max 16 ran its first
            # 32 steps on a larger stack (134.6 tok/s)
            now = reload_inputs and os.environ.get("QWEN4_BUCKET_DOWN_ON_RELOAD", "1") == "1"
            if now or self._down_n >= self.hyst:
                self._switch(want, reload_inputs)
                self._down_n = 0
        else:
            self._down_n = 0

    def _switch(self, bk, reload_inputs):
        """make stack bk resident: the PLE ring rows (logical ring: device rows of the old stack + host rows) and its
        step counter move to the new stack; the new stack's input stream is the device rows' current tokens (with
        reload_inputs the reload writes it again from the host tokens)"""
        self._finish_deferred()  # QWEN4_DEFER_RESTORE: touches the decode stack / its L1
        t0 = time.time()
        carry = self._switch_begin()
        t1 = time.time()
        self._swap_resident(bk)
        self._sw_parts = dict(begin=t1 - t0, park=self.stacks_park_s(), restore=self.ds.restore_s)
        self._switch_end(carry, reload_inputs, t0)

    def stacks_park_s(self):
        return max((getattr(d, "park_s", 0.0) for d in self.stacks.values() if d is not self.ds), default=0.0)

    def _switch_begin(self):
        """before the resident stack is parked: its logical PLE ring and step counter"""
        ttnn.synchronize_device(self.mesh)
        ring, _c = self._ring_read()
        old_step = ttnn.to_torch(ttnn.get_device_tensors(self.ple.step)[0]).to(torch.int64)
        if not bool((old_step == old_step[0:1]).all()):
            raise RuntimeError(f"PLE step counters differ across cores: {old_step[:, 0].tolist()}")
        return ring, old_step

    def _switch_end(self, carry, reload_inputs, t0):
        """after the new stack is restored (self.ds): ring rows and step counter into it, input stream"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

        ring, old_step = carry
        bk = self.ds.B
        pl = self.ple
        n_new = int(ttnn.to_torch(ttnn.get_device_tensors(pl.step)[0]).shape[0])
        stp = ttnn.from_torch(old_step[0:1].expand(n_new, -1).contiguous().to(torch.int32), dtype=ttnn.uint32,
                              layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(stp, pl.step)
        self._ring_write(ring)
        if not reload_inputs:  # steady step: the device rows hold the tokens the previous step sampled
            rows = self.state.decode.get(0)
            self.ds.set_input([int(x) for x in rows[:bk, HS.S_TOK]], self.embed)
        ttnn.synchronize_device(self.mesh)
        dt = time.time() - t0
        self.timing["bucket_switches"] = self.timing.get("bucket_switches", 0) + 1
        self.timing["bucket_switch_s"] = self.timing.get("bucket_switch_s", 0.0) + dt
        if os.environ.get("QWEN4_BUCKET_LOG", "1") == "1":
            parts = " ".join(f"{k} {v * 1e3:.0f}" for k, v in (getattr(self, "_sw_parts", None) or {}).items())
            self._sw_parts = None
            logger.info(
                f"Qwen4 decode bucket -> B={bk} in {dt * 1e3:.0f} ms (reload {bool(reload_inputs)}; ms: {parts})"
            )

    def decode(self, tokens, start_pos, page_table, sampling, *, reload_inputs, reload_page_table,reload_sampling_params, reset_sampling_state, slot_remap=None):  # fmt: skip
        """one traced step for rows 0..B-1 (B = the bucket = self.B); returns the output-buffer index"""
        self._finish_deferred()
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

        st = self.state
        nb = int(torch.as_tensor(tokens).shape[0])
        assert nb <= self.B, f"decode batch {nb} > generator B {self.B}"
        if self.spec is not None and self.spec.res is not None:
            raise RuntimeError("plain decode while a spec chain stack is resident: route the step through verify()")
        if slot_remap is not None:
            self._remap(slot_remap)
        if len(self.buckets) > 1:
            self._bucket_step(nb, reload_inputs)
        if reload_inputs:
            toks = torch.as_tensor(tokens).reshape(nb, -1)[:, 0].tolist()
            sp_ = torch.as_tensor(start_pos).reshape(-1)[:nb].tolist()
            dev_rows = st.decode.get(0)
            tok, pos, ctx = [0] * 32, [-1] * 32, [(GC.EOS_CTX, GC.EOS_CTX)] * 32
            for i in range(nb):
                p = int(sp_[i])
                if p < 0:
                    continue
                tok[i], pos[i] = int(toks[i]), p
                if i in self.fresh and self.fresh[i][0] == p:
                    ctx[i] = self.fresh[i][1]
                elif i in self.ctx_hint and self.ctx_hint[i][0] == p:
                    ctx[i] = self.ctx_hint[i][1]
                elif int(dev_rows[i, HS.S_POS]) == p:  # continuing row: the device's shifted context is right
                    ctx[i] = (int(dev_rows[i, HS.S_CTX0]), int(dev_rows[i, HS.S_CTX1]))
                else:
                    raise RuntimeError(f"decode reload row {i} at position {p}: no n-gram context (device row at "
                                       f"{int(dev_rows[i, HS.S_POS])}, no fresh prefill)")  # fmt: skip
            self._ring_idle(pos, nb)
            self.fresh = {}
            self.ctx_hint = {}
            if sampling is not None:
                for i in range(nb):
                    self.book.update(i, sampling.temperature[i], sampling.top_k[i], sampling.top_p[i], sampling.seed[i])
            self.pos = pos
            b = self.book
            rows = HS.DecodeState.rows(tok, [p & 0xFFFFFFFF for p in pos], ctx, b.seed, b.temp, b.top_k, b.top_p)
            st.decode.set(rows)
            self._set_bt_rows({i: page_table[i] for i in range(nb)})
            self.ds.set_input(tok[: self.ds.B], self.embed)
        else:
            if reload_page_table:
                self._set_bt_rows({i: page_table[i] for i in range(nb)})
            if sampling is not None and (reload_sampling_params or reset_sampling_state):
                rows = st.decode.get(0)
                for i in range(nb):
                    self.book.update(i, sampling.temperature[i], sampling.top_k[i], sampling.top_p[i], sampling.seed[i])
                    sd = self.book.seed[i]
                    rows[i, HS.S_SEED_LO], rows[i, HS.S_SEED_HI] = sd & 0xFFFFFFFF, sd >> 32
                    rows[i, HS.S_TEMP] = HS.f32_bits(self.book.temp[i])
                    rows[i, HS.S_TOPK], rows[i, HS.S_TOPP] = self.book.top_k[i], HS.f32_bits(self.book.top_p[i])
                st.decode.set(rows)
        if sampling is None:  # host sampling: greedy on device (logits are read back), the row is reloaded next step
            pass
        if self.reduced:
            st.set_positions(self.pos)
        if STEP_GUARD:
            self._qsa_guard(nb)
        # positions: the stack's first program (PosSync) copies the rows' S_POS (advanced by the head, -1 = idle)
        # into the QSA / GDN position tensor: no host write per step
        self.ds.replay(blocking=False)
        k = self.out_i % NOUT
        self.out_i += 1
        self.copier.copy(st.decode.t, self.out_bufs[k], self.out_tbl, 64, 64, 64)  # rows -> step N's output buffer
        rd = None
        if sampling is not None and ASYNC_READ:
            # the read of step N's output is queued right behind step N (before step N + 1's replay): read_tokens waits
            # on its event while step N + 1 runs. A blocking read in read_tokens would queue behind N + 1, and the device
            # would idle through the read plus the host's work between the read and step N + 2's submit
            rd = (self.out_bufs[k].cpu(blocking=False), ttnn.record_event(self.mesh, 0))
        active = [i for i in range(nb) if self.pos[i] >= 0]
        for i in active:
            self.pos[i] += 1
        self.timing["decode_steps"] += 1
        return dict(k=k, nb=nb, active=active, rd=rd, logits=None if sampling is not None else self._logits(nb))

    def _qsa_guard(self, nb):
        """raise QsaCapacityError when this step's active rows exceed the current stack's QSA batch-sum limit"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import qsa_max_tile_rows, qsa_step_fits, qsa_tile_rows

        ds = self.ds
        if self.pos is None or ds is None:
            return
        nc = getattr(ds, "_qsa_nc", None)
        if nc is None:
            qnc = [len(h.qsa.cores) for L, h in ds.handles.items() if L in QSA_LAYERS and hasattr(h, "qsa")]
            nc = ds._qsa_nc = min(qnc) if qnc else 0
        if not nc:
            return
        pos = [int(p) for p in self.pos[: ds.B]]
        if qsa_step_fits(pos, ds.B, nc):
            return
        tr = sum(qsa_tile_rows(p + 1) for p in pos if p >= 0)
        rows = {i: p for i, p in enumerate(pos) if p >= 0}
        raise QsaCapacityError(
            f"QSA batch-sum limit: decode rows {rows} (bucket B={ds.B}, {nc} QSA cores) need {tr} compressed-key tile "
            f"rows, more than the stack admits (<= {qsa_max_tile_rows(ds.B, nc)} at full occupancy); the device would "
            f"return NaN for the whole step. Rows sharing prefix blocks count them once each (the pool counts them once)"
        )

    def _logits(self, nb):
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

        ttnn.synchronize_device(self.mesh)
        hd = self.ds.head.hd
        return torch.cat([HS.read_logits(hd, self.ds.B, c)[:nb] for c in range(4)], 1)

    def read_tokens(self, h) -> torch.Tensor:
        """sampled tokens [nb] of the step `h` (blocking read of its output buffer)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

        rd = h.get("rd")
        if rd is not None:  # the non-blocking read decode() queued behind this step
            ttnn.event_synchronize(rd[1])
            rows = ttnn.to_torch(ttnn.get_device_tensors(rd[0])[0]).to(torch.int64) & 0xFFFFFFFF
        else:
            rows = ttnn.to_torch(ttnn.get_device_tensors(self.out_bufs[h["k"]])[0]).to(torch.int64) & 0xFFFFFFFF
        return rows[: h["nb"], HS.S_TOK].clone()
