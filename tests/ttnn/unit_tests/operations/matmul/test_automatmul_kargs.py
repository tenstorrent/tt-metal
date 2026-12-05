# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Device-free check of every program automatmul builds, for the hang class of runtime-argument counts.

The op runs every program through ttnn.generic_op, whose program cache keys on the program (kernel sources,
compile-time args, defines, cores, CBs, semaphores) but not on the per-core runtime-argument counts. When two programs
with the same key give a core different numbers of runtime args, the second launch reuses the first one's
runtime-arg region: TT_FATAL "Index N is larger than runtime args size N" (or, past the check, kernels reading
another program's args), then a device hang. That can happen across weights, M, modes or epilogues in one process.

The test drives automatmul.matmul (and the BANDS variants directly) with a recording fake ttnn and fake tensors over
every mode and kernel set: BANDS with its variants (aside / onerect / swap ...), ROWS, the L1-sharded /
gather path (incl. L1-interleaved decode), 1D, 2D (incl. uneven splits), fused activations, SwiGLU, fp32 output, M = 1 ..
4096, DRAM / L1 / sharded I/O, strip-layout and plain ttnn weights (DRAM-sharded and interleaved). Then:
1. reach: every core gets more runtime args than the highest literal get_arg_val index of its kernel;
2. cache key: no two recorded programs with the same key differ in any kernel's per-core runtime-arg count;
3. multicast destinations: no activation sender multicasts to a rectangle with no destination other than itself
   (a non-loopback multicast needs one: the F3 fn M=8 hang, DESIGN.md §2.12).
No device needed. AMM_PKG=dir: check dir/automatmul instead of the tree's copy. AMM_KARGS_QUICK=1: fewer points."""
import importlib, importlib.util, itertools, math, os, re, sys, types
from pathlib import Path

import pytest


# tt-metal's root conftest has autouse fixtures that call into ttnn (graph report, default-device reset). This test
# swaps ttnn for a recording fake, so those fixtures would run against the fake; override them with no-ops here.
@pytest.fixture(autouse=True)
def ttnn_graph_report():
    yield


@pytest.fixture(autouse=True)
def reset_default_device():
    yield

HERE = Path(__file__).resolve()
AMM_DIR = (Path(os.environ["AMM_PKG"]) / "automatmul") if os.environ.get("AMM_PKG") else \
    HERE.parents[5] / "ttnn" / "ttnn" / "_experimental" / "automatmul"
# The op is C++ (ttnn/cpp/ttnn/operations/experimental/automatmul); its Python implementation stays in _pyref as the
# parity reference, whose builders this test drives. The C++ factories build these same programs (cpp-op/parity:
# 16324 / 16324 identical, runtime args included), and the C++ launch keys its program cache on every non-io runtime
# arg (LaunchSpec::hash), so the hazard checked here cannot reach the C++ path through a shared key.
if (AMM_DIR / "_pyref" / "__init__.py").exists():
    AMM_DIR = AMM_DIR / "_pyref"
QUICK = os.environ.get("AMM_KARGS_QUICK") == "1"


# ------------------------------------------------------------------------------------------------- recording fake ttnn
class _Rec:
    """A descriptor or any other object the builders construct: records its constructor arguments."""

    def __init__(self, *a, **k):
        self.a, self.k = a, k

    def __getattr__(self, n):
        if n in ("a", "k"):
            raise AttributeError(n)
        if n in self.k:
            return self.k[n]
        return _Rec()

    def __call__(self, *a, **k):
        return _Rec()


class _Enum:
    def __init__(self, name):
        self._n = name

    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        return f"{self._n}.{a}"


class _CoreCoord:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _CoreRange:
    def __init__(self, a, b):
        self.start, self.end = a, b
        self.a, self.b = a, b


class _CoreRangeSet:
    def __init__(self, rs):
        self.rs = sorted(rs, key=lambda r: (r.start.y, r.start.x)) if isinstance(rs, (set, frozenset)) else list(rs)

    def ranges(self):
        return self.rs

    def num_cores(self):
        return sum((r.end.x - r.start.x + 1) * (r.end.y - r.start.y + 1) for r in self.rs)

    def bounding_box(self):
        return _CoreRange(_CoreCoord(min(r.start.x for r in self.rs), min(r.start.y for r in self.rs)),
                          _CoreCoord(max(r.end.x for r in self.rs), max(r.end.y for r in self.rs)))


class _RuntimeArgs(dict):
    def __getitem__(self, x):
        return self.setdefault(x, {})


TML = _Enum("TensorMemoryLayout")
BT = _Enum("BufferType")


def _mc(layout, bt, ss=None):
    return types.SimpleNamespace(memory_layout=layout, buffer_type=bt, shard_spec=ss)


class _Tensor:
    _addr = [1 << 22]

    def __init__(self, shape, dtype="bfloat16", mc=None, th=32):
        self.shape = list(shape)
        self.padded_shape = list(shape[:-2]) + [-(-shape[-2] // th) * th, -(-shape[-1] // 32) * 32]
        self.dtype, self.layout = dtype, "Layout.TILE"
        self.tile = types.SimpleNamespace(tile_shape=[th, 32])
        self._mc = mc or _mc(TML.INTERLEAVED, BT.DRAM)
        _Tensor._addr[0] += 1 << 20
        self._a = _Tensor._addr[0]

    def memory_config(self):
        return self._mc

    def buffer_address(self):
        return self._a

    def device(self):
        return DEV


class _Spec:
    def __init__(self, shape, dtype, layout, *rest, buffer_type=None, tile=None):
        self.shape, self.dtype = list(shape), dtype
        if rest:  # (memory_layout, shard_spec, buffer_type, tile)
            self.mc = _mc(rest[0], rest[2], rest[1])
            tile = rest[3]
        else:
            self.mc = _mc(TML.INTERLEAVED, buffer_type)
        self.th = tile.tile_shape[0]


# AMM_KARGS_GX=12: a Blackhole Galaxy chip's 12 x 10 grid (GLX, 2026-11-27: translated x 1-7, 10-14; the same bank
# anchors, probed on bh-glx-110-a07u02 chip 0); default the p300c 11 x 10
GX = int(os.environ.get("AMM_KARGS_GX", "11"))


class _Dev:
    def compute_with_storage_grid_size(self):
        return types.SimpleNamespace(x=GX, y=10)


DEV = _Dev()
# Blackhole p300c: logical (x, y) -> NoC0 = NoC1 translated coordinates, and tt-metal's DRAM bank anchors
CO = {(x, y): (x + 1 if x < 7 else x + 3, y + 2, x + 1 if x < 7 else x + 3, y + 2) for x in range(GX) for y in range(10)}
ANCHORS = [(0, 9), (0, 0), (0, 7), (0, 3), (7, 9), (7, 1), (7, 6), (7, 4)]
PROGS = []  # every ProgramDescriptor passed to generic_op: (label, program)
ASSERTS = []  # builder assertions: (label, message); plan=... labels are automatmul.matmul calls
LABEL = [""]


def _fake_ttnn():
    tt = types.ModuleType("ttnn")
    tt.__getattr__ = lambda n: _Rec()
    tt.CoreRange, tt.CoreRangeSet, tt.CoreCoord, tt.RuntimeArgs = _CoreRange, _CoreRangeSet, _CoreCoord, _RuntimeArgs
    for n in ("KernelDescriptor", "CBDescriptor", "CBFormatDescriptor", "SemaphoreDescriptor", "ProgramDescriptor",
              "DataMovementConfigDescriptor", "ComputeConfigDescriptor", "UnaryWithParam", "TileDescriptor"):
        setattr(tt, n, type(n, (_Rec,), {}))
    tt.KernelDescriptor.SourceType = _Enum("SourceType")
    tt.bfloat16, tt.bfloat8_b, tt.bfloat4_b, tt.float32, tt.uint32 = "bfloat16", "bfloat8_b", "bfloat4_b", "float32", "uint32"
    tt.TILE_LAYOUT, tt.ROW_MAJOR_LAYOUT = "Layout.TILE", "Layout.ROW_MAJOR"
    for n in ("MathFidelity", "NOC", "DataMovementProcessor", "UnpackToDestMode", "ShardOrientation", "UnaryOpType"):
        setattr(tt, n, _Enum(n))
    tt.TensorMemoryLayout, tt.BufferType = TML, BT
    tt.Tensor = _Tensor
    tt.MemoryConfig = lambda layout, bt, ss=None: _mc(layout, bt, ss)
    tt.ShardSpec = lambda grid, shape, orient: types.SimpleNamespace(grid=grid, shape=tuple(shape), orientation=orient)
    tt.DRAM_MEMORY_CONFIG = _mc(TML.INTERLEAVED, BT.DRAM)
    tt.L1_MEMORY_CONFIG = _mc(TML.INTERLEAVED, BT.L1)
    tt.L1_WIDTH_SHARDED_MEMORY_CONFIG = _mc(TML.WIDTH_SHARDED, BT.L1)
    tt.Shape = lambda s: list(s)
    tt.Tile = lambda s: types.SimpleNamespace(tile_shape=list(s))
    tt.TensorSpec = _Spec
    tt.allocate_tensor_on_device = lambda spec, dev: _Tensor(spec.shape, spec.dtype, spec.mc, spec.th)
    tt.to_memory_config = lambda t, mc: _Tensor(t.shape, t.dtype, mc, t.tile.tile_shape[0])
    tt.deallocate = lambda *a, **k: None
    tt.copy = lambda *a, **k: None
    tt.get_memory_view = lambda dev, bt: types.SimpleNamespace(block_table=[], total_bytes_per_bank=1536 * 1024,
                                                               num_banks=110 if bt == BT.L1 else 8)
    tt.device = types.SimpleNamespace(
        get_optimal_dram_bank_to_logical_worker_assignment=lambda dev, noc: [_CoreCoord(x, y) for x, y in ANCHORS])

    class _TAA:
        def __init__(self, t):
            pass

        def get_compile_time_args(self):
            return [0, 0]

    tt.TensorAccessorArgs = _TAA
    tt.generic_op = lambda tensors, prog: PROGS.append((LABEL[0], prog))
    return tt


@pytest.fixture(scope="module")
def amm():
    saved = sys.modules.get("ttnn")
    fake = _fake_ttnn()
    try:
        import torch  # noqa: F401  (imported, unused, by the raw-weight wrappers)
    except ImportError:
        sys.modules["torch"] = types.ModuleType("torch")
    sys.modules["ttnn"] = fake
    name = "_amm_kargs"
    no_tables = None
    try:
        spec = importlib.util.spec_from_file_location(name, AMM_DIR / "__init__.py", submodule_search_locations=[str(AMM_DIR)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[name] = pkg
        spec.loader.exec_module(pkg)
        for m in ("_hw", "_bands", "_mm2d", "_l1s", "_rowsmode", "_mode1d", "_cost_bands", "_cost2d"):
            mod = importlib.import_module(f"{name}.{m}")
            if hasattr(mod, "probe_coords"):
                mod.probe_coords = lambda dev: CO
        hw = importlib.import_module(f"{name}._hw")
        hw._COORDS[id(DEV)] = CO
        # the arg-table launch (_dispatch, O1) moves per-core args into L1 tables on a device; here the programs are
        # checked as built (their per-core args are what the table rows hold), so launch them unconverted
        if (AMM_DIR / "_debug.py").exists():
            no_tables = importlib.import_module(f"{name}._debug").force(ARGTAB=0)
            no_tables.__enter__()
        elif (AMM_DIR / "_dispatch.py").exists():  # an older tree (AMM_PKG): the import-time switch
            importlib.import_module(f"{name}._dispatch").ENABLED = False
        l1s = importlib.import_module(f"{name}._l1s")
        for bt in (BT.L1, BT.DRAM):
            l1s._DUMMY[(id(DEV), bt)] = _Tensor([32, 32], mc=_mc(TML.INTERLEAVED, bt))
        yield pkg  # the fake stays installed while this module's tests run (the builders import ttnn lazily too)
    finally:
        if no_tables is not None:
            no_tables.__exit__(None, None, None)
        if saved is not None:
            sys.modules["ttnn"] = saved
        else:
            sys.modules.pop("ttnn", None)
        for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[k]


# --------------------------------------------------------------------------------------------------------- weights
def _strip_weight(amm, K, N, dt, fid, pairs=False):
    """AutoMatmulWeight in the strip layout, as prepare_weight builds it, without torch / a device."""
    B = importlib.import_module(amm.__name__ + "._bands")
    w = object.__new__(B.AutoMatmulWeight)
    w.device, w.pairs, w.n_half = DEV, pairs, (N // 2 if pairs else None)
    w.layout_kind, w.k_order_kind, w.num_devices = "strips", "natural", 1
    w.K, w.N, w.Kt, w.Nt = K, N, K // 32, math.ceil(N / 32)
    w.wdtype, w.fidelity, w.tb = dt, fid, B.TB[dt]
    widths = w._widths(w.Nt)
    c0s, c0 = {}, 0
    for j in range(B.STRIPS_PER_BANK):
        for b in range(B.NUM_BANKS):
            c0s[(b, j)] = c0
            c0 += widths[b][j]
    w.strips, bank_tiles = [], []
    for b in range(B.NUM_BANKS):
        off = 0
        for j in range(B.STRIPS_PER_BANK):
            w.strips.append(B.Strip(b, j, widths[b][j], c0s[(b, j)], off))
            off += widths[b][j] * w.Kt
        bank_tiles.append(off)
    w.k_order()
    w.W = _Tensor([1, 1, B.NUM_BANKS * max(bank_tiles) * 32, 32], dt, _mc(TML.HEIGHT_SHARDED, BT.DRAM))
    w.weight_bytes, w.bank_bytes_max = w.Kt * w.Nt * w.tb, max(bank_tiles) * w.tb
    w._finish_init(DEV)
    return w


def _raw_weight(K, N, dt, kind):
    if kind == "dram_sharded":
        Wb = -(-N // 256)
        grid = _CoreRangeSet([_CoreRange(_CoreCoord(0, 0), _CoreCoord(7, 0))])
        ss = types.SimpleNamespace(grid=grid, shape=(K, Wb * 32), orientation="ShardOrientation.ROW_MAJOR")
        t = _Tensor([1, 1, K, 8 * Wb * 32], dt, _mc(TML.WIDTH_SHARDED, BT.DRAM, ss))
        t.shape = [1, 1, K, N]
        return t
    return _Tensor([1, 1, K, N], dt, _mc(TML.INTERLEAVED, BT.DRAM))


# ------------------------------------------------------------------------------------------------------ the sweep
SHAPES = [  # (K, N, weight dtype, fidelity, kind)
    (2560, 256, "bfloat8_b", "HiFi2", "strips"),     # qsa_kv: narrow N (2D one tile per core at M=64, ROWS)
    (5120, 1024, "bfloat8_b", "HiFi4", "strips"),    # the 27B drafter-q shape (L1-interleaved decode)
    (4096, 2048, "bfloat16", "HiFi2", "strips"),
    (16384, 1024, "bfloat8_b", "LoFi", "strips"),    # long K: K-split BANDS
    (2048, 4096, "bfloat4_b", "LoFi", "strips"),
    (2560, 3072, "bfloat8_b", "HiFi2", "swiglu"),    # paired weight
    (2560, 320, "bfloat8_b", "HiFi2", "swiglu"),     # Flash-Next shared-expert gate | up: 5 pair strips, so a BANDS
                                                     # "aside" plan has a side group of one member (the fn M=8 hang)
    (2560, 1024, "bfloat8_b", "HiFi2", "dram_sharded"),
    (2048, 2048, "bfloat8_b", "HiFi2", "interleaved"),
]
# families that share K, dtype and fidelity but differ in N: their plans can share kernels and compile-time args
# (same per-core block sizes) while the per-core strip segments, core counts or bands differ
FAMILIES = [(2560, n, "bfloat8_b", "HiFi2", "strips") for n in (896, 1024, 1056, 1088, 1280, 1536, 2048, 2560)] + \
           [(5120, n, "bfloat8_b", "HiFi4", "strips") for n in (1024, 1152, 1280, 2048)] + \
           [(4096, n, "bfloat16", "HiFi2", "strips") for n in (1024, 1536, 2048)]
FAMILY_MS = [1, 8, 32, 64, 128, 256, 512, 1024, 2048]
MS = [1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096] if not QUICK else [8, 32, 128, 1024]
EPIS = [(None, None), ("silu", None), ("gelu", "float32"), ("relu", None)] if not QUICK else [(None, None), ("silu", "float32")]


def _io_cases(amm, w, M):
    """(label, input tensor, output kwargs) for one M: DRAM / L1 interleaved, L1 width-sharded input, sharded output"""
    th_s = [32] + ([8, 16] if M <= 16 else [])
    out = []
    for th in th_s:
        for ib, ob in ((BT.DRAM, BT.DRAM), (BT.L1, BT.L1), (BT.L1, BT.DRAM), (BT.DRAM, BT.L1)):
            out.append((f"th{th} in {ib} out {ob}", _Tensor([1, 1, M, w.K], mc=_mc(TML.INTERLEAVED, ib), th=th),
                        dict(memory_config=_mc(TML.INTERLEAVED, ob))))
        # L1 width-sharded input over 8 cores (decode-sized M), interleaved and derived width-sharded outputs
        if M <= 128 and w.K % 256 == 0:
            grid = _CoreRangeSet([_CoreRange(_CoreCoord(0, 0), _CoreCoord(7, 0))])
            ss = types.SimpleNamespace(grid=grid, shape=(-(-M // th) * th, w.K // 8), orientation="ShardOrientation.ROW_MAJOR")
            a = _Tensor([1, 1, M, w.K], mc=_mc(TML.WIDTH_SHARDED, BT.L1, ss), th=th)
            out.append((f"th{th} in L1-ws out DRAM", a, dict(memory_config=_mc(TML.INTERLEAVED, BT.DRAM))))
            out.append((f"th{th} in L1-ws out L1-ws", a, dict(memory_config=_mc(TML.WIDTH_SHARDED, BT.L1))))
    return out


def _calls(amm, w, M, label, a, okw, act, odt):
    """automatmul.matmul with every forced plan, plus every BANDS (P, cs, ks, variant) built directly"""
    kw = dict(okw, activation=act, dtype=odt)
    plans = [None, "2D", "BANDS", "ROWS", "1D", "gather"]  # pull-relay ("gather:pr=...") removed 2026-11-18
    for pl in plans:
        LABEL[0] = f"{label} M={M} plan={pl} act={act} odt={odt}"
        try:
            amm.matmul(a, w, plan=pl, **kw)
        except (ValueError, NotImplementedError):
            pass  # infeasible for this M / I/O
        except AssertionError as e:
            ASSERTS.append((LABEL[0], repr(e)[:200]))
    # every BANDS variant at its own (P, cs, ks): what the planner may pick, built as the op builds it
    if a.memory_config().memory_layout != TML.INTERLEAVED or M > 512:
        return
    th = a.tile.tile_shape[0]
    io = (a.memory_config().buffer_type == BT.L1, okw["memory_config"].buffer_type == BT.L1)
    B = importlib.import_module(amm.__name__ + "._bands")
    w.act, w.odt = amm._hw.act_variant(amm._hw.act_key(act), amm._hw.odt_name(odt) if odt else "bf16"), \
        (amm._hw.odt_name(odt) if odt else "bf16")
    for P in range(1, w.g.y + 1):
        for cs in B.CS_CHOICES:
            # every K split the planner prices (QKV: the divisors of Kt up to the grid rows)
            for ks in ((B.ks_choices(w.Kt, w.g.y) if hasattr(B, "ks_choices") else B.KS_CHOICES) if P == 1 else (1,)):
                if w.Kt % ks:
                    continue
                try:
                    vs = w.variants(P, cs, ks)
                except (ValueError, AssertionError):
                    continue
                for v in vs:
                    try:
                        p = w.estimate5(M, P, th, cs, ks, io, variant=v)
                    except (ValueError, AssertionError):
                        p = None
                    if p is None or p.tile_h != th:
                        continue
                    LABEL[0] = f"{label} M={M} BANDS P{P}c{cs}k{ks} {v} act={act}"
                    o = amm._bands.ttnn.allocate_tensor_on_device(w.output_spec(a, p, okw["memory_config"]), DEV)
                    try:
                        w.run(a, M, p, o)
                    except (ValueError, NotImplementedError):
                        pass
                    except AssertionError as e:
                        ASSERTS.append((LABEL[0], repr(e)[:200]))


@pytest.fixture(scope="module")
def recorded(amm):
    PROGS.clear()
    for K, N, dt, fid, kind in SHAPES:
        if kind in ("strips", "swiglu"):
            w = _strip_weight(amm, K, N, dt, fid, pairs=kind == "swiglu")
        else:
            w = _raw_weight(K, N, dt, kind)
        epis = [("swiglu", None), ("swiglu", "float32")] if kind == "swiglu" else EPIS
        for M in MS:
            if M >= 2048 and K * N > 2560 * 2048 and not QUICK:
                ms_ok = M == 2048  # the largest shapes: one prefill M (planner time)
                if not ms_ok:
                    continue
            ww = w if kind in ("strips", "swiglu") else w
            for label, a, okw in _io_cases(amm, ww if not isinstance(ww, _Tensor) else
                                           types.SimpleNamespace(K=K), M):
                for act, odt in epis:
                    odt_t = None if odt is None else odt
                    _calls(amm, ww, M, f"{K}x{N} {dt} {fid} {kind} {label}", a, okw, act, odt_t) \
                        if not isinstance(ww, _Tensor) else _raw_calls(amm, ww, M, f"{K}x{N} {dt} {kind} {label}", a,
                                                                        okw, act, odt_t)
    for K, N, dt, fid, kind in FAMILIES:
        w = _strip_weight(amm, K, N, dt, fid)
        for M in FAMILY_MS:
            for ib, ob in ((BT.DRAM, BT.DRAM), (BT.L1, BT.L1)):
                a = _Tensor([1, 1, M, K], mc=_mc(TML.INTERLEAVED, ib))
                okw = dict(memory_config=_mc(TML.INTERLEAVED, ob))
                for pl in (None, "2D", "BANDS", "ROWS", "1D", "gather"):
                    LABEL[0] = f"family {K}x{N} {dt} {fid} M={M} in {ib} out {ob} plan={pl}"
                    try:
                        amm.matmul(a, w, plan=pl, **okw)
                    except (ValueError, NotImplementedError):
                        pass
                    except AssertionError as e:
                        ASSERTS.append((LABEL[0], repr(e)[:200]))
    return list(PROGS)


def _raw_calls(amm, t, M, label, a, okw, act, odt):
    for pl in (None, "2D", "BANDS", "ROWS"):
        LABEL[0] = f"{label} M={M} plan={pl} act={act}"
        try:
            amm.matmul(a, t, plan=pl, activation=act, dtype=odt, **okw)
        except (ValueError, NotImplementedError):
            pass
        except AssertionError as e:
            ASSERTS.append((LABEL[0], repr(e)[:200]))


# ----------------------------------------------------------------------------------------------------------- checks
ARG = re.compile(r"get_arg_val<\s*uint32_t\s*>\(\s*(\d+)\s*\)")
_LIT = {}


def _src(k):
    return str(k.k.get("kernel_source"))


def _active_text(text, defined):
    """the source lines a kernel build with these defines compiles: #ifdef / #ifndef / #else / #endif honoured (an #if
    expression is taken as compiled, the conservative side)"""
    out, stack = [], []
    for line in text.split("\n"):
        t = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef)\s+(\w+)", t)
        if m:
            stack.append([(m.group(2) in defined) == (m.group(1) == "ifdef"), True])
            continue
        if re.match(r"#\s*if\b", t):
            stack.append([True, False])
            continue
        if re.match(r"#\s*else\b", t) and stack:
            if stack[-1][1]:
                stack[-1][0] = not stack[-1][0]
            continue
        if re.match(r"#\s*endif\b", t) and stack:
            stack.pop()
            continue
        if all(on for on, _ in stack):
            out.append(line)
    return "\n".join(out)


def _lit_max(src, defines=()):
    key = (src, tuple(sorted(defines)))
    if key not in _LIT:
        _LIT[key] = (max([int(m) for m in ARG.findall(_active_text(Path(src).read_text(), set(defines)))] or [-1])
                     if os.path.exists(src) else -1)
    return _LIT[key]


def _per_core(k):
    rt = k.k.get("runtime_args") or {}
    return {(x, y): v for x, col in rt.items() for y, v in col.items()}


def _freeze(o):
    if isinstance(o, _Rec):
        return (type(o).__name__, _freeze(o.a), tuple((n, _freeze(v)) for n, v in sorted(o.k.items()) if n != "runtime_args"))
    if isinstance(o, _CoreRangeSet):
        return tuple((r.start.x, r.start.y, r.end.x, r.end.y) for r in o.rs)
    if isinstance(o, _CoreRange):
        return (o.start.x, o.start.y, o.end.x, o.end.y)
    if isinstance(o, _CoreCoord):
        return (o.x, o.y)
    if isinstance(o, (list, tuple)):
        return tuple(_freeze(v) for v in o)
    if isinstance(o, dict):
        return tuple((k, _freeze(v)) for k, v in sorted(o.items(), key=lambda kv: str(kv[0])))
    if isinstance(o, types.SimpleNamespace):
        return _freeze(vars(o))
    return o if isinstance(o, (int, float, str, bool, type(None))) else repr(o)


def test_no_builder_assertion(recorded):
    """automatmul.matmul never trips a builder assertion (BANDS variants built directly that the planner would not
    pick are listed, not failed)"""
    calls = [x for x in ASSERTS if " plan=" in x[0]]
    direct = [x for x in ASSERTS if " plan=" not in x[0]]
    print(f"builder assertions: {len(calls)} in matmul calls, {len(direct)} in directly built BANDS variants")
    for x in (calls + direct)[:10]:
        print("   ", x)
    # the planner (estimate5 -> _cost_bands.build) prices only layouts program5 can build (wstream partner slots,
    # _bands.buildable_layout), so no forced or picked plan reaches a builder assertion
    assert not calls and not direct, f"{len(calls) + len(direct)} builds hit a builder assertion, e.g. {(calls + direct)[:4]}"


def test_sweep_covers_every_mode(recorded):
    kinds = {}
    for label, prog in recorded:
        for k in prog.k["kernels"]:
            n = os.path.basename(_src(k))
            kinds[n] = kinds.get(n, 0) + 1
    print(f"{len(recorded)} programs; kernels: {sorted(kinds.items())}")
    modes = {}
    for label, prog in recorded:
        m = re.search(r"plan=(\S+)|(BANDS P\d+c\d+k\d+)", label)
        key = (m.group(1) or "BANDS-variant") if m else "?"
        modes[key] = modes.get(key, 0) + 1
    print("programs by forced plan:", sorted(modes.items()))
    for key in ("None", "2D", "BANDS", "ROWS", "1D", "gather", "BANDS-variant"):
        assert modes.get(key, 0) > 0, f"no program built with plan {key}"
    for n in ("mm2d_in1_sender_writer.cpp", "mm2d_in0_sender.cpp", "astream_out.cpp", "wstream.cpp", "l1s_astream.cpp",
              "compute.cpp", "mm2d_compute.cpp"):
        assert kinds.get(n, 0) > 0, f"no program with {n}"


def test_runtime_arg_reach(recorded):
    bad = []
    for label, prog in recorded:
        for k in prog.k["kernels"]:
            d = k.k.get("defines") or []
            d = list(d.keys()) if hasattr(d, "keys") else [x[0] if isinstance(x, (list, tuple)) else x for x in d]
            hi = _lit_max(_src(k), d)  # (define-aware: an #ifdef-ed read only counts when its define is set)
            for core, args in _per_core(k).items():
                if len(args) <= hi:
                    bad.append((label, os.path.basename(_src(k)), core, len(args), hi))
    assert not bad, f"{len(bad)} cores short of runtime args, e.g. {bad[:5]}"


def _check_keys(recorded, keyf):
    """-> (pairs with the same key and different per-core runtime-arg counts, keys shared by different calls)"""
    seen, bad, shared = {}, [], set()
    for label, prog in recorded:
        key = keyf(prog)
        counts = tuple(tuple(sorted((c, len(a)) for c, a in _per_core(k).items())) for k in prog.k["kernels"])
        if key in seen:
            if seen[key][2] is not prog:  # another program object (not the op's own cache reused)
                shared.add(key)
            if seen[key][1] != counts:
                prev_label, prev, _ = seen[key]
                diff = [os.path.basename(_src(k)) for k, a, b in zip(prog.k["kernels"], prev, counts) if a != b]
                bad.append((prev_label, label, diff))
        else:
            seen[key] = (label, counts, prog)
    return bad, shared, len(seen)


def test_cache_key_check_detects(recorded):
    """the check itself: a copy of a program that shares its key with another call, one core given one more arg"""
    bad, shared, n = _check_keys(recorded, _freeze)
    print(f"{n} distinct program keys, {len(shared)} shared by different calls (M, N, I/O, plan or epilogue)")
    assert shared, "the sweep has no program key shared by two calls: it cannot catch a count mismatch"
    label, prog = next((l, p) for l, p in recorded if _freeze(p) in shared)
    ks, done = [], False
    for k in prog.k["kernels"]:
        kk = type(k)(*k.a, **k.k)
        if not done and _per_core(k):
            rt = _RuntimeArgs()
            for x, col in k.k["runtime_args"].items():
                for y, v in col.items():
                    rt[x][y] = list(v) + ([0] if not done else [])
                    done = True
            kk.k["runtime_args"] = rt
        ks.append(kk)
    p2 = type(prog)(*prog.a, **dict(prog.k, kernels=ks))
    bad2, _, _ = _check_keys(list(recorded) + [("injected", p2)], _freeze)
    assert len(bad2) == len(bad) + 1


def test_runtime_arg_cache_key(recorded):
    seen, bad = {}, []
    for label, prog in recorded:
        key = _freeze(prog)
        counts = tuple(tuple(sorted((c, len(a)) for c, a in _per_core(k).items())) for k in prog.k["kernels"])
        if key in seen:
            if seen[key][1] != counts:
                prev_label, prev = seen[key]
                diff = [os.path.basename(_src(k)) for k, a, b in zip(prog.k["kernels"], prev, counts) if a != b]
                bad.append((prev_label, label, diff))
        else:
            seen[key] = (label, counts)
    assert not bad, f"{len(bad)} same-key program pairs with different runtime-arg counts, e.g. {bad[:4]}"


def test_runtime_arg_cache_key_kernels_only(recorded):
    """the same check under a looser key (the kernels alone: sources, compile-time args, defines, cores, configs; CBs
    and semaphores ignored), so it holds whatever else the program hash may leave out"""
    seen, bad = {}, []
    for label, prog in recorded:
        key = tuple(_freeze(k) for k in prog.k["kernels"])
        counts = tuple(tuple(sorted((c, len(a)) for c, a in _per_core(k).items())) for k in prog.k["kernels"])
        if key in seen:
            if seen[key][1] != counts:
                prev_label, prev = seen[key]
                diff = [os.path.basename(_src(k)) for k, a, b in zip(prog.k["kernels"], prev, counts) if a != b]
                bad.append((prev_label, label, diff))
        else:
            seen[key] = (label, counts)
    assert not bad, f"{len(bad)} same-kernel program pairs with different runtime-arg counts, e.g. {bad[:4]}"


# activation-stream kernels: runtime args 0 role, 7 S, 8 my sender index, 13 + 5 r .. 17 + 5 r rectangle r
# (x0, y0, x1, y1, destinations), 23 rectangles, 24 receivers (members - 1); mlp_astream.cpp holds two phases, the
# second from define AMM_RT_B
_MC_KERNELS = ("astream_out.cpp", "l1s_astream.cpp", "mlp_astream.cpp")


def _phase_bases(k):
    d = k.k.get("defines") or []
    d = dict(d.items() if hasattr(d, "items") else d)
    return [0] + ([int(d["AMM_RT_B"])] if "AMM_RT_B" in d else [])


def test_no_zero_destination_multicast(recorded):
    """every activation sender's multicast rectangles have at least one destination besides the sender. A rectangle
    holding only its sender (a BANDS "aside" side group of one member) is left out by _bands.mc_rect_args; before
    that fix the fn gate | up P1 c2 aside plan multicast to 0 destinations and hung the die (F3, 2026-11-24)."""
    bad, lone = [], 0
    for label, prog in recorded:
        for k in prog.k["kernels"]:
            if os.path.basename(_src(k)) not in _MC_KERNELS:
                continue
            for core, args in _per_core(k).items():
                args = [int(v) for v in args]
                for b in _phase_bases(k):
                    if len(args) < b + 25 or args[b] == 0:
                        continue
                    S, me, nrect, nrecv = args[b + 7], args[b + 8], args[b + 23], args[b + 24]
                    if me >= S:
                        continue
                    lone += int(nrecv == 0 and S == 1)
                    for r in range(nrect):
                        if args[b + 17 + 5 * r] == 0:
                            bad.append((label, os.path.basename(_src(k)), core, r))
    print(f"senders of one-member groups (their own-rectangle multicast left out): {lone}")
    assert not bad, f"{len(bad)} multicasts to a rectangle with no destination, e.g. {bad[:4]}"
    assert lone > 0, "the sweep built no one-member sender group: the zero-destination case is not exercised"
