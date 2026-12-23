# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kernel keys for the matmul family (static: no ttnn / torch import).

``kernel_key(record)`` predicts the program factory a tier-1 inventory record (see ../SCHEMA.md) runs, plus the
properties that pick kernel sources / code-path defines. Two records with the same key run the same factory with the
same kernel sources and the same code-path defines; numeric compile-time args (block sizes, tile counts) are left out.

``shrink(record)`` returns a smaller record with the same key: it searches a small parameter space per factory (tile
counts, shard grids, program-config numbers), rebuilds the record and keeps the cheapest candidate whose key matches.

Modelled device: Quasar on tt-sim -- compute grid 8x4, DRAM shards on 2 of the 4 DRAM banks
(tt_metal/soc_descriptors/quasar_32_arch.yaml) and 3+ MB of L1 (so the auto picker's per-core factor is
always 16). Selection logic is cited in matmul.md.
"""

from __future__ import annotations

import copy
import itertools
import math

# --------------------------------------------------------------------------------------------------------------------
# Device model
# --------------------------------------------------------------------------------------------------------------------
DEVICE_GRID = (8, 4)  # tt-sim Quasar compute_with_storage_grid_size (x cols, y rows)
MAX_X, MAX_Y = 8, 4
NUM_DRAM_BANKS = 2  # banks a shrunk DRAM shard grid uses, of quasar_32_arch.yaml's 4
PER_CORE_FACTOR = 16  # get_per_core_factor(): 16x16 tiles always fit Quasar L1 (matmul_program_config.cpp:47)
TILE = 32
BLOCK_FLOATS = ("BFLOAT8_B", "BFLOAT4_B")
MX_DTYPE = "MXFP8_E4M3"  # ttnn.mxfp8_e4m3 (LLK MxFp8P): the shrink replacement for block-float operands
MX_DTYPES = ("MXFP8_E4M3", "MXFP8_E5M2", "MXFP6_E2M3", "MXFP6_E3M2", "MXFP4", "MXINT8", "MXINT4")

OPS = [
    "ttnn.matmul",
    "ttnn.linear",
    "ttnn.experimental.quasar.matmul",
    "ttnn.experimental.quasar.linear",
    "ttnn.experimental.minimal_matmul",
    "ttnn.experimental.minimal_matmul_split",
    "ttnn.experimental.dit_minimal_matmul_addcmul_fused",
    "ttnn.sparse_matmul",
]

_INTERLEAVED_DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}


class _Unresolved(Exception):
    pass


class _NoShrink(Exception):
    pass


# --------------------------------------------------------------------------------------------------------------------
# Record access
# --------------------------------------------------------------------------------------------------------------------
_POSITIONAL = {
    "ttnn.matmul": ["input_tensor_a", "input_tensor_b"],
    "ttnn.linear": ["input_tensor_a", "input_tensor_b"],
    "ttnn.experimental.quasar.matmul": ["input_tensor_a", "input_tensor_b"],
    "ttnn.experimental.quasar.linear": ["input_tensor_a", "input_tensor_b"],
    "ttnn.experimental.minimal_matmul": [
        "input_tensor",
        "weight_tensor",
        "bias_tensor",
        "fused_activation",
        "config",
        "memory_config",
        "dtype",
        "compute_kernel_config",
        "fuse_swiglu",
    ],
    "ttnn.experimental.minimal_matmul_split": [
        "input_tensor",
        "weight_tensor",
        "chunks",
        "dim",
        "bias_tensor",
        "fused_activation",
        "config",
        "memory_config",
        "dtype",
        "compute_kernel_config",
        "fuse_swiglu",
    ],
    "ttnn.experimental.dit_minimal_matmul_addcmul_fused": [
        "matmul_input_tensor",
        "matmul_weight_tensor",
        "scalar",
        "addcmul_input_tensor1",
        "addcmul_input_tensor2",
        "bias_tensor",
        "config",
        "memory_config",
        "dtype",
        "compute_kernel_config",
    ],
    "ttnn.sparse_matmul": [
        "input_tensor_a",
        "input_tensor_b",
        "sparsity",
        "program_config",
        "nnz",
        "is_input_a_sparse",
        "is_input_b_sparse",
        "memory_config",
        "dtype",
        "compute_kernel_config",
    ],
}


def _has_expr(v):
    if isinstance(v, dict):
        if v.get("k") == "expr":
            return True
        return any(_has_expr(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return any(_has_expr(x) for x in v)
    return False


def _slot(rec, name):
    """(container, key) of a named argument (kwargs first, then positional), or None."""
    kw = rec.get("kwargs") or {}
    if name in kw:
        return kw, name
    names = _POSITIONAL.get(rec["op"], [])
    if name in names:
        i = names.index(name)
        args = rec.get("args") or []
        if i < len(args):
            return args, i
    return None


def _raw(rec, name):
    s = _slot(rec, name)
    return None if s is None else s[0][s[1]]


def _lit(v):
    if isinstance(v, dict):
        k = v.get("k")
        if k in ("lit", "dtype", "layout", "acts"):
            return v.get("v")
        if k == "expr":
            raise _Unresolved(v.get("v"))
    return v


def _tensor(rec, name):
    v = _raw(rec, name)
    if v is None or (isinstance(v, dict) and v.get("k") == "lit" and v.get("v") is None):
        return None
    if isinstance(v, dict) and v.get("k") in ("t", "tlist"):
        return v
    raise _Unresolved(f"{name} is not a tensor spec: {v!r}")


def _cfg(rec, name):
    v = _raw(rec, name)
    if isinstance(v, dict) and v.get("k") == "cfg":
        return v
    if isinstance(v, dict) and "kind" in v and "fields" in v:
        return v
    return None


def _mem_kw(rec, name="memory_config"):
    v = _raw(rec, name)
    if isinstance(v, dict) and v.get("k") == "mem":
        return v
    if isinstance(v, dict) and "layout" in v and "buffer" in v:
        return v
    return None


def _act_name(v):
    """Normalise an activation encoding ('silu', ['silu'], 'UnaryOpType.SILU', {'op_type': ...}) to a lower-case name."""
    v = _lit(v)
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        if not v:
            return None
        v = v[0]
    if isinstance(v, dict):
        v = v.get("op_type") or v.get("name") or v.get("v")
        if v is None:
            return None
    s = str(v).strip().lower()
    for prefix in ("unaryoptype.", "ttnn.unaryoptype.", "ttnn."):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    s = s.split("(")[0].strip()
    return s or None


def _act_define(name):
    """Compute define a fused activation selects (matmul_multicore_reuse_mcast_2d_program_factory.cpp:657-662)."""
    if name is None:
        return None
    return "PACK_RELU" if name == "relu" else ("SFPU_ACTIVATION", name)


def _mem(t):
    m = t.get("mem") if t else None
    return m if m else dict(_INTERLEAVED_DRAM)


def _sharded(mem):
    return mem is not None and mem.get("layout", "INTERLEAVED") != "INTERLEAVED"


def _mem_class(mem):
    # Interleaved L1 vs DRAM selects no define (same accessor); sharded layouts do (IN0_SHARDED, IN1_SHARDED,
    # IN1_DRAM_WIDTH/HEIGHT_SHARDED, OUT_SHARDED, the block-sharded in0 sender source).
    if mem is None or mem.get("layout", "INTERLEAVED") == "INTERLEAVED":
        return ("INTERLEAVED",)
    return (mem.get("layout"), mem.get("buffer", "DRAM"))


def _grid_cores(mem):
    sh = (mem or {}).get("shard")
    if not sh:
        return 0
    return sum((r[2] - r[0] + 1) * (r[3] - r[1] + 1) for r in sh["grid"])


def _grid_bbox(mem):
    sh = (mem or {}).get("shard")
    if not sh:
        return (0, 0)
    xs = [r[0] for r in sh["grid"]] + [r[2] for r in sh["grid"]]
    ys = [r[1] for r in sh["grid"]] + [r[3] for r in sh["grid"]]
    return (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)


def _dtype_class(dt):
    if dt is None:
        return None
    if dt in ("BFLOAT16",) + BLOCK_FLOATS + MX_DTYPES:
        # bf16, block-float and MX run the same kernels: MX is unpacked to Float16_b in Src and packed back by the
        # packer (quasar matmul_device_operation.cpp:1100-1106), so the dtype is not a code-path property.
        return "bf"
    return dt


def _tiles(x):
    return max(1, -(-int(x) // TILE))


def _pad32(x):
    return _tiles(x) * TILE


def _prod(xs):
    p = 1
    for x in xs:
        p *= int(x)
    return p


def _ckc(rec, out_dtype):
    """(fp32_dest_acc_en, packer_l1_acc): explicit config fields, else the op defaults
    (create_matmul_attributes: default_fp32_acc = output fp32, default_l1_acc = !output fp32)."""
    c = _cfg(rec, "compute_kernel_config")
    if c is not None:
        f = c.get("fields") or {}
        return bool(_lit(f.get("fp32_dest_acc_en", False))), bool(_lit(f.get("packer_l1_acc", False)))
    is32 = out_dtype == "FLOAT32"
    return is32, not is32


# Properties computed but left out of the key: none of them changes the factory, a kernel source file or a
# compile-time define -- they are runtime args / numeric CTAs / extra instances of the same sources, or separate
# ops around the matmul (post-processed bias add, trailing unary).
_NOT_IN_KEY = frozenset(
    {
        "config",  # explicit vs auto: same factory either way
        "pad_M",
        "pad_N",  # partial last core row / column: runtime args (last_block_h/w)
        "out_multi_block",  # out_block vs per_core: numeric CTAs
        "k_multi_block",  # K block count: numeric (its define effect is captured by l1acc -> PACKER_L1_ACC)
        "k_unaligned",
        "k_padded",  # last-K-tile padding width: CTA (in0_last_ktile_w) / padded_K_tiles
        "in0_idle_senders",  # extra instances of the same in0 sender source
        "in0_shard_multi_block",  # numeric
        "padding_only_banks",
        "per_core_M_gt1",  # worker count / subblock choice (numeric)
        "bcast_batch",
        "in0_batched",
        "in1_batched",
        "fuse_batch",
        "in0_batched_rows",  # batch CTAs
        "transpose_mcast",  # core placement only
        "in0_column_offset",
        "untilize_out",  # CTAs
        "chunks_gt1",
        "ternary_b_bcast",  # N_chunks CTA / broadcast_ternary_b runtime arg
        "dtypes",  # MX/bfp/bf16 one class; FLOAT32 partials -> MM_PARTIALS_RELOAD_ALIAS is fp32_acc + bias
        "post_bias_add",
        "post_unary",  # separate ops (ttnn.add / unary_chain), not this program
    }
)
_MULTICORE_IS_SOURCE = {
    # multi_core decides whether a receiver kernel SOURCE is built; elsewhere it is just more instances
    "MatmulMultiCoreReuseMcast1DProgramFactory",
    "qsr::MatmulMultiCoreReuseMcast1DProgramFactory",
    "SparseMatmulMultiCoreReuseMcast1DProgramFactory",
    "SparseMatmulMultiCoreReuseMcast1DSpecFactory",
}


def _key(factory, items):
    keep = []
    for k, v in items:
        if k in _NOT_IN_KEY:
            continue
        if k == "multi_core" and factory not in _MULTICORE_IS_SOURCE:
            continue
        keep.append((k, v))
    return (factory,) + tuple(keep)


# --------------------------------------------------------------------------------------------------------------------
# ttnn.matmul / ttnn.linear (+ quasar fork)
# --------------------------------------------------------------------------------------------------------------------
class _MM:
    """Everything the matmul picker reads, from one record."""

    def __init__(self, rec):
        self.rec = rec
        self.op = rec["op"]
        self.fork = "qsr" if ".quasar." in self.op else "main"
        self.is_linear = self.op.endswith("linear")
        a = _tensor(rec, "input_tensor_a")
        b = _tensor(rec, "input_tensor_b")
        if a is None or b is None or a.get("k") != "t" or b.get("k") != "t":
            raise _Unresolved("missing matmul operands")
        self.a, self.b = a, b
        self.bias = _tensor(rec, "bias") if self.is_linear else None
        self.ta = bool(_lit(_raw(rec, "transpose_a")) or False)
        self.tb = bool(_lit(_raw(rec, "transpose_b")) or False)
        self.pc = _cfg(rec, "program_config")
        self.act = _act_name(_raw(rec, "activation"))
        cg = _lit(_raw(rec, "core_grid"))
        if isinstance(cg, dict):
            cg = (cg.get("x"), cg.get("y"))
        self.core_grid = tuple(cg) if cg else None
        self.out_mem = _mem_kw(rec) or dict(_INTERLEAVED_DRAM)
        dt = _lit(_raw(rec, "dtype"))
        self.out_dtype = dt or a["dtype"]
        self.fp32, self.l1acc = _ckc(rec, self.out_dtype)
        self.untilize_out = bool(self.pc and _lit(self.pc["fields"].get("untilize_out", False)))
        self.global_cb = _lit(_raw(rec, "global_cb")) is not None
        pipes = _lit(_raw(rec, "prefetcher_pipes"))
        self.prefetcher = bool(pipes)
        self.optional_out = _lit(_raw(rec, "optional_output_tensor")) is not None

        a_sh, b_sh = list(a["shape"]), list(b["shape"])
        if len(b_sh) == 1:
            b_sh = [b_sh[0], 1]
        if len(a_sh) == 1:
            a_sh = [1, a_sh[0]]
        self.a_logical = a_sh[:-2] + ([a_sh[-1], a_sh[-2]] if self.ta else a_sh[-2:])
        self.b_logical = b_sh[:-2] + ([b_sh[-1], b_sh[-2]] if self.tb else b_sh[-2:])
        self.M, self.K = self.a_logical[-2], self.a_logical[-1]
        self.N = self.b_logical[-1]
        self.Mt, self.Kt, self.Nt = _tiles(self.M), _tiles(self.K), _tiles(self.N)
        self.batch_a = _prod(self.a_logical[:-2])
        self.batch_b = _prod(self.b_logical[:-2])
        self.b_batched = any(int(d) > 1 for d in self.b_logical[:-2])
        self.a_mem, self.b_mem = _mem(a), _mem(b)
        self.a_sharded, self.b_sharded = _sharded(self.a_mem), _sharded(self.b_mem)
        self.out_sharded = _sharded(self.out_mem)
        self.out_batch = max(self.batch_a, self.batch_b)

    # ---- auto program config (matmul_program_config.cpp) ----------------------------------------------------------
    def _shard_shape(self, mem):
        return (mem.get("shard") or {}).get("shape")

    def _cfg1d(self, grid, w, pm, pn, fuse_batch, mcast_in0, act=None, obh=None, obw=None):
        return {
            "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            "fields": {
                "compute_with_storage_grid_size": list(grid),
                "in0_block_w": w,
                "per_core_M": pm,
                "per_core_N": pn,
                "out_block_h": obh or pm,
                "out_block_w": obw or pn,
                "fuse_batch": fuse_batch,
                "mcast_in0": mcast_in0,
                "fused_activation": act,
            },
        }

    def _cfg2d(self, grid, w, pm, pn, transpose_mcast, act=None, fuse_batch=False):
        return {
            "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
            "fields": {
                "compute_with_storage_grid_size": list(grid),
                "in0_block_w": w,
                "per_core_M": pm,
                "per_core_N": pn,
                "out_block_h": pm,
                "out_block_w": pn,
                "transpose_mcast": transpose_mcast,
                "fuse_batch": fuse_batch,
                "fused_activation": act,
            },
        }

    def _cfg_reuse(self, grid, w, pm, pn):
        return {
            "kind": "MatmulMultiCoreReuseProgramConfig",
            "fields": {
                "compute_with_storage_grid_size": list(grid),
                "in0_block_w": w,
                "per_core_M": pm,
                "per_core_N": pn,
            },
        }

    def _systolic_1d(self, grid, act):
        # create_matmul_1d_systolic_array_program_config (matmul_program_config.cpp:232-320)
        n = grid[0] * grid[1]
        bm = self.batch_a * self.Mt
        is_tall = bm > self.Nt
        lay = self.a_mem.get("layout")
        if lay == "HEIGHT_SHARDED":
            is_tall = True
        elif lay == "WIDTH_SHARDED":
            is_tall = False
        kpc = -(-self.Kt // n)
        if is_tall:
            pm, pn = -(-bm // n), self.Nt
        else:
            pm, pn = bm, -(-self.Nt // n)
        while self.Kt % kpc:
            kpc -= 1
        return self._cfg1d(grid, kpc, pm, pn, True, not is_tall, act)

    def _create(self, grid, act, split_by_batch=False):
        # create_matmul_program_config (matmul_program_config.cpp:429-655)
        if self.b_batched:
            if not self.a_sharded and not self.b_sharded:
                w = 1
                if split_by_batch:
                    simple = self._simple()
                    if simple is None or simple["kind"] not in (
                        "MatmulMultiCoreReuseMultiCastProgramConfig",
                        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                    ):
                        return simple
                    w = simple["fields"]["in0_block_w"]
                return self._cfg_reuse(grid, w, self.Mt, self.Nt)
            if self.a_sharded:
                ss = self._shard_shape(self.a_mem)
                return self._cfg_reuse(grid, ss[1] // TILE, ss[0] // TILE, self.Nt)
            ss = self._shard_shape(self.b_mem)
            return self._cfg_reuse(grid, 1, self.Mt, ss[1] // TILE)
        height, width = self.batch_a * self.Mt * TILE, self.Nt * TILE
        any_within = self.Kt <= 1 or self.Mt <= 1 or self.Nt <= 1
        a_block = self.a_mem.get("layout") == "BLOCK_SHARDED"
        if (_is_narrow(height, width, False) or any_within) and not a_block:
            return self._systolic_1d(grid, act)
        if not self.a_sharded:
            pm = -(-(self.batch_a * self.Mt) // grid[1])
            pn = -(-self.Nt // grid[0])
            k = 4
            while self.Kt % k:
                k -= 1
        else:
            if not a_block:
                return self._systolic_1d(grid, act)
            ss = self._shard_shape(self.a_mem)
            pm = ss[0] // TILE
            pn = (self.Nt * ss[1]) // (self.Kt * TILE)
            k = math.gcd(ss[1] // TILE, self.Kt)
        pn = max(pn, 1)
        tm = a_block and self.a_mem["shard"].get("orientation") == "COL_MAJOR"
        return self._cfg2d(grid, k, pm, pn, tm, act)

    def _simple(self):
        # create_simple_matmul_program_config (matmul_program_config.cpp:1202-1468)
        gx, gy = DEVICE_GRID
        Mt, Kt, Nt = self.Mt, self.Kt, self.Nt
        all_int = not self.a_sharded and not self.b_sharded and not self.out_sharded
        all_dram = (
            self.a_mem.get("buffer") == "DRAM"
            and self.b_mem.get("buffer") == "DRAM"
            and self.out_mem.get("buffer") == "DRAM"
        )
        adi = all_int and all_dram
        height, width = Mt * TILE, Nt * TILE
        narrow = _is_narrow(height, width, all_dram)
        is_wide = is_tall = False
        if all_int and narrow:
            is_wide = width > height
            is_tall = not is_wide
        pm, pn = min(PER_CORE_FACTOR, Mt), min(PER_CORE_FACTOR, Nt)
        nby, nbx = -(-Mt // pm), -(-Nt // pn)
        w = 2
        if (self.out_sharded or nby > 1 or nbx > 1) and Kt % w:
            w = 1
        if not (adi or (nbx * nby <= gx * gy and Kt % w == 0)):
            return None  # MatmulMultiCoreProgramConfig
        cr = (nbx, nby) if (not (nby == 1 and nbx == 1) and nby <= gy and nbx <= gx) else (0, 0)
        out_lay = self.out_mem.get("layout")
        bs_col = bs_row = False
        if self.out_sharded and out_lay == "BLOCK_SHARDED" and self.out_mem.get("shard"):
            bx, by = _grid_bbox(self.out_mem)
            single = bx == 1 and by == 1
            bs_col = not single and bx == 1
            bs_row = not single and by == 1
        use_in0 = is_wide or (cr[1] == 0 and self.out_sharded and (out_lay == "WIDTH_SHARDED" or bs_row))
        use_in1 = is_tall or (cr[1] == 0 and self.out_sharded and (out_lay == "HEIGHT_SHARDED" or bs_col))
        use_2d = adi or (cr[1] == 0 and self.out_sharded and out_lay == "BLOCK_SHARDED" and not bs_col and not bs_row)
        srow = cr[1] == 1 and not adi
        scol = cr[0] == 1 and not adi
        if srow or use_in0:
            return self._mcast_1d(True, bs_row and self.batch_b == 1, self.out_mem if bs_row else None)
        if scol or use_in1:
            return self._mcast_1d(False, bs_col and self.batch_b == 1, self.out_mem if bs_col else None)
        if (cr[1] > 0 and nbx <= gx and nby <= gy) or use_2d:
            tm = self.a_mem.get("layout") == "BLOCK_SHARDED" and self.a_mem["shard"].get("orientation") == "COL_MAJOR"
            if adi:
                w = (Kt // gx) if Kt % gx == 0 else 1
                pm = -(-Mt // (gx if tm else gy))
                pn = -(-Nt // (gy if tm else gx))
            fb = self.out_sharded and self.batch_a > 1 and self.batch_b == 1
            return self._cfg2d((gx, gy), w, pm, pn, tm, None, fb)
        return None

    def _mcast_1d(self, mcast_in0, fuse_batch, user_mem):
        # get_mcast_1d_config (matmul_program_config.cpp:322-427)
        grid = DEVICE_GRID
        M = self.Mt * (self.batch_a if fuse_batch else 1)
        if user_mem is not None and user_mem.get("shard"):
            ss = user_mem["shard"]["shape"]
            pm, pn = ss[0] // TILE, ss[1] // TILE
            grid = _grid_bbox(user_mem)
        elif mcast_in0:
            pm, pn = M, -(-self.Nt // (grid[0] * grid[1]))
        else:
            pm, pn = -(-M // (grid[0] * grid[1])), self.Nt
        w = 2 if self.Kt % 2 == 0 else 1
        return self._cfg1d(grid, w, pm, pn, fuse_batch, mcast_in0)

    def _split_by_batch(self):
        # should_split_by_batch (matmul_program_config.cpp:946-992)
        def dint(m):
            return m.get("buffer") == "DRAM" and not _sharded(m)

        if not (dint(self.a_mem) and dint(self.b_mem) and dint(self.out_mem)):
            return False
        if self.bias is not None or self.act is not None or self.untilize_out:
            return False
        nb = self.out_batch
        tpb = self.Mt * self.Nt
        ncores = DEVICE_GRID[0] * DEVICE_GRID[1]
        both = nb > 1 and self.batch_b > 1
        small = tpb < ncores and nb >= tpb
        long_k = self.Kt * TILE > 1024 and tpb > 8
        wide = self.Nt > 16
        return both and small and not long_k and not wide

    def auto_config(self, act):
        # generate_matmul_program_config (matmul_program_config.cpp:994-1076)
        if self.a_sharded:
            if not self.b_batched:  # matmul == !user_run_batched
                lay = self.a_mem.get("layout")
                ss = self._shard_shape(self.a_mem)
                grid = _grid_bbox(self.a_mem)
                if lay == "WIDTH_SHARDED":
                    ncores = _grid_cores(self.a_mem)
                    return self._cfg1d(
                        grid,
                        math.gcd(ss[1] // TILE, self.Kt),
                        self.batch_a * self.Mt,
                        -(-self.Nt // ncores),
                        True,
                        True,
                    )
                if lay == "HEIGHT_SHARDED":
                    return self._cfg1d(grid, self.Kt, ss[0] // TILE, self.Nt, True, False)
                if lay == "BLOCK_SHARDED" and grid[0] > 1 and grid[1] > 1:
                    tm = self.a_mem["shard"].get("orientation") == "COL_MAJOR"
                    vx, vy = (grid[1], grid[0]) if tm else grid
                    mt = self.batch_a * self.Mt
                    match_x = vx == self.Kt // max(1, ss[1] // TILE)
                    w = math.gcd(ss[1] // TILE, self.Kt) if match_x else 1
                    return self._cfg2d(grid, w, -(-mt // vy), -(-self.Nt // vx), tm)
                return self._create(self.core_grid or DEVICE_GRID, None)
            ss = self._shard_shape(self.a_mem)
            return self._cfg_reuse(_grid_bbox(self.a_mem), ss[1] // TILE, ss[0] // TILE, self.Nt)
        if self.core_grid:
            cg = self.core_grid
            grid = cg if (cg[0] <= DEVICE_GRID[0] and cg[1] <= DEVICE_GRID[1]) else DEVICE_GRID
            return self._create(grid, act)
        if self._split_by_batch():
            return self._create(DEVICE_GRID, None, split_by_batch=True)
        return self._simple()

    # ---- bias / activation routing (matmul.cpp:165-249, 385-425) --------------------------------------------------
    def post_process_bias(self, cfg_kind, cfg_given):
        if self.bias is None:
            return False
        bsh = list(self.bias["shape"])
        reuse_given = cfg_given and cfg_kind == "MatmulMultiCoreReuseProgramConfig"
        if reuse_given and not (self.ta or self.tb):
            full = len(bsh) >= 2 and bsh[-2] == self.M and bsh[-1] == self.N and not any(d > 1 for d in bsh[:-2])
            if full:
                return False
        if reuse_given and (len(bsh) < 2 or bsh[-2] == 1):
            return True
        if self.b_batched:
            return True
        if any(int(d) > 1 for d in bsh[:-2]):
            return True
        if (bsh[-1] if bsh else 1) < self.N:
            return True
        if _pad32(bsh[-2] if len(bsh) >= 2 else 1) != TILE:
            return True
        if cfg_given:
            return cfg_kind == "MatmulMultiCoreProgramConfig"
        if self.core_grid is None:
            if self.out_mem.get("buffer") != "DRAM":
                return True
            if not self.a_sharded:
                adi = (
                    not self.a_sharded
                    and not self.b_sharded
                    and not self.out_sharded
                    and self.a_mem.get("buffer") == "DRAM"
                    and self.b_mem.get("buffer") == "DRAM"
                )
                if not adi:
                    return True
        return False


def _is_narrow(height, width, all_dram):
    # is_narrow_shape (matmul_program_config.cpp:30-45)
    ratio = (height // width) if height > width else (width // height)
    if ratio > 8:
        return True
    if all_dram:
        return height <= TILE or width <= TILE
    return False


def _cfg_kind(cfg):
    return cfg["kind"] if cfg else "MatmulMultiCoreProgramConfig"


_FACTORY = {
    "MatmulMultiCoreProgramConfig": "MatmulMultiCoreProgramFactory",
    "MatmulMultiCoreReuseProgramConfig": "MatmulMultiCoreReuseOptimizedProgramFactory",
    "MatmulMultiCoreReuseMultiCastProgramConfig": "MatmulMultiCoreReuseMcast2DProgramFactory",
    "MatmulMultiCoreReuseMultiCast1DProgramConfig": "MatmulMultiCoreReuseMcast1DProgramFactory",
    "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig": "MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory",
    "MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig": "MatmulMultiCoreReuseBatchedHSDRAMShardedProgramFactory",
    "MatmulUnifiedProgramConfig": "MatmulUnifiedProgramFactory",
}


def _f(fields, name, default=None):
    v = _lit(fields.get(name, default))
    return default if v is None else v


def _mm_cfg_items(c, cfg, fused_bias, fused_act):
    """Code-path properties of one (record, program config) pair for the legacy-config factories."""
    kind = _cfg_kind(cfg)
    f = cfg["fields"] if cfg else {}
    items = []
    w = int(_f(f, "in0_block_w", 1) or 1)
    pm = int(_f(f, "per_core_M", 1) or 1)
    pn = int(_f(f, "per_core_N", 1) or 1)
    obh = int(_f(f, "out_block_h", pm) or pm)
    obw = int(_f(f, "out_block_w", pn) or pn)
    fuse_batch = bool(_f(f, "fuse_batch", False))
    Mt_eff = c.Mt * (c.batch_a if fuse_batch else 1)
    k_multi = (c.Kt // max(1, w)) > 1
    a_ss = c._shard_shape(c.a_mem) if c.a_sharded else None
    a_cores = _grid_cores(c.a_mem) if c.a_sharded else 0
    tile_tr = (c.ta, c.tb)
    common_tail = [
        ("fp32_acc", c.fp32),
        ("l1acc", bool(c.l1acc and k_multi)),
        ("k_multi_block", k_multi),
        ("bias", fused_bias),
        ("act", _act_define(fused_act)),
        ("dtypes", (_dtype_class(c.a["dtype"]), _dtype_class(c.b["dtype"]), _dtype_class(c.out_dtype))),
        ("k_unaligned", c.K % TILE != 0),
    ]
    if kind == "MatmulMultiCoreProgramConfig":
        items = [
            ("in0", _mem_class(c.a_mem)),
            ("in1", _mem_class(c.b_mem)),
            ("out", _mem_class(c.out_mem)),
            ("pre_transpose", tile_tr),  # bound_matmul transposes with a separate ttnn.transpose for this config
            ("multi_core", c.out_batch * c.Mt * c.Nt > 1),
            ("bcast_batch", c.batch_a > 1 and c.batch_b == 1),
            ("in1_batched", c.batch_b > 1),
            ("fp32_acc", c.fp32),
            ("dtypes", (_dtype_class(c.a["dtype"]), _dtype_class(c.b["dtype"]), _dtype_class(c.out_dtype))),
            ("k_unaligned", c.K % TILE != 0),
        ]
        return "MatmulMultiCoreProgramFactory", items
    if kind == "MatmulMultiCoreReuseProgramConfig":
        blocks = c.out_batch * (-(-c.Mt // pm)) * (-(-c.Nt // pn))
        items = [
            ("in0", _mem_class(c.a_mem)),
            ("in1", _mem_class(c.b_mem)),
            ("out", _mem_class(c.out_mem)),
            ("tile_transpose", tile_tr),
            ("multi_core", blocks > 1),
            ("bcast_batch", c.batch_a > 1 and c.batch_b == 1),
            ("in1_batched", c.batch_b > 1),
            ("out_multi_block", (pm // max(1, obh)) * (pn // max(1, obw)) > 1),
        ] + common_tail
        return _FACTORY[kind], items
    if kind == "MatmulMultiCoreReuseMultiCastProgramConfig":
        tm = bool(_f(f, "transpose_mcast", False))
        Mt2 = Mt_eff
        cores_n, cores_m = -(-c.Nt // pn), -(-Mt2 // pm)
        idle = False
        if c.a_mem.get("layout") == "BLOCK_SHARDED" and a_ss:
            gx, gy = _grid_bbox(c.a_mem)
            along_w = gy if tm else gx
            idle = along_w > cores_n
        items = [
            ("in0", _mem_class(c.a_mem)),
            ("in1", _mem_class(c.b_mem)),
            ("out", _mem_class(c.out_mem)),
            ("tile_transpose", tile_tr),
            ("transpose_mcast", tm),
            ("roles", (cores_n > 1, cores_m > 1)),
            ("in0_idle_senders", idle),
            ("pad_M", Mt2 % pm != 0),
            ("pad_N", c.Nt % pn != 0),
            ("out_multi_block", (pm // max(1, obh)) * (pn // max(1, obw)) > 1),
            ("fuse_batch", fuse_batch and c.batch_a > 1),
            ("in0_batched", not fuse_batch and c.batch_a > 1),
            ("in1_batched", c.batch_b > 1),
            ("in0_column_offset", _lit(_raw(c.rec, "in0_column_offset")) is not None),
        ] + common_tail
        return _FACTORY[kind], items
    if kind == "MatmulMultiCoreReuseMultiCast1DProgramConfig":
        gather = bool(_f(f, "gather_in0", False))
        mcast_in0 = bool(_f(f, "mcast_in0", True))
        if c.prefetcher:
            factory = "MatmulMultiCoreReuseMcast1DProgramFactory"
        elif gather or c.global_cb:
            factory = "MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory"
        else:
            factory = "MatmulMultiCoreReuseMcast1DProgramFactory"
        if gather:
            items = [
                ("variant", "gather_in0"),
                ("in0", _mem_class(c.a_mem)),
                ("in1", _mem_class(c.b_mem)),
                ("out", _mem_class(c.out_mem)),
                ("global_cb", c.global_cb),
                ("prefetcher_pipes", c.prefetcher),
                ("hop_cores", bool(_f(f, "hop_cores", None))),
                ("untilize_out", c.untilize_out),
            ] + common_tail
            return factory, items
        b_cls = _mem_class(c.b_mem)
        if mcast_in0:
            cores_n = -(-c.Nt // pn)
            items = [
                ("variant", "mcast_in0"),
                ("in0", _mem_class(c.a_mem)),
                ("in1", b_cls),
                ("out", _mem_class(c.out_mem)),
                ("tile_transpose", tile_tr),
                ("multi_core", max(cores_n, a_cores) > 1),
                ("in0_idle_senders", c.a_sharded and a_cores > cores_n),
                ("in0_shard_multi_block", bool(a_ss) and (a_ss[1] // TILE) // max(1, w) > 1),
                ("pad_N", c.Nt % pn != 0),
                ("out_multi_block", (pm // max(1, obh)) * (pn // max(1, obw)) > 1),
                ("in0_batched", not fuse_batch and c.batch_a > 1),
                ("in1_batched", c.batch_b > 1),
                ("untilize_out", c.untilize_out),
                ("global_cb", c.global_cb),
                ("prefetcher_pipes", c.prefetcher),
            ] + common_tail
        else:
            cores_m = -(-Mt_eff // pm)
            extract = bool(a_ss) and (
                (a_ss[1] // TILE) // max(1, w) > 1 or ((pm // max(1, obh)) > 1 and (pn // max(1, obw)) > 1)
            )
            items = [
                ("variant", "mcast_in1"),
                ("in0", _mem_class(c.a_mem)),
                ("in1", b_cls),
                ("out", _mem_class(c.out_mem)),
                ("tile_transpose", tile_tr),
                ("multi_core", cores_m > 1),
                ("extract_shard_sub_blocks", extract),
                ("pad_M", Mt_eff % pm != 0),
                ("out_multi_block", (pm // max(1, obh)) * (pn // max(1, obw)) > 1),
                ("in0_batched", not fuse_batch and c.batch_a > 1),
                ("in1_batched", c.batch_b > 1),
                ("untilize_out", c.untilize_out),
            ] + common_tail
        return factory, items
    if kind == "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig":
        b_ss = c._shard_shape(c.b_mem) or [c.Kt * TILE, c.Nt * TILE]
        s = max(1, b_ss[1] // TILE)
        banks = max(1, _grid_cores(c.b_mem))
        used = min(banks, -(-c.Nt // s))
        a_w = (a_ss[1] // TILE) if a_ss else c.Kt
        multicore = bool(_f(f, "use_multicore_pipeline", False)) and int(_f(f, "num_workers_per_dram_bank", 1)) >= 2
        items = [
            ("in0", _mem_class(c.a_mem)),
            ("in1", _mem_class(c.b_mem)),
            ("out", _mem_class(c.out_mem)),
            ("in1_tile_transpose", c.tb),
            # worker count = DRAM bank count (a device property, 2 on tt-sim), so no multi_core flag here
            ("padding_only_banks", used < banks),
            ("in0_multishard", w > a_w),
            ("per_core_M_gt1", pm > 1),
            ("multicore_pipeline", multicore),
        ] + common_tail
        return _FACTORY[kind], items
    if kind == "MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig":
        items = [
            ("in0", _mem_class(c.a_mem)),
            ("in1", _mem_class(c.b_mem)),
            ("out", _mem_class(c.out_mem)),
        ] + common_tail
        return _FACTORY[kind], items
    raise _Unresolved(f"unknown program config kind {kind}")


def _unified_supported(c):
    # find_unsupported_feature (matmul_unified_plan.cpp:72-99)
    return not (c.ta or c.tb or c.untilize_out or c.global_cb or len(c.a["shape"]) < 2 or len(c.b["shape"]) < 2)


def _mm_key(rec):
    c = _MM(rec)
    cfg = c.pc
    given = cfg is not None
    qsr = c.fork == "qsr"
    if given and cfg["kind"] == "MatmulUnifiedProgramConfig":
        return _unified_key(c, cfg.get("fields") or {}, explicit=True)
    if not given and qsr and _unified_supported(c):
        # get_program_config (quasar matmul_program_config.cpp:994-1042): Quasar -> unified matmul
        return _unified_key(c, {"fused_activation": c.act}, explicit=False)
    if not given:
        act_for_cfg = c.act if c.core_grid else None
        cfg = c.auto_config(act_for_cfg)
    kind = _cfg_kind(cfg)
    ppb = c.post_process_bias(kind, given)
    if qsr and c.bias is not None and kind == "MatmulMultiCoreReuseProgramConfig":
        ppb = True  # quasar matmul.cpp: the reuse factory has no fused bias
    fused_act = _act_name((cfg or {}).get("fields", {}).get("fused_activation")) if cfg else None
    trailing = []
    if ppb and fused_act:
        trailing.append(fused_act)
        fused_act = None
    if c.act and (c.core_grid is None or ppb):
        trailing.append(c.act)
    factory, items = _mm_cfg_items(c, cfg, c.bias is not None and not ppb, fused_act)
    items = (
        [("config", "explicit" if given else "auto")]
        + items
        + [
            ("post_bias_add", ppb),
            ("post_unary", tuple(trailing)),
        ]
    )
    return _key(("qsr::" if qsr else "") + factory, items)


def _unified_key(c, fields, explicit):
    # MatmulUnifiedProgramFactory (quasar matmul_unified_program_factory.cpp:305-345); bias fusing per
    # quasar matmul.cpp:113-123 (one-row, unbatched bias and no fp32 DST).
    ppb = False
    if c.bias is not None:
        bsh = list(c.bias["shape"])
        one_row = len(bsh) >= 1 and (bsh[-2] if len(bsh) >= 2 else 1) == 1
        batched = any(int(d) > 1 for d in bsh[:-2])
        ppb = (not one_row) or batched or c.fp32
    act = _act_name(fields.get("fused_activation"))
    trailing = []
    if ppb and act:
        trailing.append(act)
        act = None
    if explicit and c.act and (c.core_grid is None or ppb):
        trailing.append(c.act)
    items = [
        ("config", "explicit" if explicit else "auto"),
        ("in0", _mem_class(c.a_mem)),
        ("in1", _mem_class(c.b_mem)),
        ("out", _mem_class(c.out_mem)),
        ("in1_batched", c.batch_b > 1),
        ("in0_batched", c.batch_a > 1),
        ("fp32_acc", c.fp32),
        ("bias", c.bias is not None and not ppb),
        ("act", act),
        ("dtypes", (_dtype_class(c.a["dtype"]), _dtype_class(c.b["dtype"]), _dtype_class(c.out_dtype))),
        ("k_unaligned", c.K % TILE != 0),
        ("prefetcher_pipes", c.prefetcher),
        ("post_bias_add", ppb),
        ("post_unary", tuple(trailing)),
    ]
    return _key("qsr::MatmulUnifiedProgramFactory", items)


# --------------------------------------------------------------------------------------------------------------------
# minimal_matmul / minimal_matmul_split / dit_minimal_matmul_addcmul_fused
# --------------------------------------------------------------------------------------------------------------------
_MIN_NAMES = {
    "ttnn.experimental.minimal_matmul": ("input_tensor", "weight_tensor"),
    "ttnn.experimental.minimal_matmul_split": ("input_tensor", "weight_tensor"),
    "ttnn.experimental.dit_minimal_matmul_addcmul_fused": ("matmul_input_tensor", "matmul_weight_tensor"),
}


def _min_parts(rec):
    an, wn = _MIN_NAMES[rec["op"]]
    a = _tensor(rec, an)
    w = _tensor(rec, wn)
    if a is None or w is None:
        raise _Unresolved("missing minimal_matmul operands")
    a_list = a["v"] if a.get("k") == "tlist" else [a]
    return a, a_list, w


def _min_key(rec):
    op = rec["op"]
    a, a_list, w = _min_parts(rec)
    a0 = a_list[0]
    K_in = a0["shape"][-1]
    K = w["shape"][-2]
    M = _prod(a0["shape"]) // K_in  # physical volume / K (minimal_matmul_program_descriptor.cpp:323)
    N_w = w["shape"][-1]
    swiglu = bool(_lit(_raw(rec, "fuse_swiglu")) or False)
    chunks = int(_lit(_raw(rec, "chunks")) or 1) if op.endswith("_split") else 1
    bias = _tensor(rec, "bias_tensor")
    act = _act_name(_raw(rec, "fused_activation"))
    ternary = op.endswith("addcmul_fused")
    tb = _tensor(rec, "addcmul_input_tensor2") if ternary else None
    cfg = _cfg(rec, "config")
    out_dtype = _lit(_raw(rec, "dtype")) or a0["dtype"]
    fp32, _l1 = _ckc(rec, out_dtype)
    if cfg:
        fl = cfg["fields"]
        grid = tuple(_f(fl, "compute_with_storage_grid_size", DEVICE_GRID))
        kb = int(_f(fl, "K_block_size", 8))
    else:
        grid, kb = DEVICE_GRID, 8
    Mt, Kt = _tiles(M), _tiles(K)
    transpose_core_grid = M > N_w  # minimal_matmul_program_descriptor.cpp:211
    in0_axis = grid[0] if transpose_core_grid else grid[1]
    in1_axis = grid[1] if transpose_core_grid else grid[0]
    out_mem = _mem_kw(rec) or _mem(a0)
    items = [
        ("in0", _mem_class(_mem(a0))),
        ("in1", _mem_class(_mem(w))),
        ("out", _mem_class(out_mem)),
        ("in0_virtual_concat", len(a_list) > 1),  # IN0_VIRTUAL_CONCAT
        ("chunks_gt1", chunks > 1),
        ("swiglu", swiglu),  # FUSE_SWIGLU; Quasar always takes the swiglu_block epilogue
        ("bias", bias is not None),  # FUSE_BIAS
        ("act", act),  # ACTIVATION defines (unary get_defines)
        ("ternary", ternary),  # FUSE_TERNARY
        ("ternary_b_fp32", bool(tb) and tb["dtype"] == "FLOAT32"),  # TERNARY_B_IS_FLOAT32
        ("ternary_b_bcast", bool(tb) and _prod(tb["shape"][:-1]) == 1),
        ("transpose_core_grid", transpose_core_grid),  # which DM kernel is IS_OUTPUT_WRITER
        ("roles", (in0_axis > 1, in1_axis > 1)),
        ("k_multi_block", -(-Kt // kb) > 1),
        ("k_padded", Kt % kb != 0),
        ("fp32_acc", fp32),
        ("dtypes", (_dtype_class(a0["dtype"]), _dtype_class(w["dtype"]), _dtype_class(out_dtype))),
        ("in0_batched_rows", len(a0["shape"]) > 2 and _prod(a0["shape"][:-2]) > 1),
    ]
    return _key("MinimalMatmulProgramFactory", items)


# --------------------------------------------------------------------------------------------------------------------
# sparse_matmul
# --------------------------------------------------------------------------------------------------------------------
def _sparse_key(rec):
    a = _tensor(rec, "input_tensor_a")
    b = _tensor(rec, "input_tensor_b")
    sp = _tensor(rec, "sparsity")
    cfg = _cfg(rec, "program_config")
    if a is None or b is None or sp is None or cfg is None:
        raise _Unresolved("sparse_matmul needs a, b, sparsity, program_config")
    f = cfg["fields"]
    pm, pn, w = int(_f(f, "per_core_M", 1)), int(_f(f, "per_core_N", 1)), int(_f(f, "in0_block_w", 1))
    obh, obw = int(_f(f, "out_block_h", pm)), int(_f(f, "out_block_w", pn))
    nnz = _lit(_raw(rec, "nnz"))
    a_sp = bool(_lit(_raw(rec, "is_input_a_sparse")) or False)
    bs = _raw(rec, "is_input_b_sparse")
    b_sp = True if bs is None else bool(_lit(bs))
    indices = _tensor(rec, "indices")
    bias = _tensor(rec, "bias")
    pipes = bool(_lit(_raw(rec, "prefetcher_pipes")))
    out_dtype = _lit(_raw(rec, "dtype")) or a["dtype"]
    fp32, l1acc = _ckc(rec, out_dtype)
    Kt, Nt = _tiles(a["shape"][-1]), _tiles(b["shape"][-1])
    k_multi = Kt // max(1, w) > 1
    factory = (
        "SparseMatmulMultiCoreReuseMcast1DSpecFactory" if pipes else "SparseMatmulMultiCoreReuseMcast1DProgramFactory"
    )
    out_mem = _mem_kw(rec) or dict(_INTERLEAVED_DRAM)
    items = [
        ("in0", _mem_class(_mem(a))),
        ("in1", _mem_class(_mem(b))),
        ("out", _mem_class(out_mem)),
        ("a_sparse", a_sp),
        ("b_sparse", b_sp),
        ("nnz_given", nnz is not None),
        # Quasar: get_batch_from_reader -> BATCH_VALID_DFB (sparse_matmul_multicore_reuse_mcast_1d_optimized.cpp:119,145)
        ("batch_valid_dfb", nnz is None and indices is None),
        ("indices", indices is not None),
        ("bias", bias is not None),  # FUSE_BIAS + BIAS_PER_GROUP
        ("multi_core", -(-Nt // pn) > 1),
        ("pad_N", Nt % pn != 0),
        ("out_multi_block", (pm // max(1, obh)) * (pn // max(1, obw)) > 1),
        ("fp32_acc", fp32),
        ("l1acc", bool(l1acc and k_multi)),
        ("k_multi_block", k_multi),
        ("dtypes", (_dtype_class(a["dtype"]), _dtype_class(b["dtype"]), _dtype_class(out_dtype))),
        ("k_unaligned", a["shape"][-1] % TILE != 0),
    ]
    return _key(factory, items)


# --------------------------------------------------------------------------------------------------------------------
# Public: kernel_key
# --------------------------------------------------------------------------------------------------------------------
def kernel_key(record) -> tuple:
    op = record.get("op")
    if _has_expr(record.get("args")) or _has_expr(record.get("kwargs")):
        return ("UNRESOLVED", op)
    try:
        if op in ("ttnn.matmul", "ttnn.linear", "ttnn.experimental.quasar.matmul", "ttnn.experimental.quasar.linear"):
            return _mm_key(record)
        if op in _MIN_NAMES:
            return _min_key(record)
        if op == "ttnn.sparse_matmul":
            return _sparse_key(record)
    except _Unresolved as e:
        return ("UNRESOLVED", op, str(e))
    except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError) as e:
        return ("UNRESOLVED", op, f"{type(e).__name__}: {e}")
    return ("UNHANDLED", op)


def _strip_roles(key):
    return tuple(x for x in key if not (isinstance(x, tuple) and len(x) == 2 and x[0] == "roles"))


# --------------------------------------------------------------------------------------------------------------------
# Record rebuilding
# --------------------------------------------------------------------------------------------------------------------
def _elems(t, r):
    """Element count with t tiles and the original sub-tile remainder r (0 = tile aligned)."""
    return t * TILE if r == 0 else (t - 1) * TILE + r


def _shrink_batch(dims, bsz=2):
    return [bsz if int(d) > 1 else int(d) for d in dims]


def _mk_mem(mem, shape, grid, dram=False):
    """Rebuild a memory spec for a new shape: shard grid (cols, rows) starting at (0,0) (DRAM: bank row)."""
    if mem is None:
        return None
    m = copy.deepcopy(mem)
    if not _sharded(m) or not m.get("shard"):
        return m
    lay = m["layout"]
    H = _prod(shape[:-2]) * _pad32(shape[-2]) if len(shape) >= 2 else 1
    W = _pad32(shape[-1])
    cols, rows = grid
    g = cols * rows
    orient = m["shard"].get("orientation", "ROW_MAJOR")
    if lay == "WIDTH_SHARDED":
        shard = [H, -(-(W // TILE) // g) * TILE]
    elif lay == "HEIGHT_SHARDED":
        shard = [-(-(H // TILE) // g) * TILE, W]
    elif lay == "BLOCK_SHARDED":
        hc, wc = (cols, rows) if orient == "COL_MAJOR" else (rows, cols)
        shard = [-(-(H // TILE) // hc) * TILE, -(-(W // TILE) // wc) * TILE]
    else:
        raise _NoShrink(f"cannot rebuild {lay}")
    m["shard"] = {"grid": [[0, 0, cols - 1, rows - 1]], "shape": shard, "orientation": orient}
    return m


_BIAS_NAMES = ("bias", "bias_tensor")


def _mx_policy(rec):
    """(replacement dtype for BFLOAT8_B/BFLOAT4_B, reason if it is not MX).

    MXFP8_E4M3 unless the op rejects MX: minimal_matmul's dtype_supported() takes only BF16/BFP8/BFP4/FP32
    (minimal_matmul_device_operation.cpp:178-186); matmul (quasar matmul_device_operation.cpp:1115-1136, same kernels as
    mainline) rejects MX with transpose_a/b or a K that is not a tile multiple, and MX bias tensors.
    """
    op = rec["op"]
    if op in _MIN_NAMES:
        return "BFLOAT16", "minimal_matmul rejects MX inputs (dtype_supported)"
    try:
        if op == "ttnn.sparse_matmul":
            a = _tensor(rec, "input_tensor_a")
            if a["shape"][-1] % TILE:
                return "BFLOAT16", "MX needs K tile-aligned"
            return MX_DTYPE, None
        c = _MM(rec)
    except Exception:  # noqa: BLE001
        return "BFLOAT16", "MX eligibility unknown"
    if c.ta or c.tb:
        return "BFLOAT16", "MX matmul rejects transpose_a/b"
    if c.K % TILE:
        return "BFLOAT16", "MX matmul needs K tile-aligned"
    return MX_DTYPE, None


def _fix_dtypes(rec):
    """BFLOAT8_B/BFLOAT4_B -> MXFP8_E4M3 (or BFLOAT16 where the op rejects MX; bias always BFLOAT16)."""
    rep, _why = _mx_policy(rec)

    def walk(v, bias=False):
        if isinstance(v, dict):
            if v.get("k") == "t" and v.get("dtype") in BLOCK_FLOATS:
                v["dtype"] = "BFLOAT16" if bias else rep
            if v.get("k") in ("dtype", "lit") and v.get("v") in BLOCK_FLOATS:
                v["v"] = rep
            for x in v.values():
                walk(x, bias)
        elif isinstance(v, list):
            for x in v:
                walk(x, bias)

    names = _POSITIONAL.get(rec["op"], [])
    for i, x in enumerate(rec.get("args") or []):
        walk(x, i < len(names) and names[i] in _BIAS_NAMES)
    for k, x in (rec.get("kwargs") or {}).items():
        walk(x, k in _BIAS_NAMES)
    for o in rec.get("outs") or []:
        if o and o.get("dtype") in BLOCK_FLOATS:
            o["dtype"] = rep


def _set(rec, name, value):
    s = _slot(rec, name)
    if s is None:
        rec.setdefault("kwargs", {})[name] = value
    else:
        s[0][s[1]] = value


def _set_outs(rec, shapes):
    outs = rec.get("outs") or []
    if not outs:
        return
    new = []
    for i, shp in enumerate(shapes):
        o = copy.deepcopy(outs[i]) if i < len(outs) and outs[i] else None
        if o is None:
            new.append(None)
            continue
        o["shape"] = list(shp)
        if o.get("mem") and o["mem"].get("shard"):
            o["mem"]["shard"] = None  # placement re-derived by the op; graph_case checks layout/buffer only then
        new.append(o)
    rec["outs"] = new


# ---- matmul family ----------------------------------------------------------------------------------------------
def _mm_rebuild(orig, c, Mt, Kt, Nt, grids, cfg_fields=None, bsz=2):
    """New matmul record: Mt/Kt/Nt tiles (sub-tile remainders kept), batch dims >1 -> bsz, shard grids per role."""
    rec = copy.deepcopy(orig)
    M, K, N = _elems(Mt, c.M % TILE), _elems(Kt, c.K % TILE), _elems(Nt, c.N % TILE)
    a_b = _shrink_batch(c.a_logical[:-2], bsz)
    b_b = _shrink_batch(c.b_logical[:-2], bsz)
    a_shape = a_b + ([K, M] if c.ta else [M, K])
    b_shape = b_b + ([N, K] if c.tb else [K, N])
    if len(c.b["shape"]) == 1:
        b_shape = [K]
    a = copy.deepcopy(c.a)
    a["shape"] = a_shape
    a["mem"] = _mk_mem(a.get("mem"), a_shape, grids.get("a", (1, 1)))
    b = copy.deepcopy(c.b)
    b["shape"] = b_shape
    b["mem"] = _mk_mem(b.get("mem"), b_shape, grids.get("b", (1, 1)))
    _set(rec, "input_tensor_a", a)
    _set(rec, "input_tensor_b", b)
    if c.bias is not None:
        bias = copy.deepcopy(c.bias)
        bsh = list(bias["shape"])
        if len(bsh) >= 2 and bsh[-2] == c.M:
            bsh[-2] = M
        bsh[-1] = N if bsh and bsh[-1] == c.N else bsh[-1]
        bsh[:-2] = _shrink_batch(bsh[:-2], bsz) if len(bsh) > 2 else bsh[:-2]
        bias["shape"] = bsh
        bias["mem"] = _mk_mem(bias.get("mem"), bsh, grids.get("b", (1, 1)))
        _set(rec, "bias", bias)
    om = _mem_kw(rec)
    if om is not None and om.get("shard"):
        nm = _mk_mem(om, [_prod(a_b) if a_b else 1, M, N], grids.get("out", (1, 1)))
        nm["k"] = "mem"
        _set(rec, "memory_config", nm)
    if cfg_fields is not None and c.pc is not None:
        pc = copy.deepcopy(c.pc)
        pc["fields"].update(cfg_fields)
        _set(rec, "program_config", pc)
    ob = [max(x, y) for x, y in zip([1] * (len(b_b) - len(a_b)) + a_b, [1] * (len(a_b) - len(b_b)) + b_b)]
    out_shape = ob + [M, N] if len(c.b["shape"]) > 1 else a_b + [M]
    _set_outs(rec, [out_shape])
    _fix_dtypes(rec)
    return rec


def _mm_cores(c, cfg):
    """Worker cores a matmul config occupies (for ranking candidates)."""
    kind = _cfg_kind(cfg)
    f = cfg["fields"] if cfg else {}
    pm, pn = int(_f(f, "per_core_M", 1) or 1), int(_f(f, "per_core_N", 1) or 1)
    fb = bool(_f(f, "fuse_batch", False))
    Mt_eff = c.Mt * (c.batch_a if fb else 1)
    a_cores = _grid_cores(c.a_mem) if c.a_sharded else 0
    if kind == "MatmulMultiCoreProgramConfig":
        return min(c.out_batch * c.Mt * c.Nt, DEVICE_GRID[0] * DEVICE_GRID[1]), (DEVICE_GRID[0], 1)
    if kind == "MatmulMultiCoreReuseProgramConfig":
        n = c.out_batch * (-(-c.Mt // pm)) * (-(-c.Nt // pn))
        return max(n, a_cores), (min(n, MAX_X), -(-n // MAX_X))
    if kind == "MatmulMultiCoreReuseMultiCastProgramConfig":
        tm = bool(_f(f, "transpose_mcast", False))
        cn, cm = -(-c.Nt // pn), -(-Mt_eff // pm)
        gx, gy = (cm, cn) if tm else (cn, cm)
        if c.a_mem.get("layout") == "BLOCK_SHARDED":
            ax, ay = _grid_bbox(c.a_mem)
            gx, gy = max(gx, ax), max(gy, ay)
        return gx * gy, (gx, gy)
    if kind == "MatmulMultiCoreReuseMultiCast1DProgramConfig":
        if bool(_f(f, "mcast_in0", True)):
            n = max(-(-c.Nt // pn), a_cores)
        else:
            n = max(-(-Mt_eff // pm), a_cores)
        return n, (min(n, MAX_X), -(-n // MAX_X))
    if kind == "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig":
        b_ss = c._shard_shape(c.b_mem) or [1, TILE]
        used = -(-c.Nt // max(1, b_ss[1] // TILE))
        return max(used, a_cores), (max(used, a_cores), 1)
    return 99, (MAX_X + 1, MAX_Y + 1)


def _fits(grid):
    return grid[0] <= MAX_X and grid[1] <= MAX_Y


_T = (1, 2, 3, 4)


def _search(orig, target, candidates, two_node):
    """Cheapest candidate (cost, record) whose key equals target."""
    cmp = _strip_roles if two_node else (lambda k: k)
    want = cmp(target)
    best = None
    for cost, rec in candidates:
        if best is not None and cost >= best[0]:
            continue
        try:
            if cmp(kernel_key(rec)) == want:
                best = (cost, rec)
        except Exception:  # noqa: BLE001 - a malformed candidate is simply skipped
            continue
    return None if best is None else best[1]


def _mm_explicit_candidates(orig, c):
    kind = c.pc["kind"]
    f = c.pc["fields"]
    tm = bool(_f(f, "transpose_mcast", False))
    fb = bool(_f(f, "fuse_batch", False))
    bsz = 2 if c.batch_a > 1 or c.batch_b > 1 else 1
    a_lay = c.a_mem.get("layout")
    b_dram_sh = c.b_sharded and c.b_mem.get("buffer") == "DRAM"
    for pm, pn, w, kb, padM, padN, half_h, half_w in itertools.product(
        (1, 2), (1, 2), (1, 2), (1, 2), (0, 1), (0, 1), (False, True), (False, True)
    ):
        if (padM and pm < 2) or (padN and pn < 2) or (half_h and pm < 2) or (half_w and pn < 2):
            continue
        obh, obw = (pm // 2 if half_h else pm), (pn // 2 if half_w else pn)
        Kt = w * kb
        fields = {"per_core_M": pm, "per_core_N": pn, "in0_block_w": w, "out_block_h": obh, "out_block_w": obw}
        if "out_subblock_h" in f or kind != "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig":
            fields.update({"out_subblock_h": 1, "out_subblock_w": 1})
        if kind == "MatmulMultiCoreReuseMultiCastProgramConfig":
            for cn, cm, extra_k in itertools.product((1, 2), (1, 2), (0, 1)):
                Mt_eff = cm * pm - padM
                if fb and Mt_eff % bsz:
                    continue
                Mt = Mt_eff // bsz if fb and c.batch_a > 1 else Mt_eff
                Nt = cn * pn - padN
                gx, gy = (cm, cn) if tm else (cn, cm)
                grids = {"out": (gx, gy)}
                if a_lay == "BLOCK_SHARDED":
                    gk = cn + extra_k  # in0 shards along K; > cn leaves idle in0 senders
                    if Kt % gk:
                        continue
                    grids["a"] = (cm, gk) if tm else (gk, cm)
                elif extra_k:
                    continue
                elif a_lay == "HEIGHT_SHARDED":
                    grids["a"] = (cm, 1)
                grids["b"] = (NUM_DRAM_BANKS, 1) if b_dram_sh else (cn, 1)
                bb = max(gx, grids.get("a", (1, 1))[0]), max(gy, grids.get("a", (1, 1))[1])
                fields2 = dict(fields, compute_with_storage_grid_size=[bb[0], bb[1]])
                yield (bb[0] * bb[1], Mt * Kt * Nt), _mm_rebuild(orig, c, Mt, Kt, Nt, grids, fields2, bsz)
        elif kind == "MatmulMultiCoreReuseMultiCast1DProgramConfig":
            mcast_in0 = bool(_f(f, "mcast_in0", True))
            for ncores, g in itertools.product((1, 2), (1, 2, 3)):
                if mcast_in0:
                    if padM:
                        continue
                    Nt = ncores * pn - padN
                    Mt_eff = pm
                    if fb and c.batch_a > 1:
                        if Mt_eff % bsz:
                            continue
                        Mt = Mt_eff // bsz
                    else:
                        Mt = Mt_eff
                    grids = {"out": (ncores, 1), "b": (NUM_DRAM_BANKS, 1) if b_dram_sh else (ncores, 1)}
                    if c.a_sharded:
                        if Kt % g:
                            continue
                        grids["a"] = (g, 1)
                    elif g > 1:
                        continue
                    n = max(ncores, g if c.a_sharded else 0)
                else:
                    if padN:
                        continue
                    Mt_eff = ncores * pm - padM
                    if fb and c.batch_a > 1:
                        if Mt_eff % bsz:
                            continue
                        Mt = Mt_eff // bsz
                    else:
                        Mt = Mt_eff
                    Nt = pn
                    grids = {"out": (ncores, 1), "b": (NUM_DRAM_BANKS, 1) if b_dram_sh else (1, 1)}
                    if c.a_sharded:
                        if g > 1:
                            continue
                        grids["a"] = (ncores, 1)
                    elif g > 1:
                        continue
                    n = ncores
                fields2 = dict(fields, compute_with_storage_grid_size=[n, 1])
                yield (n, Mt * Kt * Nt), _mm_rebuild(orig, c, Mt, Kt, Nt, grids, fields2, bsz)
        elif kind == "MatmulMultiCoreReuseProgramConfig":
            if padM or padN:
                continue
            for cm, cn in itertools.product((1, 2), (1, 2)):
                Mt, Nt = cm * pm, cn * pn
                n = max(1, (bsz if c.out_batch > 1 else 1)) * cm * cn
                grids = {"a": (n, 1), "b": (n, 1), "out": (n, 1)}
                fields2 = dict(fields, compute_with_storage_grid_size=[min(n, MAX_X), -(-n // MAX_X)])
                yield (n, Mt * Kt * Nt), _mm_rebuild(orig, c, Mt, Kt, Nt, grids, fields2, bsz)
        elif kind == "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig":
            if padM or half_h or half_w:
                continue
            for s, used, g in itertools.product((1, 2), (1, 2), (1, 2, 4)):
                if used > NUM_DRAM_BANKS:
                    continue
                Nt = (used - 1) * s + (s - padN)
                if Nt <= 0 or (padN and s < 2):
                    continue
                if Kt % g:
                    continue
                aw = Kt // g
                if w > aw and (w % aw or (Kt // w) * (w // aw) != g):
                    continue
                Mt = pm
                fields2 = {"per_core_M": pm, "per_core_N": -(-Nt // g), "in0_block_w": w}
                grids = {"a": (g, 1), "b": (NUM_DRAM_BANKS, 1), "out": (g, 1)}
                rec = _mm_rebuild(orig, c, Mt, Kt, Nt, grids, fields2, bsz)
                # B is width-sharded over every bank with shard width s tiles
                bt = _tensor(rec, "input_tensor_b")
                if bt["mem"].get("shard"):
                    bt["mem"]["shard"]["shape"] = [bt["mem"]["shard"]["shape"][0], s * TILE]
                yield (max(used, g), Mt * Kt * Nt), rec
        else:
            return


def _mm_auto_candidates(orig, c):
    bsz = 2 if c.batch_a > 1 or c.batch_b > 1 else 1
    Ms = (1, 2, 3, 4, 5, 9, 17, 18, 33)
    Ks = (1, 2, 3, 4, 8, 16)
    Ns = (1, 2, 3, 4, 5, 9, 17, 18, 33)
    a_lay, out_lay = c.a_mem.get("layout"), c.out_mem.get("layout")

    def grid_opts(lay, sharded):
        if not sharded:
            return [(1, 1)]
        if lay == "BLOCK_SHARDED":
            return [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (2, 3), (4, 2), (4, 4)]
        return [(1, 1), (2, 1), (3, 1), (4, 1), (8, 1)]

    for Mt, Kt, Nt in itertools.product(Ms, Ks, Ns):
        for ga in grid_opts(a_lay, c.a_sharded):
            for go in grid_opts(out_lay, c.out_sharded and c.out_mem.get("shard") is not None):
                grids = {"a": ga, "out": go, "b": (NUM_DRAM_BANKS, 1) if c.b_mem.get("buffer") == "DRAM" else (1, 1)}
                try:
                    rec = _mm_rebuild(orig, c, Mt, Kt, Nt, grids, None, bsz)
                    c2 = _MM(rec)
                    if c2.fork == "qsr" and _unified_supported(c2) and c2.pc is None:
                        cores = Mt * Nt * (bsz if c2.out_batch > 1 else 1)
                    else:
                        cfg = c2.auto_config(c2.act if c2.core_grid else None)
                        cores, gb = _mm_cores(c2, cfg)
                        if not _fits(gb):
                            continue
                    yield (cores, Mt * Kt * Nt), rec
                except Exception:  # noqa: BLE001
                    continue


def _gather_shrink(record, c, target):
    """gather_in0 (1D ring) on a 2-core ring [[0,0,1,0]] (+ one hop core at (2,0) when the original had hop cores).

    Ring = input A's WIDTH_SHARDED grid (factory :2098 all_worker_cores = a.shard_spec().grid; ring_size = its core
    count); hop cores must not intersect it (device op :866-873). Shapes: M = 32 (per_core_M 1, fuse_batch kept),
    K = ring * 32 (one K tile per core, in0_block_w 1 -> 2 K blocks, keeps l1acc), N = ring * 32 (per_core_N 1).
    Output WIDTH_SHARDED on the ring cores [32, 32]; a DRAM WIDTH_SHARDED in1 gets one bank per ring core (factory
    :2606 ring_size >= in1 shard cores). The runtime drops a recorded prefetcher global_cb (plain gather_in0 path),
    which the device op only accepts with num_global_cb_receivers == 1 (:2363-2368), so that field becomes 1. The
    config grid is not used for placement (gather_in0 skips the grid check, :708-731): set to the ring (+hop) extent.
    """
    rec = copy.deepcopy(record)
    cc = _MM(rec)
    f = cc.pc["fields"]
    if cc.ta or cc.tb or cc.batch_a != 1 or cc.batch_b != 1 or cc.bias is not None:
        return None
    ring, hop = 2, bool(_f(f, "hop_cores", None))
    ring_grid = [[0, 0, ring - 1, 0]]
    K, N, M = ring * TILE, ring * TILE, TILE
    a, b = cc.a, cc.b
    a["shape"] = list(a["shape"][:-2]) + [M, K]
    a["mem"] = {
        "layout": "WIDTH_SHARDED",
        "buffer": "L1",
        "shard": {"grid": copy.deepcopy(ring_grid), "shape": [M, K // ring], "orientation": "ROW_MAJOR"},
    }
    b["shape"] = list(b["shape"][:-2]) + [K, N]
    bm = b.get("mem") or {}
    if _sharded(bm):
        if bm.get("buffer") == "DRAM":
            bgrid, bshape = [[0, 0, ring - 1, 0]], [K, N // ring]
        else:  # L1 width-sharded in1 lives on the ring cores (device op :2325-2331)
            bgrid, bshape = copy.deepcopy(ring_grid), [K, N // ring]
        b["mem"] = {
            "layout": bm.get("layout", "WIDTH_SHARDED"),
            "buffer": bm.get("buffer"),
            "shard": {"grid": bgrid, "shape": bshape, "orientation": "ROW_MAJOR"},
        }
    om = _mem_kw(rec)
    if om is not None:
        om["layout"] = om.get("layout") or "WIDTH_SHARDED"
        om["shard"] = {"grid": copy.deepcopy(ring_grid), "shape": [M, N // ring], "orientation": "ROW_MAJOR"}
    f.update(in0_block_w=1, out_subblock_h=1, out_subblock_w=1, per_core_M=1, per_core_N=1)
    if "out_block_h" in f:
        f["out_block_h"] = 1
    if "out_block_w" in f:
        f["out_block_w"] = 1
    if hop:
        f["hop_cores"] = [[ring, 0, ring, 0]]
    if "compute_with_storage_grid_size" in f and isinstance(f["compute_with_storage_grid_size"], list):
        f["compute_with_storage_grid_size"] = [ring + (1 if hop else 0), 1]
    if cc.global_cb and "num_global_cb_receivers" in f:
        f["num_global_cb_receivers"] = 1
    rec["outs"] = []
    if kernel_key(rec) != target:
        return None
    return _note(
        rec,
        "gather_in0 ring -> 2 cores [[0,0,1,0]]%s; global_cb dropped by runtime -> "
        "num_global_cb_receivers=1" % (" + hop (2,0)" if hop else ""),
    )


def _global_cb_shrink(record, c, target):
    """Prefetcher-fed (global_cb / prefetcher_pipes) mcast_in0 1D matmul with a note-only ring config.

    The runtime drops both the global_cb and a note-only program_config (graph_case: global_cb -> _DROP, plain
    path of the same op; _notes_only_cfg -> op default config), so nothing couples K/N to a prefetcher ring here:
    K = 2 tiles (keeps K multi-block -> PACKER_L1_ACC), N = 2 tiles, M kept; a sharded in0 goes to 2 cores [32, 32].
    Explicit (non-note) configs keep their fields consistent through the explicit-candidate search instead.
    """
    f = (c.pc or {}).get("fields") or {}
    if c.pc is not None and set(f) - {"note", "_source", "blocking"}:
        cands = _mm_explicit_candidates(record, c)
        out = _search(record, target, cands, False)
        if out is None:
            raise _NoShrink("global_cb / prefetcher_pipes transport with explicit config: no key-preserving candidate")
        return out
    grids = {"a": (2, 1), "out": (2, 1), "b": (NUM_DRAM_BANKS, 1)}
    for Kt, Nt in ((2, 2), (4, 2), (2, 4), (4, 4), (8, 8)):
        rec = _mm_rebuild(record, c, c.Mt, Kt, Nt, grids, None, 1)
        if kernel_key(rec) == target:
            return _note(
                rec,
                "prefetcher ring matmul: global_cb + note-only config dropped by runtime -> "
                "K=%d N=%d tiles, in0 on 2 cores" % (Kt, Nt),
            )
    raise _NoShrink("global_cb / prefetcher_pipes transport; no small K/N keeps the key")


def _mm_shrink(record, two_node):
    c = _MM(record)
    target = kernel_key(record)
    if (
        c.pc is not None
        and c.pc["kind"] == "MatmulMultiCoreReuseMultiCast1DProgramConfig"
        and _f(c.pc["fields"], "gather_in0", False)
    ):
        out = _gather_shrink(record, c, target)
        if out is None:
            raise _NoShrink("gather_in0: no 2-core ring keeps the key; not shrunk")
        return out
    if c.global_cb or c.prefetcher:
        return _global_cb_shrink(record, c, target)
    if c.pc is not None and c.pc["kind"] not in ("MatmulUnifiedProgramConfig", "MatmulMultiCoreProgramConfig"):
        cands = _mm_explicit_candidates(record, c)
    else:
        cands = _mm_auto_candidates(record, c)
    return _search(record, target, cands, two_node)


# ---- minimal_matmul -------------------------------------------------------------------------------------------------
def _min_shrink(record, two_node):
    target = kernel_key(record)
    op = record["op"]
    a, a_list, w = _min_parts(record)
    a0 = a_list[0]
    K_in0 = a0["shape"][-1]
    K = w["shape"][-2]
    M = _prod(a0["shape"]) // K_in0
    N_w = w["shape"][-1]
    chunks = int(_lit(_raw(record, "chunks")) or 1) if op.endswith("_split") else 1
    swiglu = bool(_lit(_raw(record, "fuse_swiglu")) or False)
    an, wn = _MIN_NAMES[op]
    rM, rK = a0["shape"][-2] % TILE, K % TILE
    nunit = chunks * (2 if swiglu else 1)

    def cands():
        # Mt up to 4: transpose_core_grid (M > N) with chunks=3 needs M >= 4 tiles when N = 3 tiles
        for Mt, Kt, Nu, gx, gy, kb in itertools.product((1, 2, 3, 4), (1, 2, 3, 4), (1, 2, 3), (1, 2), (1, 2), (1, 2)):
            lead_n = _prod(_shrink_batch(a0["shape"][:-2]))
            if rM and lead_n > 1:
                continue  # rows of a batched non-aligned input are not modelled
            Mn = _elems(Mt, rM)
            Kn = _elems(Kt, rK)
            Nn = Nu * nunit * TILE
            transpose = Mn > Nn
            rec = copy.deepcopy(record)
            # input(s)
            lead = list(a0["shape"][:-2])
            rows_shape = _shrink_batch(lead) + [Mn]
            if len(a_list) > 1:
                k_split = [x["shape"][-1] for x in a_list]
                parts = []
                kk = [Kn // 2 if Kn >= 2 * TILE else TILE, 0]
                kk[1] = max(TILE, Kn - kk[0])
                kn_total = kk[0] + kk[1]
                for x, kx in zip(a_list, kk):
                    y = copy.deepcopy(x)
                    y["shape"] = rows_shape + [kx]
                    y["mem"] = _mk_mem(y.get("mem"), y["shape"], (1, 1))
                    parts.append(y)
                newa = copy.deepcopy(a)
                newa["v"] = parts
                Kw = kn_total
                del k_split
            else:
                newa = copy.deepcopy(a0)
                newa["shape"] = rows_shape + [Kn]
                newa["mem"] = _mk_mem(newa.get("mem"), newa["shape"], (gx, gy))
                Kw = Kn
            _set(rec, an, newa)
            nw = copy.deepcopy(w)
            nw["shape"] = list(w["shape"][:-2]) + [Kw, Nn]
            nw["mem"] = _mk_mem(
                nw.get("mem"),
                nw["shape"],
                (NUM_DRAM_BANKS, 1) if (nw.get("mem") or {}).get("buffer") == "DRAM" else (gx, 1),
            )
            _set(rec, wn, nw)
            n_out = Nn // 2 if swiglu else Nn
            bt = _tensor(record, "bias_tensor")
            if bt is not None:
                nb = copy.deepcopy(bt)
                # the bias spans the weight's N (minimal_matmul_device_operation.cpp: b_logical[-1] == N), which
                # with fuse_swiglu is the gate/up width, twice the output's
                nb["shape"] = list(bt["shape"][:-1]) + [Nn if bt["shape"][-1] == w["shape"][-1] else n_out]
                _set(rec, "bias_tensor", nb)
            if op.endswith("addcmul_fused"):
                for nm in ("addcmul_input_tensor1", "addcmul_input_tensor2"):
                    tt = _tensor(record, nm)
                    nt_ = copy.deepcopy(tt)
                    bcast = _prod(tt["shape"][:-1]) == 1
                    nt_["shape"] = ([1] * (len(tt["shape"]) - 1) + [n_out]) if bcast else (rows_shape + [n_out])
                    nt_["mem"] = _mk_mem(nt_.get("mem"), nt_["shape"], (1, 1))
                    _set(rec, nm, nt_)
            cfg = {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "M_block_size": 1,
                    "K_block_size": kb,
                    # fuse_swiglu: an N block must hold whole gate/up tile pairs (minimal_matmul_program_descriptor.cpp
                    # "N_block_tiles ... all even")
                    "N_block_size": 2 if swiglu else 1,
                    "subblock_h": 1,
                    "subblock_w": 1,
                    "compute_with_storage_grid_size": [gx, gy],
                },
            }
            _set(rec, "config", cfg)
            om = _mem_kw(rec)
            if om is not None and om.get("shard"):
                nm_ = _mk_mem(om, rows_shape + [n_out // chunks], (gx, gy))
                nm_["k"] = "mem"
                _set(rec, "memory_config", nm_)
            _set_outs(rec, [rows_shape + [n_out // chunks]] * chunks)
            _fix_dtypes(rec)
            yield (gx * gy, Mt * Kt * Nu), rec
            del transpose

    return _search(record, target, cands(), two_node)


# ---- sparse_matmul -------------------------------------------------------------------------------------------------
def _sparse_shrink(record, two_node):
    target = kernel_key(record)
    a = _tensor(record, "input_tensor_a")
    b = _tensor(record, "input_tensor_b")
    sp = _tensor(record, "sparsity")
    a_sp = bool(_lit(_raw(record, "is_input_a_sparse")) or False)
    bs = _raw(record, "is_input_b_sparse")
    b_sp = True if bs is None else bool(_lit(bs))
    nnz = _lit(_raw(record, "nnz"))
    if _tensor(record, "indices") is not None:
        raise _NoShrink("indexed (gather) sparse_matmul: indices content must stay consistent; not shrunk")
    a_b = _shrink_batch(a["shape"][:-2])
    b_b = _shrink_batch(b["shape"][:-2])
    blA, blB = _prod(a_b), _prod(b_b)
    bl = blB if (a_sp and b_sp) else (blA if a_sp else blA * blB)
    old_blA, old_blB = _prod(a["shape"][:-2]), _prod(b["shape"][:-2])
    old_bl = old_blB if (a_sp and b_sp) else (old_blA if a_sp else old_blA * old_blB)
    rM, rK = a["shape"][-2] % TILE, a["shape"][-1] % TILE
    cfg = _cfg(record, "program_config")

    def cands():
        for pm, pn, w, kb, padN, ncores, half_w in itertools.product(
            (1, 2), (1, 2), (1, 2), (1, 2), (0, 1), (1, 2), (False, True)
        ):
            if (padN and pn < 2) or (half_w and pn < 2):
                continue
            Mt, Kt, Nt = pm, w * kb, ncores * pn - padN
            rec = copy.deepcopy(record)
            na = copy.deepcopy(a)
            na["shape"] = a_b + [_elems(Mt, rM), _elems(Kt, rK)]
            nb = copy.deepcopy(b)
            nb["shape"] = b_b + [_elems(Kt, rK), Nt * TILE]
            _set(rec, "input_tensor_a", na)
            _set(rec, "input_tensor_b", nb)
            ns = copy.deepcopy(sp)
            r = len(sp["shape"])
            ns["shape"] = ([1] * (r - 2) + [bl // blB, blB]) if r >= 2 else [bl]
            _set(rec, "sparsity", ns)
            if nnz is not None:
                new_nnz = bl if nnz >= old_bl else max(1, min(bl - 1, nnz))
                _set(rec, "nnz", {"k": "lit", "v": new_nnz})
            pc = copy.deepcopy(cfg)
            pc["fields"].update(
                {
                    "compute_with_storage_grid_size": [ncores, 1],
                    "in0_block_w": w,
                    "per_core_M": pm,
                    "per_core_N": pn,
                    "out_block_h": pm,
                    "out_block_w": pn // 2 if half_w else pn,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                }
            )
            _set(rec, "program_config", pc)
            bias = _tensor(record, "bias")
            if bias is not None:
                nbias = copy.deepcopy(bias)
                nbias["shape"] = list(bias["shape"][:-1]) + [Nt * TILE]
                if len(nbias["shape"]) >= 3:
                    nbias["shape"][-3] = blB
                _set(rec, "bias", nbias)
            outs = rec.get("outs") or []
            if outs and outs[0]:
                rec["outs"] = [dict(copy.deepcopy(outs[0]), shape=None)]
                rec["outs"] = [None]
            _fix_dtypes(rec)
            yield (ncores, Mt * Kt * Nt), rec

    return _search(record, target, cands(), two_node)


# --------------------------------------------------------------------------------------------------------------------
# Public: shrink
# --------------------------------------------------------------------------------------------------------------------
def _note(rec, msg):
    rec["notes"] = (rec.get("notes") or "") + " | shrink: " + msg
    return rec


def _default_out_mem(rec):
    """matmul / linear without memory_config write DRAM interleaved (matmul.cpp: memory_config.value_or(
    DRAM_MEMORY_CONFIG)); a recorded out placement inferred from the inputs is stale."""
    if rec.get("op") not in (
        "ttnn.matmul",
        "ttnn.linear",
        "ttnn.experimental.quasar.matmul",
        "ttnn.experimental.quasar.linear",
    ):
        return
    if _raw(rec, "memory_config") is not None or _raw(rec, "optional_output_tensor") is not None:
        return
    for o in rec.get("outs") or []:
        if isinstance(o, dict) and o.get("mem") and o["mem"] != _INTERLEAVED_DRAM:
            o["mem"] = dict(_INTERLEAVED_DRAM)
            _note(rec, "out placement -> DRAM interleaved (no memory_config: op default)")


def shrink(record, two_node=False) -> dict:
    """Smallest record with the same kernel_key (<= 8x4 grid, shard grids from (0,0)).

    Block-float never survives: BFLOAT8_B/BFLOAT4_B -> MXFP8_E4M3 where the op accepts MX, else BFLOAT16 (also on
    records returned otherwise unchanged). If that dtype swap changes the key, the record carries
    ``key_changed_by_dtype = True`` and a note (cannot happen with this model: bf16/bfp/MX are one dtype class).

    two_node=True ignores the ``roles`` element (2D-mcast sender/receiver roles along both grid axes) so a 2D
    matmul / minimal_matmul can be squeezed onto 2 cores for the two-node emulator, at the cost of one receiver role.
    """
    out = _shrink_inner(record, two_node)
    _default_out_mem(out)
    had_bfp = any(
        x in repr(record.get("args")) + repr(record.get("kwargs")) + repr(record.get("outs")) for x in BLOCK_FLOATS
    )
    if had_bfp:
        before = kernel_key(out)
        _fix_dtypes(out)
        after = kernel_key(out)
        rep, why = _mx_policy(out)
        if rep != MX_DTYPE:
            out = _note(out, f"block-float -> BFLOAT16 ({why})")
        else:
            out = _note(out, "block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)")
        if before != after and before[0] not in ("UNRESOLVED", "UNHANDLED"):
            out["notes"] += f" | bfp-only path unreachable on Quasar: key {before} -> {after}"
            out["key_changed_by_dtype"] = True
    return out


def _shrink_inner(record, two_node):
    rec = copy.deepcopy(record)
    key = kernel_key(rec)
    if key[0] in ("UNRESOLVED", "UNHANDLED"):
        return _note(rec, f"unchanged ({key[0]})")
    op = rec["op"]
    try:
        if op in ("ttnn.matmul", "ttnn.linear", "ttnn.experimental.quasar.matmul", "ttnn.experimental.quasar.linear"):
            out = _mm_shrink(rec, two_node)
        elif op in _MIN_NAMES:
            out = _min_shrink(rec, two_node)
        elif op == "ttnn.sparse_matmul":
            out = _sparse_shrink(rec, two_node)
        else:
            out = None
    except _NoShrink as e:
        return _note(rec, f"unchanged: {e}")
    if out is None:
        return _note(rec, "cannot fit 8x4 grid (or <= search space) with the same kernel key; unchanged")
    return _note(out, "shrunk by kernel_keys/matmul.py")


# --------------------------------------------------------------------------------------------------------------------
# Self-check
# --------------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":

    def T(shape, dtype="BFLOAT16", mem=None, layout="TILE"):
        return {"k": "t", "shape": shape, "dtype": dtype, "layout": layout, "mem": mem or dict(_INTERLEAVED_DRAM)}

    def MEM(layout, buffer, grid=None, shape=None, orient="ROW_MAJOR", kw=False):
        m = {"layout": layout, "buffer": buffer, "shard": None}
        if grid is not None:
            m["shard"] = {"grid": [grid], "shape": shape, "orientation": orient}
        if kw:
            m["k"] = "mem"
        return m

    def CFG(kind, **fields):
        return {"k": "cfg", "kind": kind, "fields": fields}

    def R(op, args, kwargs=None, outs=None):
        return {"op": op, "args": args, "kwargs": kwargs or {}, "outs": outs or [], "notes": ""}

    L1_INT = MEM("INTERLEAVED", "L1", kw=True)
    HIFI4_FP32 = CFG("WormholeComputeKernelConfig", math_fidelity="HiFi4", fp32_dest_acc_en=True, packer_l1_acc=True)
    HIFI2 = CFG("WormholeComputeKernelConfig", math_fidelity="HiFi2", fp32_dest_acc_en=False, packer_l1_acc=True)

    examples = {}

    # ---- ttnn.linear / ttnn.matmul : no program config (auto picker) -------------------------------------------
    examples["auto"] = [
        # SD/flux-style DRAM-interleaved 2D (the 640x320 / 320x640 / 320x320 family must collapse)
        R("ttnn.linear", [T([1, 1, 1024, 640]), T([1, 1, 640, 320])]),
        R("ttnn.linear", [T([1, 1, 1024, 320]), T([1, 1, 320, 640])]),
        R("ttnn.linear", [T([1, 1, 1024, 320]), T([1, 1, 320, 320])]),
        # narrow decode-like (M=32): 1D mcast_in0
        R("ttnn.matmul", [T([1, 1, 32, 2048]), T([1, 1, 2048, 8192])]),
        # tall: 1D mcast_in1
        R("ttnn.matmul", [T([1, 1, 8192, 256]), T([1, 1, 256, 64])]),
        # bias + gelu with core_grid -> fused activation in the auto 2D config
        R(
            "ttnn.linear",
            [T([1, 1, 1024, 1024]), T([1, 1, 1024, 4096], "BFLOAT8_B")],
            {
                "bias": T([1, 1, 1, 4096]),
                "activation": {"k": "lit", "v": "gelu"},
                "core_grid": {"k": "lit", "v": [8, 4]},
            },
        ),
        # bias + silu without core_grid -> activation is a trailing unary
        R(
            "ttnn.linear",
            [T([1, 1, 512, 1536]), T([1, 1, 1536, 1536])],
            {"bias": T([1, 1, 1, 1536]), "activation": {"k": "lit", "v": "silu"}, "compute_kernel_config": HIFI4_FP32},
        ),
        # batched BMM (attention scores): Reuse
        R("ttnn.matmul", [T([1, 8, 128, 64]), T([1, 8, 64, 128])]),
        # transpose_b
        R("ttnn.matmul", [T([1, 1, 256, 128]), T([1, 1, 512, 128])], {"transpose_b": {"k": "lit", "v": True}}),
        # L1 interleaved small -> MatmulMultiCoreProgramConfig
        R(
            "ttnn.matmul",
            [T([1, 1, 64, 64], mem=MEM("INTERLEAVED", "L1")), T([1, 1, 64, 64])],
            {"memory_config": L1_INT},
        ),
        # width-sharded A -> auto 1D mcast_in0 from the shard spec
        R(
            "ttnn.matmul",
            [T([1, 1, 32, 2048], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 3], [32, 64])), T([1, 1, 2048, 1024])],
            {"memory_config": MEM("WIDTH_SHARDED", "L1", kw=True)},
        ),
        # unresolved
        R(
            "ttnn.linear",
            [T([1, 1, {"k": "expr", "v": "seq_len"}, 2048]), T([1, 1, 2048, 2048], "BFLOAT8_B")],
            {"dtype": {"k": "dtype", "v": "BFLOAT8_B"}},
        ),
    ]

    # ---- 1D mcast (decode width-sharded) ----------------------------------------------------------------------
    def CFG1D(grid, w, pm, pn, mcast_in0=True, fuse_batch=True, act=None, sbh=1, sbw=1):
        return CFG(
            "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            compute_with_storage_grid_size=list(grid),
            in0_block_w=w,
            out_subblock_h=sbh,
            out_subblock_w=sbw,
            per_core_M=pm,
            per_core_N=pn,
            fuse_batch=fuse_batch,
            fused_activation=act,
            mcast_in0=mcast_in0,
        )

    examples["1d"] = [
        # llama decode QKV: A width-sharded on 8x4, out width-sharded
        R(
            "ttnn.linear",
            [
                T([1, 1, 32, 2048], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 3], [32, 64])),
                T([1, 1, 2048, 3072], "BFLOAT8_B"),
            ],
            {
                "program_config": CFG1D((8, 4), 2, 1, 3),
                "memory_config": MEM("WIDTH_SHARDED", "L1", kw=True),
                "compute_kernel_config": HIFI2,
            },
        ),
        # same shape class, different numbers -> same key
        R(
            "ttnn.linear",
            [
                T([1, 1, 32, 4096], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 3], [32, 128])),
                T([1, 1, 4096, 1024], "BFLOAT4_B"),
            ],
            {
                "program_config": CFG1D((8, 4), 4, 1, 1),
                "memory_config": MEM("WIDTH_SHARDED", "L1", kw=True),
                "compute_kernel_config": HIFI2,
            },
        ),
        # interleaved A, mcast_in0 with silu fused
        R(
            "ttnn.linear",
            [T([1, 1, 32, 1024]), T([1, 1, 1024, 4096])],
            {"program_config": CFG1D((8, 4), 2, 1, 4, act="silu")},
        ),
        # prefill mcast_in1 (tall), interleaved
        R(
            "ttnn.linear",
            [T([1, 1, 2048, 512]), T([1, 1, 512, 256])],
            {"program_config": CFG1D((8, 4), 2, 2, 8, mcast_in0=False)},
        ),
        # gpt-oss style: mcast_in1, height-sharded A
        R(
            "ttnn.matmul",
            [T([1, 1, 1024, 256], mem=MEM("HEIGHT_SHARDED", "L1", [0, 0, 7, 3], [32, 256])), T([1, 1, 256, 128])],
            {
                "program_config": CFG1D((8, 4), 8, 1, 4, mcast_in0=False),
                "memory_config": MEM("HEIGHT_SHARDED", "L1", kw=True),
            },
        ),
        # mcast_in0 with bias + fp32
        R(
            "ttnn.linear",
            [T([1, 1, 32, 1536]), T([1, 1, 1536, 1536])],
            {
                "bias": T([1, 1, 32, 1536]),
                "program_config": CFG1D((8, 4), 3, 1, 2),
                "compute_kernel_config": HIFI4_FP32,
            },
        ),
    ]

    # ---- 2D mcast (prefill) ------------------------------------------------------------------------------------
    def CFG2D(grid, w, pm, pn, tm=False, act=None, fuse_batch=False):
        return CFG(
            "MatmulMultiCoreReuseMultiCastProgramConfig",
            compute_with_storage_grid_size=list(grid),
            in0_block_w=w,
            out_subblock_h=1,
            out_subblock_w=4,
            per_core_M=pm,
            per_core_N=pn,
            transpose_mcast=tm,
            fused_activation=act,
            fuse_batch=fuse_batch,
        )

    examples["2d"] = [
        R(
            "ttnn.linear",
            [T([1, 1, 4096, 4096]), T([1, 1, 4096, 1536], "BFLOAT8_B")],
            {"program_config": CFG2D((8, 8), 4, 16, 6)},
        ),
        R("ttnn.linear", [T([1, 1, 1024, 2048]), T([1, 1, 2048, 2048])], {"program_config": CFG2D((8, 4), 4, 8, 8)}),
        R(
            "ttnn.linear",
            [T([1, 1, 2048, 3072]), T([1, 1, 3072, 8192], "BFLOAT4_B")],
            {"program_config": CFG2D((8, 8), 4, 8, 32, act="silu"), "compute_kernel_config": HIFI2},
        ),
        # block-sharded A, block-sharded out (qwen vision)
        R(
            "ttnn.linear",
            [T([1, 1, 1024, 1280], mem=MEM("BLOCK_SHARDED", "L1", [0, 0, 4, 7], [128, 256])), T([1, 1, 1280, 1280])],
            {"program_config": CFG2D((5, 8), 8, 4, 8), "memory_config": MEM("BLOCK_SHARDED", "L1", kw=True)},
        ),
        # padded last core row/col
        R("ttnn.linear", [T([1, 1, 1000, 2000]), T([1, 1, 2000, 1000])], {"program_config": CFG2D((8, 4), 1, 8, 4)}),
        # transpose_mcast + bias
        R(
            "ttnn.linear",
            [
                T([1, 1, 512, 512], mem=MEM("BLOCK_SHARDED", "L1", [0, 0, 3, 3], [128, 128], "COL_MAJOR")),
                T([1, 1, 512, 512]),
            ],
            {
                "bias": T([1, 1, 32, 512]),
                "program_config": CFG2D((4, 4), 4, 4, 4, tm=True),
                "memory_config": MEM("BLOCK_SHARDED", "L1", kw=True),
            },
        ),
    ]

    # ---- DRAM-sharded (decode) ---------------------------------------------------------------------------------
    def CFGDS(w, pm, pn, act=None):
        return CFG(
            "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
            in0_block_w=w,
            per_core_M=pm,
            per_core_N=pn,
            fused_activation=act,
        )

    examples["dram_sharded"] = [
        R(
            "ttnn.linear",
            [
                T([1, 1, 32, 2560], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 1], [32, 160])),
                T([1, 1, 2560, 9728], "BFLOAT4_B", MEM("WIDTH_SHARDED", "DRAM", [0, 0, 11, 0], [2560, 832])),
            ],
            {
                "program_config": CFGDS(5, 1, 19),
                "memory_config": MEM("WIDTH_SHARDED", "L1", kw=True),
                "dtype": {"k": "dtype", "v": "BFLOAT16"},
            },
        ),
        R(
            "ttnn.linear",
            [
                T([1, 1, 32, 4096], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 3], [32, 128])),
                T([1, 1, 4096, 2560], "BFLOAT8_B", MEM("WIDTH_SHARDED", "DRAM", [0, 0, 11, 0], [4096, 224])),
            ],
            {
                "program_config": CFGDS(4, 1, 3),
                "memory_config": MEM("WIDTH_SHARDED", "L1", kw=True),
                "dtype": {"k": "lit", "v": "BFLOAT8_B"},
            },
            [T([1, 1, 32, 2560], "BFLOAT8_B", MEM("WIDTH_SHARDED", "L1"))],
        ),
        R(
            "ttnn.linear",
            [
                T([1, 1, 32, 2048], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 1], [32, 128])),
                T([1, 1, 2048, 8192], "BFLOAT8_B", MEM("WIDTH_SHARDED", "DRAM", [0, 0, 11, 0], [2048, 704])),
            ],
            {
                "program_config": CFGDS(4, 1, 16, act="silu"),
                "memory_config": MEM("WIDTH_SHARDED", "L1", kw=True),
                "compute_kernel_config": HIFI2,
            },
        ),
        # in0_block_w wider than one in0 shard -> IN0_MULTISHARD
        R(
            "ttnn.linear",
            [
                T([1, 1, 32, 1024], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 3], [32, 32])),
                T([1, 1, 1024, 512], "BFLOAT8_B", MEM("WIDTH_SHARDED", "DRAM", [0, 0, 11, 0], [1024, 64])),
            ],
            {"program_config": CFGDS(8, 1, 1), "memory_config": MEM("WIDTH_SHARDED", "L1", kw=True)},
        ),
        # padding-only banks (N smaller than banks * shard)
        R(
            "ttnn.linear",
            [
                T([1, 1, 32, 1024], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 0], [32, 128])),
                T([1, 1, 1024, 128], "BFLOAT8_B", MEM("WIDTH_SHARDED", "DRAM", [0, 0, 11, 0], [1024, 32])),
            ],
            {"program_config": CFGDS(4, 1, 1), "memory_config": MEM("WIDTH_SHARDED", "L1", kw=True)},
        ),
        R(
            "ttnn.linear",
            [
                T([1, 1, 64, 2048], mem=MEM("WIDTH_SHARDED", "L1", [0, 0, 7, 1], [64, 128])),
                T([1, 1, 2048, 1536], "BFLOAT8_B", MEM("WIDTH_SHARDED", "DRAM", [0, 0, 11, 0], [2048, 128])),
            ],
            {"program_config": CFGDS(4, 2, 3), "memory_config": MEM("WIDTH_SHARDED", "L1", kw=True)},
        ),
    ]

    # ---- quasar fork (unified auto) ----------------------------------------------------------------------------
    examples["qsr"] = [
        R("ttnn.experimental.quasar.linear", [T([1, 1, 128, 2048]), T([1, 1, 2048, 8192])]),
        R("ttnn.experimental.quasar.linear", [T([1, 1, 32, 2048]), T([1, 1, 2048, 2048])]),
        R("ttnn.experimental.quasar.linear", [T([1, 1, 32, 2048]), T([1, 1, 2048, 512])], {"bias": T([1, 1, 1, 512])}),
        R(
            "ttnn.experimental.quasar.linear",
            [T([1, 1, 32, 2048]), T([1, 1, 2048, 512])],
            {"activation": {"k": "lit", "v": "silu"}},
        ),
        R("ttnn.experimental.quasar.matmul", [T([1, 8, 32, 64]), T([1, 8, 64, 32])]),
        R(
            "ttnn.experimental.quasar.matmul",
            [T([1, 1, 32, 64]), T([1, 1, 32, 64])],
            {"transpose_b": {"k": "lit", "v": True}},
        ),
    ]

    # ---- minimal_matmul -----------------------------------------------------------------------------------------
    MMC = CFG(
        "MinimalMatmulConfig",
        M_block_size=8,
        K_block_size=8,
        N_block_size=8,
        subblock_h=2,
        subblock_w=2,
        compute_with_storage_grid_size=[8, 8],
    )
    examples["minimal"] = [
        R(
            "ttnn.experimental.minimal_matmul",
            [
                T([1, 2, 2048, 2560]),
                T([1, 1, 2560, 6144], "BFLOAT8_B", MEM("WIDTH_SHARDED", "DRAM", [0, 0, 11, 0], [2560, 512])),
            ],
            {"config": MMC},
        ),
        R(
            "ttnn.experimental.minimal_matmul",
            [T([1, 4096, 3072]), T([3072, 3072])],
            {"bias_tensor": T([1, 3072]), "config": MMC},
        ),
        R(
            "ttnn.experimental.minimal_matmul",
            [T([1, 4096, 3072]), T([3072, 12288])],
            {"fused_activation": {"k": "lit", "v": "gelu"}},
        ),
        R("ttnn.experimental.minimal_matmul", [T([1, 1, 32, 3072]), T([3072, 3072])], {"config": MMC}),
        R(
            "ttnn.experimental.minimal_matmul_split",
            [T([1, 4096, 3072]), T([3072, 9216])],
            {"chunks": {"k": "lit", "v": 3}, "bias_tensor": T([1, 9216]), "config": MMC},
        ),
        R(
            "ttnn.experimental.dit_minimal_matmul_addcmul_fused",
            [T([1, 4096, 3072]), T([3072, 3072]), {"k": "lit", "v": 1.0}, T([1, 4096, 3072]), T([1, 1, 3072])],
            {"config": MMC},
        ),
        R(
            "ttnn.experimental.minimal_matmul",
            [T([1, 4096, 3072]), T([3072, 16384])],
            {"fuse_swiglu": {"k": "lit", "v": True}, "config": MMC},
        ),
    ]

    # ---- sparse_matmul (gpt-oss MoE) ---------------------------------------------------------------------------
    SPC = CFG1D((8, 4), 2, 1, 3)
    examples["sparse"] = [
        R(
            "ttnn.sparse_matmul",
            [T([1, 4, 32, 2880]), T([1, 32, 2880, 2880], "BFLOAT8_B"), T([1, 1, 4, 32], layout="ROW_MAJOR")],
            {"program_config": SPC, "nnz": {"k": "lit", "v": 16}, "is_input_a_sparse": {"k": "lit", "v": False}},
        ),
        R(
            "ttnn.sparse_matmul",
            [T([1, 4, 32, 2880]), T([1, 32, 2880, 2880], "BFLOAT8_B"), T([1, 1, 4, 32], layout="ROW_MAJOR")],
            {"program_config": SPC, "is_input_a_sparse": {"k": "lit", "v": False}},
        ),
        R(
            "ttnn.sparse_matmul",
            [T([4, 32, 32, 2880]), T([1, 32, 2880, 2880], "BFLOAT8_B"), T([1, 1, 4, 32], layout="ROW_MAJOR")],
            {"program_config": SPC, "nnz": {"k": "lit", "v": 32}, "is_input_a_sparse": {"k": "lit", "v": True}},
        ),
        R(
            "ttnn.sparse_matmul",
            [T([1, 4, 32, 2880]), T([1, 32, 2880, 2880], "BFLOAT8_B"), T([1, 1, 4, 32], layout="ROW_MAJOR")],
            {"program_config": SPC, "nnz": {"k": "lit", "v": 16}, "bias": T([1, 32, 1, 2880])},
        ),
        R(
            "ttnn.sparse_matmul",
            [T([1, 4, 32, 2880]), T([1, 32, 2880, 2880], "BFLOAT8_B"), T([1, 1, 4, 32], layout="ROW_MAJOR")],
            {
                "program_config": CFG1D((8, 4), 2, 1, 4),
                "nnz": {"k": "lit", "v": 16},
                "compute_kernel_config": HIFI4_FP32,
            },
        ),
        R(
            "ttnn.sparse_matmul",
            [T([1, 4, 32, 2880]), T([1, 32, 2880, 5760], "BFLOAT8_B"), T([1, 1, 4, 32], layout="ROW_MAJOR")],
            {"program_config": CFG1D((8, 4), 2, 1, 6), "nnz": {"k": "lit", "v": 16}},
        ),
    ]

    def cores_of(r):
        k = kernel_key(r)
        if r["op"] in _MIN_NAMES:
            g = _cfg(r, "config")["fields"]["compute_with_storage_grid_size"]
            return g[0] * g[1], tuple(g)
        if r["op"] == "ttnn.sparse_matmul":
            g = _cfg(r, "program_config")["fields"]["compute_with_storage_grid_size"]
            return g[0] * g[1], tuple(g)
        c = _MM(r)
        if c.pc is None and k[0] == "qsr::MatmulUnifiedProgramFactory":
            return c.Mt * c.Nt, None
        cfg = c.pc if c.pc is not None else c.auto_config(c.act if c.core_grid else None)
        return _mm_cores(c, cfg)

    def no_bfp(r):
        s = repr(r.get("args")) + repr(r.get("kwargs")) + repr(r.get("outs"))
        return all(x not in s for x in BLOCK_FLOATS)

    failures = 0
    for fam, recs in examples.items():
        print(f"== {fam}")
        for i, r in enumerate(recs):
            k = kernel_key(r)
            s = shrink(r)
            ks = kernel_key(s)
            assert no_bfp(s), (fam, i, "block-float left in shrunk record")
            if k[0] == "UNRESOLVED":
                assert ks[0] == "UNRESOLVED" and "unchanged" in s["notes"], (fam, i)
                print(f"  [{i}] UNRESOLVED -> unchanged")
                continue
            ok = ks == k or s.get("key_changed_by_dtype", False)
            n, g = cores_of(s)
            fits = g is None or (g[0] <= MAX_X and g[1] <= MAX_Y)
            flag = "OK " if ok and fits and no_bfp(s) else "BAD"
            if not (ok and fits):
                failures += 1
            print(f"  [{i}] {flag} {k[0]:<62} cores={n} grid={g}  {s['notes'].strip(' |')[:60]}")
            if not ok:
                print("      key   ", k)
                print("      shrunk", ks)
            # two-node mode never grows the core count
            s2 = shrink(r, two_node=True)
            assert _strip_roles(kernel_key(s2)) == _strip_roles(k), (fam, i)

    # duplicates collapse: the 640x320 / 320x640 / 320x320 family is one key
    a = examples["auto"]
    assert kernel_key(a[0]) == kernel_key(a[2]), "640x320 / 320x320 should collapse"
    assert kernel_key(a[0]) == kernel_key(a[1]), "320x640 (partial last core column) collapses too"
    assert kernel_key(examples["1d"][0]) == kernel_key(
        examples["1d"][1]
    ), "decode QKV / WO width-sharded should collapse"
    assert kernel_key(examples["dram_sharded"][0]) == kernel_key(examples["dram_sharded"][1])
    assert kernel_key(examples["2d"][0]) == kernel_key(examples["2d"][1])
    # ...but code-path differences do not
    assert kernel_key(examples["sparse"][0]) != kernel_key(examples["sparse"][1]), "nnz vs batch_valid_dfb"
    assert kernel_key(examples["2d"][1]) != kernel_key(examples["2d"][2]), "fused silu"
    assert kernel_key(examples["dram_sharded"][1]) != kernel_key(examples["dram_sharded"][3]), "IN0_MULTISHARD"
    # 2D shrinks to 2x2, 1D to <= 2 cores
    assert cores_of(shrink(examples["2d"][1]))[0] == 4
    assert cores_of(shrink(examples["1d"][0]))[0] <= 2
    assert cores_of(shrink(examples["2d"][1], two_node=True))[0] <= 2
    # block-float -> MXFP8_E4M3 where MX is accepted, BFLOAT16 (+ note) where the op rejects it
    s_ds = shrink(examples["dram_sharded"][0])
    assert _tensor(s_ds, "input_tensor_b")["dtype"] == MX_DTYPE and "MXFP8" in s_ds["notes"]
    s_mm = shrink(examples["minimal"][0])
    assert _tensor(s_mm, "weight_tensor")["dtype"] == "BFLOAT16" and "rejects MX" in s_mm["notes"]
    s_sp = shrink(examples["sparse"][0])
    assert _tensor(s_sp, "input_tensor_b")["dtype"] == MX_DTYPE
    assert failures == 0, f"{failures} shrink failures"
    print("all matmul kernel-key self-checks passed")
