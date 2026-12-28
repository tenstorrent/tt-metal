# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
"""Host side of the ND stage probe: inputs, program building, result analysis.

The probe is a matmul kernel that runs at high duty on every core, next to a checker kernel on the same core that
compares the output run-to-run. Only a result record and the iteration-0 output copy leave the core, once per launch.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
import yaml
from loguru import logger

import ttnn
from tt_py_test_utils_common import nd_core_map
from tt_py_test_utils_common.chip_identity import chip_identities, ident_str

KERNEL_DIR = "tests/didt/nd_stage/kernels"
COMPUTE_KERNEL = f"{KERNEL_DIR}/nd_stage_compute.cpp"
CHECKER_KERNEL = f"{KERNEL_DIR}/nd_stage_checker.cpp"

CB_IN0, CB_IN1, CB_OUT = 0, 1, 16
RT, CT, KT = 2, 2, 8  # matmul block: 2x2 output tiles fill half-sync fp32 DEST, 8 k-tiles per sweep
DST_TILES = RT * CT
IN0_TILES, IN1_TILES = RT * KT, KT * CT
IN_TILE_BYTES, OUT_TILE_BYTES = 2048, 4096  # bf16 operands, fp32 output
# Matmul blocks per iteration, one output push each. cb_out holds two pushes, so each slot ends as the sum of
# 14 partials.
BLOCKS = 28
# The checker compares the last two pushes of an iteration: the final sum of each cb_out slot, and one push from
# each half of half-sync DEST.
CHECK_LAST = 2
REF_BYTES = CHECK_LAST * DST_TILES * OUT_TILE_BYTES

# Result words; mirrors kernels/nd_stage_result.h.
MAGIC_CHECKER = 0x4E445354
NO_ITER = 0xFFFFFFFF
INJECT_XOR = 1 << 20  # fp32 mantissa bit 20
(
    W_MAGIC,
    W_ITERS_DONE,
    W_ITERS_CHECKED,
    W_BAD_ITERS,
    W_BAD_WORDS,
    W_FIRST_BAD_ITER,
    W_FIRST_BAD_WORD,
    W_FIRST_GOT,
    W_FIRST_REF,
    W_LAST_BAD_ITER,
    W_XOR_UNION,
    W_ROW_MASK,
    W_COL_MASK,
    W_TILE_MASK,
    W_ARC_START,
    W_ARC_END,
    W_CYCLES_LO,
    W_CYCLES_HI,
    W_N_SAMPLES,
    W_CORE_ID,
    W_BIT_HIST,  # 8 words: a saturating u8 count per element bit position
) = range(21)
W_SAMPLES = W_BIT_HIST + 8
MAX_SAMPLES = 4
W_COUNT = W_SAMPLES + 4 * MAX_SAMPLES
RESULT_BYTES = 256


# ---------------------------------------------------------------------------------------------- data


def tilize(x):
    """[R*32, C*32] -> flat elements in tile order (row-major tiles, four 16x16 faces each row-major)."""
    r, c = x.shape[0] // 32, x.shape[1] // 32
    return x.reshape(r, 32, c, 32).permute(0, 2, 1, 3).reshape(r, c, 2, 16, 2, 16).permute(0, 1, 2, 4, 3, 5).reshape(-1)


def _bytes(t):
    return t.contiguous().view(torch.uint8).numpy().copy()


def make_inputs():
    """(in0 bytes, in1 bytes): tilized bf16 operands, the same on every core.

    The partial sums of random operands are not exact, so there is no golden; the cross-core consensus stands in.
    """
    gen = torch.Generator().manual_seed(0)
    a = torch.randn((RT * 32, KT * 32), generator=gen).to(torch.bfloat16)
    b = torch.randn((KT * 32, CT * 32), generator=gen).to(torch.bfloat16)
    in0, in1 = _bytes(tilize(a)), _bytes(tilize(b))
    assert len(in0) == IN0_TILES * IN_TILE_BYTES and len(in1) == IN1_TILES * IN_TILE_BYTES
    return in0, in1


# ----------------------------------------------------------------------------------------- inject


@dataclass(frozen=True)
class Inject:
    """A flipped output bit on one core, on every device."""

    core: tuple
    iteration: int


def parse_inject(spec):
    """ "x,y" or "x,y@iter". The default iteration is 1; 0 corrupts the reference copy, which the host catches by
    consensus instead of run-to-run."""
    if not spec:
        return None
    core, _, it = spec.partition("@")
    xy = core.split(",")
    assert len(xy) == 2, f"ND_INJECT={spec!r}: want x,y[@iter]"
    return Inject((int(xy[0]), int(xy[1])), int(it) if it else 1)


# --------------------------------------------------------------------------------------- program


def _sharded(mesh, grid_crs, rows):
    """HEIGHT_SHARDED uint8 L1 tensor, one row per core of grid_crs in row-major core order."""
    shard_bytes = rows.shape[1]
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid_crs, [1, shard_bytes], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        torch.from_numpy(rows),
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _pad64(n):
    return max(64, (n + 63) // 64 * 64)


class Runner:
    """Holds the grid and the inputs; builds and runs the probe on every core of the grid."""

    def __init__(self, mesh, gx, gy, inject=None):
        self.mesh = mesh
        self.inject = inject
        self.cores = [(x, y) for y in range(gy) for x in range(gx)]  # row-major = shard order
        self.index = {c: i for i, c in enumerate(self.cores)}
        self.grid_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        self.inputs = make_inputs()

    def _group(self, iters, t):
        crs = self.grid_crs
        cbs = []
        for cb, key, tiles in ((CB_IN0, "in0", IN0_TILES), (CB_IN1, "in1", IN1_TILES)):
            d = ttnn.cb_descriptor_from_sharded_tensor(
                cb, t[key], address_offset=0, total_size=tiles * IN_TILE_BYTES, core_ranges=crs
            )
            d.format_descriptors = [ttnn.CBFormatDescriptor(cb, ttnn.bfloat16, IN_TILE_BYTES)]
            cbs.append(d)
        cbs.append(
            ttnn.CBDescriptor(
                total_size=2 * DST_TILES * OUT_TILE_BYTES,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_OUT, ttnn.float32, OUT_TILE_BYTES)],
            )
        )
        compute_rt, checker_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ref_addr, res_addr = t["ref"].buffer_address(), t["result"].buffer_address()
        inj = self.inject
        for x, y in self.cores:
            hit = inj is not None and inj.core == (x, y)
            compute_rt[x][y] = [iters, BLOCKS]
            checker_rt[x][y] = [
                iters,
                BLOCKS,
                DST_TILES,
                CHECK_LAST,
                OUT_TILE_BYTES,
                IN0_TILES,
                IN1_TILES,
                ref_addr,
                res_addr,
                self.index[(x, y)],
                *([inj.iteration, 0, INJECT_XOR] if hit else [NO_ITER, 0, 0]),
            ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=COMPUTE_KERNEL,
                core_ranges=crs,
                compile_time_args=[CB_IN0, CB_IN1, CB_OUT, RT, CT, KT],
                runtime_args=compute_rt,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            ),
            ttnn.KernelDescriptor(
                kernel_source=CHECKER_KERNEL,
                core_ranges=crs,
                compile_time_args=[CB_IN0, CB_IN1, CB_OUT],
                runtime_args=checker_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
        ]
        return kernels, cbs

    def _tensors(self):
        n = len(self.cores)
        t = {}
        for key, data in zip(("in0", "in1"), self.inputs):
            rows = np.zeros((n, _pad64(len(data))), np.uint8)
            rows[:, : len(data)] = data
            t[key] = _sharded(self.mesh, self.grid_crs, rows)
        t["ref"] = _sharded(self.mesh, self.grid_crs, np.zeros((n, _pad64(REF_BYTES)), np.uint8))
        t["result"] = _sharded(self.mesh, self.grid_crs, np.zeros((n, RESULT_BYTES), np.uint8))
        return t

    def run(self, iters, t=None):
        """One program launch, `iters` iterations on every core. Returns (tensors, wall seconds)."""
        t = t or self._tensors()
        kernels, cbs = self._group(iters, t)
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        io = list(t.values())
        start = time.perf_counter()
        ttnn.generic_op(io, program)
        ttnn.synchronize_device(self.mesh)
        wall = time.perf_counter() - start
        return t, wall

    def calibrate(self, seconds, min_wall=0.3):
        """Iterations that fill `seconds`."""
        t = self._tensors()
        self.run(2, t)  # compile + warm-up
        n = 8
        while True:
            _, wall = self.run(n, t)
            if wall >= min_wall or n >= 1 << 26:
                break
            n *= 4
        free(t)
        rate = n / wall
        return max(4, min(int(rate * seconds), 0xFFFFFFF0)), rate


def free(t):
    for v in t.values():
        ttnn.deallocate(v)


# -------------------------------------------------------------------------------------- readback


def device_shards(tensor, nbytes):
    """[(shard index, np.uint8[ncores, nbytes])] for every device of the mesh."""
    out = []
    for i, d in enumerate(ttnn.get_device_tensors(tensor)):
        a = ttnn.to_torch(d).numpy().astype(np.uint8)
        out.append((i, a.reshape(a.shape[0], -1)[:, :nbytes]))
    return out


@dataclass
class CoreResult:
    words: np.ndarray  # uint32[W_COUNT]

    @property
    def magic(self):
        return int(self.words[W_MAGIC])

    def __getitem__(self, w):
        return int(self.words[w])

    @property
    def nd(self):
        return self[W_BAD_ITERS] > 0

    def bit_hist(self):
        """{element bit: times it flipped}, each count saturating at 255."""
        words = self.words[W_BIT_HIST : W_BIT_HIST + 8]
        counts = {b: int(words[b // 4]) >> (8 * (b % 4)) & 0xFF for b in range(32)}
        return {b: n for b, n in counts.items() if n}

    def samples(self):
        return [
            tuple(int(v) for v in self.words[W_SAMPLES + 4 * i : W_SAMPLES + 4 * i + 4])
            for i in range(min(self[W_N_SAMPLES], MAX_SAMPLES))
        ]


def parse_results(rows):
    words = rows[:, : 4 * W_COUNT].copy().view(np.uint32)
    return [CoreResult(words[i]) for i in range(words.shape[0])]


# --------------------------------------------------------------------------------------- signature


def bit_fields(xor_union):
    """Which fp32 fields the flipped bits fall in."""
    if xor_union == 0:
        return "-"
    bits = [b for b in range(32) if xor_union >> b & 1]
    parts = []
    for name, lo, hi in [("sign", 31, 31), ("exp", 23, 30), ("mant", 0, 22)]:
        hit = [b - lo for b in bits if lo <= b <= hi]
        if hit:
            parts.append(name if name == "sign" else f"{name}[{_ranges(hit)}]")
    return " ".join(parts)


def _ranges(v):
    v = sorted(v)
    out, start = [], None
    for i, b in enumerate(v):
        if start is None:
            start = b
        if i + 1 == len(v) or v[i + 1] != b + 1:
            out.append(str(start) if start == b else f"{start}-{b}")
            start = None
    return ",".join(out)


def mask_list(m):
    return _ranges([b for b in range(32) if m >> b & 1]) or "-"


# --------------------------------------------------------------------------------------- analysis


@dataclass
class Finding:
    """One failing (device, core) in one launch."""

    device: int  # physical device id
    shard: int
    core: tuple
    kind: str  # "ND" (run-to-run) or "consensus" (stable, but differs from the other cores)
    detail: dict


def analyze(runner, t, device_ids):
    """Findings for one finished launch, plus notes on cores whose result record looks wrong."""
    findings, notes = [], []
    res_rows = dict(device_shards(t["result"], RESULT_BYTES))
    ref_rows = dict(device_shards(t["ref"], REF_BYTES))

    def check_magic(shard, i, r):
        if r.magic != MAGIC_CHECKER:
            notes.append(f"dev {device_ids[shard]} core {runner.cores[i]}: no result (magic {r.magic:#x})")
            return False
        if r[W_CORE_ID] != i:
            notes.append(f"dev {device_ids[shard]} shard row {i} reports core id {r[W_CORE_ID]}")
        if (r[W_ARC_START] | r[W_ARC_END]) & 1:
            notes.append(f"dev {device_ids[shard]} core {runner.cores[i]}: ARC throttle flag set")
        return True

    def nd_finding(shard, i, r):
        return Finding(
            device_ids[shard], shard, runner.cores[i], "ND",
            {
                "iters_checked": r[W_ITERS_CHECKED], "bad_iters": r[W_BAD_ITERS], "bad_words": r[W_BAD_WORDS],
                "first_bad_iter": r[W_FIRST_BAD_ITER], "first_word": r[W_FIRST_BAD_WORD],
                "first_got": f"{r[W_FIRST_GOT]:#010x}", "first_ref": f"{r[W_FIRST_REF]:#010x}",
                "bits": bit_fields(r[W_XOR_UNION]), "xor_union": f"{r[W_XOR_UNION]:#010x}",
                "tiles": mask_list(r[W_TILE_MASK]), "rows": mask_list(r[W_ROW_MASK]), "cols": mask_list(r[W_COL_MASK]),
                "face_cols": _ranges({c % 16 for c in range(32) if r[W_COL_MASK] >> c & 1}) or "-",
                "bit_hist": r.bit_hist(),
                "samples": [[it, w, f"{g:#010x}", f"{e:#010x}"] for it, w, g, e in r.samples()],
            },
        )  # fmt: skip

    # Run-to-run from the on-core checker, consensus from the iteration-0 copy.
    refs = {}
    for shard, rows in res_rows.items():
        for i, r in enumerate(parse_results(rows)):
            if check_magic(shard, i, r) and r.nd:
                findings.append(nd_finding(shard, i, r))
            refs[(shard, i)] = ref_rows[shard][i]
    hashes = {k: hashlib.blake2b(v.tobytes(), digest_size=16).digest() for k, v in refs.items()}
    if hashes:
        top, count = Counter(hashes.values()).most_common(1)[0]
        if count < len(hashes):
            major = next(refs[k] for k, h in hashes.items() if h == top).view(np.uint32)
            for (shard, i), h in hashes.items():
                if h != top:
                    got = refs[(shard, i)].view(np.uint32)
                    bad = np.nonzero(got != major)[0]
                    detail = {
                        "bad_words": int(len(bad)),
                        "first_word": int(bad[0]),
                        "first_got": f"{int(got[bad[0]]):#010x}",
                        "first_want": f"{int(major[bad[0]]):#010x}",
                        "bits": bit_fields(int(np.bitwise_or.reduce(got[bad] ^ major[bad]))),
                        "tiles": _ranges(sorted({int(w) // (OUT_TILE_BYTES // 4) for w in bad})),
                        "majority": f"{count}/{len(hashes)}",
                    }
                    findings.append(Finding(device_ids[shard], shard, runner.cores[i], "consensus", detail))
    return findings, notes


def summarize(findings):
    """Per failing (device, core): how it failed and which bits flipped."""
    by_core = {}
    for f in findings:
        by_core.setdefault((f.device, f.core), []).append(f)
    verdicts = []
    for (dev, core), fs in sorted(by_core.items()):
        kinds = sorted({f.kind for f in fs})
        # Every later iteration disagreeing with iteration 0, while iteration 0 disagrees with the other
        # cores: the reference copy was the bad one, not the rest of the run.
        all_bad = any(f.kind == "ND" and f.detail["bad_iters"] == f.detail["iters_checked"] for f in fs)
        verdicts.append(
            {
                "device": dev,
                "core": list(core),
                "kinds": kinds,
                "bits": sorted({f.detail["bits"] for f in fs}),
                "iter0_outlier": all_bad and "consensus" in kinds,
            }
        )
    return verdicts


def env_seconds(default=20.0):
    return float(os.environ.get("ND_PROBE_SECONDS", default))


def device_identity(device_ids, cluster_yaml=None):
    """{device id: chip_identity fields + kmd (the /dev/tenstorrent index)}; a chip it cannot place maps to {}.

    Device ids and kmd numbers change between boots and hosts; the ASIC ID and tray serial name the hardware. The
    tray serials need the BMC FRU: run as root, with passwordless sudo ipmitool, or with TT_FRU_FILE pointing at a
    saved `ipmitool fru print` of this host. Never raises: identity is reporting only.
    """
    kmd = {}
    try:
        if cluster_yaml is None:
            with open(ttnn.cluster.serialize_cluster_descriptor()) as f:
                cluster_yaml = f.read()
        desc = yaml.load(cluster_yaml, Loader=yaml.BaseLoader) or {}
        kmd = {int(k): int(v) for d in desc.get("chips_with_mmio") or [] for k, v in d.items()}
    except Exception as e:
        logger.warning(f"kmd device numbers unavailable: {type(e).__name__}: {e}")
    ids, host_line = chip_identities(device_ids, cluster_yaml)
    logger.info(f"asic map: host {host_line}")
    for dev in device_ids:
        if ids.get(dev) and dev in kmd:
            ids[dev]["kmd"] = kmd[dev]
        logger.info(f"asic map: chip {dev} = {where(ids, dev)}")
    return ids


def where(identity, dev):
    """One-line location of a device for logs, e.g. UBB4 ASIC8 tray_serial=T38S7TBA... 0000:c6:00.0 asic_id=0x09d1...
    kmd=27; the chip_identity format, so one grep joins these logs with the other didt and dram tests."""
    r = identity.get(dev)
    loc = ident_str(r)
    return f"{loc} kmd={r['kmd']}" if r and r.get("kmd") is not None else loc


def signature(v):
    """One line for a failing core of summarize(): how it failed and which fp32 bits flipped."""
    line = f"{'+'.join(v['kinds'])}: {'; '.join(v['bits'])}"
    if v["iter0_outlier"]:
        line += " | iteration 0 was the outlier"
    return line


def log_nd_report(mesh, device_ids, identity, findings, verdicts, num_checks, grid):
    """End-of-run lines in the format of OpTestBase.log_nd_core_summary, which the didt runner's nd_report check and
    the health-check report parse into failing devices and cores. A check here is one program launch; a device or
    core fails a check on any finding in it, ND or consensus."""
    for dev in sorted(device_ids):
        logger.info(f"Chip map device {dev}: {where(identity, dev)}")
    by_core = {}
    for f in findings:
        by_core.setdefault(f.device, {}).setdefault(f.core, set()).add(f.detail.get("launch"))
    logger.info(f"ND report: {len(by_core)} of {len(device_ids)} devices non-deterministic ({num_checks} checks)")
    sig = {(v["device"], tuple(v["core"])): signature(v) for v in verdicts}
    for dev in sorted(by_core):
        hits = sorted(((c, len(n)) for c, n in by_core[dev].items()), key=lambda c: (-c[1], c[0][1], c[0][0]))
        failing = len(set().union(*by_core[dev].values()))
        per_core = " ".join(f"({x},{y})x{n}" for (x, y), n in hits)
        logger.info(
            f"ND summary device {dev} [{where(identity, dev)}]: {failing}/{num_checks} checks; "
            f"pattern {nd_core_map.classify(by_core[dev], grid)}; failing checks per core: {per_core}"
        )
        for (x, y), n in hits[:8]:
            try:
                t = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                translated = f" translated=({t.x},{t.y})"
            except Exception:
                translated = ""
            logger.info(
                f"ND summary device {dev} core ({x},{y}){translated}: failed {n}/{num_checks} checks; "
                f"{sig.get((dev, (x, y)), 'no verdict')}"
            )
