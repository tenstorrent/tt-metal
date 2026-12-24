# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
"""Host side of the ND stage probes: probe table, inputs and goldens, program building, result analysis.

Every probe is a small kernel set that loads one part of the Tensix pipeline at high duty and checks its own
output run-to-run on the core. A core that fails some probes and passes others narrows the fault to the
stages the failing probes share and the passing ones do not touch (see Probe.stages and localize()).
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

CB_IN0, CB_IN1, CB_OUT, CB_LOOP = 0, 1, 16, 24
NUM_CBS = 64  # host descriptors carry the maximum CB count (Blackhole)
RT, CT, KT = 2, 2, 8  # matmul block: 2x2 output tiles fill half-sync fp32 DEST, 8 k-tiles per sweep
DST_TILES = 4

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

# Stages a probe exercises. Names follow the Blackhole Tensix coprocessor docs (tt-isa-documentation,
# BlackholeA0/TensixTile/TensixCoprocessor).
UNPACK0_SRCA = "unpacker 0 -> SrcA"
UNPACK1_SRCB = "unpacker 1 -> SrcB"
UNPACK_DEST = "unpacker 0 -> DEST (32-bit)"
FPU_MVMUL = "FPU MVMUL (multiplier array + adder tree)"
DEST = "DEST register file"
PACK = "packer (DEST -> L1)"
PACK_L1ACC = "packer L1 accumulate (L1-port adder)"
L1 = "L1 SRAM"


@dataclass(frozen=True)
class Fmt:
    ttnn_dtype: object
    tile_bytes: int


FMTS = {
    "bf16": Fmt(ttnn.bfloat16, 2048),
    "f32": Fmt(ttnn.float32, 4096),
    "int32": Fmt(ttnn.int32, 4096),
}


@dataclass(frozen=True)
class Probe:
    name: str
    probe_id: int  # ND_PROBE in nd_stage_compute.cpp
    in0: str
    in1: str | None
    out: str
    in0_tiles: int
    in1_tiles: int
    reps: int  # inner passes per iteration (runtime arg)
    pushes_per_iter: int
    check_last: int  # pushes per iteration the checker compares
    check_every: int  # checked iterations; the rest are popped unread so the checker keeps up
    unpack_to_dest: bool  # in0 (and the loop CB) unpack straight to DEST
    loop_cb: bool
    stages: frozenset

    def __post_init__(self):
        # Half-sync DEST switches halves on every push. If the checked pushes all land in one half, the
        # other is compared only on the forced last iteration.
        first = self.pushes_per_iter - self.check_last
        checked = [(it, p) for it in (0, self.check_every) for p in range(first, self.pushes_per_iter)]
        halves = {(it * self.pushes_per_iter + p) % 2 for it, p in checked}
        assert halves == {0, 1}, f"{self.name}: checked pushes only ever read DEST half {halves.pop()}"

    @property
    def push_bytes(self):
        return DST_TILES * FMTS[self.out].tile_bytes

    @property
    def ref_bytes(self):
        return self.check_last * self.push_bytes


_COMPUTE = frozenset({DEST, PACK, L1})
PROBES = {
    p.name: p
    for p in [
        # Matmul, K=256 per block, partials summed by packer L1 accumulation.
        Probe(
            "MM_L1ACC", 1, "bf16", "bf16", "f32", RT * KT, KT * CT, 28, 28, 2, 1, False, False,
            _COMPUTE | {UNPACK0_SRCA, UNPACK1_SRCB, FPU_MVMUL, PACK_L1ACC},
        ),
        # int32 tiles cycled L1 -> DEST -> L1, no arithmetic.
        Probe(
            "UNPACK_PACK", 4, "int32", None, "int32", 2 * DST_TILES, 0, 16, 2, 2, 4, True, True,
            _COMPUTE | {UNPACK_DEST},
        ),
    ]
}  # fmt: skip


def clears(probe_name):
    """Stages a pass of this probe rules out. Its CBs cover a small part of L1, so a pass never clears L1."""
    return PROBES[probe_name].stages - {L1}


# ---------------------------------------------------------------------------------------------- data


def tilize(x):
    """[R*32, C*32] -> flat elements in tile order (row-major tiles, four 16x16 faces each row-major)."""
    r, c = x.shape[0] // 32, x.shape[1] // 32
    return x.reshape(r, 32, c, 32).permute(0, 2, 1, 3).reshape(r, c, 2, 16, 2, 16).permute(0, 1, 2, 4, 3, 5).reshape(-1)


def _bytes(t):
    return t.contiguous().view(torch.uint8).numpy().copy()


def make_inputs(probe):
    """(in0 bytes, in1 bytes or None, golden bytes of the checked region or None).

    UNPACK_PACK must return its input, so that is its golden. The matmul's partial sums of random operands are
    not exact, so MM_L1ACC has none and the cross-core consensus stands in.
    """
    gen = torch.Generator().manual_seed(0)
    n = probe.name
    if n == "MM_L1ACC":
        a = torch.randn((RT * 32, KT * 32), generator=gen).to(torch.bfloat16)
        b = torch.randn((KT * 32, CT * 32), generator=gen).to(torch.bfloat16)
        in0, in1, golden = _bytes(tilize(a)), _bytes(tilize(b)), None
    elif n == "UNPACK_PACK":
        x = torch.randint(-(2**31), 2**31, (2 * DST_TILES * 1024,), generator=gen, dtype=torch.int64).to(
            torch.int32
        )
        in0 = golden = _bytes(x)
        in1 = None
    else:
        raise ValueError(n)
    assert len(in0) == probe.in0_tiles * FMTS[probe.in0].tile_bytes, n
    assert in1 is None or len(in1) == probe.in1_tiles * FMTS[probe.in1].tile_bytes, n
    assert golden is None or len(golden) == probe.ref_bytes, n
    return in0, in1, golden


# ----------------------------------------------------------------------------------------- inject


@dataclass(frozen=True)
class Inject:
    """A flipped output bit of `probe` on one core, on every device."""

    probe: str
    core: tuple
    iteration: int


def parse_inject(spec):
    """ "PROBE@x,y" or "PROBE@x,y@iter". The default iteration is the first checked one after 0; 0 corrupts
    the reference copy, which the host catches by consensus (and golden) instead of run-to-run."""
    if not spec:
        return None
    parts = spec.split("@")
    assert len(parts) in (2, 3) and parts[0] in PROBES, f"ND_INJECT={spec!r}: want PROBE@x,y[@iter]"
    x, y = (int(v) for v in parts[1].split(","))
    it = int(parts[2]) if len(parts) == 3 else PROBES[parts[0]].check_every
    return Inject(parts[0], (x, y), it)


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
    """Holds the grid and the probe inputs; builds and runs one probe on every core of the grid."""

    def __init__(self, mesh, gx, gy, inject=None):
        self.mesh = mesh
        self.inject = inject
        self.cores = [(x, y) for y in range(gy) for x in range(gx)]  # row-major = shard order
        self.index = {c: i for i, c in enumerate(self.cores)}
        self.grid_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        self.inputs = {p: make_inputs(PROBES[p]) for p in PROBES}

    def _compute_config(self, probe):
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        if probe.unpack_to_dest:
            modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
            modes[CB_IN0] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if probe.loop_cb:
                modes[CB_LOOP] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cfg.unpack_to_dest_mode = modes
        return cfg

    def _group(self, probe, iters, t):
        crs = self.grid_crs
        f0, fo = FMTS[probe.in0], FMTS[probe.out]
        cbs = []
        in0 = ttnn.cb_descriptor_from_sharded_tensor(
            CB_IN0, t["in0"], address_offset=0, total_size=probe.in0_tiles * f0.tile_bytes, core_ranges=crs
        )
        in0.format_descriptors = [ttnn.CBFormatDescriptor(CB_IN0, f0.ttnn_dtype, f0.tile_bytes)]
        cbs.append(in0)
        if probe.in1:
            f1 = FMTS[probe.in1]
            in1 = ttnn.cb_descriptor_from_sharded_tensor(
                CB_IN1, t["in1"], address_offset=0, total_size=probe.in1_tiles * f1.tile_bytes, core_ranges=crs
            )
            in1.format_descriptors = [ttnn.CBFormatDescriptor(CB_IN1, f1.ttnn_dtype, f1.tile_bytes)]
            cbs.append(in1)
        cbs.append(
            ttnn.CBDescriptor(
                total_size=2 * DST_TILES * fo.tile_bytes,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_OUT, fo.ttnn_dtype, fo.tile_bytes)],
            )
        )
        if probe.loop_cb:
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=2 * DST_TILES * f0.tile_bytes,
                    core_ranges=crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(CB_LOOP, f0.ttnn_dtype, f0.tile_bytes)],
                )
            )
        compute_rt, checker_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ref_addr, res_addr = t["ref"].buffer_address(), t["result"].buffer_address()
        inj = self.inject
        for x, y in self.cores:
            hit = inj is not None and inj.probe == probe.name and inj.core == (x, y)
            compute_rt[x][y] = [iters, probe.reps]
            checker_rt[x][y] = [
                iters,
                probe.pushes_per_iter,
                DST_TILES,
                probe.check_last,
                fo.tile_bytes,
                probe.check_every,
                probe.in0_tiles,
                probe.in1_tiles,
                ref_addr,
                res_addr,
                self.index[(x, y)],
                *([inj.iteration, 0, INJECT_XOR] if hit else [NO_ITER, 0, 0]),
            ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=COMPUTE_KERNEL,
                core_ranges=crs,
                compile_time_args=[CB_IN0, CB_IN1, CB_OUT, CB_LOOP, RT, CT, KT, probe.in0_tiles, probe.in1_tiles],
                defines=[("ND_PROBE", str(probe.probe_id))],
                runtime_args=compute_rt,
                config=self._compute_config(probe),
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

    def _tensors(self, p):
        n = len(self.cores)
        in0, in1, _ = self.inputs[p]
        t = {}
        for key, data in (("in0", in0), ("in1", in1)):
            if data is not None:
                rows = np.zeros((n, _pad64(len(data))), np.uint8)
                rows[:, : len(data)] = data
                t[key] = _sharded(self.mesh, self.grid_crs, rows)
        t["ref"] = _sharded(self.mesh, self.grid_crs, np.zeros((n, _pad64(PROBES[p].ref_bytes)), np.uint8))
        t["result"] = _sharded(self.mesh, self.grid_crs, np.zeros((n, RESULT_BYTES), np.uint8))
        return t

    def run(self, p, iters, t=None):
        """One program launch of probe `p`, `iters` iterations on every core. Returns (tensors, wall seconds)."""
        t = t or self._tensors(p)
        kernels, cbs = self._group(PROBES[p], iters, t)
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        io = list(t.values())
        start = time.perf_counter()
        ttnn.generic_op(io, program)
        ttnn.synchronize_device(self.mesh)
        wall = time.perf_counter() - start
        return t, wall

    def calibrate(self, p, seconds, min_wall=0.3):
        """Iterations of probe `p` that fill `seconds`."""
        t = self._tensors(p)
        self.run(p, 2, t)  # compile + warm-up
        n = 8
        while True:
            _, wall = self.run(p, n, t)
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


def bit_fields(xor_union, fmt):
    """Which fields of the element format the flipped bits fall in."""
    if xor_union == 0:
        return "-"
    bits = [b for b in range(32) if xor_union >> b & 1]
    if fmt != "f32":
        return f"bits {_ranges(bits)}"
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
    """One failing (device, core) in one launch of a probe."""

    probe: str
    device: int  # physical device id
    shard: int
    core: tuple
    kind: str  # "ND" (run-to-run), "golden" or "consensus" (stable but wrong)
    detail: dict


def analyze_probe(runner, p, t, device_ids):
    """Findings for one finished launch of probe `p`, plus per-core health records for the summary."""
    findings, notes = [], []
    probe = PROBES[p]
    golden = runner.inputs[p][2]
    res_rows = dict(device_shards(t["result"], RESULT_BYTES))
    ref_rows = dict(device_shards(t["ref"], t["ref"].shape[-1]))

    def check_magic(shard, i, r):
        if r.magic != MAGIC_CHECKER:
            notes.append(f"{p}: dev {device_ids[shard]} core {runner.cores[i]}: no result (magic {r.magic:#x})")
            return False
        if r[W_CORE_ID] != i:
            notes.append(f"{p}: dev {device_ids[shard]} shard row {i} reports core id {r[W_CORE_ID]}")
        if (r[W_ARC_START] | r[W_ARC_END]) & 1:
            notes.append(f"{p}: dev {device_ids[shard]} core {runner.cores[i]}: ARC throttle flag set")
        return True

    def nd_finding(shard, i, r):
        return Finding(
            p, device_ids[shard], shard, runner.cores[i], "ND",
            {
                "iters_checked": r[W_ITERS_CHECKED], "bad_iters": r[W_BAD_ITERS], "bad_words": r[W_BAD_WORDS],
                "first_bad_iter": r[W_FIRST_BAD_ITER], "first_word": r[W_FIRST_BAD_WORD],
                "first_got": f"{r[W_FIRST_GOT]:#010x}", "first_ref": f"{r[W_FIRST_REF]:#010x}",
                "bits": bit_fields(r[W_XOR_UNION], probe.out), "xor_union": f"{r[W_XOR_UNION]:#010x}",
                "tiles": mask_list(r[W_TILE_MASK]), "rows": mask_list(r[W_ROW_MASK]), "cols": mask_list(r[W_COL_MASK]),
                "face_cols": _ranges({c % 16 for c in range(32) if r[W_COL_MASK] >> c & 1}) or "-",
                "bit_hist": r.bit_hist(),
                "samples": [[it, w, f"{g:#010x}", f"{e:#010x}"] for it, w, g, e in r.samples()],
            },
        )  # fmt: skip

    # Run-to-run from the on-core checker, golden and consensus from the iteration-0 copy.
    refs = {}
    for shard, rows in res_rows.items():
        for i, r in enumerate(parse_results(rows)):
            if check_magic(shard, i, r) and r.nd:
                findings.append(nd_finding(shard, i, r))
            refs[(shard, i)] = ref_rows[shard][i, : probe.ref_bytes]
    if golden is not None:  # make_inputs only returns a golden when it is exact
        g32 = golden.view(np.uint32)
        for (shard, i), ref in refs.items():
            bad = np.nonzero(ref.view(np.uint32) != g32)[0]
            if len(bad):
                findings.append(_stable_finding(probe, "golden", device_ids, shard, runner.cores[i], ref, g32, bad))
    hashes = {k: hashlib.blake2b(v.tobytes(), digest_size=16).digest() for k, v in refs.items()}
    if hashes:
        top, count = Counter(hashes.values()).most_common(1)[0]
        if count < len(hashes):
            major = next(refs[k] for k, h in hashes.items() if h == top).view(np.uint32)
            for k, h in hashes.items():
                if h != top:
                    bad = np.nonzero(refs[k].view(np.uint32) != major)[0]
                    findings.append(
                        _stable_finding(
                            probe,
                            "consensus",
                            device_ids,
                            k[0],
                            runner.cores[k[1]],
                            refs[k],
                            major,
                            bad,
                            count,
                            len(hashes),
                        )
                    )
    return findings, notes


def _stable_finding(probe, kind, device_ids, shard, core, ref, want32, bad, majority=None, total=None):
    got32 = ref.view(np.uint32)
    xor = int(np.bitwise_or.reduce(got32[bad] ^ want32[bad])) if len(bad) else 0
    words_per_tile = FMTS[probe.out].tile_bytes // 4
    detail = {
        "bad_words": int(len(bad)),
        "first_word": int(bad[0]),
        "first_got": f"{int(got32[bad[0]]):#010x}",
        "first_want": f"{int(want32[bad[0]]):#010x}",
        "bits": bit_fields(xor, probe.out),
        "tiles": _ranges(sorted({int(w) // words_per_tile for w in bad})),
    }
    if majority is not None:
        detail["majority"] = f"{majority}/{total}"
    return Finding(probe.name, device_ids[shard], shard, core, kind, detail)


def localize(findings):
    """Per (device, core): which probes failed, which passed, and the stages left standing.

    Suspects are the stages every failing probe shares, minus what a passing probe clears.
    """
    by_core = {}
    for f in findings:
        by_core.setdefault((f.device, f.core), []).append(f)
    verdicts = []
    for (dev, core), fs in sorted(by_core.items()):
        failed = sorted({f.probe for f in fs})
        passed = [p for p in PROBES if p not in failed]
        common = set.intersection(*(set(PROBES[p].stages) for p in failed))
        cleared = set().union(*(clears(p) for p in passed)) if passed else set()
        suspects = common - cleared
        kinds = sorted({f.kind for f in fs})
        # Every later iteration disagreeing with iteration 0, while iteration 0 disagrees with the other
        # cores: the reference copy was the bad one, not the rest of the run.
        stable = {f.probe for f in fs if f.kind != "ND"}
        iter0 = sorted(
            {
                f.probe
                for f in fs
                if f.kind == "ND" and f.detail["bad_iters"] == f.detail["iters_checked"] and f.probe in stable
            }
        )
        verdicts.append(
            {
                "device": dev,
                "core": list(core),
                "failed": failed,
                "passed": sorted(passed),
                "kinds": kinds,
                "suspects": sorted(suspects),
                "iter0_outlier": iter0,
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
    """One line for a failing core of localize(): how it failed, which probes, the stage verdict."""
    line = f"{'+'.join(v['kinds'])}: {', '.join(v['failed'])} | suspects: {'; '.join(v['suspects'])}"
    if v["iter0_outlier"]:
        line += f" | iteration 0 was the outlier in {', '.join(v['iter0_outlier'])}"
    return line


def log_nd_report(mesh, device_ids, identity, findings, verdicts, num_checks, grid):
    """End-of-run lines in the format of OpTestBase.log_nd_core_summary, which the didt runner's nd_report check and
    the health-check report parse into failing devices and cores. A check here is one program launch of one probe; a
    device or core fails a check on any finding in it, ND or stable-wrong. The per-core signature is its verdict."""
    for dev in sorted(device_ids):
        logger.info(f"Chip map device {dev}: {where(identity, dev)}")
    by_core = {}
    for f in findings:
        check = (f.probe, f.detail.get("launch"))
        by_core.setdefault(f.device, {}).setdefault(f.core, set()).add(check)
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
