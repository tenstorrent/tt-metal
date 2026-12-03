# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ring_indexer_score_dsa(natural_query_blocks=True) on the METADATA path (pone perf-trace, Blocker 2):
chunk_start_idx_tensor + valid_end_tensor in KEY ROWS (start / ratio, kv_len), the trace-safe form of P's indexer call
(models/demos/deepseek_v41_flash_d_p/tt/indexer.py TtIndexer.scores), on the box's mesh (BRINGUP_TEST_MESH, default 4x8:
SP = axis 0 ring, TP = axis 1 query sub-shard; BRINGUP_TEST_FABRIC, default FABRIC_1D_RING; P's Linear topology, 2 links).

Keys: DeepSeek-V4.1's served index-key cache, SP-sharded, TP-replicated, block-cyclic with W / ratio key rows per SP rank
per chunk (reference.k_local_positions with tp = 1). Queries: natural blocks, device (d, c) holds tokens
start + d W + c Sq + [0, Sq). Per case (ratio, chunk) and start (all multiples of 32 * ratio: the key-row start the fused
all-gather reads must be tile-aligned):
  1. scalar path (chunk_start_idx, kv_len) vs metadata path: BIT-EQUAL on every device's columns [0, kv_len)
     (both also checked against a float32 reference: -inf exactly on future columns, PCC / rel L2 on visible ones);
  2. trace: the metadata call captured once at the first start, then for every other start new q / w copied into the
     captured inputs and the two metadata words rewritten -> replay == the scalar eager call at that start, bit-equal;
  3. latency (synced, median of REPS): scalar eager, metadata eager, traced replay -> 'PONE_NATMETA {json}' lines.
Refusal: natural_query_blocks + chunk_start_idx_tensor without valid_end_tensor.

    BRINGUP_TEST_MESH=4x8 pytest ttnn/ttnn/bringup/indexer_score/tests/unit/test_natural_metadata.py
"""

import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

_TESTS = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"bringup_indexer_score_tests_nmeta_{name}", _TESTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ref = _load("reference")
_MESH = tuple(int(v) for v in os.environ.get("BRINGUP_TEST_MESH", "4x8").split("x"))
_FABRIC = getattr(ttnn.FabricConfig, os.environ.get("BRINGUP_TEST_FABRIC", "FABRIC_1D_RING"))
REPS = int(os.environ.get("NATMETA_REPS", "5"))
OUT = os.environ.get("NATMETA_OUT", "")
MOCK = os.environ.get("NATMETA_MODE", "device") == "mock"  # G0m (simulated Galaxy): build + dispatch only, no data checks, no trace
HEADS, HEAD_DIM, GATE, SEED = 32, 128, 1.0 / 64, 23
PCC, REL = 0.9999, 0.004
# (ratio, chunk tokens, cache capacity in chunks): P's enc sources (ratio 2) at its two chunk sizes, the candidate source
CASES = [(2, 5120, 4), (2, 1024, 8), (1, 1024, 8)]
CASES = [c for c in CASES if os.environ.get("NATMETA_CASES", "all") == "all" or f"{c[0]}x{c[1]}" in os.environ["NATMETA_CASES"]]

pytestmark = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="indexer_score is Blackhole-only")


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def _put(mesh_device, t, mapper, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        t, device=mesh_device, dtype=dtype, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
    )


def _u32(mesh_device, v):
    return ttnn.from_torch(
        torch.tensor([[int(v)]], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


class Case:
    def __init__(self, mesh_device, ratio, chunk, nchunks):
        sp, tp = _MESH
        self.md, self.sp, self.tp, self.r, self.s = mesh_device, sp, tp, ratio, chunk
        self.w = chunk // sp  # query tokens per SP rank
        self.sq = self.w // tp  # query rows a chip
        self.t = nchunks * chunk // ratio  # key capacity
        assert (self.w // ratio) % 32 == 0 and self.sq % 32 == 0, (ratio, chunk)
        g = torch.Generator().manual_seed(SEED + ratio * 7 + chunk)
        self.g = g
        self.k_nat = torch.randn(self.t, HEAD_DIM, generator=g).to(torch.bfloat16)
        pos = ref.k_local_positions(self.t, sp, 1, self.w // ratio)  # [sp, t / sp]
        k_local = self.k_nat[pos.reshape(-1)].reshape(sp, 1, self.t // sp, HEAD_DIM)
        self.k_local = _put(
            mesh_device, k_local, ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(0, None))
        )
        garbage = torch.randn(1, 1, self.t, HEAD_DIM, generator=g).to(torch.bfloat16)
        self.kbuf = _put(mesh_device, garbage, ttnn.ReplicateTensorToMesh(mesh_device))  # persistent, as P's _kbuf
        grid = mesh_device.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        self.sems = [ttnn.create_global_semaphore(mesh_device, crs, 0) for _ in range(2)]  # a fixed pair (Blocker 3)
        self.mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(0, 1))
        self.st = ttnn.to_device(_u32(mesh_device, 0), mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.ve = ttnn.to_device(_u32(mesh_device, 0), mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        q_chunk = max(q for q in range(32, min(64, self.sq) + 1, 32) if self.sq % q == 0)
        self.cfg = ttnn.bringup.IndexerScoreProgramConfig(q_chunk_size=q_chunk, k_chunk_size=32, head_group_size=0)
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
            dst_full_sync_en=False,
        )

    def kv_len(self, start):
        return min(self.t, -(-((start + self.s) // self.r) // 32) * 32)

    def starts(self):
        """chunk-aligned (cold, continued), a 512-granular APC-like resume, the cache's last window"""
        last = self.t * self.r - self.s
        cand = [0, self.s, 3 * self.s, 512 * max(1, (self.s + 600) // 512), last]
        return [x for i, x in enumerate(cand) if x % (32 * self.r) == 0 and 0 <= x <= last and x not in cand[:i]]

    def queries(self):
        sp, tp, sq = self.sp, self.tp, self.sq
        q = torch.randn(1, HEADS, self.s, HEAD_DIM, generator=self.g).to(torch.bfloat16)
        wt = (torch.randn(1, 1, self.s, HEADS, generator=self.g) * GATE).to(torch.bfloat16)
        qd = q.reshape(1, HEADS, sp, tp, sq, HEAD_DIM).permute(2, 3, 1, 4, 5, 0).reshape(sp, tp * HEADS, sq, HEAD_DIM)
        wd = wt.reshape(1, 1, sp, tp, sq, HEADS).permute(2, 3, 0, 1, 4, 5).reshape(sp, tp, sq, HEADS)
        return q, wt, qd, wd

    def call(self, tt_q, tt_w, start=None, meta=False, **extra):
        kw = dict(
            cluster_axis=0,
            topology=ttnn.Topology.Linear,
            num_links=2,
            key_compression_ratio=self.r,
            program_config=self.cfg,
            compute_kernel_config=self.ckc,
            seq_subshard_axis=1 if self.tp > 1 else None,
            block_cyclic_sp_axis=0,
            block_cyclic_chunk_local=self.w,
            natural_query_blocks=True,
        )
        if meta:
            kw.update(chunk_start_idx_tensor=self.st, valid_end_tensor=self.ve)
        else:
            kw.update(chunk_start_idx=start, kv_len=self.kv_len(start))
        kw.update(extra)
        return ttnn.bringup.ring_indexer_score_dsa(tt_q, self.kbuf, tt_w, self.k_local, self.sems, **kw)

    def set_meta(self, start):
        assert start % (32 * self.r) == 0, start
        ttnn.copy_host_to_device_tensor(_u32(self.md, start // self.r), self.st)
        ttnn.copy_host_to_device_tensor(_u32(self.md, self.kv_len(start)), self.ve)

    def host(self, out, start):
        kl = self.kv_len(start)
        return [ttnn.to_torch(x).float().reshape(self.sq, self.t)[:, :kl] for x in ttnn.get_device_tensors(out)]

    def check_ref(self, outs, q, wt, start, tag):
        kl = self.kv_len(start)
        for d in range(self.sp):
            for c in range(self.tp):
                blk = slice(d * self.w + c * self.sq, d * self.w + (c + 1) * self.sq)
                q0 = start + d * self.w + c * self.sq
                want = ref.dsa_score(q[0, :, blk], self.k_nat, wt[0, 0, blk], q0, key_stride=self.r)[:, :kl]
                got = outs[d * self.tp + c]
                fut = torch.isneginf(want)
                assert int((~torch.isneginf(got[fut])).sum()) == 0, f"{tag} {start} ({d},{c}): future not -inf"
                assert int((~torch.isfinite(got[~fut])).sum()) == 0, f"{tag} {start} ({d},{c}): visible not finite"
                a, b = got[~fut], want[~fut]
                pcc, rel = _pcc(a, b), float((a - b).norm() / b.norm())
                assert pcc >= PCC and rel <= REL, f"{tag} {start} ({d},{c}): pcc {pcc} rel {rel}"


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)


def _ms(fn, md):
    ws = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        ttnn.synchronize_device(md)
        ws.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ws), 4)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [(_MESH, {"fabric_config": _FABRIC, "trace_region_size": 64 * 1024 * 1024})],
    ids=[f"{_MESH[0]}x{_MESH[1]}-natural-metadata"],
    indirect=True,
)
def test_natural_metadata(mesh_device, device_params, expect_error):
    md = mesh_device
    rows = []
    for ratio, chunk, nchunks in CASES:
        cs = Case(md, ratio, chunk, nchunks)
        starts = cs.starts()
        assert len(starts) >= 3, starts
        tag = f"r{ratio}_c{chunk}"
        # 1. scalar vs metadata, eager, every start (+ reference)
        saved = {}
        for start in starts:
            q, wt, qd, wd = cs.queries()
            tt_q, tt_w = _put(md, qd, cs.mapper), _put(md, wd, cs.mapper)
            o_s = cs.call(tt_q, tt_w, start)
            cs.set_meta(start)
            if MOCK:  # (both programs built and enqueued; the mock's data is meaningless)
                o_m = cs.call(tt_q, tt_w, meta=True)
                ttnn.synchronize_device(md)
                logger.info(f"PONE_NATMETA {tag} start {start}: MOCK_OK scalar + metadata built and enqueued")
                for x in (o_s, o_m, tt_q, tt_w):
                    ttnn.deallocate(x)
                continue
            h_s = cs.host(o_s, start)
            cs.check_ref(h_s, q, wt, start, f"{tag} scalar")
            o_m = cs.call(tt_q, tt_w, meta=True)
            h_m = cs.host(o_m, start)
            eq = _same(h_s, h_m)
            logger.info(f"PONE_NATMETA {tag} start {start}: kv_len {cs.kv_len(start)} metadata == scalar: {eq}")
            assert eq, f"{tag} start {start}: metadata path != scalar path"
            saved[start] = (qd, wd, h_s)
            for x in (o_s, o_m, tt_q, tt_w):
                ttnn.deallocate(x)
        if MOCK:
            continue
        # 2. trace: capture at starts[0], replay at every other start (new q / w + rewritten words)
        s0 = starts[0]
        qd0, wd0, _ = saved[s0]
        tq, tw = _put(md, qd0, cs.mapper), _put(md, wd0, cs.mapper)  # the captured inputs (persistent)
        cs.set_meta(s0)
        ttnn.deallocate(cs.call(tq, tw, meta=True))  # (warm: the program exists before the capture)
        ttnn.synchronize_device(md)
        tid = ttnn.begin_trace_capture(md, cq_id=0)
        o_t = cs.call(tq, tw, meta=True)
        ttnn.end_trace_capture(md, tid, cq_id=0)
        replay = {}
        for start in starts[1:] + [s0]:
            qd, wd, h_s = saved[start]
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(qd, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=cs.mapper), tq)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(wd, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=cs.mapper), tw)
            cs.set_meta(start)
            ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
            h_t = cs.host(o_t, start)
            replay[start] = _same(h_t, h_s)
            logger.info(f"PONE_NATMETA {tag} replay at {start} (captured at {s0}) == scalar eager: {replay[start]}")
        # 3. latency at the last start (synced medians)
        start = starts[-1]
        cs.set_meta(start)
        lat = dict(
            scalar_ms=_ms(lambda: ttnn.deallocate(cs.call(tq, tw, start)), md),
            meta_ms=_ms(lambda: ttnn.deallocate(cs.call(tq, tw, meta=True)), md),
            traced_ms=_ms(lambda: ttnn.execute_trace(md, tid, cq_id=0, blocking=False), md),
        )
        ttnn.release_trace(md, tid)
        rec = dict(case=tag, mesh=f"{_MESH[0]}x{_MESH[1]}", starts=starts, captured_at=s0, replay_bit_equal=replay, **lat)
        print(f"PONE_NATMETA {json.dumps(rec)}", flush=True)
        rows.append(rec)
        assert all(replay.values()), f"{tag}: replay != eager at {[s for s, v in replay.items() if not v]}"
        for x in (o_t, tq, tw):
            ttnn.deallocate(x)
    if OUT:
        os.makedirs(OUT, exist_ok=True)
        json.dump(rows, open(os.path.join(OUT, "natmeta.json"), "w"), indent=1)
    # refusal: natural metadata without valid_end_tensor
    cs = Case(md, *CASES[0])
    q, wt, qd, wd = cs.queries()
    tt_q, tt_w = _put(md, qd, cs.mapper), _put(md, wd, cs.mapper)
    with expect_error(RuntimeError, "natural_query_blocks with chunk_start_idx_tensor needs valid_end_tensor"):
        cs.call(tt_q, tt_w, meta=True, valid_end_tensor=None)
