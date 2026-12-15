# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IQ.1 probe (F340, op level; PT.1: repointed at main's block maxima): the ring indexer score's dynamic glued call
(tt/packed_glued.GluedCall._index_dynamic, the gate's packed path: lane_ranges, keys_gathered, the kind's score_qk
options) at 256 rows a chip, q chunk 32 vs 128 (each segment's range rounded up to whole q chunks:
tt/packed_glued._ranges), on the held model's indexers (their dtypes, grids, ring and compute settings; no layer runs).
A range's rows are whole q chunks and every q chunk does the same products in the same head order, so the bytes must
not depend on the q chunk.

Random queries, gates and keys at the held model's key capacity. Chip-aligned layouts (PB.9G: each segment from a
chip's row 0): ``single`` (one 8192-row segment), ``4x2k`` (whole chips) and ``mid`` (segments ending inside a chip at
32 / 96 / 160 / 224 rows: the rounded ranges), each at history IQ1_POS (default 131072 and 1024000). Per case and
indexer kind (the plain indexer, with main's block maxima (TtIndexer.bsel_epilogue: block_max_output, [Sq, T / 32]
bf16 row-major) where use_block_select takes the block path; the candidate indexer with its fp32 block maxes):
- bytes: every real row's scores over its segment's kv_len (bf16 bits) and every real row's block maxima over its
  segment's kv_len / block (main's [Sq, T / 32] rows; the candidate's [Sq, NB]), q chunk 32 vs 128: must be equal
  (iq1_mismatch); 128 twice: equal (determinism). Each compared call writes its maxima into a fresh buffer filled with
  a sentinel, so a block one side leaves unwritten shows as a difference (DS41-522: compare bits);
- time: IQ1_N rounds, each side once a round (order alternating), a sync before and after each call: the call's host
  wall, median (ms a call; the op is device-bound at these sizes).

    <the gate's walls env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_iq1_qchunk_probe.py
"""

from __future__ import annotations

import json
import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("IQ1_POS", "IQ1_N", "IQ1_OUT", "IQ1_CASES", "IQ1_KINDS")
RANGE_STRIDE = 41  # ring_indexer_score lane_ranges: words a device


def _layouts(R: int, n: int) -> dict:
    """name -> segment rows (chip-aligned: each starts at a chip's row 0)."""
    return {
        "single": [n * R],
        "4x2k": [n * R // 4] * 4,
        "mid": [4 * R + 32, 8 * R + 96, 5 * R + 224, 6 * R + 160],
    }


def _words(R: int, n: int, rows: list, starts: list, lens: list, qc: int) -> tuple[list, list]:
    """lane_ranges words (tt/packed_glued._ranges: one buffer, keys gathered) and per chip (j, a, b) real rows."""
    out, real = [], []
    off = 0
    chips = [[] for _ in range(n)]
    for j, k in enumerate(rows):
        assert off % R == 0, off
        for q in range(off // R, (off + k - 1) // R + 1):
            a, b = 0, min(off + k, (q + 1) * R) - q * R
            chips[q].append((j, a, b, starts[j] + q * R - off))
        off = -(-(off + k) // R) * R
    for q in range(n):
        w = []
        last = 0
        for j, a, b, p in chips[q]:
            bb = min(R, -(-b // qc) * qc)
            w.append((a, bb, 0, p, lens[j]))
            real.append((q, j, a, b))
            last = bb
        if last < R:
            w.append((last, R, 0, 0, 32))
        flat = [len(w)]
        for r in w:
            flat += [int(v) for v in r]
        out += flat + [0] * (RANGE_STRIDE - len(flat))
    return out, real


def _bits(t):
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _diag(eo, en, ea, q, j, a, b, kv, pos0, ratio, block):
    """(diagnostic) where the block maxima differ (bits): per real row the first / last differing block vs the row's
    causal limit block (its newest visible key / block) and the bits there."""
    print(f"IQ1 diag maxes chip {q} seg {j} rows [{a}, {b}) kv {kv} pos0 {pos0}: on!=on {not torch.equal(en, ea)}")
    shown = 0
    for r in range(eo.shape[0]):
        diff = (eo[r] != en[r]).nonzero().flatten()
        if diff.numel() and shown < 4:
            shown += 1
            blk = int(diff[0])
            print(
                f"IQ1 diag row {a + r}: {diff.numel()} blocks differ, [{blk}, {int(diff[-1])}], causal limit block "
                f"{(pos0 + r) // ratio // block}; off bits {int(eo[r, blk]) & 0xFFFFFFFF:#x} on bits {int(en[r, blk]) & 0xFFFFFFFF:#x}"
            )


@mesh_parametrize(timeout_s=3600)
def test_iq1_qchunk_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import (
        BSEL_BLOCK,
        TtCandidateIndexer,
        TtIndexer,
        TtReindexer,
        score_config,
        use_block_select,
    )

    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    sp, tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
    n = sp * tp
    picks = {}
    for i in model.layers:
        ix = getattr(model.blocks[i], "indexer", None)
        if ix is None or isinstance(ix, TtReindexer):
            continue
        picks.setdefault(type(ix), ix)
    assert TtIndexer in picks or TtCandidateIndexer in picks, "no indexer layer held"
    poss = [int(x) for x in os.environ.get("IQ1_POS", "131072,1024000").split(",") if x.strip()]
    nrounds = int(os.environ.get("IQ1_N", "6"))
    want = [x.strip() for x in os.environ.get("IQ1_CASES", "single,4x2k,mid").split(",") if x.strip()]
    torch.manual_seed(11)
    res, fails = [], []
    kinds = [x.strip() for x in os.environ.get("IQ1_KINDS", "").split(",") if x.strip()]
    for kind, ix in picks.items():
        if kinds and kind.__name__ not in kinds:
            continue
        R, nh, hd, ratio = ix.sq, ix.nh, ix.hd, ix.ratio
        assert R == 256 and R * n == model.chunk, (R, n, model.chunk)
        stripe = model.chunk // ratio  # (a 1M slot's key capacity in whole stripes, as tt/state's caches)
        T = max(ix._kbuf) if ix._kbuf else -(-(1044480 // ratio) // stripe) * stripe
        cand = kind is TtCandidateIndexer
        q_dtype = ttnn.bfloat4_b if ix.q_bfp4 else ttnn.bfloat16

        def up(t, dtype, dims):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=dims),
            )

        k_local = up(torch.randn(sp, 1, T // sp, hd), ix.k_dtype, (0, None))
        kg = ttnn.from_torch(
            torch.randn(1, 1, T, hd),
            dtype=ix.k_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        qd = up(torch.randn(sp, tp * nh, R, hd), q_dtype, (0, 1))
        wd = up(torch.randn(sp, tp, R, nh) / 64, ttnn.bfloat16, (0, 1))
        # the maxima buffers: the candidate's fp32 [R, ceil32(T / 8)] (as tt/indexer's _bmax), main's bf16 [R, T / 32]
        # (as TtIndexer.main_maxima); a fresh one, filled with a sentinel, for every compared call
        mx_shape, mx_dtype = (
            ([1, 1, R, -(-(T // ix.block) // 32) * 32], ttnn.float32)
            if cand
            else ([1, 1, R, T // BSEL_BLOCK], ttnn.bfloat16)
        )
        mx_block = ix.block if cand else BSEL_BLOCK

        def fresh_max():
            return ttnn.full(
                mx_shape,
                fill_value=-1.0e30,
                dtype=mx_dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        bm = fresh_max()  # (the timed calls' buffer)
        for pos in poss:
            for name in want:
                rows = _layouts(R, n)[name]
                starts = [min(pos + 4096 * j, T * ratio - model.chunk) // 32 * 32 for j in range(len(rows))]
                lens = [min(T, -(-((s + ix.chunk) // ratio) // 32) * 32) for s in starts]
                bsel = (not cand) and use_block_select(ix, max(lens), T, packed=True)
                assert not bsel or set(ix.bsel_epilogue(T)) == {"block_max_output"}, set(ix.bsel_epilogue(T))

                def epilogue(buf):
                    """the kind's block epilogue into ``buf`` (today's: _index_dynamic's ep)."""
                    if cand:
                        return dict(block_keys=ix.block, block_max_out=buf, block_max_pin=True)
                    return dict(block_max_output=buf) if bsel else {}

                with_max = cand or bsel
                side = {}
                for label, qc in (("off", 32), ("on", 128)):
                    words, real = _words(R, n, rows, starts, lens, qc)
                    side[label] = (words, score_config(ix.score_cfg_for(qc), gathered=True))
                common = dict(
                    cluster_axis=SP_AXIS,
                    topology=ix.topology,
                    num_links=ix.num_links,
                    chunk_start_idx=0,
                    key_compression_ratio=ratio,
                    compute_kernel_config=ix.score_ckc,
                    **ix.score_qk,  # IL.1 / IL.2: the kind's qk options, as _index_dynamic
                    kv_len=max(lens),
                    seq_subshard_axis=TP_AXIS if tp > 1 else None,
                    block_cyclic_sp_axis=SP_AXIS,
                    block_cyclic_chunk_local=ix.key_rows,
                    natural_query_blocks=True,
                    natural_query_rows=0 if ix.key_rows == ix.w_rows else ix.w_rows,
                    k_extra=[],
                    k_local_extra=[],
                    keys_gathered=True,
                )

                def call(label, buf=None):
                    words, cfg = side[label]
                    return ttnn.bringup.ds41.ring_indexer_score(
                        qd,
                        kg,
                        wd,
                        k_local,
                        ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                        program_config=cfg,
                        lane_ranges=words,
                        **common,
                        **epilogue(bm if buf is None else buf),
                    )

                def grab(label):
                    em = fresh_max() if with_max else None
                    out = call(label, em)
                    lo = [ttnn.to_torch(t).reshape(R, -1) for t in ttnn.get_device_tensors(out)]
                    ttnn.deallocate(out)
                    eo = None
                    if em is not None:
                        eo = [ttnn.to_torch(t).reshape(R, -1) for t in ttnn.get_device_tensors(em)]
                        ttnn.deallocate(em)
                    return lo, eo

                got = {lab: grab(lab) for lab in ("off", "on")}
                again = grab("on")
                bad = 0
                diag_done = False

                def sum_off(j):
                    return sum(-(-k // R) * R for k in rows[:j])

                for q, j, a, b in real:
                    kv = lens[j]
                    x = got["off"][0][q][a:b, :kv].contiguous().view(torch.int16)
                    y = got["on"][0][q][a:b, :kv].contiguous().view(torch.int16)
                    z = again[0][q][a:b, :kv].contiguous().view(torch.int16)
                    if not torch.equal(x, y) or not torch.equal(y, z):
                        print(
                            f"IQ1 diag logits chip {q} seg {j}: off!=on {not torch.equal(x, y)} on!=on {not torch.equal(y, z)}"
                        )
                    bad += int(not torch.equal(x, y)) + int(not torch.equal(y, z))
                    if got["off"][1] is not None:
                        # every real row's maxima over its segment's kv_len / block (bits: DS41-522)
                        nbv = kv // mx_block
                        eo, en, ea = (_bits(e[q][a:b, :nbv]) for e in (got["off"][1], got["on"][1], again[1]))
                        bad += int(not torch.equal(eo, en)) + int(not torch.equal(en, ea))
                        if not torch.equal(eo, en) and not diag_done:
                            diag_done = True
                            _diag(eo, en, ea, q, j, a, b, kv, starts[j] + q * R - sum_off(j), ratio, mx_block)
                del got, again
                walls = {"off": [], "on": []}
                for lab in ("off", "on", "off", "on"):  # warm both programs
                    ttnn.deallocate(call(lab))
                ttnn.synchronize_device(mesh)
                for r in range(nrounds):
                    for lab in ("off", "on") if r % 2 == 0 else ("on", "off"):
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        out = call(lab)
                        ttnn.synchronize_device(mesh)
                        walls[lab].append((time.perf_counter() - t0) * 1e3)
                        ttnn.deallocate(out)
                row = {
                    "kind": kind.__name__,
                    "case": name,
                    "pos": pos,
                    "bsel": bool(bsel),
                    "maxima": "cand_fp32" if cand else ("main_bf16" if bsel else None),
                    "off_ms": round(statistics.median(walls["off"]), 4),
                    "on_ms": round(statistics.median(walls["on"]), 4),
                    "mismatch": bad,
                }
                res.append(row)
                print(f"IQ1 {row}", flush=True)
                tag = f"{kind.__name__}_{name}_p{pos}"
                metrics.record(f"iq1_off_ms_{tag}", row["off_ms"])
                metrics.record(f"iq1_on_ms_{tag}", row["on_ms"])
                if bad:
                    fails.append(tag)
        for t in (k_local, kg, qd, wd, bm):
            ttnn.deallocate(t)
    metrics.record("iq1_mismatch", sum(r["mismatch"] for r in res))
    out = os.environ.get("IQ1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/iq1/op_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    assert not fails, f"off vs on bytes differ: {fails}"
