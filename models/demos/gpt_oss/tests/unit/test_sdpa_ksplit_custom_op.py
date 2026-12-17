# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gpt-oss's resumed-prefill SDPA with the chunked K split as the model's own generic_op op (tt/sdpa/op.py, the SDPA
interleaved kernels of PR #69609 copied into tt/sdpa/kernels).

The device tests (one Blackhole chip, 1x1 mesh; one case also on the 1x4 mesh the model runs on) build the inputs of
attention/prefill.py's resumed-prompt call at served shapes: Q [1, 16, S, 64] bf16 (16 local Q heads of 64 over TP 4),
a paged bf8 K / V cache [blocks, 2, 64, 64] (2 local KV heads, 64-token blocks) holding a cached prefix of P tokens plus
the S new ones, the page table padded to 2048 blocks with -1 (model.py DFLASH_APC_PT_BLOCKS), the int32 chunk start
tensor (P), the [1, 16, 1, 1] attention sinks, HiFi2, and the DFLASH_RESUME_SDPA_MAP chunks (q 128 / k 512 up to 128
rows, q 256 / k 512 above) with both served split counts (7 and 4). For each case the op must:
  * match a torch reference (fp32 causal attention with sinks over the bf8 cache as stored), PCC >= 0.999;
  * match ttnn's chunked SDPA without a split (k_splits = 1: main's program, a different summation order) tightly;
  * hit the program cache on a second call with new Q data (no new program in ttnn's cache or the op's own);
  * on a build with PR #69609's ttnn change (detected: ttnn's k_splits = s output differs from its k_splits = 1 output),
    be bit-identical to ttnn's chunked SDPA with the same k_splits, on both calls.
The routing test checks chunked_scaled_dot_product_attention sends exactly the K-split calls here.

Measured on the patched build (tt-metal-pr69h at 562e169bcd = #69609's head, Blackhole, 2026-12-16): every case below
(12 on 1x1, the 1x4 case on all four devices) was bit-identical to ttnn with the same k_splits on both calls (0
differing elements). PCC vs torch 0.99966-0.99972 (ttnn k_splits = 1 against the same reference: 0.99959-0.99973);
against ttnn k_splits = 1 PCC 0.99953-0.99976, max abs diff <= 0.0039 (the outputs are small, ~0.05: bf16 rounding of
the two summation orders). Once ttnn is back to main its k_splits is ignored, the bit-exact check is skipped (logged)
and torch / k_splits = 1 remain the references.

test_sdpa_ksplit_bench (GPT_OSS_SDPA_KSPLIT_BENCH=1) measures device time by trace replay (20 calls per trace) and host
time per call for the op, ttnn with the same k_splits and ttnn with k_splits = 1. Measured 2026-12-16 (us, op / ttnn
same split / ttnn k_splits = 1): device S128 P8K s7 114 / 114 / 256, S128 P64K s7 442 / 445 / 1854, S2048 P8K s4
935 / 938 / 1041, S2048 P64K s4 4999 / 5177 / 7078, S8192 P64K s4 20706 / 20756 / 23501; host per call in bursts of 5
(device busy) 104-388 vs ttnn 57-120 (op.py module doc: generic_op's cache-hit slow path).
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn

from ..test_factory import parametrize_mesh_with_fabric

HEAD_DIM = 64
Q_HEADS, KV_HEADS = 16, 2  # per device (64 / 8 heads over TP 4)
BLOCK = 64  # vLLM KV block (page) size
PT_BLOCKS = 2048  # model.py DFLASH_APC_PT_BLOCKS: the page table's padded width
SERVED_MAP = {128: (128, 512), 2048: (256, 512), 131072: (256, 512)}  # rows <= key: (q chunk, k chunk)
MEASURED_BITEXACT = True  # see the module doc
# Against ttnn k_splits = 1 (same bf16 inputs, a different K summation order): the outputs are small (attention over
# random V averages to ~0.05), so bf16 rounding of the two orders alone keeps PCC near 0.9996 (module doc).
PCC_VS_K1 = 0.999
MAX_DIFF_VS_K1 = 0.016  # measured <= 0.0039
PCC_SLACK = 2e-4  # the split's PCC vs torch may trail k_splits = 1's by at most this

# (suffix S, cached prefix P, k_splits)
CASES = [(S, P, s) for S in (128, 2048, 8192) for P in (8192, 65536) for s in (7, 4)]


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1])


def _chunks(S):
    return next(v for b, v in sorted(SERVED_MAP.items()) if S <= b)


class Inputs:
    """Paged cache, page table, chunk start and sinks for a resume of S rows after P cached tokens."""

    def __init__(self, device, S, P, seed):
        g = torch.Generator().manual_seed(seed)
        self.S, self.P = S, P
        n_used = (P + S) // BLOCK
        n_blocks = n_used + 17
        perm = torch.randperm(n_blocks, generator=g)[:n_used].to(torch.int32)
        pt = torch.full((1, PT_BLOCKS), -1, dtype=torch.int32)
        pt[0, :n_used] = perm
        self.page_table_host = pt
        kc = torch.randn(n_blocks, KV_HEADS, BLOCK, HEAD_DIM, generator=g)
        vc = torch.randn(n_blocks, KV_HEADS, BLOCK, HEAD_DIM, generator=g)
        kw = dict(layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rep = ttnn.ReplicateTensorToMesh(device)
        self.k = ttnn.from_torch(kc, dtype=ttnn.bfloat8_b, mesh_mapper=rep, **kw)
        self.v = ttnn.from_torch(vc, dtype=ttnn.bfloat8_b, mesh_mapper=rep, **kw)
        # the cache as stored (bf8), per sequence position
        kq = ttnn.to_torch(ttnn.get_device_tensors(self.k)[0]).float()
        vq = ttnn.to_torch(ttnn.get_device_tensors(self.v)[0]).float()
        idx = perm.long()
        self.k_seq = kq[idx].permute(1, 0, 2, 3).reshape(KV_HEADS, n_used * BLOCK, HEAD_DIM)
        self.v_seq = vq[idx].permute(1, 0, 2, 3).reshape(KV_HEADS, n_used * BLOCK, HEAD_DIM)
        rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        self.page_table = ttnn.from_torch(pt, dtype=ttnn.int32, **rm)
        self.start = ttnn.from_torch(torch.tensor([P], dtype=torch.int32), dtype=ttnn.int32, **rm)
        # sinks in the model's pre-divided form (sink / scale), bf16 [1, 16, 1, 1]
        self.sinks_host = (torch.randn(1, Q_HEADS, 1, 1, generator=g) * 2.0 / HEAD_DIM**-0.5).bfloat16()
        self.sinks = ttnn.from_torch(self.sinks_host, dtype=ttnn.bfloat16, mesh_mapper=rep, **kw)
        self.g = g
        self.device = device

    def q(self):
        qh = torch.randn(1, Q_HEADS, self.S, HEAD_DIM, generator=self.g).bfloat16()
        rep = ttnn.ReplicateTensorToMesh(self.device)
        qt = ttnn.from_torch(
            qh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        return qh, qt

    def reference(self, qh, rows):
        """fp32 causal attention with sinks for Q rows `rows` (positions P + row) over the stored cache."""
        scale = HEAD_DIM**-0.5
        out = torch.empty(Q_HEADS, len(rows), HEAD_DIM)
        r = torch.tensor(rows)
        pos = self.P + r
        n_keys = int(pos.max()) + 1
        mask = torch.arange(n_keys)[None, :] > pos[:, None]
        for h in range(Q_HEADS):
            kv = h // (Q_HEADS // KV_HEADS)
            s = (qh[0, h, r].float() @ self.k_seq[kv, :n_keys].T) * scale
            s = s.masked_fill(mask, float("-inf"))
            sink = self.sinks_host[0, h, 0, 0].float() * scale
            s = torch.cat([s, sink.expand(len(rows), 1)], dim=1)
            p = torch.softmax(s, dim=1)[:, :-1]
            out[h] = p @ self.v_seq[kv, :n_keys]
        return out


def _program_config(device, S, s):
    qc, kc = _chunks(S)
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        exp_approx_mode=False,
        q_chunk_size=qc,
        k_chunk_size=kc,
        k_splits=s,
    )


def _compute_config():
    # attention/prefill.py: program_config.get_compute_kernel_config(DFLASH_RESUME_SDPA_FID = "HiFi2")
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False
    )


def _ttnn(inp, qt, pc):
    return ttnn.transformer.chunked_scaled_dot_product_attention(
        qt,
        inp.k,
        inp.v,
        inp.page_table,
        chunk_start_idx_tensor=inp.start,
        program_config=pc,
        compute_kernel_config=_compute_config(),
        attention_sink=inp.sinks,
    )


def _local(inp, qt, pc):
    from models.demos.gpt_oss.tt.sdpa import chunked_sdpa_ksplit

    return chunked_sdpa_ksplit(
        qt, inp.k, inp.v, inp.page_table, inp.start, pc, _compute_config(), attention_sink=inp.sinks
    )


def _host(t):
    return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]


def _rows(S):
    return list(range(S)) if S <= 2048 else list(range(256)) + list(range(S - 256, S))


def _check(mesh_device, S, P, s):
    from models.demos.gpt_oss.tt.sdpa import op as sdpa_op

    inp = Inputs(mesh_device, S, P, seed=1000 * S + P + s)
    pc = _program_config(mesh_device, S, s)
    pc1 = _program_config(mesh_device, S, 1)
    rows = _rows(S)
    patched = None
    for call in range(2):
        qh, qt = inp.q()
        n0 = mesh_device.num_program_cache_entries()
        p0 = len(sdpa_op._PROGRAMS)
        got = _local(inp, qt, pc)
        n1 = mesh_device.num_program_cache_entries()
        if call == 1:
            assert n1 == n0, f"second call built {n1 - n0} new program(s)"
            assert len(sdpa_op._PROGRAMS) == p0, "second call built a new descriptor"
        assert list(got.shape) == [1, Q_HEADS, S, HEAD_DIM] and got.dtype == ttnn.bfloat16
        got_h = _host(got)
        want_s = _host(_ttnn(inp, qt, pc))
        want_1 = _host(_ttnn(inp, qt, pc1))
        if patched is None:
            # #69609's ttnn honours k_splits (a different summation order than k_splits = 1); main ignores it
            patched = not torch.equal(want_s[0], want_1[0])
            logger.info(f"S={S} P={P} s={s}: ttnn {'honours' if patched else 'ignores'} k_splits")
        ref = inp.reference(qh, rows)
        for d, (a, b, c1) in enumerate(zip(got_h, want_s, want_1)):
            a = a.float()
            assert torch.isfinite(a).all(), f"device {d}: NaN / Inf"
            if patched:
                n_diff = int((a != b.float()).sum())
                assert n_diff == 0, f"device {d} call {call}: {n_diff} elements differ from ttnn k_splits={s}"
            pcc = _pcc(a[0][:, rows], ref)
            pcc_k1 = _pcc(c1.float()[0][:, rows], ref)  # ttnn without a split, against the same reference
            pcc1 = _pcc(a, c1.float())
            diff1 = (a - c1.float()).abs().max().item()
            logger.info(
                f"S={S} P={P} s={s} device {d} call {call}: PCC vs torch {pcc:.6f} (ttnn k_splits=1: {pcc_k1:.6f}), "
                f"vs ttnn k_splits=1 {pcc1:.6f}, max abs diff {diff1:.4g}"
            )
            assert pcc >= 0.999, f"PCC vs torch {pcc}"
            assert pcc >= pcc_k1 - PCC_SLACK, f"PCC vs torch {pcc} below ttnn k_splits=1's {pcc_k1}"
            assert pcc1 >= PCC_VS_K1, f"PCC vs ttnn k_splits=1 {pcc1}"
            assert diff1 <= MAX_DIFF_VS_K1, f"max abs diff vs ttnn k_splits=1 {diff1}"
        for t in (got, qt):
            ttnn.deallocate(t)


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize("S, P, s", CASES, ids=[f"S{S}-P{P // 1024}k-s{s}" for S, P, s in CASES])
def test_sdpa_ksplit_matches(mesh_device, device_params, S, P, s):
    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the K-split resumed prefill runs on Blackhole")
    _check(mesh_device, S, P, s)


@parametrize_mesh_with_fabric([(1, 4)])
def test_sdpa_ksplit_mesh(mesh_device, device_params):
    """One served case on the 1x4 mesh the model runs on (one program for every device)."""
    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the K-split resumed prefill runs on Blackhole")
    _check(mesh_device, 2048, 65536, 4)


@parametrize_mesh_with_fabric([(1, 1)])
def test_sdpa_ksplit_routing(mesh_device, device_params):
    """chunked_scaled_dot_product_attention sends K-split calls here and everything else to ttnn."""
    from models.demos.gpt_oss.tt.sdpa import op as sdpa_op

    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the K-split resumed prefill runs on Blackhole")
    inp = Inputs(mesh_device, 128, 8192, seed=7)
    _, qt = inp.q()
    calls = []
    orig = sdpa_op.chunked_sdpa_ksplit
    sdpa_op.chunked_sdpa_ksplit = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        for s, sliding, fp32, want in ((7, None, False, 1), (4, None, False, 1), (1, None, False, 0),
                                       (4, 128, False, 0), (4, None, True, 0)):  # fmt: skip
            calls.clear()
            ckc = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=fp32,
                packer_l1_acc=False,
            )
            out = sdpa_op.chunked_scaled_dot_product_attention(
                qt,
                inp.k,
                inp.v,
                inp.page_table,
                chunk_start_idx_tensor=inp.start,
                program_config=_program_config(mesh_device, 128, s),
                compute_kernel_config=ckc,
                sliding_window_size=sliding,
                attention_sink=inp.sinks,
            )
            assert len(calls) == want, f"k_splits={s} sliding={sliding} fp32={fp32}: {len(calls)} local calls"
            ttnn.deallocate(out)
    finally:
        sdpa_op.chunked_sdpa_ksplit = orig


@parametrize_mesh_with_fabric([(1, 1)])
def test_sdpa_ksplit_rejects_other_device(mesh_device, device_params, expect_error):
    """K, V, the page table, the chunk start and the sinks must be on q's device, checked on every call: after a valid
    call built the program (the key holds q's device only), each operand on the host or on another mesh (a stand-in
    whose device has another id: a second mesh cannot be opened next to the test's own) is rejected before anything
    is enqueued."""
    from types import SimpleNamespace

    from models.demos.gpt_oss.tt.sdpa import chunked_sdpa_ksplit

    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the K-split resumed prefill runs on Blackhole")
    S, P, s = 128, 8192, 7
    inp = Inputs(mesh_device, S, P, seed=11)
    pc = _program_config(mesh_device, S, s)
    _, qt = inp.q()
    ttnn.deallocate(_local(inp, qt, pc))  # (builds and caches the program)
    other = SimpleNamespace(id=lambda: mesh_device.id() + 1)
    names = ("k", "v", "page_table", "start", "sinks")
    for where in ("the host", "another mesh"):
        for name in names:
            args = {n: getattr(inp, n) for n in names}
            if where == "the host":
                args[name] = ttnn.from_device(getattr(inp, name))
            else:
                args[name] = SimpleNamespace(device=lambda: other)
            label = {"start": "chunk_start_idx", "sinks": "attention_sink"}.get(name, name)
            logger.info(f"{label} on {where}")
            with expect_error(AssertionError, f"{label} must be on q's device"):
                chunked_sdpa_ksplit(qt, args["k"], args["v"], args["page_table"], args["start"], pc, _compute_config(),
                                    attention_sink=args["sinks"])  # fmt: skip
    ttnn.deallocate(_local(inp, qt, pc))  # (still runs)
    ttnn.deallocate(qt)


BENCH_CASES = [(128, 8192, 7), (128, 65536, 7), (2048, 8192, 4), (2048, 65536, 4), (8192, 65536, 4)]


@pytest.mark.skipif(os.environ.get("GPT_OSS_SDPA_KSPLIT_BENCH") != "1", reason="GPT_OSS_SDPA_KSPLIT_BENCH=1 runs it")
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [((1, 1), {"fabric_config": None, "l1_small_size": 32768, "trace_region_size": 64 * 1024 * 1024})],
    indirect=True,
    ids=["1x1"],
)
def test_sdpa_ksplit_bench(mesh_device, device_params):
    n, n_bursts = 20, 20
    for S, P, s in BENCH_CASES:
        inp = Inputs(mesh_device, S, P, seed=S + P)
        _, qt = inp.q()
        runs = {
            "local": lambda: _local(inp, qt, _program_config(mesh_device, S, s)),
            f"ttnn_s{s}": lambda: _ttnn(inp, qt, _program_config(mesh_device, S, s)),
            "ttnn_s1": lambda: _ttnn(inp, qt, _program_config(mesh_device, S, 1)),
        }
        res = {}
        for name, fn in runs.items():
            ttnn.deallocate(fn())  # compile
            ttnn.synchronize_device(mesh_device)
            host = []
            for _ in range(n):
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                out = fn()
                host.append(time.perf_counter() - t0)
                ttnn.synchronize_device(mesh_device)
                ttnn.deallocate(out)
            host.sort()
            # back to back: host time per call in bursts of 5 calls with no sync between them (short enough that the
            # command queue never fills, so the device time does not leak in), median over the bursts
            b2b = []
            for _ in range(n_bursts):
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                for _ in range(5):
                    ttnn.deallocate(fn())
                b2b.append((time.perf_counter() - t0) / 5)
            ttnn.synchronize_device(mesh_device)
            b2b.sort()
            tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            outs = [fn() for _ in range(n)]
            ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            dev = []
            for _ in range(5):
                t0 = time.perf_counter()
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                dev.append((time.perf_counter() - t0) / n)
            ttnn.release_trace(mesh_device, tid)
            for o in outs:
                ttnn.deallocate(o)
            res[name] = (min(dev) * 1e6, host[n // 2] * 1e6, b2b[n_bursts // 2] * 1e6)
        logger.info(
            f"BENCH S={S} P={P} s={s}: "
            + ", ".join(
                f"{k} device {d:.1f} us, host {h:.1f} us (synced call) {b:.1f} us (back to back)"
                for k, (d, h, b) in res.items()
            )
        )
