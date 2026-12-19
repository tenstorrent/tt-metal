# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Chunked causal SDPA with a K split (SDPAProgramConfig.k_splits > 1).

A resumed prompt (prefix caching) runs S new rows over a cached prefix of P tokens in a paged K / V cache. With
k_splits = s, s adjacent cores share each (batch, head, Q chunk) unit, each over 1 / s of its K chunks, and the last
core of the group merges the partial (max, sum, out) states. The split changes the K summation order, so its output
is not bit-identical to k_splits = 1: the tests compare it with k_splits = 1 and with an fp32 torch reference by PCC
and max |diff| (bf16 rounding of the two orders). k_splits = 1 keeps the unsplit program; calls the split does not
cover (fp32 dest accumulation, a sliding window) fall back to it bit for bit.
"""

import pytest
import torch
from loguru import logger

import ttnn

BLOCK = 64  # paged KV block size
# Against k_splits = 1 (same inputs, another K summation order): attention over random V gives small outputs
# (~0.05), so bf16 rounding of the two orders alone keeps the PCC near 0.9995.
PCC_VS_K1 = 0.999
MAX_DIFF_VS_K1 = 0.016
PCC_VS_TORCH = 0.999
PCC_SLACK = 2e-4  # the split's PCC vs torch may trail k_splits = 1's by at most this


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1])


class _Resume:
    """Paged bf8 K / V cache holding P cached + S new tokens per batch, a shuffled page table padded with -1, and
    optional attention sinks."""

    def __init__(self, device, b, nh, nkv, d, S, P, sinks, seed):
        g = torch.Generator().manual_seed(seed)
        self.device, self.b, self.nh, self.nkv, self.d, self.S, self.P, self.g = device, b, nh, nkv, d, S, P, g
        blocks_per_seq = (P + S) // BLOCK
        n_blocks = b * blocks_per_seq + 17
        perm = torch.randperm(n_blocks, generator=g)[: b * blocks_per_seq].to(torch.int32)
        # padded with -1 to a 32-byte row (the page table stick size must be a multiple of 32 bytes)
        pt = torch.full((b, (blocks_per_seq + 8 + 7) // 8 * 8), -1, dtype=torch.int32)
        pt[:, :blocks_per_seq] = perm.reshape(b, blocks_per_seq)
        kc = torch.randn(n_blocks, nkv, BLOCK, d, generator=g)
        vc = torch.randn(n_blocks, nkv, BLOCK, d, generator=g)
        dram = dict(layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.k = ttnn.from_torch(kc, dtype=ttnn.bfloat8_b, **dram)
        self.v = ttnn.from_torch(vc, dtype=ttnn.bfloat8_b, **dram)
        # the cache as stored (bf8), per batch and sequence position: [b, nkv, P + S, d]
        kq, vq = ttnn.to_torch(self.k).float(), ttnn.to_torch(self.v).float()
        idx = perm.long().reshape(b, blocks_per_seq)
        self.k_seq = kq[idx].permute(0, 2, 1, 3, 4).reshape(b, nkv, blocks_per_seq * BLOCK, d)
        self.v_seq = vq[idx].permute(0, 2, 1, 3, 4).reshape(b, nkv, blocks_per_seq * BLOCK, d)
        self.page_table = ttnn.from_torch(pt, dtype=ttnn.int32, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.start = ttnn.from_torch(
            torch.tensor([P], dtype=torch.int32), dtype=ttnn.int32, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.sinks_host = None
        self.sinks = None
        if sinks:
            # pre-divided by the scale, as gpt-oss passes them
            self.sinks_host = (torch.randn(1, nh, 1, 1, generator=g) * 2.0 / d**-0.5).bfloat16()
            self.sinks = ttnn.from_torch(self.sinks_host, dtype=ttnn.bfloat16, **dram)

    def q(self):
        qh = torch.randn(self.b, self.nh, self.S, self.d, generator=self.g).bfloat16()
        qt = ttnn.from_torch(
            qh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        return qh, qt

    def reference(self, qh):
        """fp32 causal attention (with sinks) of the S new rows, at positions P.., over the stored cache."""
        scale = self.d**-0.5
        n_keys = self.P + self.S
        pos = self.P + torch.arange(self.S)
        mask = torch.arange(n_keys)[None, :] > pos[:, None]
        out = torch.empty(self.b, self.nh, self.S, self.d)
        for bi in range(self.b):
            for h in range(self.nh):
                kv = h // (self.nh // self.nkv)
                s = (qh[bi, h].float() @ self.k_seq[bi, kv, :n_keys].T) * scale
                s = s.masked_fill(mask, float("-inf"))
                if self.sinks_host is not None:
                    sink = self.sinks_host[0, h, 0, 0].float() * scale
                    s = torch.cat([s, sink.expand(self.S, 1)], dim=1)
                    p = torch.softmax(s, dim=1)[:, :-1]
                else:
                    p = torch.softmax(s, dim=1)
                out[bi, h] = p @ self.v_seq[bi, kv, :n_keys]
        return out

    def run(self, qt, k_splits, q_chunk, k_chunk, fp32_dest=False, sliding_window=None, legacy_start=False):
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
            exp_approx_mode=False,
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            k_splits=k_splits,
        )
        ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest,
            packer_l1_acc=False,
        )
        kwargs = dict(
            program_config=pc,
            compute_kernel_config=ckc,
            sliding_window_size=sliding_window,
            attention_sink=self.sinks,
        )
        if legacy_start:
            return ttnn.transformer.chunked_scaled_dot_product_attention(
                qt, self.k, self.v, self.page_table, self.P, **kwargs
            )
        return ttnn.transformer.chunked_scaled_dot_product_attention(
            qt, self.k, self.v, self.page_table, chunk_start_idx_tensor=self.start, **kwargs
        )


def _chunks(S, d):
    # gpt-oss's resumed-prefill map: q 128 / k 512 up to 128 rows, q 256 / k 512 above (k 256 at head dim 128)
    return (128 if S <= 128 else 256), (512 if d <= 64 else 256)


# (b, nh, nkv, d, S, P, sinks)
CASES = [
    (1, 16, 2, 64, 128, 8192, True),  # gpt-oss-20b per device (TP 4): short suffix over an 8K prefix
    (1, 16, 2, 64, 128, 65536, True),  # ... over a 64K prefix
    (1, 16, 2, 64, 2048, 8192, True),
    (1, 8, 1, 128, 512, 16384, False),  # head dim 128, no sinks
    (2, 8, 1, 128, 256, 4096, False),  # two sequences
]
CASE_IDS = [f"b{b}-nh{nh}-nkv{nkv}-d{d}-S{S}-P{P // 1024}k{'-sink' if sk else ''}" for b, nh, nkv, d, S, P, sk in CASES]


@pytest.mark.parametrize("k_splits", [2, 4, 8])
@pytest.mark.parametrize("b, nh, nkv, d, S, P, sinks", CASES, ids=CASE_IDS)
def test_sdpa_chunked_ksplit(device, b, nh, nkv, d, S, P, sinks, k_splits):
    """k_splits = s against k_splits = 1 and torch; a second call with new Q hits the program cache, and the same Q
    gives the same bits."""
    inp = _Resume(device, b, nh, nkv, d, S, P, sinks, seed=S + P + nh + b)
    qc, kc = _chunks(S, d)
    for call in range(2):
        qh, qt = inp.q()
        n0 = device.num_program_cache_entries()
        got = inp.run(qt, k_splits, qc, kc)
        if call == 1:
            assert device.num_program_cache_entries() == n0, "second call built a new program"
        got_h = ttnn.to_torch(got).float()
        k1_h = ttnn.to_torch(inp.run(qt, 1, qc, kc)).float()
        assert torch.isfinite(got_h).all(), "NaN / Inf in the K-split output"
        assert not torch.equal(got_h, k1_h), "k_splits > 1 gave k_splits = 1's bits: the split did not run"
        ref = inp.reference(qh)
        pcc, pcc_k1, pcc1 = _pcc(got_h, ref), _pcc(k1_h, ref), _pcc(got_h, k1_h)
        diff1 = (got_h - k1_h).abs().max().item()
        logger.info(
            f"call {call}: PCC vs torch {pcc:.6f} (k_splits=1: {pcc_k1:.6f}), vs k_splits=1 {pcc1:.6f}, "
            f"max |diff| vs k_splits=1 {diff1:.4g}"
        )
        assert pcc >= PCC_VS_TORCH, f"PCC vs torch {pcc}"
        assert pcc >= pcc_k1 - PCC_SLACK, f"PCC vs torch {pcc} below k_splits=1's {pcc_k1}"
        assert pcc1 >= PCC_VS_K1, f"PCC vs k_splits=1 {pcc1}"
        assert diff1 <= MAX_DIFF_VS_K1, f"max |diff| vs k_splits=1 {diff1}"
        again = ttnn.to_torch(inp.run(qt, k_splits, qc, kc)).float()
        assert torch.equal(again, got_h), "the same inputs gave different bits"


@pytest.mark.parametrize("k_splits", [4, 8])
@pytest.mark.parametrize("P", [0, 512], ids=["P0", "P512"])
def test_sdpa_chunked_ksplit_empty_slices(device, P, k_splits):
    """Units with fewer K chunks than splits (a short or empty prefix, k chunks of 512 over Q chunks of 32 rows) leave
    some senders with an empty slice: they still take part in the ready / ack handshake, and each core group runs many
    units, so a stale or skipped hand-off would hang or corrupt a later unit. Checked against torch and k_splits = 1
    over two calls (the second with new Q), and for repeatability."""
    inp = _Resume(device, 1, 16, 2, 64, 1024, P, True, seed=17 + P + k_splits)
    for call in range(2):
        qh, qt = inp.q()
        got_h = ttnn.to_torch(inp.run(qt, k_splits, 32, 512)).float()
        k1_h = ttnn.to_torch(inp.run(qt, 1, 32, 512)).float()
        assert torch.isfinite(got_h).all(), "NaN / Inf in the K-split output"
        ref = inp.reference(qh)
        pcc, pcc_k1 = _pcc(got_h, ref), _pcc(k1_h, ref)
        diff1 = (got_h - k1_h).abs().max().item()
        logger.info(
            f"call {call}: PCC vs torch {pcc:.6f} (k_splits=1: {pcc_k1:.6f}), max |diff| vs k_splits=1 {diff1:.4g}"
        )
        assert pcc >= PCC_VS_TORCH, f"PCC vs torch {pcc}"
        assert pcc >= pcc_k1 - PCC_SLACK, f"PCC vs torch {pcc} below k_splits=1's {pcc_k1}"
        assert diff1 <= MAX_DIFF_VS_K1, f"max |diff| vs k_splits=1 {diff1}"
        again = ttnn.to_torch(inp.run(qt, k_splits, 32, 512)).float()
        assert torch.equal(again, got_h), "the same inputs gave different bits"


@pytest.mark.parametrize("k_splits", [2, 4])
@pytest.mark.parametrize("P", [0, 1024], ids=["P0", "P1024"])  # a multiple of the Q chunk
def test_sdpa_chunked_ksplit_q_chunk_over_k_chunks(device, P, k_splits):
    """Q chunks taller than K chunks (q 512 / k 256): the reducer's slice starts past the first rows of a unit's Q
    chunk, so its K range masks those rows entirely; the merge must still give k_splits = 1's result."""
    inp = _Resume(device, 1, 16, 2, 64, 1024, P, True, seed=23 + P + k_splits)
    qh, qt = inp.q()
    got_h = ttnn.to_torch(inp.run(qt, k_splits, 512, 256)).float()
    k1_h = ttnn.to_torch(inp.run(qt, 1, 512, 256)).float()
    assert torch.isfinite(got_h).all(), "NaN / Inf in the K-split output"
    pcc, pcc_k1 = _pcc(got_h, inp.reference(qh)), _pcc(k1_h, inp.reference(qh))
    diff1 = (got_h - k1_h).abs().max().item()
    logger.info(f"PCC vs torch {pcc:.6f} (k_splits=1: {pcc_k1:.6f}), max |diff| vs k_splits=1 {diff1:.4g}")
    assert pcc >= PCC_VS_TORCH, f"PCC vs torch {pcc}"
    assert pcc >= pcc_k1 - PCC_SLACK, f"PCC vs torch {pcc} below k_splits=1's {pcc_k1}"
    assert diff1 <= MAX_DIFF_VS_K1, f"max |diff| vs k_splits=1 {diff1}"


def test_sdpa_chunked_ksplit_legacy_start(device):
    """The legacy int chunk_start_idx gives the same bits as the chunk start tensor."""
    inp = _Resume(device, 1, 16, 2, 64, 256, 8192, True, seed=3)
    qh, qt = inp.q()
    qc, kc = _chunks(256, 64)
    flex = ttnn.to_torch(inp.run(qt, 4, qc, kc)).float()
    legacy = ttnn.to_torch(inp.run(qt, 4, qc, kc, legacy_start=True)).float()
    assert torch.equal(flex, legacy), "legacy chunk_start_idx differs from chunk_start_idx_tensor"
    assert _pcc(legacy, inp.reference(qh)) >= PCC_VS_TORCH


def test_sdpa_chunked_ksplit_cap(device):
    """k_splits above 8 is capped at 8."""
    inp = _Resume(device, 1, 16, 2, 64, 128, 8192, True, seed=5)
    _, qt = inp.q()
    s8 = ttnn.to_torch(inp.run(qt, 8, 128, 512)).float()
    s16 = ttnn.to_torch(inp.run(qt, 16, 128, 512)).float()
    assert torch.equal(s8, s16), "k_splits=16 differs from k_splits=8"


@pytest.mark.parametrize("fallback", ["fp32_dest", "sliding_window"])
def test_sdpa_chunked_ksplit_fallback(device, fallback):
    """Calls the split does not cover keep the unsplit program: k_splits = 4 gives k_splits = 1's bits."""
    inp = _Resume(device, 1, 16, 2, 64, 256, 8192, True, seed=9)
    qh, qt = inp.q()
    qc, kc = _chunks(256, 64)
    kw = dict(fp32_dest=True) if fallback == "fp32_dest" else dict(sliding_window=128)
    s4 = ttnn.to_torch(inp.run(qt, 4, qc, kc, **kw)).float()
    s1 = ttnn.to_torch(inp.run(qt, 1, qc, kc, **kw)).float()
    assert torch.equal(s4, s1), f"{fallback}: k_splits=4 differs from k_splits=1"


@pytest.mark.parametrize("k_splits", [2, 4])
def test_sdpa_chunked_ksplit_odd_q_tiles(device, k_splits):
    """A Q chunk of three tiles (q_chunk_size 96) cannot be merged in two-row groups: the split falls back to the
    unsplit program (k_splits = 1's bits) instead of failing to compile."""
    inp = _Resume(device, 1, 16, 2, 64, 192, 6144, True, seed=13)
    qh, qt = inp.q()
    s = ttnn.to_torch(inp.run(qt, k_splits, 96, 512)).float()
    s1 = ttnn.to_torch(inp.run(qt, 1, 96, 512)).float()
    assert torch.equal(s, s1), f"q_chunk_size 96: k_splits={k_splits} differs from k_splits=1"
    assert _pcc(s, inp.reference(qh)) >= PCC_VS_TORCH
