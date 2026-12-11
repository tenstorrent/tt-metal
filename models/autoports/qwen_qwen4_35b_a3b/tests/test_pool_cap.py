# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only check (ttnn import blocked: no device) of the adapter's KV pool sizing against the generator's QSA
batch-sum startup check: for every served shape the pool get_max_tokens_all_users returns, plus the blocks vLLM puts on
top of it (gen_core.vllm_extra_blocks, the 1c0ef11 plugin's _mamba_hybrid_num_blocks: the upper bound), must fit every
decode bucket stack's QSA capacity, with QWEN4_KV_POOL_TOKENS pinned too (CI 47874139911 / 47879390601: a pinned pool
skipped the cap; align-mode blocks were undercounted).

    python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_pool_cap      (or pytest)
"""

import os
import sys

sys.modules.setdefault("ttnn", None)  # no device: the adapter's ttnn import fails over to its host-only path


def _fits(GC, b, nc, tokens):
    """the generator's check (tt/generator.py: qsa_ctx_fits) with gen_core's copy of qsa_max_tile_rows"""
    return -(-tokens // GC.QSA_BLOCK_TOK) + b <= GC.qsa_max_tile_rows(b, nc)


def _cases():
    for seats in (8, 16):
        for max_len in (65536, 172032, 262144):
            for prefix in (True, False):
                for pin in (None, 589824, 655360):
                    yield seats, max_len, prefix, pin


def test_pool_cap():
    from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
    from models.autoports.qwen_qwen4_35b_a3b.tt import generator_vllm as GV

    # the CI failures' shapes: the cap equals the pools CI's workaround found by hand (tti 087e69c1)
    os.environ["QWEN4_DECODE_BUCKETS"], os.environ["QWEN4_BUCKET_AUTO_MAX"] = "auto", "16"
    os.environ["QMK_QSA_LONG_MAXB"] = "1"  # the release layout (B 2-7 on 23 QSA cores)
    assert GC.qsa_pool_cap(GC.decode_buckets(16), 16, 262144, True) == 505856
    assert GC.qsa_pool_cap(GC.decode_buckets(8), 8, 262144, True) == 563200
    os.environ.pop("QMK_QSA_LONG_MAXB")  # default 4: B 2 / 4 on 59 cores; the cap stays the release one by default
    assert GC.qsa_pool_cap(GC.decode_buckets(8), 8, 262144, True) == 563200
    os.environ["QWEN4_POOL_LONG_CORES"] = "1"  # opt-in: the cap follows the 59 cores (more than any DRAM pool)
    assert GC.qsa_pool_cap(GC.decode_buckets(16), 16, 262144, True) is None
    assert GC.qsa_pool_cap(GC.decode_buckets(8), 8, 524288, True) > 1_500_000  # B 4 on 59: 1.61M
    os.environ.pop("QWEN4_POOL_LONG_CORES")
    bad = []
    for seats, max_len, prefix, pin in _cases():
        if pin is None:
            os.environ.pop("QWEN4_KV_POOL_TOKENS", None)
        else:
            os.environ["QWEN4_KV_POOL_TOKENS"] = str(pin)
        GV._PREFIX_CACHING = prefix
        try:
            pool = GV.Qwen4TTForCausalLM.get_max_tokens_all_users(max_model_len=max_len, max_num_seqs=seats)
        except ValueError as e:  # pool < max_model_len: refused at sizing, never a NaN step
            print(f"seats {seats} len {max_len} prefix {prefix} pin {pin}: refused ({e})")
            continue
        nvb = pool // GC.VB + GC.vllm_extra_blocks(seats, prefix)
        for b in GC.decode_buckets(seats):
            lmb = int(
                os.environ.get("QMK_QSA_LONG_MAXB", "4")
            )  # B 2..lmb on 59 cores (qsa_cores_for), other B 2-7 on 23
            nc = (max(b, 23) if b > lmb else 59) if 2 <= b <= 7 else 64
            if not _fits(GC, b, nc, min(nvb * GC.VB, b * max_len)):
                bad.append((seats, max_len, prefix, pin, pool, b))
        print(f"seats {seats} len {max_len} prefix {prefix} pin {pin}: pool {pool} ({nvb} blocks with vLLM's)")
    os.environ.pop("QWEN4_KV_POOL_TOKENS", None)
    assert not bad, f"pools past a bucket's QSA limit: {bad}"


if __name__ == "__main__":
    test_pool_cap()
    print("test_pool_cap PASS")
