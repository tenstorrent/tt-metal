# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned host sampler and input gather after a worker thread change."""

import os
import statistics
import sys
import time
from types import SimpleNamespace

if __name__ == "__main__":
    sys.modules["ttnn"] = None
    sys.modules["tt_metal"] = None
    os.environ.update(VLLM_PLUGINS="", OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
    import numpy as np
    import torch
    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    vllm.platforms.current_platform = CpuPlatform()
    from vllm_tt_plugin.host_sampler import TTTopKTopPSampler
    from vllm_tt_plugin.input_batch import InputBatch

    def sample(n, shards):
        sampler = TTTopKTopPSampler()
        torch.manual_seed(321)
        seeds = {i: torch.Generator().manual_seed(i + 50) for i in range(n)}
        raw = torch.cat([x[:n] for x in shards], dim=1).float().add_(8)
        results = [raw, raw.log_softmax(-1), raw.argmax(-1)]
        top_p = torch.full((n,), 0.95)
        for generators in (seeds, {}):
            for _ in range(2):
                ids, _ = sampler.forward_native(raw.clone(), generators, None, top_p)
                results.append(ids)
        results.extend(g.get_state() for g in seeds.values())
        results.append(torch.get_rng_state())
        if sampler._sampling_pool is not None:
            sampler._sampling_pool.shutdown()
        return results

    def set_threads(n):
        state = torch.get_rng_state()
        torch.set_num_threads(n)
        assert torch.equal(state, torch.get_rng_state())
        assert torch.get_num_threads() == n

    def score_checks():
        x = torch.randn(4, 8, 32768, generator=torch.Generator().manual_seed(71)).bfloat16()
        for n in (1, 8):
            set_threads(4)
            control = sample(n, x)
            set_threads(1)
            trial = sample(n, x)
            assert all(torch.equal(a, b) for a, b in zip(control, trial, strict=True))
            print(f"B{n} identical host logits, logprobs, greedy, seeded and unseeded draws, and RNG states")

    def block_checks():
        pages = torch.arange(16 * 8192, dtype=torch.int32).reshape(16, 8192).remainder_(8224)
        used = np.arange(16) + 1
        entry = SimpleNamespace(get_cpu_tensor=lambda: pages, num_blocks_per_row=used)
        batch = SimpleNamespace(block_table=SimpleNamespace(block_tables=[entry]))
        for n in (1, 8, 16):
            rows = list(range(n))
            ref = pages[:n].numpy().copy()
            ref[np.arange(8192) >= used[:n, None]] = 0
            for threads in (4, 1, 1, 4):
                set_threads(threads)
                samples = []
                for i in range(10):
                    time.sleep(0.005 if n == 1 else 0.015)
                    start = time.perf_counter_ns()
                    (result,) = InputBatch.block_tables_for_rows(batch, rows, 8192)
                    elapsed = time.perf_counter_ns() - start
                    assert np.array_equal(result.numpy(), ref)
                    if i > 1:
                        samples.append(elapsed / 1000)
                print(
                    f"B{n} threads={threads} us mean/median/max",
                    statistics.mean(samples),
                    statistics.median(samples),
                    max(samples),
                )

    score_checks()
    block_checks()
