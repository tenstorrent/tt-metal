# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Time the pinned CPU sampler on BF16-cast fp32 reference rows."""

import os
import statistics
import sys
from time import perf_counter_ns

if __name__ == "__main__":
    sys.modules["ttnn"] = None
    sys.modules["tt_metal"] = None
    os.environ.update(VLLM_PLUGINS="", OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
    import torch
    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    torch.set_num_threads(4)
    torch.manual_seed(803)
    vllm.platforms.current_platform = CpuPlatform()
    from vllm_tt_plugin.host_sampler import TTTopKTopPSampler

    sampler = TTTopKTopPSampler()
    data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
    logits = data["logits"].bfloat16().float()
    for batch in (1, 5):
        p = torch.full((batch,), 0.95)
        for name, fn in (
            ("sort", lambda x: x.sort()),
            ("greedy", lambda x: x.argmax(-1)),
            ("p=.95", lambda x: sampler.forward_native(x, {}, None, p)),
            ("softmax", lambda x: x.softmax(dim=-1)),
        ):
            samples = []
            for i in range(70):
                row = logits[i : i + batch].clone()
                start = perf_counter_ns()
                fn(row)
                samples.append((perf_counter_ns() - start) * 1e-6)
            print(
                f"B{batch} {name} milliseconds median={statistics.median(samples[10:]):.5f} mean={statistics.mean(samples[10:]):.5f}",
                flush=True,
            )
