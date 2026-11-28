# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Strata (나): where the batch engine's host memory goes after it is built (the served container sits at ~28 GB of
anonymous memory right after boot, 2026-11-28; the user's host budget is 64 GB in all). Builds AdaptiveEngine as
vllm_adaptive.allocate_kv_cache does (--max-pos, --blocks) and prints the process RSS before / after, the live CPU torch
tensors by size (gc), the RSS after gc + malloc_trim (memory freed but held by the allocator).
usage: python -m qwen36_resident.tests.host_rss [--max-pos 262216] [--blocks 40032] [--top 20]
"""
import argparse
import ctypes
import gc
import sys
from collections import defaultdict

import torch

import ttnn
from qwen36_resident import weights as Q
from qwen36_resident.tests.e0_bringup import close_mesh, open_mesh


def rss_gb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1e6
    return 0.0


def cpu_tensors(top):
    seen, by = set(), defaultdict(lambda: [0, 0])
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.Tensor) and o.device.type == "cpu":
                st = o.untyped_storage()
                key = st.data_ptr()
                if key in seen or st.nbytes() == 0:
                    continue
                seen.add(key)
                k = (tuple(o.shape), str(o.dtype))
                by[k][0] += st.nbytes()
                by[k][1] += 1
        except Exception:
            continue
    tot = sum(v[0] for v in by.values())
    rows = sorted(by.items(), key=lambda kv: -kv[1][0])[:top]
    return tot, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pos", type=int, default=262144 + 2 * 4 + 64)
    ap.add_argument("--blocks", type=int, default=40032)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    print(f"RSS at start {rss_gb():.2f} GB", flush=True)
    mesh = open_mesh()
    try:
        print(f"RSS after the mesh {rss_gb():.2f} GB", flush=True)
        from qwen36_resident.adaptive import AdaptiveEngine

        ck = Q.Checkpoint(Q.checkpoint_dir())
        eng = AdaptiveEngine(mesh, ck, a.max_pos, a.blocks)
        ttnn.synchronize_device(mesh)
        print(f"RSS after AdaptiveEngine {rss_gb():.2f} GB", flush=True)
        tot, rows = cpu_tensors(a.top)
        print(f"live CPU torch tensors: {tot / 1e9:.2f} GB", flush=True)
        for (shape, dt), (nb, n) in rows:
            print(f"  {nb / 1e9:7.3f} GB  {n:4d} x {dt} {shape}", flush=True)
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        print(f"RSS after gc + malloc_trim {rss_gb():.2f} GB", flush=True)
        del eng, ck
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        print(f"RSS after dropping the engine {rss_gb():.2f} GB", flush=True)
        print("host rss: done", flush=True)
    finally:
        close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
