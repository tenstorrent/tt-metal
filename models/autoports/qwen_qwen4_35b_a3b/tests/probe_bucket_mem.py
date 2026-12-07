# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Host RAM per decode-bucket stack (served max 32 + buckets was OOM-killed: ~14 GB RSS per stack). Builds a generator
with QWEN4_DECODE_BUCKETS, prints RSS after each part and the largest host objects still alive (torch tensors, numpy
arrays, ttnn host tensors) with their referrer types.
Run: QWEN4_DECODE_BUCKETS=1,2 tools/devjob.sh bk_mem 1200 python -m models.autoports.qwen_qwen4_35b_a3b.tests.probe_bucket_mem
"""
import argparse
import collections
import gc

import numpy as np
import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import specs
from models.autoports.qwen_qwen4_35b_a3b.tt import generator as G
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def rss_gb():
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS"):
                return int(ln.split()[1]) / 1e6
    return -1.0


def big_objects(top=25):
    gc.collect()
    rows = []
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.Tensor) and not o.is_meta:
                n = o.untyped_storage().nbytes()
                if n >= 16 << 20:
                    rows.append((n, "torch", tuple(o.shape), str(o.dtype), o))
            elif isinstance(o, np.ndarray) and o.nbytes >= 16 << 20:
                rows.append((o.nbytes, "numpy", o.shape, str(o.dtype), o))
        except Exception:  # noqa: BLE001
            pass
    tot = collections.Counter()
    for n, kind, shp, dt, _ in rows:
        tot[(kind, shp, dt)] += n
    print(f"[bk_mem] big host arrays: {len(rows)}, {sum(r[0] for r in rows) / 1e9:.2f} GB")
    for (kind, shp, dt), n in tot.most_common(top):
        print(f"[bk_mem]   {n / 1e9:7.2f} GB {kind} {shp} {dt}")
    seen = 0
    for n, kind, shp, dt, o in sorted(rows, key=lambda r: -r[0])[:6]:
        refs = [
            type(r).__name__ + (f":{list(r.keys())[:6]}" if isinstance(r, dict) else "")
            for r in gc.get_referrers(o)
            if r is not rows and not isinstance(r, (list, tuple)) or isinstance(r, (list, tuple)) and len(r) < 50
        ]
        print(f"[bk_mem]   {n / 1e6:.0f} MB {kind} {shp}: referrers {refs[:5]}")
        seen += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=8)
    a = ap.parse_args()
    print(f"[bk_mem] start rss {rss_gb():.1f} GB")
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=a.B, max_seq_len=8192)
        print(f"[bk_mem] constructed rss {rss_gb():.1f} GB")
        orig = gen._build_buckets

        def wrapped(dl):
            print(f"[bk_mem] top stack built rss {rss_gb():.1f} GB")
            big_objects()
            from models.autoports.qwen_qwen4_35b_a3b.tt import decode as D

            old_init = D.DecodeStack.__init__

            def init(self, *args, **kw):
                old_init(self, *args, **kw)
                print(f"[bk_mem] stack B={self.B} built rss {rss_gb():.1f} GB")

            D.DecodeStack.__init__ = init
            try:
                return orig(dl)
            finally:
                D.DecodeStack.__init__ = old_init

        gen._build_buckets = wrapped
        gen.allocate(specs(64), lambda e: isinstance(e[0][0], (tuple, list)))
        print(f"[bk_mem] allocated rss {rss_gb():.1f} GB; buckets {gen.buckets}")
        big_objects()
    finally:
        close_mesh(mesh)
    print(f"[bk_mem] done; generator module {G.__name__}")


if __name__ == "__main__":
    main()
