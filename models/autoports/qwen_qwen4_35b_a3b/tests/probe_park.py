# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""park_l1 / restore_l1 of one decode stack right after allocate (no bucket builds in between), with and without
keep_shared and the arena in the park: which one breaks the B >= 16 restore (buckets at max 16 / 32).
Run: tools/devjob.sh bk_park 1200 python -m models.autoports.qwen_qwen4_35b_a3b.tests.probe_park --B 16"""
import argparse

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import specs
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=16)
    a = ap.parse_args()
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=a.B, max_seq_len=8192)
        gen.allocate(specs(64), lambda e: isinstance(e[0][0], (tuple, list)))
        ds = gen.ds
        for mode in ("plain", "keep_shared"):
            ds.keep_shared = mode == "keep_shared"
            n = len(ds.l1_tensors())
            try:
                ds.park_l1()
                ds.restore_l1()
                print(f"[bk_park] B={a.B} {mode}: park + restore OK ({n} tensors)", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"[bk_park] B={a.B} {mode}: FAIL {ex}", flush=True)
                break
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
