"""Decode build at a max context, in the server's order (NemoGenerator, allocate_caches, prepare_traces: every
bucket's programs built, L1-contract checked, enqueued once with all rows inactive, traces captured), then one traced
step. Reproduces the served 1M-context static-CB clash (smoke_sampling2: fused MQA decode CBs on 0-0..8-0 end at
1431424, bucket-1 residents at 1222400); DecodeStep._check_l1 now reports every program's static CB end at build.
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.decode_build_ctx B MAX_SEQ_LEN"""
import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    L = int(sys.argv[2]) if len(sys.argv) > 2 else 1048576
    mesh = open_mesh()
    try:
        with heartbeat("decode_build_ctx"):
            t = time.perf_counter()
            g = NemoGenerator(mesh, max_batch=B, max_seq_len=L)
            g.allocate_caches(64)
            print(f"RES B={B} max_seq_len {L} buckets {g.buckets}", flush=True)
            g.prepare_traces()
            for b, st in g.steps.items():
                print(f"RES bucket {b}: decode MQA {st.mqa_choice}; residents {st.l1_reserved / 1024:.1f} KB",
                      flush=True)
            g.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)
            pos = torch.full((B,), -1, dtype=torch.int32)
            pos[0] = 5
            g.refresh_inputs(torch.zeros(B, dtype=torch.int32), pos, torch.zeros(B, 1, dtype=torch.int32))
            g.decode(sample=True)
            ttnn.synchronize_device(mesh)
            print(f"RES build + traced step PASS ({time.perf_counter() - t:.0f} s)", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
