"""L1_SMALL budget of the served model (rc_served4 died when the 24576 B per bank ran out): every cached CCL program
holds its global semaphores there for the process lifetime, plus the explicit create_global_semaphore of the decode
build. Builds the generator as served (B 16, 1M context, the served KV pool), then reads L1_SMALL per bank after each
phase: build, caches, decode traces, the served prefill warm-up (every T bucket, continuations, batched specs, MQA p0
shapes to 64K), then the MQA key buckets past 64K (warm_p0_shapes on 32-row chunks to 1M: the shapes long agentic
prefixes reach), then a repeat of the T-bucket sweep at other starts (cached: + 0 expected). During the eager phases a
post-op hook (slow runtime mode) attributes every L1_SMALL increase to the op and input shape that caused it, so the
families are listed with their bytes.
FAIL if the total after everything exceeds 16 KB per bank (2/3 of the region) or the final repeat sweep grows it.
L1S_ATTRIB=0: no attribution (fast runtime mode; the slow-mode hook made the warm-up 20 min instead of ~1).
Run (snapjob, lane all): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.l1s_bound
"""
import os
import sys
from collections import defaultdict

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, heartbeat, open_mesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.generator import NemoGenerator

LIMIT = 16384


def l1s(mesh):
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
    return int(v.total_bytes_allocated_per_bank), int(v.largest_contiguous_bytes_free_per_bank)


class Attrib:
    """Post-op hook: L1_SMALL growth per (op, first input shape / dtype)."""

    def __init__(self, mesh):
        self.mesh, self.last, self.fam = mesh, l1s(mesh)[0], defaultdict(lambda: [0, 0])

    def hook(self, operation, args, kwargs, output):
        a = l1s(self.mesh)[0]
        if a != self.last:
            t = next((x for x in args if isinstance(x, ttnn.Tensor)), None)
            key = (getattr(operation, "python_fully_qualified_name", str(operation)),
                   tuple(t.shape) if t is not None else None, str(t.dtype) if t is not None else None)
            self.fam[key][0] += a - self.last
            self.fam[key][1] += 1
            self.last = a

    def __enter__(self):
        if os.environ.get("L1S_ATTRIB", "1") == "0":  # no per-op attribution: fast runtime mode (20 -> ~1 min warm-up)
            self._cm = None
            return self
        self.last = l1s(self.mesh)[0]
        self._fast = ttnn.CONFIG.enable_fast_runtime_mode
        ttnn.CONFIG.enable_fast_runtime_mode = False
        self._cm = ttnn.register_post_operation_hook(self.hook)
        self._cm.__enter__()
        return self

    def __exit__(self, *exc):
        if self._cm is None:
            return False
        self._cm.__exit__(*exc)
        ttnn.CONFIG.enable_fast_runtime_mode = self._fast
        return False


def main():
    mesh = open_mesh()
    fails = []
    phases = []

    def mark(label):
        a, lg = l1s(mesh)
        d = a - (phases[-1][1] if phases else 0)
        phases.append((label, a))
        print(f"PHASE {label}: L1_SMALL {a} B per bank (+{d}), largest free {lg}", flush=True)

    try:
        with heartbeat("l1s_bound"):
            mark("open")
            g = NemoGenerator(mesh, max_batch=16, max_seq_len=1 << 20)
            mark("generator build (weights, sampler, CCL handles)")
            nblocks = int(os.environ.get("L1S_KV_BLOCKS", "8208"))
            g.allocate_caches(nblocks)
            mark(f"allocate_caches({nblocks}) (decode build)")
            g.prepare_traces()
            mark("prepare_traces (every decode bucket)")
            att = Attrib(mesh)
            with att:
                g.warm_prefill(8192, nblocks)
            mark("served prefill warm-up (T buckets, continuations, batched, MQA p0 to 64K)")
            from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.prefill import warm_p0_shapes

            i = next(i for i, b in enumerate(g.model.blocks) if b.mixer == "mqa")
            with att:
                warm_p0_shapes(g.model.mixer_w[i], mesh, [32], 1 << 20, log=None)
            mark("MQA key buckets to 1M (32-row chunks)")
            before = phases[-1][1]
            with att:
                bs = g.block_size
                for b in (32, 512, 2048, 8192):
                    for st in (3 * bs, 7 * bs):
                        ids = torch.full((st + b,), 1000, dtype=torch.int64)
                        pt = torch.arange(0, (st + b + bs - 1) // bs, dtype=torch.int32)
                        g.model.prefill_row(ids, st, g.model.dummy_slot, pt, want_hidden=False)
                ttnn.synchronize_device(mesh)
            mark("repeat sweep (T buckets at other starts)")
            if phases[-1][1] != before:
                fails.append(f"repeat sweep grew L1_SMALL by {phases[-1][1] - before} B per bank")
        fam = sorted(att.fam.items(), key=lambda kv: -kv[1][0])
        print(f"FAMILIES (eager phases, {len(fam)} keys, {sum(v[0] for _, v in fam)} B per bank):", flush=True)
        by_op = defaultdict(lambda: [0, 0])
        for (op, shp, dt), (b, n) in fam:
            print(f"  {b:6d} B  x{n:3d}  {op} {shp} {dt}", flush=True)
            by_op[op][0] += b
            by_op[op][1] += 1
        for op, (b, n) in sorted(by_op.items(), key=lambda kv: -kv[1][0]):
            print(f"OP {op}: {b} B per bank over {n} shapes", flush=True)
        total = phases[-1][1]
        print(f"RES total {total} B per bank of 24576 (limit {LIMIT}); phases {phases}", flush=True)
        if total > LIMIT:
            fails.append(f"total {total} > {LIMIT}")
    finally:
        close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
