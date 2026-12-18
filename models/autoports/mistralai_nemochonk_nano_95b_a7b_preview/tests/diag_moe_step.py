"""Decode step with NEMO_STEP_TRACE=1 plus a dump of every program's per-core Tracer marks and role -> cores map
(MoE FFN critical-path analysis). Usage: NEMO_STEP_TRACE=1 python -m ...tests.diag_moe_step B K OUT.pt"""
import os
import sys

import torch

os.environ.setdefault("NEMO_STEP_TRACE", "1")
from ..tt import decode as D  # noqa: E402
from . import test_decode_step as T  # noqa: E402

OUT = sys.argv.pop(3) if len(sys.argv) > 3 else "/tmp/moe_step_marks.pt"
_orig = D.DecodeStep.timeline


def timeline(self, chip=0):
    dump = []
    for fp in self._traced:
        roles = {r.name: [(c.x, c.y) for c in r.cores] for r in getattr(fp, "roles", [])}
        tr = fp.read_trace()
        dump.append(dict(name=fp.name, roles=roles, trace={k: tr[k] for k in tr}))
    torch.save(dump, OUT)
    print(f"RES dumped marks of {len(dump)} programs to {OUT}", flush=True)
    return _orig(self, chip)


D.DecodeStep.timeline = timeline
if __name__ == "__main__":
    T.main()
