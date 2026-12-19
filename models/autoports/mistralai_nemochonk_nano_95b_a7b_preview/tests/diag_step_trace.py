"""Diag: does any decode program write into the StepTrace tensor outside its own slot (stray L1 writes)?

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.diag_step_trace [B] [steps]
Wraps test_decode_step (same args / env; NEMO_STEP_TRACE=1 forced). At the 2nd DecodeStep call (the first one after
the build): zero-fills the shared trace tensor, runs the step's programs one at a time and after each reads the
whole tensor on every chip. A word that changed outside the program's own slot, or inside its slot on a core the
program has no kernel on, is a stray write: printed per (program, chip, core) with the word range and values. The
tensor stays zero-filled for the rest of the test, so its timeline shows marks without stale L1 contents.
"""
import os
import sys

os.environ["NEMO_STEP_TRACE"] = "1"

import torch  # noqa: E402

import ttnn  # noqa: E402

from ..tt import decode as DEC  # noqa: E402
from ..tt.fused.kernels_layout import TRACE_WORDS_PER_CORE  # noqa: E402
from . import test_decode_step as T  # noqa: E402

W = TRACE_WORDS_PER_CORE


def _read(st):
    return [ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF for t in ttnn.get_device_tensors(st.tensor)]


def _zero(st, mesh):
    z = torch.zeros(len(st.cores), st.nprog * W, dtype=torch.int32)
    h = ttnn.from_torch(z, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    ttnn.copy_host_to_device_tensor(h, st.tensor)


_orig = DEC.DecodeStep.__call__
_calls = [0]


def _diag(self):
    st, mesh = self.step_trace, self.mesh
    ttnn.synchronize_device(mesh)
    print(f"RES diag trace tensor at {st.tensor.buffer_address()} ({st.nprog} slots x {W * 4} B per core, "
          f"{len(st.cores)} cores)", flush=True)
    _zero(st, mesh)
    ttnn.synchronize_device(mesh)
    prev = _read(st)
    print(f"RES diag zero-fill: nonzero words after the fill {sum(int((p != 0).sum()) for p in prev)}", flush=True)
    assert len(self.steps) == len(self._traced), (len(self.steps), len(self._traced))
    cores = [(c.x, c.y) for c in st.cores]
    nstray, lines = 0, 0
    for i, (f, fp) in enumerate(zip(self.steps, self._traced)):
        f()
        ttnn.synchronize_device(mesh)
        cur = _read(st)
        own = {(c.x, c.y) for r in fp.roles for c in r.cores}
        n_own = 0
        for ci, (a, b) in enumerate(zip(prev, cur)):
            ch = (a != b).nonzero().tolist()
            per = {}
            for k, w in ch:
                if w // W == i and cores[k] in own:
                    n_own += 1
                    continue
                per.setdefault(k, []).append(w)
            for k, ws in per.items():
                nstray += len(ws)
                if lines < 80:
                    lines += 1
                    slots = sorted({w // W for w in ws})
                    roles = [r.name for r in fp.roles if any((c.x, c.y) == cores[k] for c in r.cores)]
                    vals = " ".join(f"{int(b[k, w]):08x}" for w in ws[:6])
                    print(f"RES diag STRAY prog {i} {fp.name} chip {ci} core {cores[k]} (roles here: {roles or '-'}): "
                          f"{len(ws)} words, slots {slots[:8]}{'...' if len(slots) > 8 else ''}, word {min(ws)}..{max(ws)}"
                          f" (addr {st.tensor.buffer_address() + 4 * min(ws)}..{st.tensor.buffer_address() + 4 * max(ws) + 3}),"
                          f" values {vals}", flush=True)
        print(f"RES diag prog {i} {fp.name}: own-slot words written {n_own}", flush=True)
        prev = cur
    print(f"RES diag stray words total {nstray} -> {'PASS' if nstray == 0 else 'FAIL'}", flush=True)


def _call(self, tok, pos, pt, logits):
    _calls[0] += 1
    if _calls[0] != 2 or self.step_trace is None:
        return _orig(self, tok, pos, pt, logits)
    _diag(self)
    return logits


DEC.DecodeStep.__call__ = _call

if __name__ == "__main__":
    sys.exit(T.main())
