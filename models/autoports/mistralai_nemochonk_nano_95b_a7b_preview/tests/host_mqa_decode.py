"""Host-only construction check of the MQA decode program (no device, no real ttnn: a stand-in module).

Builds MQADecode and its descriptor for the shapes the tests and the fused block use, under every NEMO_MQA_EXP
combination given, and checks what construction checks (CB ids, semaphore ids, role overlap, runtime-arg ints) plus
the per-core CB bytes against the L1 budget (static CBs must end below the 320 KB of decode residents). Run before
every commit of tt/mqa/decode.py or of the kernels' CB / semaphore use (doc/AGENT_RULES.md):

    python models/autoports/mistralai_nemochonk_nano_95b_a7b_preview/tests/host_mqa_decode.py [exp ...]

Exits 1 on any failure.
"""
from __future__ import annotations

import itertools
import os
import sys
import types


class _Any:
    """Absorbs any attribute / call (layouts, memory configs, mappers)."""

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return _Any()

    def __call__(self, *a, **k):
        return _Any()


class CoreCoord:
    def __init__(self, x, y):
        self.x, self.y = int(x), int(y)

    def __repr__(self):
        return f"({self.x},{self.y})"


class _Tensor:
    _next = itertools.count(0x100000, 0x10000)

    def __init__(self, shape=None, dtype=None):
        self.shape, self.dtype = shape, dtype
        self._a = next(_Tensor._next)

    def buffer_address(self):
        return self._a


class _Mesh:
    def __init__(self, nd):
        self.shape = (1, nd)

    def worker_core_from_logical_core(self, c):
        return CoreCoord(c.x + 1, c.y + 2)

    def compute_with_storage_grid_size(self):
        return CoreCoord(11, 10)

    def get_fabric_node_id(self, c):
        return c


def _fake_ttnn():
    m = types.ModuleType("ttnn")
    m.__file__ = "<host stand-in>"
    for n in ("bfloat16", "float32", "bfloat8_b", "bfloat4_b", "uint32", "int32", "uint16"):
        setattr(m, n, type(n, (), {"__repr__": lambda s, n=n: n})())
    m.CoreCoord = CoreCoord
    m.CoreRange = lambda a, b: (a, b)
    m.CoreRangeSet = lambda rs: list(rs)
    m.MeshCoordinate = lambda r, c: (r, c)
    m.MeshCoordinateRange = lambda a, b: (a, b)
    m.from_torch = lambda data, **k: _Tensor(tuple(data.shape), k.get("dtype"))
    m.allocate_tensor_on_device = lambda shape, dtype, *a, **k: _Tensor(shape, dtype)
    m.create_global_semaphore = lambda *a: object()
    _g = itertools.count(0x8000, 16)
    m.get_global_semaphore_address = lambda h: next(_g)
    m.setup_fabric_connection = lambda *a: [1, 2, 3, 4, 5, 6, 7, 8]
    m.get_eth_forwarding_direction = lambda *a: 0
    m.get_forwarding_link_indices = lambda *a: [0, 1]
    m.corerange_to_cores = lambda crs, *a: []

    class ProgramDescriptor:
        def __init__(self, kernels=(), semaphores=(), cbs=()):
            self.kernels, self.semaphores, self.cbs = list(kernels), list(semaphores), list(cbs)

    class KernelDescriptor:
        SourceType = types.SimpleNamespace(FILE_PATH=0)

        def __init__(self, **k):
            self.__dict__.update(k)

    m.ProgramDescriptor = ProgramDescriptor
    m.MeshProgramDescriptor = dict
    m.KernelDescriptor = KernelDescriptor
    ns = lambda **k: types.SimpleNamespace(**k)  # noqa: E731
    m.CBDescriptor = m.CBFormatDescriptor = m.ComputeConfigDescriptor = ns
    m.DataMovementConfigDescriptor = m.SemaphoreDescriptor = ns
    m.TileDescriptor = lambda *a: a
    m.NOC = ns(NOC_0=0, NOC_1=1)
    m.DataMovementProcessor = ns(RISCV_0=0, RISCV_1=1)
    m.MathFidelity = ns(LoFi=0, HiFi2=2, HiFi3=3, HiFi4=4)
    m.UnpackToDestMode = ns(Default=0, UnpackToDestFp32=1)
    m.__getattr__ = lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith("__") else _Any()
    tt = types.ModuleType("ttnn._ttnn")
    rep = types.ModuleType("ttnn._ttnn.reports")
    rep.get_device_info = lambda mesh: ns(address_at_first_l1_cb_buffer=CB_BASE)
    tt.reports = rep
    m._ttnn = tt
    sys.modules["ttnn"], sys.modules["ttnn._ttnn"], sys.modules["ttnn._ttnn.reports"] = m, tt, rep
    return m


WORKER_L1 = 1460288  # fused/mesh.py BH_DEFAULT_WORKER_L1 (bytes above the unreserved base, which is CB_BASE)
CB_BASE = 112576
TOP = CB_BASE + WORKER_L1  # L1 top
MAX_CB_END = TOP - 320 * 1024  # decode residents in the top 320 KB


def main():
    exps = sys.argv[1:] or ["", "nomask", "nor7even", "nostglocal", "ksplit", "spec", "outw", "fasth", "nolscale", "mask,ksplit,spec,outw,fasth"]
    import torch  # noqa: F401  (before the stand-in: torch's import walks sys.modules)

    _fake_ttnn()
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4))
    sys.path.insert(0, root)
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mqa_block as MB
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import decode as D

    ln = dict(c1=torch.zeros(512), c2=torch.zeros(512), kg=torch.ones(128), kb=torch.zeros(128))
    grid = CoreCoord(11, 10)
    rows = [(x, y) for y in MB.MQA_ROWS for x in range(grid.x)]
    # max_ctx: the served max-model-len (131072); 33000 for the b1 test shapes
    shapes = []  # (batch, nd, max_ctx, placement kwargs, land)
    for nd in (2, 4):
        for B, nc in ((1, 64), (1, 32), (1, 16), (1, 4), (2, 64), (4, 64), (8, 64), (16, 64)):
            shapes.append((B, nd, 33000, dict(ncores=nc), None))
        for B in (1, 2, 4, 8):
            shapes.append((B, nd, 33000, dict(rects=D.line_rects(B, rows, 32), ccl_core=rows[32]), None))
            shapes.append((B, nd, 131072, dict(rects=D.line_rects(B, rows, 32), ccl_core=rows[32]), "self"))
        # B = 16: the free-core placement (test_mqa_decode r_b16g2 rects: G = 2, CCL (5, 5))
        r16 = [[(6, 0, 7, 0)], [(8, 0, 9, 0)], [(0, 1, 1, 1)], [(2, 1, 3, 1)], [(4, 1, 5, 1)], [(0, 2, 1, 2)],
               [(2, 2, 3, 2)], [(4, 2, 5, 2)], [(6, 2, 7, 2)], [(8, 2, 9, 2)], [(4, 3, 5, 3)], [(6, 3, 7, 3)],
               [(8, 3, 9, 3)], [(4, 4, 5, 4)], [(6, 5, 7, 5)], [(8, 5, 9, 5)]]
        for land in (None, "self"):
            shapes.append((16, nd, 131072, dict(rects=r16, ccl_core=(5, 5)), land))
        # the served 1M max-model-len (kring: dm independent of max_ctx; without it B = 16 exceeds the budget)
        shapes.append((16, nd, 1048576, dict(rects=r16, ccl_core=(5, 5)), "self", "kring"))
        shapes.append((1, nd, 1048576, dict(rects=D.line_rects(1, rows, 32), ccl_core=rows[32]), "self", "kring"))
    meshes = {nd: _Mesh(nd) for nd in (2, 4)}  # alive for the run (fused.mesh caches lines by id(mesh))
    fails = 0
    for exp in exps:
        os.environ["NEMO_MQA_EXP"] = exp
        for B, nd, ctx, kw, land, *need in shapes:
            if need and need[0] not in exp.split(","):
                continue
            place = f"ncores={kw['ncores']}" if "ncores" in kw else "rects"
            tag = f"exp={exp or '-'} b{B} nd{nd} ctx={ctx} {place} {land or 'dram'}"
            try:
                cache = C.MQACache(kv=_Tensor(), idx=_Tensor(), block_size=32 * nd, num_blocks=64, nd=nd)
                dec = D.MQADecode(meshes[nd], cache, B, ctx, debug=True, land=land, ln=ln if land else None, **kw)
                dec.prog.descriptor()
                P = dec.prog
                per = {}
                for cb in P.cbs.values():
                    cs = cb.cores if not cb.landing else [c for r in P.roles for c in r.cores]
                    for c in cs:
                        per[(c.x, c.y)] = per.get((c.x, c.y), 0) + -(-cb.page * cb.pages // 64) * 64
                for _n, (core, nb) in P._local.items():  # one-core landings (stglocal: the CCL staging)
                    per[(core.x, core.y)] = per.get((core.x, core.y), 0) + nb
                end = CB_BASE + max(per.values())
                big = sorted(P.cbs.values(), key=lambda c: -c.page * c.pages)[:3]
                big = " ".join(f"{c.name}={c.page * c.pages // 1024}K" for c in big)
                ok = end <= MAX_CB_END
                print(f"{'ok  ' if ok else 'FAIL'} {tag}: G={dec.G} cbs={len(P.cbs)} "
                      f"max_cb_id={max(cb.id for cb in P.cbs.values())} sem_ids<={max(s for s, _, _ in P.sems.values())}"
                      f" CB {max(per.values()) / 1024:.0f} KB/core (group cores {max(v for k, v in per.items() if k != tuple(kw.get('ccl_core', (-1, -1)))) / 1024:.0f}), end {end / 1024:.0f} KB "
                      f"(limit {MAX_CB_END / 1024:.0f}; {big})", flush=True)
                fails += not ok
                dec.release = None
                D._SHARED.clear()
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                print(f"FAIL {tag}: {type(e).__name__}: {e}", flush=True)
                fails += 1
    print("HOSTCHECK", "PASS" if not fails else f"FAIL ({fails})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
