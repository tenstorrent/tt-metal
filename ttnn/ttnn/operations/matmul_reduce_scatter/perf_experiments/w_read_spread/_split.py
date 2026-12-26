"""w_read_spread host shim: kernels_split + WS readers per column. install(pd, ws, kb_max)."""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
_SEMS = {}


def install(pd, ws, kb_max=None):
    import ttnn

    pd.KERNEL_DIR = HERE / "kernels_split"
    if kb_max is not None:
        pd.KB_MAX = kb_max
    orig_cmpd = pd.create_mesh_program_descriptor
    orig_def = pd._defines
    state = {}

    def defines():
        return orig_def() + state.get("defs", [])

    def cmpd(mesh, a, w, out, plan, **kw):
        key = id(mesh)
        if key not in _SEMS:
            grid = mesh.compute_with_storage_grid_size()
            rect = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
            _SEMS[key] = (mesh, ttnn.create_global_semaphore(mesh, rect, 0))
        sem = _SEMS[key][1]
        vx = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x for x in range(plan.gx)]
        vy = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y for y in range(plan.gy)]
        state["defs"] = [
            ("MRS_WS", str(ws)),
            ("MRS_WSEM", str(int(ttnn.get_global_semaphore_address(sem)))),
            ("MRS_VX", ",".join(map(str, vx))),
            ("MRS_VY", ",".join(map(str, vy))),
        ]
        print(
            f"[w_read_spread] WS={ws} KB_MAX={pd.KB_MAX} kb={plan.kb} nkb={plan.nkb} gx={plan.gx} gy={plan.gy}",
            flush=True,
        )
        return orig_cmpd(mesh, a, w, out, plan, **kw)

    pd._defines = defines
    pd.create_mesh_program_descriptor = cmpd
