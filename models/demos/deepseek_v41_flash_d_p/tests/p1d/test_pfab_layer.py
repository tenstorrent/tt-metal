# pfab (G1-P / G2): ONE layer of P's prefill model (deepseek_v41_flash_d_p TtDS41Model, P's default settings, real
# checkpoint weights) on a chosen mesh shape and fabric. One 5120-token chunk from position 0; the layer's output
# streams to the host (saved for the cross-shape PCC), warm wall time of the layer. Env:
#   PFAB_MESH "8x4" | "4x8";  PFAB_FAB "torus_xy" | "1d" | "2d";  PFAB_LAYERS "0" (ascending, sources included)
#   PFAB_CHUNK 5120;  PFAB_MODE "mock" | "device";  PFAB_OUT <dir> (the streams .pt)
import os
import time

import pytest
import torch
from loguru import logger

import ttnn

R, C = (int(v) for v in os.environ.get("PFAB_MESH", "8x4").split("x"))
FAB = os.environ.get("PFAB_FAB", "torus_xy")
LAYERS = [int(v) for v in os.environ.get("PFAB_LAYERS", "0").split(",")]
CHUNK = int(os.environ.get("PFAB_CHUNK", "5120"))
MODE = os.environ.get("PFAB_MODE", "mock")
OUT = os.environ.get("PFAB_OUT", "/tmp")
ID = f"L{'-'.join(map(str, LAYERS))}-{R}x{C}-{FAB}-{CHUNK}-{MODE}"


def _params():
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(spec()))
    p["fabric_config"] = {
        "torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "1d": ttnn.FabricConfig.FABRIC_1D,
        "2d": ttnn.FabricConfig.FABRIC_2D,
        "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING,
    }[FAB]
    return p


def _wrap_sync(mesh):
    """PFAB_SYNC_OPS=1 (hang localisation): every ttnn / ttnn.experimental / ttnn.bringup(.*) callable logs BEGIN, runs,
    synchronizes the mesh and logs END (flushed), so the last BEGIN without END names the op that hangs."""
    import inspect
    import types

    log = open(os.path.join(OUT, f"pfab_syncops_{ID}.log"), "w", buffering=1)
    skip = {"synchronize_device", "deallocate", "get_fabric_config", "from_torch", "to_torch", "Shape", "MeshShape"}
    sync = ttnn.synchronize_device
    depth = [0]

    def wrap(name, f):
        def g(*a, **k):
            if depth[0]:
                return f(*a, **k)
            depth[0] += 1
            try:
                log.write(f"BEGIN {name}\n")
                r = f(*a, **k)
                sync(mesh)
                log.write(f"END {name}\n")
                return r
            finally:
                depth[0] -= 1

        return g

    def walk(mod, prefix, level):
        for n in dir(mod):
            if n.startswith("_") or n in skip:
                continue
            try:
                v = getattr(mod, n)
            except Exception:
                continue
            if inspect.isclass(v):
                continue
            if isinstance(v, types.ModuleType) or type(v).__name__ == "module":
                if level < 2 and getattr(v, "__name__", "").startswith("ttnn"):
                    walk(v, f"{prefix}.{n}", level + 1)
                continue
            if callable(v):
                try:
                    setattr(mod, n, wrap(f"{prefix}.{n}", v))
                except Exception:
                    pass

    walk(ttnn.experimental, "ttnn.experimental", 1)
    walk(ttnn.bringup, "ttnn.bringup", 0)
    for n in dir(ttnn):
        v = getattr(ttnn, n, None)
        if n.startswith("_") or n in skip or inspect.isclass(v) or isinstance(v, types.ModuleType):
            continue
        if callable(v):
            try:
                setattr(ttnn, n, wrap(f"ttnn.{n}", v))
            except Exception:
                pass
    logger.info("PFAB_SYNC_OPS: ttnn callables wrapped (log in PFAB_OUT)")


def _fabric_route_patch(mesh):
    """PFAB_FABRIC_ROUTE=1 (the 4x8 fix candidate): combine_rf.sparse_combine_l1.route returns its Y-first hops, or the
    X-first ones when the fabric's own first hop (ttnn.get_eth_forwarding_direction) leaves toward the X-first route's
    first peer - so a multi-hop unicast is injected on the port the fabric routes it through (a 4x8 mesh view is the
    8x4 system mesh transposed: the fabric's Y-first is the view's X-first)."""
    import ttnn.bringup.combine_rf.sparse_combine_l1 as L1

    orig = L1.route
    R, C = tuple(mesh.shape)
    node = lambda ch: mesh.get_fabric_node_id(ttnn.MeshCoordinate(*ch))  # noqa: E731

    def peer(ch, d):
        r, c = ch
        if d[0] == "X":
            return (r, (c + (1 if d[1] == "+" else -1)) % C)
        return ((r + (1 if d[1] == "+" else -1)) % R, c)

    def xfirst(src, home, wrap_x, wrap_y):
        hops, (r, c) = [], src

        def step(n, a, b, wrap):
            if wrap:
                f = (b - a) % n
                plus = f * 2 <= n
                return (1 if plus else -1), (f if plus else n - f)
            return (1 if b > a else -1), abs(b - a)

        s, k = step(C, c, home[1], wrap_x)
        for _ in range(k):
            hops.append(((r, c), "X+" if s > 0 else "X-"))
            c = (c + s) % C
        s, k = step(R, r, home[0], wrap_y)
        for _ in range(k):
            hops.append(((r, c), "Y+" if s > 0 else "Y-"))
            r = (r + s) % R
        return hops

    def route(src, home, R_, C_, wrap_x, wrap_y, link, ytie=False):
        h = orig(src, home, R_, C_, wrap_x, wrap_y, link, ytie)
        if len(h) < 2 or (R_, C_) != (R, C):
            return h
        want = ttnn.get_eth_forwarding_direction(mesh, node(src), node(home))
        if ttnn.get_eth_forwarding_direction(mesh, node(src), node(peer(src, h[0][1]))) == want:
            return h
        hx = xfirst(src, home, wrap_x, wrap_y)
        if ttnn.get_eth_forwarding_direction(mesh, node(src), node(peer(src, hx[0][1]))) == want:
            logger.info(f"PFAB_FABRIC_ROUTE {src}->{home}: Y-first {h[0][1]} -> X-first {hx[0][1]} (the fabric's)")
            return hx
        raise AssertionError(f"PFAB_FABRIC_ROUTE {src}->{home}: no first hop matches the fabric's ({want})")

    L1.route = route
    logger.info("PFAB_FABRIC_ROUTE: combine_rf route() follows the fabric's first hop")


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R, C), _params(), id=ID)], indirect=["mesh_device", "device_params"]
)
@pytest.mark.timeout(7200)
def test_pfab_layer(mesh_device, device_params):
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.common.bringup.testing.positions import _free
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import model_path

    logger.info(f"PFAB {ID}: mesh {tuple(mesh_device.shape)} fabric {ttnn.get_fabric_config()} params {device_params}")
    if os.environ.get("PFAB_FABRIC_ROUTE") == "1":
        _fabric_route_patch(mesh_device)
    t0 = time.time()
    model = TtDS41Model(mesh_device, model_path(), LAYERS, max_seq=CHUNK, chunk=CHUNK)
    logger.info(f"PFAB {ID}: model loaded in {time.time() - t0:.1f} s (sp {model.sp} tp {model.tp})")
    g = torch.Generator().manual_seed(1234)
    tokens = torch.randint(100, 120000, (CHUNK,), generator=g, dtype=torch.int64)

    save_each = [os.environ.get("PFAB_SAVE_EACH") == "1"]  # (first chunk only: each layer's output streams to PFAB_OUT)

    def one(state, timed=False):
        begin_chunk(model, tokens, 0)
        h = model.embed(tokens)
        t = time.perf_counter()
        for i in LAYERS:
            h2 = model.layer(i, h, 0, state)
            model.free(h)
            h = h2
            if save_each[0]:
                torch.save(model.to_host(h).detach().cpu().to(torch.bfloat16), os.path.join(OUT, f"each_{ID}_L{i}.pt"))
        save_each[0] = False
        model.sync()
        dt = (time.perf_counter() - t) * 1e3
        return h, dt

    state = model.new_state(CHUNK)
    if os.environ.get("PFAB_SYNC_OPS") == "1":
        _wrap_sync(mesh_device)
    try:
        h, dt0 = one(state)
        logger.info(f"PFAB {ID}: first chunk (compile) layers {dt0:.1f} ms")
        if MODE == "mock":
            logger.info(f"PFAB_RESULT {ID}: BUILD_OK (mock: every program of the layer built + enqueued, no execution)")
            model.free(h)
            return
        out = model.to_host(h).detach().float().cpu().clone()
        model.free(h)
        walls = []
        for _ in range(6):
            _free(state)
            state = model.new_state(CHUNK)
            h, dt = one(state)
            o2 = model.to_host(h).detach().float().cpu()
            model.free(h)
            walls.append(dt)
        same = bool(torch.equal(o2, out))
        os.makedirs(OUT, exist_ok=True)
        torch.save(out, os.path.join(OUT, f"pfab_{ID}.pt"))
        w = sorted(walls[1:])
        logger.info(
            f"PFAB_RESULT {ID}: out {tuple(out.shape)} finite {bool(torch.isfinite(out).all())} "
            f"rerun_bit_identical {same} | layer wall (eager, host-synced) med {w[len(w) // 2]:.2f} ms "
            f"min {w[0]:.2f} ms over {len(w)}"
        )
    finally:
        _free(state)
