# p1d_attn (2026-12-02): P's attention-side fabric sends on FABRIC_1D vs the torus, on P layers (TtDS41Model, real
# 1017 checkpoint, P defaults + DS41_DECODER_SKIP=decode). Based on relpf/pfab/tests/test_pfab_layer.py.
# The MoE is a STUB on both fabrics (P1D_MOE_STUB=1, default): build_moe_block_layer returns _StubMoE, y = 0.5 x in the
# block's output dtype, so torus and 1D compare like with like and nothing of the MoE block's 2D kernels is built.
# The stub keeps FFN_FEED in play (can_feed / feed_buffer as the real adapter): the mhc_post feed sends run, and the
# feed buffer is dumped and compared. Dumped per run (PFAB_OUT/p1d_<ID>.pt): the layer output, every window send's
# region + tail, every snapshot send's slab, every feed buffer.
# Env: PFAB_MESH "8x4" | "4x8"; PFAB_FAB "torus_xy" | "1d" | "1d_ring" | "2d"; PFAB_LAYERS "0"; PFAB_CHUNK 5120;
#   PFAB_MODE "mock" | "device"; PFAB_OUT <dir>; P1D_MOE_STUB 1 | 0; P1D_TIME 1: synced wall of each send call
#   (window, snapshot, history gather, feed's mhc_post) over the timed reps (separate from the layer walls).
import os
import time
from collections import defaultdict

import pytest
import torch
from loguru import logger

import ttnn

R, C = (int(v) for v in os.environ.get("PFAB_MESH", "8x4").split("x"))
FAB = os.environ.get("PFAB_FAB", "torus_xy")
LAYERS = [int(v) for v in os.environ.get("PFAB_LAYERS", "0").split(",")]
CHUNK = int(os.environ.get("PFAB_CHUNK", "5120"))
PREFIX = int(os.environ.get("P1D_PREFIX", "0"))  # (tokens before the measured chunk: run as earlier chunks first)
MODE = os.environ.get("PFAB_MODE", "mock")
OUT = os.environ.get("PFAB_OUT", "/tmp")
STUB = os.environ.get("P1D_MOE_STUB", "1") == "1"
TIME = os.environ.get("P1D_TIME", "0") == "1"
ID = f"L{'-'.join(map(str, LAYERS))}-{R}x{C}-{FAB}-{CHUNK}-{MODE}" + (f"-p{PREFIX}" if PREFIX else "") + os.environ.get("P1D_TAG", "")


def _params():
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(spec()))
    fc = ttnn.FabricConfig
    p["fabric_config"] = {
        "torus_xy": fc.FABRIC_2D_TORUS_XY,
        "1d": fc.FABRIC_1D,
        "1d_ring": getattr(fc, "FABRIC_1D_RING", None),
        "2d": fc.FABRIC_2D,
    }[FAB]
    return p


class _StubMoE:
    """P1D_MOE_STUB: the MoE layer's contract (x -> same rows, the block's output dtype) without the block."""

    feeds = []

    def __init__(self, mesh, ck, cfg, layer, chunk, cache_dir=None, own_rows=False):
        from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

        self.mesh, self.cfg, self.layer, self.chunk, self.own_rows = mesh, cfg, layer, chunk, own_rows
        self.fold = settings.get("GLUE_FOLD") == "on"
        self._feed = None

    def can_feed(self):
        return bool(self.own_rows)

    def feed_buffer(self):
        if self._feed is None:
            from models.demos.deepseek_v41_flash_d_p.tt import ccl

            shape = [1, 1, self.chunk // R, int(self.cfg.dim) // C]
            self._feed = ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            ccl.pin(self.mesh, self._feed)
        return self._feed

    def __call__(self, x, xq_ready=False, fed=False):
        if fed:
            # FFN_FEED: x is only the staging of the head's input (its shape stands for the rows; its own column block
            # is never written: undefined bytes [M .32 10:25Z]); the real block reads feed_buffer(). The stub's output
            # must not read x then: zeros (the feed buffer itself is dumped and compared)
            _StubMoE.feeds.append((self.layer, self._feed))
            y = ttnn.zeros_like(x, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            y = ttnn.multiply(x, 0.5, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if not self.fold:
            y32 = ttnn.typecast(y, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(y)
            y = y32
        return y


def _install_stub():
    import models.demos.deepseek_v41_flash_d_p.tt.moe_block_adapter as A

    A.build_moe_block_layer = lambda mesh, ck, cfg, layer, chunk, cache_dir=None, own_rows=False: _StubMoE(
        mesh, ck, cfg, layer, chunk, cache_dir=cache_dir, own_rows=own_rows
    )
    logger.info("P1D_MOE_STUB: build_moe_block_layer -> _StubMoE (y = 0.5 x)")


SEEN = {"window": [], "snapshot": []}
TIMES = defaultdict(list)
SYNC = os.environ.get("P1D_SYNC_OPS") == "1"
OPSUM_ON = [True]
SAVE = set(n for n in os.environ.get("P1D_OPSAVE", "").split(",") if n)  # (P1D_OPSUM: the first forward only)
TIMING = [SYNC]
ARMED = [False]  # (P1D_TIME reps: TIMING on for the measured chunk only)  # (P1D_SYNC_OPS: every send synced + logged from the first call)


def _install_recorders(mesh):
    """Record the io tensors of every window / snapshot send (dumped after the forward); P1D_TIME: synced walls."""
    import models.demos.deepseek_v41_flash_d_p.tt.snapshot_send as SS
    import models.demos.deepseek_v41_flash_d_p.tt.window_send as WS

    def timed(name, f):
        def g(*a, **k):
            if not TIMING[0]:
                return f(*a, **k)
            ttnn.synchronize_device(mesh)
            if SYNC:
                logger.info(f"P1D_SEND BEGIN {name}")
            t = time.perf_counter()
            r = f(*a, **k)
            ttnn.synchronize_device(mesh)
            TIMES[name].append((time.perf_counter() - t) * 1e6)
            if SYNC:
                logger.info(f"P1D_SEND END {name}")
            return r

        return g

    wf, wc, sc = WS.WindowSend.fused, WS.WindowSend.__call__, SS.SnapshotSend.__call__

    def fused(self, region, tail, rows, ring, pieces):
        SEEN["window"].append((region, tail))
        return timed("window_send(fused)", wf)(self, region, tail, rows, ring, pieces)

    def call(self, region, tail):
        SEEN["window"].append((region, tail))
        return timed("window_send", wc)(self, region, tail)

    def snap(self, ring, slab, page0, blocks):
        SEEN["snapshot"].append((slab, int(page0)))
        return timed("snapshot_send", sc)(self, ring, slab, page0, blocks)

    WS.WindowSend.fused, WS.WindowSend.__call__, SS.SnapshotSend.__call__ = fused, call, snap
    if TIME:
        import ttnn.bringup as B

        for mod, name in ((ttnn.experimental, "high_bw_all_gather"), (B, "mhc_post"), (ttnn, "all_gather")):
            f = getattr(mod, name, None)
            if f is not None:
                setattr(mod, name, timed(name, f))
        try:
            import models.demos.deepseek_v41_flash_d_p.tt.history_gather as HG

            for n in ("gather",):
                if hasattr(HG, n):
                    setattr(HG, n, timed(f"history_gather.{n}", getattr(HG, n)))
        except Exception as e:  # noqa: BLE001
            logger.info(f"P1D_TIME: history_gather not wrapped ({e})")
        # the whole history step of a sparse layer, either HISTORY_GATHER mode (rows: pack + whole-mesh gather; rows_axes:
        # pack_own + TP / SP gathers): the like-for-like time of the gather
        import models.demos.deepseek_v41_flash_d_p.tt.sparse_attention as SA

        SA.TtSparseAttention._compressed = timed("sparse._compressed", SA.TtSparseAttention._compressed)
        SA.TtSparseAttention._gather_mesh = timed("sparse._gather_mesh", SA.TtSparseAttention._gather_mesh)
        if hasattr(HG, "pack_own"):
            HG.pack_own = timed("history_gather.pack_own", HG.pack_own)
        if hasattr(HG, "gather_axes"):
            HG.gather_axes = timed("history_gather.gather_axes", HG.gather_axes)
        if hasattr(HG, "_pack"):
            HG._pack = timed("history_gather._pack", HG._pack)


def _wrap_sync(mesh):
    """P1D_SYNC_OPS=1 (hang localisation): every ttnn / ttnn.experimental / ttnn.bringup(.*) callable logs BEGIN, runs,
    synchronizes the mesh and logs END (flushed), so the last BEGIN without END names the op that hangs."""
    import inspect
    import types

    log = open(os.path.join(OUT, f"p1d_syncops_{ID}.log"), "w", buffering=1)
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
    logger.info("P1D_SYNC_OPS: ttnn callables wrapped (log in PFAB_OUT)")



def _wrap_opsum(mesh):
    """P1D_OPSUM=1 (numerics localisation, torus vs 1D): after every top-level ttnn / ttnn.experimental /
    ttnn.bringup(.*) call, each output tensor is read back (all chips) and (name, shape, sum, abs-sum, nonfinite) goes to
    PFAB_OUT/p1d_opsum_<ID>.txt; compare two runs line by line (the first differing op names the culprit)."""
    import inspect
    import types

    log = open(os.path.join(OUT, f"p1d_opsum_{ID}.txt"), "w", buffering=1)
    skip = {"synchronize_device", "deallocate", "get_fabric_config", "from_torch", "to_torch", "Shape", "MeshShape",
            "get_device_tensors", "ConcatMesh2dToTensor", "ReplicateTensorToMesh", "ShardTensor2dMesh"}
    depth = [0]
    count = [0]

    def outs(r):
        if isinstance(r, ttnn.Tensor):
            return [r]
        if isinstance(r, (list, tuple)):
            return [x for x in r if isinstance(x, ttnn.Tensor)]
        return []

    def wrap(name, f):
        def g(*a, **k):
            if depth[0] or not OPSUM_ON[0]:
                return f(*a, **k)
            depth[0] += 1
            try:
                r = f(*a, **k)
                count[0] += 1
                for j, t in enumerate(outs(r)):
                    try:
                        h = _host(mesh, t).double()
                        nf = int((~torch.isfinite(h)).sum())
                        hf = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
                        log.write(f"{count[0]} {name}[{j}] {tuple(h.shape)} sum {float(hf.sum()):.9e} abs {float(hf.abs().sum()):.9e} nonfinite {nf}\n")
                        if name in SAVE:  # (P1D_OPSAVE: the full output too)
                            torch.save(h.float(), os.path.join(OUT, f"p1d_opsave_{ID}_{count[0]}_{name}_{j}.pt"))
                    except Exception as e:  # noqa: BLE001
                        log.write(f"{count[0]} {name}[{j}] unreadable {type(e).__name__}\n")
                if not outs(r):
                    log.write(f"{count[0]} {name} (no tensor out)\n")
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
            except Exception:  # noqa: BLE001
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
                except Exception:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001
                pass
    logger.info("P1D_OPSUM: ttnn callables wrapped (log in PFAB_OUT)")


def _host(mesh, t):
    comp = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1))
    return ttnn.to_torch(t, mesh_composer=comp).cpu().clone()


def _dump(mesh):
    out = {}
    for k, (region, tail) in enumerate(SEEN["window"]):
        try:
            out[f"window{k}.region"] = _host(mesh, region)
            out[f"window{k}.tail"] = _host(mesh, tail)
        except Exception as e:  # noqa: BLE001
            logger.info(f"P1D dump window{k}: {e}")
    for k, (slab, page0) in enumerate(SEEN["snapshot"]):
        try:
            s = _host(mesh, slab)
            out[f"snapshot{k}"] = s.reshape(R, C, -1, s.shape[-1])[:, :, page0 : page0 + 128].clone()
        except Exception as e:  # noqa: BLE001
            logger.info(f"P1D dump snapshot{k}: {e}")
    for k, (layer, fb) in enumerate(_StubMoE.feeds):
        try:
            out[f"feed{k}.L{layer}"] = _host(mesh, fb)
        except Exception as e:  # noqa: BLE001
            logger.info(f"P1D dump feed{k}: {e}")
    return out


@pytest.mark.parametrize("mesh_device, device_params", [pytest.param((R, C), _params(), id=ID)],
                         indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(7200)
def test_p1d_layer(mesh_device, device_params):
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.common.bringup.testing.positions import _free
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import model_path

    logger.info(f"P1D {ID}: fabric {ttnn.get_fabric_config()} stub {STUB}")
    if STUB:
        _install_stub()
    _install_recorders(mesh_device)
    if os.environ.get("P1D_OPSUM") == "1":  # (numerics localisation: per-op output sums, torus vs 1D)
        os.makedirs(OUT, exist_ok=True)
        _wrap_opsum(mesh_device)
    if os.environ.get("P1D_SYNC_OPS") == "1":  # (hang localisation: the last BEGIN without END names the op)
        os.makedirs(OUT, exist_ok=True)
        _wrap_sync(mesh_device)
    t0 = time.time()
    assert PREFIX % CHUNK == 0, (PREFIX, CHUNK)
    model = TtDS41Model(mesh_device, model_path(), LAYERS, max_seq=PREFIX + CHUNK, chunk=CHUNK)
    logger.info(f"P1D {ID}: model loaded in {time.time() - t0:.1f} s (sp {model.sp} tp {model.tp})")
    g = torch.Generator().manual_seed(1234)
    tokens = torch.randint(100, 120000, (PREFIX + CHUNK,), generator=g, dtype=torch.int64)

    def one(state):
        """P1D_PREFIX: the earlier chunks first (untimed, outputs freed), then the measured chunk at start PREFIX."""
        for s0 in range(0, PREFIX + CHUNK, CHUNK):
            last = s0 == PREFIX
            if ARMED[0]:  # (P1D_TIME: the measured chunk's calls only)
                model.sync()
                TIMING[0] = last
            if last:
                model.sync()
                SEEN["window"].clear()
                SEEN["snapshot"].clear()
                _StubMoE.feeds.clear()
            tk = tokens[s0 : s0 + CHUNK]
            begin_chunk(model, tk, s0)
            h = model.embed(tk)
            t = time.perf_counter()
            for i in LAYERS:
                h2 = model.layer(i, h, s0, state)
                model.free(h)
                h = h2
            if not last:
                model.free(h)
        model.sync()
        return h, (time.perf_counter() - t) * 1e3

    state = model.new_state(PREFIX + CHUNK)
    try:
        h, dt0 = one(state)
        OPSUM_ON[0] = False
        logger.info(f"P1D {ID}: first chunk (compile) layers {dt0:.1f} ms; window sends {len(SEEN['window'])} "
                    f"snapshot sends {len(SEEN['snapshot'])} feeds {len(_StubMoE.feeds)}")
        if MODE == "mock":
            logger.info(f"P1D_RESULT {ID}: BUILD_OK (mock: every program of the layer built + enqueued, no execution)")
            model.free(h)
            return
        out = model.to_host(h).detach().float().cpu().clone()
        dump = _dump(mesh_device)
        model.free(h)
        walls, same, same_dump = [], True, True
        for _ in range(6):
            _free(state)
            state = model.new_state(PREFIX + CHUNK)
            h, dt = one(state)
            o2 = model.to_host(h).detach().float().cpu()
            d2 = _dump(mesh_device)
            model.free(h)
            walls.append(dt)
            same = same and bool(torch.equal(o2, out))
            same_dump = same_dump and d2.keys() == dump.keys() and all(torch.equal(d2[k], dump[k]) for k in dump)
        if TIME:
            ARMED[0] = True
            for _ in range(5):
                _free(state)
                state = model.new_state(PREFIX + CHUNK)
                h, _ = one(state)
                model.free(h)
            TIMING[0] = ARMED[0] = False
        os.makedirs(OUT, exist_ok=True)
        dump["out"] = out
        torch.save(dump, os.path.join(OUT, f"p1d_{ID}.pt"))
        w = sorted(walls[1:])
        logger.info(f"P1D_RESULT {ID}: out {tuple(out.shape)} finite {bool(torch.isfinite(out).all())} "
                    f"rerun_bit_identical {same} dumps_bit_identical {same_dump} ({sorted(dump)}) | layer wall "
                    f"(eager, host-synced) med {w[len(w) // 2]:.2f} ms min {w[0]:.2f} ms over {len(w)}")
        for name, v in sorted(TIMES.items()):
            v = sorted(v)
            logger.info(f"P1D_TIME {ID}: {name} n {len(v)} med {v[len(v) // 2]:.1f} us min {v[0]:.1f} us")
    finally:
        _free(state)
