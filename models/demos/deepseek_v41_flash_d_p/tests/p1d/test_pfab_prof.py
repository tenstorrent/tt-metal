# pfab PREFILL_GAP: per-op device profile of P's prefill layers (TtDS41Model, real 1017 checkpoint, P defaults, 8x4
# TORUS_XY). Two 5,120-token chunks of one prompt: chunk 0 at 0 (compile / state), chunk 1 at 5120 profiled (eager,
# as P serves). Device-op id marks (GLOBAL CALL COUNT >> 10) at the start of every layer -> PFAB_OUT/opmarks_p.json.
# Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 TT_METAL_PROFILER_DIR=<dir>.
#   PFAB_LAYERS "0,1,2,3"   PFAB_CHUNK 5120   PFAB_OUT <dir>
import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from ttnn import _ttnn

LAYERS = [int(v) for v in os.environ.get("PFAB_LAYERS", "0,1,2,3").split(",")]
CHUNK = int(os.environ.get("PFAB_CHUNK", "5120"))
OUT = os.environ.get("PFAB_OUT", "/tmp")
START = int(os.environ.get("PFAB_START", "0"))  # chunk 0 at START (warm), chunk 1 at START + CHUNK profiled
LAST = {"": None, "0": False, "1": True}[os.environ.get("PFAB_LAST", "")]  # 0: not-last (DECODER_SKIP=decode serving)


def _params():
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(spec()))
    p["fabric_config"] = {
        "torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING,
    }[os.environ.get("PFAB_FAB", "torus_xy")]
    return p


def _recorder(rows):
    """every outermost ttnn / ttnn.experimental / ttnn.bringup(.*) call: (op, device-op id range [id0, id1), the model
    callers: the first frame in deepseek_v41_flash_d_p/tt or moe_block, and the nearest model.py / block frame)."""
    import inspect
    import sys
    import types

    depth = [0]
    on = [False]

    def who():
        f = sys._getframe(2)
        first, outer = None, None
        while f is not None:
            fn = f.f_code.co_filename
            if ("deepseek_v41_flash_d_p/tt/" in fn or "moe_block" in fn) and "/ttnn/ttnn/" not in fn:
                d = f"{os.path.basename(fn)}:{f.f_lineno}:{f.f_code.co_name}"
                first = first or d
                outer = d
            f = f.f_back
        return f"{first}<{outer}" if first else "?"

    def wrap(name, fn):
        def g(*a, **k):
            if not on[0] or depth[0]:
                return fn(*a, **k)
            depth[0] += 1
            i0 = int(_ttnn.get_device_operation_id())
            try:
                return fn(*a, **k)
            finally:
                depth[0] -= 1
                i1 = int(_ttnn.get_device_operation_id())
                if i1 > i0:
                    rows.append(dict(op=name, id0=i0, id1=i1, caller=who()))

        return g

    def walk(mod, prefix, level):
        for n in dir(mod):
            if n.startswith("_"):
                continue
            try:
                v = getattr(mod, n)
            except Exception:
                continue
            if inspect.isclass(v):
                continue
            if isinstance(v, types.ModuleType) or type(v).__name__ == "module":
                if level < 2 and getattr(v, "__name__", "").startswith("ttnn") and v is not ttnn:
                    walk(v, f"{prefix}.{n}", level + 1)
                continue
            if callable(v) and n not in ("synchronize_device", "ReadDeviceProfiler", "get_device_operation_id"):
                try:
                    setattr(mod, n, wrap(f"{prefix}.{n}", v))
                except Exception:
                    pass

    walk(ttnn.experimental, "ttnn.experimental", 1)
    walk(ttnn.bringup, "ttnn.bringup", 0)
    walk(ttnn, "ttnn", 2)
    return on


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(tuple(int(v) for v in os.environ.get("PFAB_MESH", "8x4").split("x")), _params(), id="p")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(7200)
def test_pfab_prof(mesh_device, device_params):
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.common.bringup.testing.positions import _free
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import model_path

    oprows = []
    rec_on = _recorder(oprows) if os.environ.get("PFAB_REC", "1") == "1" else [False]
    t0 = time.time()
    wc = None
    if os.environ.get(
        "PFAB_ART"
    ):  # pfab's private routed-expert cache (test_pfab_time's), never the spec's shared master
        from models.demos.common.bringup.testing.harness import spec
        from models.demos.deepseek_v41_flash_d_p.tt.experts import expert_cache_dir

        S = spec()
        S.data.setdefault("paths", {}).pop("tt_cache_shared", None)
        S.data["paths"]["art"] = os.environ["PFAB_ART"]
        wc = expert_cache_dir(S)
        logger.info(f"PFAB_PROF weight cache {wc}")
    model = TtDS41Model(mesh_device, model_path(), LAYERS, max_seq=START + 2 * CHUNK, chunk=CHUNK, weight_cache=wc)
    logger.info(f"PFAB_PROF model {LAYERS} loaded in {time.time() - t0:.1f} s")
    g = torch.Generator().manual_seed(1234)
    tokens = torch.randint(100, 120000, (2 * CHUNK,), generator=g, dtype=torch.int64)
    state = model.new_state(START + 2 * CHUNK)
    marks = []
    oid = lambda: int(_ttnn.get_device_operation_id())  # noqa: E731
    try:
        for c in range(2):
            s0 = START + c * CHUNK
            t = tokens[c * CHUNK : (c + 1) * CHUNK]
            prof = c == 1
            if prof:
                ttnn.synchronize_device(mesh_device)
                ttnn.ReadDeviceProfiler(mesh_device)  # (drain chunk 0)
            rec_on[0] = prof
            begin_chunk(model, t, s0, last=LAST)
            if prof:
                marks.append(("EMBED", oid()))
            h = model.embed(t, s0)
            tw = time.perf_counter()
            for i in LAYERS:
                if prof:
                    marks.append((f"L{i}", oid()))
                h2 = model.layer(i, h, s0, state)
                model.free(h)
                h = h2
                if prof:  # (drain per layer: the profiler's per-core buffer holds a bounded number of programs)
                    ttnn.synchronize_device(mesh_device)
                    ttnn.ReadDeviceProfiler(mesh_device)
            if prof:
                marks.append(("END", oid()))
            model.sync()
            dt = (time.perf_counter() - tw) * 1e3
            logger.info(f"PFAB_PROF chunk {c} at {s0}: layers {LAYERS} host-synced wall {dt:.2f} ms")
            if (
                prof and os.environ.get("PFAB_SAVE") == "1"
            ):  # the profiled chunk's output (bit-identity gate of a tuning arm)
                torch.save(model.to_host(h).detach().cpu().to(torch.bfloat16), os.path.join(OUT, "out_p.pt"))
            model.free(h)
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
        os.makedirs(OUT, exist_ok=True)
        json.dump(marks, open(os.path.join(OUT, "opmarks_p.json"), "w"))
        json.dump(oprows, open(os.path.join(OUT, "oprows_p.json"), "w"))
        rec_on[0] = False
        logger.info(f"PFAB_PROF marks {marks}")
    finally:
        _free(state)
