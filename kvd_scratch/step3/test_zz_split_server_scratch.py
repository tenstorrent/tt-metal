# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""SCRATCH experiment server: grid splits for sparse_kv_dispatch's pre-send beside sparse SDPA (GLM-5.3 shared layer,
real top-k dumps), one mesh bring-up.

SPLIT_SERVER_DIR=<dir> SPLIT_TOPK_DIR=<dumps>: requests req_<id>.json
  {"cases": ["L58_c61440"], "n": 8,
   "sdpa": [[name, [[x0,y0,x1,y1], ...]], ...],             sparse_sdpa alone on each grid
   "splits": [{"name", "attn": rects, "kvd": rects, "rest": rects?, "modes": ["pre","corun","layer"]}], "stop": bool}
Per-iteration traced ms = (T(2n) - T(n)) / n."""
import copy
import gc
import glob
import json
import os
import statistics
import time
import traceback

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import random_mla_weights
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import BOX, SparsePerfCase, real_data_params
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_reference import make_hidden
from models.demos.deepseek_v3_d_p.tt.mla import sparse_kv_push as skp
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl, per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_mla_kv_cache
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

_P = real_data_params()[0]


def _crs(rects):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, b), ttnn.CoreCoord(c, d)) for a, b, c, d in rects])


def _ncores(rects):
    return sum((c - a + 1) * (d - b + 1) for a, b, c, d in rects)


def _reset_planner(mesh_device):
    ccl = get_tt_ccl(mesh_device)
    if ccl.sparse_kv_push_planner is not None:
        ccl.sparse_kv_push_planner.release()
        ccl.sparse_kv_push_planner = None
    gc.collect()


@pytest.mark.skipif(
    not (os.environ.get("SPLIT_SERVER_DIR") and os.environ.get("SPLIT_TOPK_DIR")) or bool(_P.marks),
    reason="experiment server: set SPLIT_SERVER_DIR and SPLIT_TOPK_DIR (Galaxy only)",
)
@pytest.mark.timeout(0)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name",
    [_P.values[:4]],
    indirect=["mesh_device", "device_params", "variant"],
)
def test_zz_split_server(mesh_device, device_params, variant, case_name, config_only):
    q, topk_dir = os.environ["SPLIT_SERVER_DIR"], os.environ["SPLIT_TOPK_DIR"]
    clock = hold_full_cpu_clock()
    sp_axis = BOX.sp_axis
    tp_axis = 1 - sp_axis
    chunk = BOX.chunk
    topology = per_axis_topology(device_params["fabric_config"])
    weights = dict(random_mla_weights(config_only))
    shard_dims = [None, None]
    shard_dims[tp_axis], shard_dims[sp_axis] = -1, -2
    grid = mesh_device.compute_with_storage_grid_size()
    orig_sdpa = ttnn.transformer.sparse_sdpa

    def per_iter(step, n, mla):
        """(per-iteration traced ms, T(n) ms): n and 2n calls of step captured in one trace each."""

        def loop(k):
            def f():
                out = None
                for _ in range(k):
                    free(out)
                    out = step()
                return out

            return f

        t = {}
        for k in (n, 2 * n):
            with TracedStep(
                mesh_device, loop(k), attach=mla.set_trace_controller, detach=lambda: mla.set_trace_controller(None)
            ) as tr:
                tr.capture()
                s = []
                for _ in range(5):
                    ttnn.synchronize_device(mesh_device)
                    t0 = time.perf_counter()
                    tr.replay()
                    s.append((time.perf_counter() - t0) * 1e3)
                t[k] = statistics.median(s)
        return (t[2 * n] - t[n]) / n, t[n]

    def run_case(name, req):
        out = []
        layer = int(name.split("_")[0][1:])
        dump = torch.load(f"{topk_dir}/topk_{name}.pt")
        cache = dump["chunk_start"]
        total = cache + chunk
        config = copy.deepcopy(config_only)
        config.max_seq_len = total
        full = [i for i, m in enumerate(config.indexer_types) if m == "full"]
        pos = full.index(layer)
        first, full_idx = full[pos - 1 : pos + 1]
        cache_layer_idx = full_idx - first
        layer_idx = full_idx + 1
        rope = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False).get_rope_tensors_indexed(
            total, chunk
        )
        x = ttnn.from_torch(
            make_hidden(chunk, config.hidden_size, seed=42)[:, :chunk].unsqueeze(0),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        )
        idx = dump["indices"]
        indices = ttnn.from_torch(
            idx.reshape(-1, *idx.shape[2:]).to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )
        _reset_planner(mesh_device)
        mla = ttMLA(
            config,
            weights,
            mesh_device,
            topology=topology,
            layer_idx=layer_idx,
            seq_len=total,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            is_chunked=True,
            active_seq_len=chunk,
            layer_num=cache_layer_idx + 3,
            first_layer_idx=first,
            has_indexer=True,
            sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
        )
        kv = init_mla_kv_cache(
            cache_format=MlaKvCacheFormat.SCALED_FP8,
            hf_config=config,
            mesh_device=mesh_device,
            seq_len=total,
            mesh_shape=list(mesh_device.shape),
            sp_axis=sp_axis,
            num_kvpe_cache_layers=cache_layer_idx + 3,
            tp_axis=tp_axis,
        )
        case = SparsePerfCase(mla, x, rope, kv, None, cache_layer_idx + 1, tuple(shard_dims), indexer_indices=indices)
        cap = {}

        def sdpa_wrap(*a, **kw):
            if "q" not in cap:
                g = mla._push_prefetch_grids[0]
                cap.update(
                    q=ttnn.clone(a[0], sub_core_grids=g), kv=a[1], idx=ttnn.clone(a[2], sub_core_grids=g), kw=dict(kw)
                )
            return orig_sdpa(*a, **kw)

        orig_bp = mla._beside_prefetch

        def bp_wrap(prefetch, attention):
            cap["prefetch"] = prefetch
            return orig_bp(prefetch, attention)

        mla._beside_prefetch = bp_wrap
        ttnn.transformer.sparse_sdpa = sdpa_wrap
        try:
            free(case.forward(cache))
        finally:
            ttnn.transformer.sparse_sdpa = orig_sdpa
        planner = mla.tt_ccl.sparse_kv_push_planner
        nxt = planner.prefetched.get(layer_idx + 1)
        plan = nxt[0]
        case.prefix_entry = (plan, mla._push_buffer_parity[layer_idx])
        n = int(req.get("n", 8))
        S = cap["q"].shape[2]
        out.append(f"{name}: grid {grid.x}x{grid.y} S={S} q {list(cap['q'].shape)} idx {list(cap['idx'].shape)}")
        attn = lambda: orig_sdpa(cap["q"], cap["kv"], cap["idx"], **cap["kw"])
        try:
            for gname, rects in req.get("sdpa", []):
                kw = dict(cap["kw"], sub_core_grids=_crs(rects))
                ms, tn = per_iter(lambda: orig_sdpa(cap["q"], cap["kv"], cap["idx"], **kw), n, mla)
                out.append(f"  sdpa {gname:14s} cores {_ncores(rects):3d}: {ms * 1e3:7.1f} us/it")
            for sp in req.get("splits", []):
                skp.SCRATCH_SPLIT = {"key": sp["name"], "attn": _crs(sp["attn"]), "kvd": _crs(sp["kvd"])}
                if sp.get("rest"):
                    skp.SCRATCH_SPLIT["rest"] = _crs(sp["rest"])
                qr = mla.indexer_indices_shape()[2]
                mla._push_prefetch_grids = planner.grids(qr)
                mla._push_prefetch_manager = planner.prefetch_manager(qr)
                plan.recorded = False
                res = []
                try:
                    for mode in sp.get("modes", ["pre", "corun"]):
                        if mode == "pre":
                            ms, _ = per_iter(lambda: (cap["prefetch"](), None)[1], n, mla)
                        elif mode == "sdpa":
                            kw = dict(cap["kw"], sub_core_grids=_crs(sp["attn"]))
                            ms, _ = per_iter(lambda: orig_sdpa(cap["q"], cap["kv"], cap["idx"], **kw), n, mla)
                        elif mode == "corun":
                            ms, _ = per_iter(lambda: mla._beside_prefetch(cap["prefetch"], attn), n, mla)
                        elif mode == "layer":
                            ms, _ = per_iter(lambda: case.forward(cache), max(2, n // 4), mla)
                        res.append(f"{mode} {ms * 1e3:7.1f}")
                except Exception:
                    res.append("ERROR " + traceback.format_exc().splitlines()[-1])
                out.append(
                    f"  split {sp['name']:14s} attn {_ncores(sp['attn']):3d} kvd {_ncores(sp['kvd']):3d}: "
                    + " | ".join(res)
                    + " us/it"
                )
                with open(f"{q}/partial.txt", "w") as f:
                    f.write("\n".join(out) + "\n")
        finally:
            skp.SCRATCH_SPLIT = None
            for k in ("q", "idx"):
                if k in cap:
                    ttnn.deallocate(cap[k])
            ttnn.deallocate(x)
            ttnn.deallocate(indices)
            ttnn.deallocate(kv.storage)
            del mla, kv, case
            _reset_planner(mesh_device)
        return out

    open(f"{q}/ready", "w").write("ready\n")
    try:
        while True:
            reqs = sorted(glob.glob(f"{q}/req_*.json"), key=os.path.getmtime)
            if not reqs:
                time.sleep(0.2)
                continue
            path = reqs[0]
            rid = os.path.basename(path)[4:-5]
            try:
                req = json.load(open(path))
            except json.JSONDecodeError:
                time.sleep(0.5)
                continue
            os.rename(path, f"{q}/run_{rid}.json")
            if req.get("stop"):
                open(f"{q}/res_{rid}.txt", "w").write("stopped\n")
                break
            t0, out = time.time(), []
            rc = run_case
            if req.get("exp"):  # hot-reloaded experiment code: defines run_case(ns, name, req)
                ns = dict(globals(), **locals())
                exec(compile(open(req["exp"]).read(), req["exp"], "exec"), ns)
                rc = lambda name, req: ns["run_case_x"](ns, name, req)
            for name in req.get("cases", []):
                try:
                    out += rc(name, req)
                except Exception:
                    out.append(f"{name} ERROR " + traceback.format_exc())
            out.append(f"({time.time() - t0:.1f} s)")
            with open(f"{q}/res_{rid}.tmp", "w") as f:
                f.write("\n".join(out) + "\n")
            os.rename(f"{q}/res_{rid}.tmp", f"{q}/res_{rid}.txt")
    finally:
        clock.restore()
        _reset_planner(mesh_device)
