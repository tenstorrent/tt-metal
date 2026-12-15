# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""FK.1 probe (a), op level: ttnn.bringup.ds41.update_padded_kv_cache and high_bw_all_gather at deepseek_v41_flash_d_p's
call forms on the held mesh (mesh only, 0 model loads), for the main-rebased forks (FK.1) vs the committed ones.

The two sides are two builds of the same forks (a C++ library cannot switch in one process): run this once per build
with FK1_SIDE=<name>; each run writes /scratch/dnijemcevic/fk1/probe_<name>.json (per case: the sha256 of every chip's
output bytes, and the sync wall of a call, median of 5 rounds of 4 calls after 2 warm rounds), and when the other
side's record exists prints the comparison (bytes equal or not, ms a call both sides).

Cases (the model's forms):
- update_padded_kv_cache: tests/test_upkv_resync.py's served-cache cases at chunks 8192 and 5120 (window KV TP-dedup
  scalar, index keys ratio 1 scalar, compressed KV ratio 2 metadata path, several (slot, layer) slabs), one under
  max_grid 11 x 10, and the PF.4 targets form (4 windows of one input into 4 slots, one program).
- high_bw_all_gather: tests/test_hbag_send_noc.py's kinds (history records over the whole mesh, a prefix of them, a bf16
  tail over SP) with send_noc 1 on the whole grid and send_noc 0 on the gather sub-device, and PF.2's
  output_rank_stride (owner slots of R + 256 rows) with and without a prefix.

    FK1_SIDE=rebased python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "FK1_SIDE=rebased scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_fk1_probe.py"
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_ITEM_VARS = ("FK1_SIDE",)
OUT_DIR = Path("/scratch/dnijemcevic/fk1")
SIDE = os.environ.get("FK1_SIDE", "rebased")  # (diagnostic: which build this run measures)
ROUNDS, WARM, CALLS = 5, 2, 4
HASH_R = 2176


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(t) -> str:
    import ttnn

    h = hashlib.sha256()
    for d in ttnn.get_device_tensors(t):
        h.update(ttnn.to_torch(d).contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _time(mesh, fn) -> float:
    import ttnn

    ts = []
    for k in range(WARM + ROUNDS):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(CALLS):
            fn()
        ttnn.synchronize_device(mesh)
        if k >= WARM:
            ts.append((time.perf_counter() - t0) * 1e3 / CALLS)
    return statistics.median(ts)


def _upkv_cases(mesh, rec):
    import ttnn

    here = Path(__file__).resolve()
    resync = _load(here.parents[1] / "test_upkv_resync.py", "fk1_upkv_resync")
    ft = resync._fork_test()
    sp, tp = int(mesh.shape[0]), int(mesh.shape[1])
    cases = resync._cases(sp, tp)
    cases.append(dict(cases[0], id="max_grid-" + cases[0]["id"], max_grid=(11, 10)))
    for c in cases:
        cache = ft._Cache(mesh, c)
        _, x_t = ft._input(mesh, c, c["seed"])
        meta = None
        if c["path"] == "metadata":
            meta = tuple(ft._u32(mesh, c[k]) for k in ("slot_idx", "kv_actual_global", "valid_global"))
        orig = ttnn.bringup.ds41.update_padded_kv_cache
        if "max_grid" in c:
            g = ttnn.CoreCoord(*c["max_grid"])
            ttnn.bringup.ds41.update_padded_kv_cache = lambda *a, **k: orig(*a, **k, max_grid=g)
        try:
            ft._call(c, cache.t, x_t, meta)
            ttnn.synchronize_device(mesh)
            sha = _sha(cache.t)
            ms = _time(mesh, lambda: ft._call(c, cache.t, x_t, meta))
        finally:
            ttnn.bringup.ds41.update_padded_kv_cache = orig
        rec[f"upkv:{c['id']}"] = {"sha": sha, "ms": ms}
        print(f"[FK.1 probe] upkv {c['id']}: {ms:.4f} ms a call, sha {sha[:12]}")
        ttnn.deallocate(cache.t)
        ttnn.deallocate(x_t)

    # PF.4 targets: 4 windows of one input into 4 slots (one program), the window KV's served cache
    c0 = cases[0]
    n = 4
    w = c0["input"]["shape"][2]
    c = dict(c0, id="targets4-window-kv-tpdedup", num_layers=1, seed=17000)
    c["cache"] = dict(c0["cache"], shape=[n] + c0["cache"]["shape"][1:])
    cache = ft._Cache(mesh, c)
    _, x_t = ft._input(mesh, c, c["seed"])
    kv = c0["kv_actual_global"]
    q = w // n
    starts = [kv + j * sp * q for j in range(n)]
    valids = [s + sp * q - (32 if j == n - 1 else 0) for j, s in enumerate(starts)]

    def targets():
        ttnn.bringup.ds41.update_padded_kv_cache_targets(
            cache.t,
            x_t,
            list(range(n)),
            starts,
            valids,
            [j * q for j in range(n)],
            q,
            0,
            1,
            0,
            tp_axis=c0["tp_axis"],
        )

    targets()
    ttnn.synchronize_device(mesh)
    sha = _sha(cache.t)
    ms = _time(mesh, targets)
    rec[f"upkv:{c['id']}"] = {"sha": sha, "ms": ms}
    print(f"[FK.1 probe] upkv {c['id']}: {ms:.4f} ms a call, sha {sha[:12]}")
    ttnn.deallocate(cache.t)
    ttnn.deallocate(x_t)


def _hbag_cases(mesh, rec):
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import ccl, cores
    from models.demos.deepseek_v41_flash_d_p.tt.gather_hide import Split

    cores.init_caps(mesh)
    split = Split.of(mesh)
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(4141)

    def on(on_sub, fn):
        if not on_sub:
            return fn()
        mesh.load_sub_device_manager(split.mgr)
        try:
            return fn()
        finally:
            mesh.clear_loaded_sub_device_manager()

    places = [(False, 1)] + ([(True, 0), (True, 1)] if split is not None else [])
    for R in (2176, 8192):
        # (name, axis, dtype, width, prefix rows a chip or None, output rank stride or None)
        kinds = [
            ("records", None, ttnn.uint8, 320, None, None),
            ("prefix", None, ttnn.uint8, 320, R // 2, None),
            ("tail_sp", 0, ttnn.bfloat16, 512, None, None),
            ("records_stride", None, ttnn.uint8, 320, None, R + 256),
            ("prefix_stride", None, ttnn.uint8, 320, R // 2, R + 256),
        ]
        for name, axis, dt, w, pre, stride in kinds:
            owners = n if axis is None else sp
            if dt == ttnn.uint8:
                src = torch.randint(0, 256, (1, 1, owners * R, w), dtype=torch.uint8, generator=g)
            else:
                src = torch.randn(1, 1, owners * R, w, generator=g).to(torch.bfloat16)
            mapper = (
                ttnn.ShardTensorToMesh(mesh, dim=2)
                if axis is None
                else ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(2, None))
            )
            x = ttnn.from_torch(
                src, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM, mesh_mapper=mapper
            )
            out_rows = owners * (stride or R)
            kw = {}
            if pre is not None:
                kw["gathered_dim_size"] = owners * pre
            if stride is not None:
                kw["output_rank_stride"] = stride
            hashed = R == HASH_R  # (bytes read back at one R only: 32 chips' outputs are 0.8-2.7 GB a case)
            for on_sub, noc in places:
                if hashed:  # zeros first: the rows the gather leaves alone are part of the compared bytes
                    out = ttnn.from_torch(
                        torch.zeros(1, 1, out_rows, w, dtype=src.dtype),
                        dtype=dt,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mesh,
                        memory_config=DRAM,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                    )
                else:
                    out = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([1, 1, out_rows, w]), dt, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM
                    )
                s0, s1 = ccl._sems(mesh, axis)
                sub = split.sub if on_sub else {}

                def call():
                    ttnn.bringup.ds41.high_bw_all_gather(
                        x,
                        2,
                        out,
                        cluster_axis=axis,
                        num_links=ccl.AG_LINKS,
                        ready_semaphore=s0,
                        data_valid_semaphore=s1,
                        send_noc=noc,
                        **sub,
                        **kw,
                    )

                on(on_sub, call)
                ttnn.synchronize_device(mesh)
                sha = _sha(out) if hashed else None
                ms = on(on_sub, lambda: _time(mesh, call))
                key = f"hbag:{name}:R{R}:{'sub' if on_sub else 'grid'}:noc{noc}"
                rec[key] = {"sha": sha, "ms": ms}
                print(f"[FK.1 probe] {key}: {ms:.4f} ms a call, sha {(sha or '-')[:12]}")
                ttnn.deallocate(out)
            ttnn.deallocate(x)


@mesh_parametrize(timeout_s=1800)
def test_fk1_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    mesh = mesh_device
    rec: dict = {}
    _upkv_cases(mesh, rec)
    _hbag_cases(mesh, rec)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"probe_{SIDE}.json"
    path.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(f"[FK.1 probe] side {SIDE}: {len(rec)} cases -> {path}")
    for other in sorted(OUT_DIR.glob("probe_*.json")):
        if other == path:
            continue
        o = json.loads(other.read_text())
        same = [k for k in rec if k in o and rec[k]["sha"] and o[k]["sha"] == rec[k]["sha"]]
        diff = [k for k in rec if k in o and rec[k]["sha"] and o[k]["sha"] != rec[k]["sha"]]
        print(f"[FK.1 probe] vs {other.stem}: bytes equal {len(same)}, differ {len(diff)} {diff[:6]}")
        for k in rec:
            if k in o:
                a, b = o[k]["ms"], rec[k]["ms"]
                print(f"[FK.1 probe]   {k}: {other.stem} {a:.4f} / {SIDE} {b:.4f} ms ({(b - a) / a * 100:+.1f} %)")
