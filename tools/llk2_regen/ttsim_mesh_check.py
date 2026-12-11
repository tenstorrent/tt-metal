#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Usage: python tools/llk2_regen/ttsim_mesh_check.py [--shape 2x2|1x4|4x1] [--ops ag,rs|sdpa] [--fabric 1d|2d]
           [--sdpa-shape b,nh,seq,joint,d] [--sdpa-chunks q,k] [--num-links N] [--json OUT]

Multi-device check for ttsim's 4-chip build (bh_x4, CI SKU sim_bh_quietbox_2): opens a mesh with fabric, then runs
the Wan model's CCL path (models/tt_dit CCLManager, as the DiT calls it): all_gather_async (ag) and
reduce_scatter_minimal_async (rs) along each mesh axis longer than 1, linear topology, checked against torch; and
(sdpa, 2x2 only) ring_joint_scaled_dot_product_attention through the DiT unit test's own helper
(models/tt_dit/tests/unit/test_ring_joint_attention.py::run_test_ring_joint_sdpa, bh_qb_ge parallel config
rp_axis=0 x2, up_axis=1 x2, linear, its check at the Wan 480p bound PCC 0.9996, MSE 5e-5) at a reduced shape (default 1,4,4096,0,128; Wan 480p is
1,40,32760,0,128).
Prints a line per step with wall time. Exit 0 only if the mesh opens and every op matches.
Run under: tools/llk2_regen/ttsim_env.sh bh_x4 -- python tools/llk2_regen/ttsim_mesh_check.py
sdpa needs fast dispatch (it uses a sub-device manager, which slow dispatch refuses):
           TTSIM_FAST_DISPATCH=1 tools/llk2_regen/ttsim_env.sh bh_x4 -- python ... --ops sdpa --num-links 2  (sdpa alone)
"""
import argparse
import json
import sys
import time

T0 = time.perf_counter()
import torch  # noqa: E402
import ttnn  # noqa: E402


def log(msg):
    print(f"MESH [{time.perf_counter() - T0:8.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shape", default="2x2")
    ap.add_argument("--ops", default="ag,rs")
    ap.add_argument("--fabric", default="1d", choices=["1d", "2d"])
    ap.add_argument("--sdpa-shape", default="1,4,4096,0,128")
    ap.add_argument("--sdpa-chunks", default="128,512")
    ap.add_argument("--num-links", type=int, default=1)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows, cols = (int(x) for x in args.shape.split("x"))
    ops = set(args.ops.split(","))
    if "sdpa" in ops and ops != {"sdpa"}:
        # sdpa runs on a submesh; in fast dispatch only one mesh (parent or submesh) may use a CQ, or ops and
        # teardown hang (mesh_device.cpp close checks). Run ag/rs and sdpa in separate processes.
        ap.error("--ops sdpa cannot be combined with ag/rs in one process")
    res = {"shape": args.shape, "fabric": args.fabric, "steps": [], "pass": False}

    def step(name, fn):
        t = time.perf_counter()
        log(f"{name} ...")
        out = fn()
        dt = time.perf_counter() - t
        res["steps"].append({"step": name, "s": dt})
        log(f"{name} done in {dt:.1f}s")
        return out

    log(f"num_devices={ttnn.get_num_devices()} pcie_ids={ttnn.get_pcie_device_ids()}")
    fabric = ttnn.FabricConfig.FABRIC_1D if args.fabric == "1d" else ttnn.FabricConfig.FABRIC_2D
    step("set_fabric_config", lambda: ttnn.set_fabric_config(fabric))
    kw = {"worker_l1_size": 1344544} if "sdpa" in args.ops else {}  # as the ring SDPA unit test's device_params
    mesh = step("open_mesh_device", lambda: ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(rows, cols), **kw))
    ok = True
    try:
        log(f"mesh shape={tuple(mesh.shape)} devices={mesh.get_num_devices()} ids={mesh.get_device_ids()}")
        sys.path.insert(0, ".")
        from models.tt_dit.parallel.manager import CCLManager

        if {"ag", "rs"} & ops:
            ccl = step("CCLManager", lambda: CCLManager(mesh, num_links=args.num_links, topology=ttnn.Topology.Linear))
        torch.manual_seed(0)
        for axis in (0, 1):
            if not ({"ag", "rs"} & ops):
                break
            n = mesh.shape[axis]
            if n == 1:
                continue
            # per-device tensor [1,1,64,128]; the global tensor is sharded along dim 3 over `axis`
            full = torch.randn(1, 1, 64, 128 * n, dtype=torch.bfloat16)
            dims = [None, None]
            dims[axis] = 3
            mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=tuple(dims))
            if "ag" in ops:
                tt_in = ttnn.from_torch(full, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper)
                for it in range(2):
                    out = step(
                        f"all_gather_async axis={axis} iter={it}",
                        lambda: ccl.all_gather(tt_in, dim=3, mesh_axis=axis, use_hyperparams=False),
                    )
                    ttnn.synchronize_device(mesh)
                outs = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]
                good = all(torch.equal(o, full) for o in outs)
                log(f"all_gather axis={axis}: {len(outs)} device outputs bit-exact={good}")
                res["steps"].append({"step": f"ag_check axis={axis}", "pass": good})
                ok &= good
            if "rs" in ops:
                # every device holds a different [1,1,64,128*n]; reduce-scatter sums over `axis` and splits dim 3
                per_dev = torch.randn(rows, cols, 64, 128 * n, dtype=torch.bfloat16)
                tt_rs = ttnn.from_torch(
                    per_dev,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1)),
                )
                for it in range(2):
                    out = step(
                        f"reduce_scatter_minimal_async axis={axis} iter={it}",
                        lambda: ccl.reduce_scatter(tt_rs, dim=3, mesh_axis=axis),
                    )
                    ttnn.synchronize_device(mesh)
                outs = ttnn.get_device_tensors(out)
                coords = [(r, c) for r in range(rows) for c in range(cols)]
                worst = 1.0
                for (r, c), t in zip(coords, outs):
                    idx = r if axis == 0 else c
                    group = per_dev[:, c] if axis == 0 else per_dev[r, :]
                    ref = group.float().sum(0)[..., 128 * idx : 128 * (idx + 1)]
                    got = ttnn.to_torch(t).float().reshape(ref.shape)
                    a, b = got.flatten() - got.mean(), ref.flatten() - ref.mean()
                    worst = min(worst, float((a @ b) / (a.norm() * b.norm())))
                good = worst > 0.999
                log(f"reduce_scatter axis={axis}: min pcc={worst:.6f} pass={good}")
                res["steps"].append({"step": f"rs_check axis={axis}", "pcc": worst, "pass": good})
                ok &= good
        if "sdpa" in ops:
            from models.tt_dit.tests.unit.test_ring_joint_attention import run_test_ring_joint_sdpa

            shape = tuple(int(x) for x in args.sdpa_shape.split(","))
            qc, kc = (int(x) for x in args.sdpa_chunks.split(","))
            out = step(
                f"ring_joint_sdpa shape={shape} chunks=({qc},{kc}) links={args.num_links}",
                lambda: run_test_ring_joint_sdpa(
                    mesh,
                    shape,
                    (0, 2, 1, 2),
                    qc,
                    kc,
                    1,
                    False,
                    args.num_links,
                    ttnn.Topology.Linear,
                    False,
                    ttnn.bfloat16,
                    pcc_threshold=0.9996,
                    max_mse=5e-5,
                    min_blocked_pack_tiles=2,  # Wan 480p bh_qb_ge
                ),
            )
            good = out is not None  # the helper asserts PCC itself and returns the outputs when it checked
            log(f"ring_joint_sdpa: helper PCC check passed={good}")
            res["steps"].append({"step": "sdpa_check", "pass": good})
            ok &= good
    finally:
        for sub in mesh.get_submeshes():
            ttnn.close_mesh_device(sub)
        step("close_mesh_device", lambda: ttnn.close_mesh_device(mesh))
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    res["pass"] = bool(ok)
    res["total_s"] = time.perf_counter() - T0
    log(f"RESULT shape={args.shape} pass={ok} total={res['total_s']:.1f}s")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
