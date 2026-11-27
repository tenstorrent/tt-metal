# t791 single-op harness (FastH3 #791, user #971): one of the four cross-chip matmuls of an H3 DiT block on the 4x8
# ring at one per-device row count (9216 = served 10 s t2v, 6112 = served 6 s t2v), called as the served bucketed
# path calls it (no persistent gather pair, per-token residual and gate fused into to_out and FF down).
#   ff1     FF up      ColParallelLinear 5376 -> 2 x 7168 per device, fused SwiGLU   (all-gather matmul)
#   to_qkv             ColParallelLinear 5376 -> 3 x 1792 per device                 (all-gather matmul)
#   to_out             ColParallelLinear 7168 -> 1344 per device + addcmul           (all-gather matmul)
#   ff2     FF down    RowParallelLinear 3584 per device -> 5376 + addcmul           (matmul + reduce-scatter)
# T791_MODE=profile: the device profiler is on (run791.sh sets its env); one warm call, a flush, PROFILE_CALLS
#   measured calls, a flush. prof791.py turns the profiler's csv into the zone table.
# T791_MODE=time: ms per call (best of ROUNDS rounds of REPS calls, one host sync per round) and host_ms, the
#   time the REPS calls take to return before that sync (what the host spends dispatching one call). to_out and
#   ff2 only: today's blocking at HiFi2 and LoFi, a coordinate descent over blockings at HiFi2, then LoFi on the
#   best three. Resumable: every result is one line of $T791_OUT/ops_<op>_<rows>.jsonl; a candidate that was
#   started and never finished (a hang or a kill) is not tried again.
# Copied into the tree's models/tt_dit/tests/models/minimax_h3/ for one job.
import json
import math
import os
import signal
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.tt_dit.utils.test import ring_params

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T791_OUT", "/tmp/t791"))
ROWS = int(os.environ.get("T791_ROWS", "9216"))
END = float(os.environ.get("T791_END", "0"))
OP = os.environ.get("T791_OP", "to_out")
MODE = os.environ.get("T791_MODE", "time")
# profile mode: "table" (today's path) or "m,k,n,sb_h,sb_w,last" with a fidelity, e.g. T791_ARM=8,8,8,4,2,1:lofi
ARM = os.environ.get("T791_ARM", "table")
REPS, ROUNDS, PROFILE_CALLS = 8, 3, 3
TP_AXIS, SP_AXIS = 0, 1
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]
FIDELITY = {"hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}

# op: (K, out features, ColParallelLinear kwargs, per-device N)
AGMM = {
    "to_qkv": (5376, 3 * 7168, {"chunks": 3}, 5376),
    "ff1": (5376, 14336, {"activation_fn": "swiglu"}, 7168),
    "to_out": (7168, 5376, {}, 1344),
}
# Candidates are (M_block, K_block, N_block, subblock_h, subblock_w, last); last is the worker-grid transpose for an
# all-gather matmul and the reduce-scatter chunk width in matmul blocks for ff2. K_block divides the K tiles one
# chunk of the gather delivers (56 for to_out) or ff2's 112 K tiles.
STEPS = {
    "to_out": ((2, 4, 6, 8, 10, 12, 16), (2, 4, 7, 8, 14, 28), (2, 4, 6, 8, 12, 14, 16, 42)),
    "ff2": ((2, 4, 6, 8, 10, 12), (2, 4, 7, 8, 14, 16), (4, 6, 8, 12, 14, 16, 24)),
}
SUBBLOCKS = ((4, 2), (2, 4), (2, 2))  # 8 tiles: fp32 dest accumulation off; (2, 2): on, as today


def _valid(c):
    m, k, n, sb_h, sb_w, _ = c
    return m % sb_h == 0 and n % sb_w == 0


def _seeds(base):
    m, k, n, sb_h, sb_w, last = base
    out = [base] + [(m, k, n, *sb, last) for sb in SUBBLOCKS]
    out += [(mm, k, nn, 4, 2, last) for mm, nn in ((8, 8), (8, 6), (4, 8), (12, 8), (8, 14))]
    return [c for c in dict.fromkeys(out) if _valid(c)]


def _neighbours(c):
    m, k, n, sb_h, sb_w, last = c
    out = []
    for i, steps in enumerate(STEPS[OP]):
        at = steps.index(c[i]) if c[i] in steps else None
        near = steps if at is None else steps[max(0, at - 1) : at + 2]
        out += [(*c[:i], v, *c[i + 1 :]) for v in near if v != c[i]]
    out += [(m, k, n, *sb, last) for sb in SUBBLOCKS if sb != (sb_h, sb_w)]
    out += [(m, k, n, sb_h, sb_w, (3 - last) if OP == "ff2" else (not last))]
    return [x for x in out if _valid(x)]


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t791_ops(mesh_device):
    from models.tt_dit.layers.linear import ColParallelLinear, RowParallelLinear
    from models.tt_dit.models.transformers.minimax_h3.agmm_config import agmm_block_size, agmm_worker_grid
    from models.tt_dit.models.transformers.minimax_h3.mmrs_config import has_mmrs_config, register_mmrs_config
    from models.tt_dit.parallel.config import DiTParallelConfig, ParallelFactor
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.utils.matmul import FusedMMRSConfig, get_fused_mmrs_config
    from models.tt_dit.utils.tensor import bf16_tensor_2dshard

    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"ops_{OP}_{ROWS}.jsonl"
    seen = {}

    def _key(rec):
        return (rec["fid"], tuple(rec["key"]) if rec["key"] else None)

    for line in log.read_text().splitlines() if log.exists() else []:
        rec = json.loads(line)
        seen[_key(rec)] = rec  # a later line replaces a "started"

    def record(rec):
        rec = {"op": OP, "rows": ROWS, **rec}
        seen[_key(rec)] = rec
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
    full_grid = mesh_device.compute_with_storage_grid_size()
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=TP_AXIS, factor=4),
        sequence_parallel=ParallelFactor(mesh_axis=SP_AXIS, factor=8),
        cfg_parallel=None,
    )

    def compute_config(fid, fp32=True):  # the block's mm_compute_kernel_config, with the arm's fidelity and Dst
        return ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=FIDELITY[fid],
            math_approx_mode=True,
            fp32_dest_acc_en=fp32,
            packer_l1_acc=True,
        )

    def shard(width):
        t = torch.randn(1, 1, ROWS * 8, width)
        return bf16_tensor_2dshard(t, device=mesh_device, shard_mapping={SP_AXIS: 2, TP_AXIS: 3})

    torch.manual_seed(0)
    if OP in AGMM:
        k, out_features, layer_kwargs, n = AGMM[OP]
        layer = ColParallelLinear(
            k, out_features, bias=False, mesh_device=mesh_device, mesh_axis=TP_AXIS, ccl_manager=ccl_manager, **layer_kwargs
        )
        width = out_features * (2 if OP == "ff1" else 1)  # ff1 packs [gate | up]
        layer.load_torch_state_dict({"weight": torch.randn(width, k) * 0.02})
        x = shard(k)
        common = dict(parallel_config=parallel_config, force_transpose=False, use_persistent_buffer=False)
        if OP == "to_out":  # residual + to_out(x) * gate, both per token
            common.update(addcmul_a=shard(5376), addcmul_b=shard(5376))
        table_block = agmm_block_size(k, n, ROWS)
        base = (*table_block, 2, 2, ROWS > n)  # the op's orientation rule with force_transpose off

        def table(cfg):
            return layer(x, default_block_size=table_block, compute_kernel_config=cfg, **common)

        def pinned(c, cfg):
            m, kb, nb, sb_h, sb_w, t = c
            grid = agmm_worker_grid(full_grid, t, 2)
            config = ttnn.MinimalMatmulConfig(
                M_block_size=m,
                K_block_size=kb,
                N_block_size=nb,
                subblock_h=sb_h,
                subblock_w=sb_w,
                compute_with_storage_grid_size=grid,
            )
            workers = math.ceil((grid.x if t else grid.y) / 2)
            return layer(
                x, matmul_config=config, num_workers_per_link=workers, transpose_core_grid=t, compute_kernel_config=cfg, **common
            )

    else:
        assert OP == "ff2", OP
        k, n = 3584, 5376
        layer = RowParallelLinear(
            4 * k, n, bias=False, mesh_device=mesh_device, mesh_axis=TP_AXIS, fsdp_mesh_axis=None, ccl_manager=ccl_manager
        )
        layer.load_torch_state_dict({"weight": torch.randn(n, 4 * k) * 0.02})
        x, residual, gate = shard(4 * k), shard(n), shard(n)
        assert has_mmrs_config(ROWS, k, n, full_grid), "no fused MM+RS blocking: the served path would not fuse"
        register_mmrs_config(ROWS, k, n, full_grid)
        params = get_fused_mmrs_config(ROWS, k, n, full_grid, 2)
        cfg0 = params["config"]
        table_block = (cfg0.M_block_size, cfg0.K_block_size, cfg0.N_block_size)
        base = (*table_block, cfg0.subblock_h, cfg0.subblock_w, params["chunk_width_in_mm_blocks"])
        print(f"[t791] ff2 table params {params}", flush=True)

        def table(cfg):
            return layer.forward_fused_addcmul(
                x, residual, gate, compute_kernel_config=cfg, use_persistent_buffer=False, mmrs_config=None
            )

        def pinned(c, cfg):
            m, kb, nb, sb_h, sb_w, chunk = c
            mmrs = FusedMMRSConfig(ttnn.CoreCoord(12, 8), m, kb, nb, sb_h, sb_w, None, chunk)
            return layer.forward_fused_addcmul(
                x, residual, gate, compute_kernel_config=cfg, use_persistent_buffer=False, mmrs_config=mmrs
            )

    print(f"[t791] {OP} rows {ROWS} mode {MODE} grid {full_grid} base {base} seen {len(seen)}", flush=True)

    def once(call):
        out = call()
        for t in out if isinstance(out, (list, tuple)) else [out]:
            ttnn.deallocate(t)

    def arm_call(c, fid):
        if c is None:
            cfg = compute_config(fid)
            return lambda: table(cfg)
        cfg = compute_config(fid, c[3] * c[4] <= 4)
        return lambda: pinned(c, cfg)

    if MODE == "profile":
        c, fid = None, "hifi2"
        if ARM != "table":
            blocking, fid = ARM.split(":")
            c = tuple(int(v) for v in blocking.split(","))
            c = (*c[:5], c[5] if OP == "ff2" else bool(c[5]))
        call = arm_call(c, fid)
        once(call)  # compiles the programs
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
        walls = []
        for _ in range(PROFILE_CALLS):
            t = time.perf_counter()
            once(call)
            ttnn.synchronize_device(mesh_device)
            walls.append(round((time.perf_counter() - t) * 1e3, 3))
        ttnn.ReadDeviceProfiler(mesh_device)
        meta = {"op": OP, "rows": ROWS, "arm": ARM, "base": list(base), "calls": PROFILE_CALLS, "wall_ms": walls}
        (OUT / "profile.json").write_text(json.dumps(meta) + "\n")
        print(f"[t791] profile {meta}", flush=True)
        (OUT / "ops.complete").write_text("profile\n")
        return

    def bench(call):
        once(call)  # compiles the programs
        ttnn.synchronize_device(mesh_device)
        rounds, host = [], []
        for _ in range(ROUNDS):
            t = time.perf_counter()
            for _ in range(REPS):
                once(call)
            host.append((time.perf_counter() - t) * 1e3 / REPS)
            ttnn.synchronize_device(mesh_device)
            rounds.append((time.perf_counter() - t) * 1e3 / REPS)
        return {"ms": round(min(rounds), 4), "host_ms": round(min(host), 4), "rounds": [round(r, 3) for r in rounds]}

    failures = 0

    def run(c, fid):
        nonlocal failures
        if (fid, c) in seen:
            return
        record({"fid": fid, "key": list(c) if c else None, "started": True})
        try:
            res = bench(arm_call(c, fid))
            failures = 0
        except Exception as e:
            res = {"error": repr(e)[:400]}
            failures += 1
        record({"fid": fid, "key": list(c) if c else None, "base": list(base), **res})
        print(f"[t791] {OP} {fid} {c or 'table'}: {res}", flush=True)
        assert failures < 4, "4 candidates failed in a row: the device may be in a bad state"

    def timed(fid):
        return {key: rec["ms"] for (f, key), rec in seen.items() if f == fid and key is not None and rec.get("ms")}

    complete = True
    for fid in ("hifi2", "lofi"):
        run(None, fid)
    if OP in STEPS:
        while True:
            done = {key for (f, key) in seen if f == "hifi2" and key is not None}
            todo = [c for c in _seeds(base) if c not in done]
            if not todo and timed("hifi2"):
                best = timed("hifi2")
                todo = [c for c in _neighbours(min(best, key=best.get)) if c not in done]
            if not todo:
                break
            if not _room(90):  # keeps room for the LoFi pass below
                complete = False
                print(f"[t791] {OP}: no room, {len(todo)} candidates left", flush=True)
                break
            run(todo[0], "hifi2")
        best = timed("hifi2")
        for c in sorted(best, key=best.get)[:3]:
            if not _room(25):
                complete = False
                break
            run(c, "lofi")
    if complete:
        (OUT / "ops.complete").write_text("time\n")
