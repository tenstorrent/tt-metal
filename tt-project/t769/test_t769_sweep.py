# t769 op sweep (FastH3 #769, user #971): time the two all-gather matmuls of a 10Eros-Max DiT block that the
# Blackhole BALANCED pins re-block, to_qkv (K, N) = (5376, 5376) and FF up (5376, 7168), on the 4x8 ring at one
# per-device row count (9216 = served 10 s t2v, 6112 = served 6 s t2v), through the model's own ColParallelLinear
# as the served bucketed path calls it (no persistent gather pair, so a host sync before every call).
# models/tt_dit/utils/sweep_mm_block_sizes.py cannot do this: its AGMM runner fixes fp32 dest accumulation on
# (so no 8-tile subblock) and force_transpose, and times with the device profiler.
#
# Per candidate (M_block, K_block, N_block, subblock_h, subblock_w, transpose): one warm call, then ROUNDS rounds
# of REPS calls; ms per call, best round. Search: seeds
# around today's blocking and Wormhole's picks, then coordinate descent from the best so far. Resumable: every
# result is one line of $T769_OUT/sweep_<rows>.jsonl; a candidate that was started and never finished (a hang
# or a kill) is not tried again. Copied into the tree's models/tt_dit/tests/models/minimax_h3/ for one job.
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

OUT = Path(os.environ.get("T769_OUT", "/tmp/t769"))
ROWS = int(os.environ.get("T769_ROWS", "9216"))
END = float(os.environ.get("T769_END", "0"))
LAYERS = [name for name in os.environ.get("T769_LAYERS", "ff1,to_qkv").split(",") if name.strip()]
REPS, ROUNDS = 8, 3
TP_AXIS, SP_AXIS, K = 0, 1, 5376
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]

M_STEPS, K_STEPS, N_STEPS = (2, 4, 6, 8, 10, 12, 16), (2, 3, 6, 7, 14, 21), (4, 8, 12, 16, 20, 24, 32)
SUBBLOCKS = ((4, 2), (2, 4), (2, 2))  # 8 tiles: fp32 dest accumulation off; (2, 2): on, as the ACCURATE pins
CORE = ((4, 6, 16), (4, 7, 16), (6, 3, 16), (6, 7, 16), (8, 7, 16), (8, 6, 16), (8, 7, 12), (12, 7, 12), (10, 7, 16))
# layer: (out features, ColParallelLinear kwargs, per-device N, the subblock Wormhole's BALANCED pin uses)
SPECS = {
    "to_qkv": (3 * 7168, {"chunks": 3}, 5376, (4, 2)),
    "ff1": (14336, {"activation_fn": "swiglu"}, 7168, (2, 4)),
}


def _valid(c):
    m, k, n, sb_h, sb_w, _ = c
    return m % sb_h == 0 and n % sb_w == 0 and n % 2 == 0


def _seeds(base, transposed, wide):
    out = [(*b, *wide, transposed) for b in (base, *CORE)]
    out += [(*base, *sb, transposed) for sb in SUBBLOCKS] + [(*base, *wide, not transposed)]
    return [c for c in dict.fromkeys(out) if _valid(c)]


def _neighbours(c):
    m, k, n, sb_h, sb_w, t = c
    out = []
    for i, steps in ((0, M_STEPS), (1, K_STEPS), (2, N_STEPS)):
        at = steps.index(c[i]) if c[i] in steps else None
        near = steps if at is None else steps[max(0, at - 1) : at + 2]
        out += [(*c[:i], v, *c[i + 1 :]) for v in near if v != c[i]]
    out += [(m, k, n, *sb, t) for sb in SUBBLOCKS if sb != (sb_h, sb_w)] + [(m, k, n, sb_h, sb_w, not t)]
    return [x for x in out if _valid(x)]


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t769_sweep(mesh_device):
    from models.tt_dit.layers.linear import ColParallelLinear
    from models.tt_dit.models.transformers.minimax_h3.agmm_config import agmm_block_size, agmm_worker_grid
    from models.tt_dit.parallel.config import DiTParallelConfig, ParallelFactor
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.utils.tensor import bf16_tensor_2dshard

    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"sweep_{ROWS}.jsonl"
    seen = {}
    for line in log.read_text().splitlines() if log.exists() else []:
        rec = json.loads(line)
        seen[(rec["layer"], tuple(rec["key"]) if rec["key"] else None)] = rec  # a later line replaces a "started"

    def record(rec):
        seen[(rec["layer"], tuple(rec["key"]) if rec["key"] else None)] = rec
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

    def compute_config(fp32):  # the block's mm_compute_kernel_config, with the pin's Dst accumulation
        return ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=fp32,
            packer_l1_acc=True,
        )

    torch.manual_seed(0)
    x = bf16_tensor_2dshard(torch.randn(1, 1, ROWS * 8, K), device=mesh_device, shard_mapping={SP_AXIS: 2, TP_AXIS: 3})
    print(f"[t769] sweep rows {ROWS} grid {full_grid} layers {LAYERS} seen {len(seen)}", flush=True)

    def bench(call):
        def once():
            out = call()
            for t in out if isinstance(out, (list, tuple)) else [out]:
                ttnn.deallocate(t)

        once()  # compiles the programs
        ttnn.synchronize_device(mesh_device)
        rounds = []
        for _ in range(ROUNDS):
            t = time.perf_counter()
            for _ in range(REPS):
                once()
            ttnn.synchronize_device(mesh_device)
            rounds.append((time.perf_counter() - t) * 1e3 / REPS)
        return {"ms": round(min(rounds), 4), "rounds": [round(r, 3) for r in rounds]}

    failures, complete = 0, True
    for name in LAYERS:
        out_features, layer_kwargs, n, wide = SPECS[name]
        layer = ColParallelLinear(
            K, out_features, bias=False, mesh_device=mesh_device, mesh_axis=TP_AXIS, ccl_manager=ccl_manager, **layer_kwargs
        )
        width = out_features * (2 if name == "ff1" else 1)  # ff1 packs [gate | up]
        layer.load_torch_state_dict({"weight": torch.randn(width, K) * 0.02})
        base = agmm_block_size(K, n, ROWS)
        transposed = ROWS > n  # the op's orientation rule with force_transpose off, as today's table path runs
        common = dict(parallel_config=parallel_config, force_transpose=False, use_persistent_buffer=False)

        if (name, None) not in seen:  # today's bucketed path: the length-keyed table
            res = bench(lambda: layer(x, default_block_size=base, compute_kernel_config=compute_config(True), **common))
            record({"layer": name, "rows": ROWS, "key": None, "base": list(base), "transposed": transposed, **res})
            print(f"[t769] {name} table {base}: {res}", flush=True)

        def run(c):
            m, k, nb, sb_h, sb_w, t = c
            grid = agmm_worker_grid(full_grid, t, 2)
            config = ttnn.MinimalMatmulConfig(
                M_block_size=m,
                K_block_size=k,
                N_block_size=nb,
                subblock_h=sb_h,
                subblock_w=sb_w,
                compute_with_storage_grid_size=grid,
            )
            workers = math.ceil((grid.x if t else grid.y) / 2)
            cfg = compute_config(sb_h * sb_w <= 4)
            return bench(
                lambda: layer(
                    x, matmul_config=config, num_workers_per_link=workers, transpose_core_grid=t, compute_kernel_config=cfg, **common
                )
            )

        while True:
            done = {key: rec for (lay, key), rec in seen.items() if lay == name and key is not None}
            timed = {key: rec["ms"] for key, rec in done.items() if rec.get("ms")}
            todo = [c for c in _seeds(base, transposed, wide) if c not in done]
            if not todo and timed:
                todo = [c for c in _neighbours(min(timed, key=timed.get)) if c not in done]
            if not todo:
                break
            if not _room(40):
                complete = False
                print(f"[t769] {name}: no room, {len(todo)} candidates left", flush=True)
                break
            c = todo[0]
            record({"layer": name, "rows": ROWS, "key": list(c), "started": True})
            try:
                res = run(c)
                failures = 0
            except Exception as e:
                res = {"error": repr(e)[:400]}
                failures += 1
            record({"layer": name, "rows": ROWS, "key": list(c), **res})
            print(f"[t769] {name} {c}: {res}", flush=True)
            assert failures < 4, "4 candidates failed in a row: the device may be in a bad state"
        if not complete:
            break
        del layer
    ttnn.synchronize_device(mesh_device)
    if complete:
        (OUT / f"sweep_{ROWS}.complete").write_text("ok\n")
