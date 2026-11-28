# t901 throwaway A/B driver (never pushed): unprofiled timings of the sparse ring SDPA call at the 10 s shape on a real
# Sol mask (#764 dump), LoFi, in one session on one set of kernels per program. Arms:
#   none   no plan input (today's op)
#   build  plan input given, plan_reuse off: plans as today and saves the plan (a held mask's first call)
#   reuse  plan input given, plan_reuse on: takes the saved plan (a held mask's later calls)
# Rounds alternate the arm order (none build reuse / reuse build none); each arm of a round is timed traced (compile
# call, capture, T901_REPS replays; a trace holds the flag it was captured with) and eager (one sync per call, as the
# 4x8 denoise runs). Before the first round the three outputs are read back and compared (check.json).
#   T901_OUT results folder (results.jsonl appended; rounds already there are skipped)   T901_DEADLINE epoch to stop at
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
from loguru import logger

import ttnn
from tests.nightly.blackhole.sdpa import test_sparse_ring_sdpa_perf as P
from tests.nightly.blackhole.sdpa.test_sparse_ring_sdpa import BLOCK, _density

sys.path.insert(0, os.environ["T901_AB"])
from fasth3_ab import host_state

runtime = P.runtime
ROWS, LOGICAL_N = 9600, 73419  # sulphur's 10 s bucket
MASK = os.environ["T901_MASK"]
OUT = os.environ["T901_OUT"]
DEADLINE = float(os.environ["T901_DEADLINE"])
ROUNDS = int(os.environ.get("T901_ROUNDS", "6"))
P.REPS = int(os.environ.get("T901_REPS", "10"))
P.DENSE_CHUNKS.setdefault(ROWS, (256, 512))
ARMS = ("none", "build", "reuse")


def sol_mask(path, geo, S, H):
    """A #764 dump (bool [S, 14 heads of TP rank 0, nb, S * nb]) laid out as the op's [S, H, nb_pad, S * nb_pad]."""
    m = torch.from_numpy(np.load(path)["mask"].astype(np.int64))
    nb, nb_pad = geo.nb(), geo.nb_pad()
    assert m.shape[0] == S and m.shape[2] == nb and m.shape[3] == S * nb, (m.shape, S, nb)
    mask = torch.zeros(S, H, nb_pad, S * nb_pad, dtype=torch.int64)
    reps = H // m.shape[1]
    mask.view(S, H, nb_pad, S, nb_pad)[:, :, :nb, :, :nb] = m.repeat(1, reps, 1, 1).view(S, H, nb, S, nb)
    return mask


def sparse(bench, t_mask, **extra):
    rt, case = bench.rt, bench.case
    q, k, v = bench.tensors
    pk, pv = bench.pooled
    config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=rt.sdpa_compute_grid,
        q_chunk_size=BLOCK,
        k_chunk_size=256,
        exp_approx_mode=False,
        matmul_math_fidelity=case.sparse_config.matmul_math_fidelity,
    )
    return lambda: case.call(q, k, v, t_mask, pk, pv, program_config=config, compute_kernel_config=bench.ckc, **extra)


def host(t):
    return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]


def test_t901_ab(runtime):
    path = os.path.join(OUT, "results.jsonl")
    rows = [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []
    done = {r["round"] for r in rows if sum(x["round"] == r["round"] for x in rows) == len(ARMS)}
    bench, mesh = P.Bench(runtime), runtime.mesh_device
    case = bench.shape(ROWS, LOGICAL_N, lofi=True)
    mask = sol_mask(MASK, case.geo, case.S, case.H)
    density = round(_density(mask, case.geo, case.S), 4)
    t_mask = case._upload(mask, case.dims(0, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    del mask
    plan = case.plan_tensor()
    fns = {
        "none": sparse(bench, t_mask),
        "build": sparse(bench, t_mask, plan=plan),
        "reuse": sparse(bench, t_mask, plan=plan, plan_reuse=True),
    }
    left = []
    try:
        outs = {}
        for arm in ARMS:  # also the compile calls, and the build that fills the plan before any reuse
            out = fns[arm]()
            outs[arm] = host(out)
            ttnn.deallocate(out)
        same = lambda a, b: all(torch.equal(x, y) for x, y in zip(outs[a], outs[b]))
        check = {"reuse_eq_build": same("reuse", "build"), "build_eq_none": same("build", "none"), "density": density}
        check["plan_words_set"] = int(sum((ttnn.to_torch(x) != 0).sum() for x in ttnn.get_device_tensors(plan)))
        logger.info(f"[t901] check {json.dumps(check)}")
        with open(os.path.join(OUT, "check.json"), "w") as f:
            json.dump(check, f)
        del outs
        for r in range(ROUNDS):
            if r in done:
                continue
            if time.time() > DEADLINE - 15:
                left.append(r)
                continue
            for arm in ARMS if r % 2 == 0 else ARMS[::-1]:
                fn = fns[arm]
                traced = P.traced_ms(mesh, fn)
                eager = []
                for _ in range(P.REPS):
                    t0 = time.perf_counter()
                    out = fn()
                    ttnn.synchronize_device(mesh)
                    eager.append((time.perf_counter() - t0) * 1e3)
                    ttnn.deallocate(out)
                rec = {"round": r, "arm": arm, "op_ms": statistics.median(traced), "all_ms": traced}
                rec.update(eager_op_ms=statistics.median(eager), eager_all_ms=eager, density=density, host=host_state())
                logger.info(f"[t901] {json.dumps(rec)}")
                with open(path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        assert check["reuse_eq_build"], "a call that takes the saved plan must give the planning call's output"
    finally:
        ttnn.deallocate(t_mask)
        ttnn.deallocate(plan)
        bench._free()
    print(f"T901_LEFT={','.join(map(str, left))}")
