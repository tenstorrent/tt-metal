# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Loop-faithful MTP-acceptance dumps (b6-mtp-plan): the model's OWN greedy continuation of GSM8K questions on the real 1x4 ring.

32 questions per batch (``b6/gsm8k/tokens_<batch>.pt`` / ``meta_<batch>.pt``, prompt = ``Question: ..\\nAnswer:``), each lane fed its prompt token by token
(prefill by decode, lanes share the position) and then free-running greedy (device top-1 fed back) up to position ``--S``. Per step it taps the
post-layer-39 residual R (the MTP hidden input, BEFORE the terminal mixer: a persistent DRAM copy made inside the step, so traced replays fill it too;
``Taps`` of run_ringlite does the same for the final hidden) and reads device 0 (all 4 devices hold the same values; compared on the first
``--check-devs`` steps).  Output = the layout of the teacher-forced dumps, so ``mtp_acceptance.py --acc-pat gsm_{batch}_28_40.pt`` and
``mtp_gsm8k_stats.py loop`` run unchanged: ``gsm_<name>_28_40.pt`` (R [S,4,32,2048] bf16, hidden [S,32,2048] bf16, tokens [32,S] = prompt then the
generated ids, plen).  In the free-running region the main top-1 IS the next token, so loop-conditional == teacher-forced there.

    chips.sh run b6-mtp -- env QWEN4_GDN_RING_DRAM=1 python run_loop_chain.py --batches gsm8k0,gsm8k1,gsm8k2 --S 345      # chips 0-3, ~1 min / batch
    python run_loop_chain.py --batches gsm8k0 --S 80 --layer-ids 0,3 --chips 0,1 --fabric 1d    # pair smoke (any 2 connected chips, 2 layers)
"""

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ringlite"))
PROG = Path("/home/ttuser/ssinghal/qwen4_program/b6/gsm8k")

from types import SimpleNamespace  # noqa: E402

import run_ringlite as rr  # noqa: E402  (Taps, options, dev0, all_devs; SIGTERM handler)
import torch  # noqa: E402

import ttnn  # noqa: E402

M, msl, mbd, fp, CFG = rr.M, rr.msl, rr.mbd, rr.fp, rr.CFG


class RTap:
    """Persistent DRAM copy of the last layer's mlp-write output (R after layer B-1, [4,32,2048] per device), made inside the step."""

    def __init__(self, model, mesh):
        self.buf, last = None, model.layers[-1]
        orig = last.hc_write

        def hc_write(which, reduced, R, coef):
            out = orig(which, reduced, R, coef)
            if which == "mlp":
                if (
                    self.buf is None
                ):  # lazily, in the first (eager) call: DRAM, never a persistent L1 tensor after step 0
                    self.buf = fp.allocate(tuple(out.shape), out.dtype, out.layout, mesh, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.copy(out, self.buf)
            return out

        last.hc_write = hc_write

    def read(self, all_devices=False):
        ds = rr.all_devs(self.buf) if all_devices else [rr.dev0(self.buf)]
        return ds[0].bfloat16().reshape(4, 32, -1), all(torch.equal(ds[0], d) for d in ds[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="gsm8k0,gsm8k1,gsm8k2")
    ap.add_argument("--S", type=int, default=345, help="positions per user (prompt <= 90 tokens + >= 255 generated)")
    ap.add_argument("--chips", default="0,1,2,3")
    ap.add_argument("--layer-ids", default="all")
    ap.add_argument("--fabric", default="ring", choices=["1d", "ring"])
    ap.add_argument("--no-trace", action="store_true", help="eager steps (the taps then cost a host sync per step)")
    ap.add_argument("--check-devs", type=int, default=8, help="compare the R copy of all devices on the first N steps")
    ap.add_argument(
        "--probe", action="store_true", help="replay-only us with the R tap inside the trace (compare 16.16 ms V1)"
    )
    ap.add_argument("--tag", default="")
    ap.add_argument("--root", default=rr.ROOT)
    a = ap.parse_args()
    chips = [int(c) for c in a.chips.split(",")]
    ids = list(range(CFG.num_hidden_layers)) if a.layer_ids == "all" else [int(x) for x in a.layer_ids.split(",")]
    ring = a.fabric == "ring"
    topo = ttnn.Topology.Ring if ring else ttnn.Topology.Linear
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if ring else ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, len(chips)), trace_region_size=256 << 20, l1_small_size=4096)
    opt_args = SimpleNamespace(fused_trace=False, ring_devices=0)

    def rec(**k):
        print(json.dumps(k, default=str), flush=True)

    try:
        for name in a.batches.split(","):
            t0 = time.time()
            toks = torch.load(PROG / f"tokens_{name}.pt")
            plen = torch.load(PROG / f"meta_{name}.pt").tolist()
            prompts = [toks[u, : plen[u]].tolist() for u in range(toks.shape[0])]
            longest = max(plen)
            ms = msl.MeshSlices(mesh, chips)
            ms.install()
            try:
                model = M.Qwen4Model(
                    mesh, CFG, a.root, chip=chips[0], layer_ids=ids,
                    layer_factory=msl.layer_factory(ms, mbd.default_layer_factory),
                    parts_factory=msl.parts_factory(ms, mbd.default_parts_factory),
                    hooks=M.RingHooks(cluster_axis=1, topology=topo, reduce_memory_config=ttnn.DRAM_MEMORY_CONFIG),
                    options=rr.options(opt_args, chips, not a.no_trace),
                    log=lambda s: print("  " + s, flush=True),
                )  # fmt: skip
            finally:
                ms.uninstall()
            taps, rtap = rr.Taps(model, mesh, per_layer=False, tap_dram=True), RTap(model, mesh)
            R, H, tap_ms, same = [], [], [], True

            def on_step(pos, r):
                nonlocal same
                t1 = time.perf_counter()
                R_, ok = rtap.read(all_devices=pos < a.check_devs)
                R.append(R_)
                H.append((taps.hidden() if pos < a.check_devs else rr.dev0(taps.buf).reshape(32, -1)).bfloat16())
                same &= ok
                tap_ms.append((time.perf_counter() - t1) * 1e3)
                if pos % 32 == 0:
                    rec(
                        ev="step",
                        batch=name,
                        pos=pos,
                        wall_ms=round(r.wall_s * 1e3, 2),
                        tap_ms=round(tap_ms[-1], 2),
                        traced=bool(r.traced),
                    )

            res = model.generate(prompts, a.S + 1 - longest, on_step=on_step)
            S = len(R)
            assert S == a.S, (S, a.S)
            same &= taps.same_on_devices
            gen = [
                r.tokens.clone().long() for r in res.steps
            ]  # device greedy top-1 after step t = x[t+1] (outside the prompt)
            x = torch.zeros(toks.shape[0], S + 1, dtype=torch.int64)
            for u in range(toks.shape[0]):
                for t in range(S + 1):
                    x[u, t] = prompts[u][t] if t < plen[u] else int(gen[t - 1][u])
            wall = [r.wall_s * 1e3 for r in res.steps if r.traced]
            info = dict(
                ev="batch", batch=name, S=S, secs=round(time.time() - t0, 1), same_on_devices=same,
                wall_ms_median=round(statistics.median(wall), 3) if wall else None, tap_ms_median=round(statistics.median(tap_ms), 3),
                traced_steps=len(wall),
            )  # fmt: skip
            if a.probe and not a.no_trace:
                for pos in range(S - 1, -1, -1):
                    try:
                        info["replay_only"] = model.replay_only_us(pos, reps=20)
                        break
                    except KeyError:
                        continue
            rec(**info)
            out = dict(tokens=x[:, :S], R=torch.stack(R), hidden=torch.stack(H), plen=torch.tensor(plen), info=info)
            torch.save(out, PROG / "dev" / f"gsm_{name.replace('gsm8k', 'loop')}{a.tag}_28_40.pt")
            torch.save(torch.tensor(plen), PROG / f"meta_{name.replace('gsm8k', 'loop')}{a.tag}.pt")
            model.close()
            del model, taps, rtap, ms
            gc.collect()
            ttnn.synchronize_device(mesh)
    finally:
        msl.MeshSlices.reset_programs()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
