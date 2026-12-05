# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2 S1 / G2: the DEVICE MTP draft (``ttnn/mtp.py``) on the real-text device chains, teacher forced, 4 slice models on ONE chip (host-summed
partials, as the lockstep harness).  For every slot t the input is the device residual ``R_t`` of the main model (``sw_base_<batch>_28_40.pt``,
the same input as the CPU oracle ``mtp_acceptance.py``) and the TRUE next token ``x_{t+1}``; the draft id is compared with

  * the CPU oracle's draft (``b6/acc/acc_dev_<batch>.pt`` ``mtp_ids_stream``)              -> device vs oracle agreement
  * the main model's top-1 at position t+1 (``main_ids``)                                   -> acceptance A1 (positions 8..62, 0.7258 on CPU)

    chips.sh run b5-model -- python run_mtp_draft_device.py --batches main,docs0 --out wp2/draft_main_docs0.json
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")
B6 = Path("/home/ttuser/ssinghal/qwen4_program/b6/acc")
ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp import MtpDraft  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import WeightLoader  # noqa: E402


def build_slices(mesh, root, context, live=32):
    shared = {}
    opts = M.ModelOptions(use_trace=False, split_trace=False, context=context, live=live)
    out = []
    for k in range(4):
        b = M.BuildContext(mesh, CFG, root, k, opts, loader=WeightLoader(mesh, CFG, root, chip=k), shared=shared)
        parts = mbd.FileParts(b, with_ple=False)
        out.append(MtpDraft(b, parts))
    return out


def pump(gens, reduce=M.host_sum_reduce, gather=M.host_gather):
    """The lockstep seam loop of ``model.lockstep_stage`` over bare generators."""
    vals = [None] * len(gens)
    while True:
        seams = []
        for g, v in zip(gens, vals):
            try:
                seams.append(g.send(v))
            except StopIteration:
                seams.append(None)
        if all(s is None for s in seams):
            return
        if any(s is None for s in seams):
            raise RuntimeError("slice drafts diverged")
        vals = (reduce if seams[0].kind == "allreduce" else gather)([s.payload for s in seams], seams[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="main")
    ap.add_argument("--steps", type=int, default=63)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    res = {}
    try:
        drafts = build_slices(mesh, a.root, context=8192)
        print(json.dumps(dict(ev="built", secs=round(time.time() - t0, 1))), flush=True)
        for batch in a.batches.split(","):
            d = torch.load(ACC / f"sw_base_{batch}_28_40.pt")
            ref = torch.load(B6 / f"acc_dev_{batch}.pt")
            tokens, R = d["tokens"], d["R"]  # [32, S], [S, 4, 32, 2048]
            S = min(a.steps, tokens.shape[1] - 1)
            for dr in drafts:
                dr.reset()
            ids = torch.zeros(32, S, dtype=torch.long)
            tb = time.time()
            for t in range(S):
                gens = []
                for k, dr in enumerate(drafts):
                    dr.set_position(t)
                    Rt = dr.L.upload_residual(mesh, R[t].reshape(4, 32, -1))
                    dr.parts.upload_token_row(tokens[:, t + 1].contiguous(), dr.next_row)
                    gens.append(dr.body(Rt, dr.next_row, M.phases(CFG, t)))
                pump(gens)
                ids[:, t] = drafts[0].read_draft(0)
                if t % 16 == 0:
                    print(json.dumps(dict(ev="step", batch=batch, t=t, secs=round(time.time() - tb, 1))), flush=True)
            cpu = ref["mtp_ids_stream"][:, :S, 0]
            main_top1 = ref["main_ids"][:, 1 : S + 1, 0]
            lo = 8
            same = (ids == cpu).float()
            acc_dev = (ids[:, lo:] == main_top1[:, lo:]).float().mean().item()
            acc_cpu = (cpu[:, lo:] == main_top1[:, lo:]).float().mean().item()
            row = dict(
                steps=S,
                device_vs_cpu_draft=same.mean().item(),
                device_vs_cpu_draft_from8=same[:, lo:].mean().item(),
                acceptance_device=acc_dev,
                acceptance_cpu_oracle=acc_cpu,
            )
            res[batch] = row
            torch.save(dict(ids=ids, tokens=tokens), Path(a.out).with_suffix(f".{batch}.pt"))
            print(json.dumps(dict(ev="batch", batch=batch, **row)), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    if res:
        mean = lambda k: sum(r[k] for r in res.values()) / len(res)  # noqa: E731
        res["mean"] = {k: mean(k) for k in ("acceptance_device", "acceptance_cpu_oracle", "device_vs_cpu_draft_from8")}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res.get("mean", {})), flush=True)


if __name__ == "__main__":
    main()
