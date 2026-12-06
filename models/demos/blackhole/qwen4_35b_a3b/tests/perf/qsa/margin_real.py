# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-QSA R0 on REAL activations (ONE chip, K-split OFF, no new kernel): the one-chip slice of the real 40-layer model runs real GSM8K prompts EAGER
(teacher-forced prompt steps, then greedy tokens) with ``QWEN4_QSA_MARGIN_PROBE=1``: after every ``--every``-th call of each QSA layer the merge precondition
(row max logit of every (head, lane) over the lane's selected tokens) is read back. Prints, per QSA layer: min / max of the row max logit over the LIVE lanes and
8 heads of this chip, X - max, X - min, the window verdict (X - max >= 10 and X - min <= 75) and the suggested sink.  The slice's residual stream is the chip-local
one (TP partials, ``SliceGatherHooks``), not the all-reduced model state: the activations are real but slice-local (say so when quoting).

    chips.sh run b2-qsa -- timeout -s TERM 900 python margin_real.py --live 4 --chip 3 --new-tokens 8
"""

import argparse
import importlib.util
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ["QWEN4_QSA_MARGIN_PROBE"] = "1"  # class attribute of QsaShard: set BEFORE the import
REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"


def summary(**kw):
    print("SUMMARY " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", type=int, default=4)
    ap.add_argument("--chip", type=int, default=3)
    ap.add_argument(
        "--batch",
        default="gsm0",
        help="mtp.batch_prompts: gsm0 / gsm1 / gsm2 (real GSM8K questions), main (acc tokens), random",
    )
    ap.add_argument("--new-tokens", type=int, default=8)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    os.environ["QWEN4_QSA_MARGIN_EVERY"] = str(a.every)
    path = Path(__file__).resolve().parents[1] / "mtp" / "run_mtp_v2.py"
    spec = importlib.util.spec_from_file_location("run_mtp_v2", path)
    mtp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mtp)
    ns = SimpleNamespace(
        context=a.context, live=a.live, pair_users=min(a.live, 8), layer_ids=None, layers=a.layers, root=a.root, chip=a.chip,
        seed=0, prompt_len=a.prompt_len, new_tokens=a.new_tokens,
    )  # fmt: skip
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    try:
        t0 = time.time()
        m = mtp.build(mesh, ns, lanes=False, use_trace=False)
        prompts = mtp.batch_prompts(ns, a.batch)
        res = m.generate(prompts, a.new_tokens)
        summary(ev="generated", secs=round(time.time() - t0, 1), prompt_len=len(prompts[0]), new_tokens=a.new_tokens,
                tokens=[t[:4] for t in res.tokens[:2]])  # fmt: skip
        ok = True
        for i, layer in enumerate(m.layers):
            if layer.kind != "qsa":
                continue
            qs = layer.mix
            rows = [
                mm[:, : a.live].flatten() for step in qs.margins for mm in step
            ]  # live lanes only (dead lanes attend a zero row: logit 0)
            allv = torch.cat(rows)
            fin = allv[torch.isfinite(allv)]
            hi, lo = float(fin.max()), float(fin.min())
            x = qs.chain.sink_x
            rep = ksp.margin_report(fin, x)
            ok &= bool(rep["ok"])
            summary(ev="layer", layer=i, probes=len(qs.margins), live_lanes=a.live, row_max_hi=round(hi, 3), row_max_lo=round(lo, 3),
                    x=x, x_minus_max=round(x - hi, 2), x_minus_min=round(x - lo, 2), ok=int(rep["ok"]), suggested_sink=rep["suggested_sink"])  # fmt: skip
        summary(ev="done", ok=int(ok))
        m.close()
    finally:
        ttnn.close_mesh_device(mesh)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
