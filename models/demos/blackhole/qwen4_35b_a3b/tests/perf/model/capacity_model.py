# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""DRAM capacity of ONE chip with ALL DEFAULTS ON, measured on the real model build (``capacity.py`` loads the converter files unit by unit and so
misses the defaults: HC bfp8, fused moe_front (stock router / shared weights not uploaded), experts R1 tail, QSA fast chain buffers, shared step inputs).

    chips.sh run <task> -- python capacity_model.py --chip 0 --context 32768 --out capacity_model.jsonl

Builds ``Qwen4Model`` (40 layers, slice ``--chip``, identity or slice-gather hooks, 256 MB trace region like the demo) and reads the DRAM allocator view
(``ttnn.get_memory_view``) after every layer-piece (HC, mixer, MoE) of every layer: bytes by family; after the build; after ``--steps`` decode steps (eager +
trace capture of the 17 variants + replays: transient / trace-side allocations); plus the allocator's largest free block per bank.
"""

import argparse
import json
import os
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
GIB = 1 << 30


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as MB  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=CFG.num_hidden_layers)
    ap.add_argument("--steps", type=int, default=40, help="decode steps after the build (0 = build only)")
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)

    def view(tag, **extra):
        mv = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        n = mv.num_banks
        d = dict(
            tag=tag,
            banks=n,
            total_bytes=mv.total_bytes_per_bank * n,
            allocated_bytes=mv.total_bytes_allocated_per_bank * n,
            free_bytes=mv.total_bytes_free_per_bank * n,
            largest_free_per_bank=mv.largest_contiguous_bytes_free_per_bank,
            **extra,
        )
        return d

    fam = defaultdict(int)  # family -> bytes (DRAM allocator view deltas around each piece's construction)
    cur = [view("open")["allocated_bytes"]]

    def delta(name):
        now = view("x")["allocated_bytes"]
        fam[name] += now - cur[0]
        cur[0] = now

    # wrap the piece constructors of ConverterLayer so every family's allocator delta is attributed
    MB.gdn_p3.configure()  # the p3 preset must be selected before the layer module imports gdn_step
    L = MB.layer_impl()
    wrapped = {}
    for cls_name in ("Hc", "GdnShard", "QsaShard", "MoeShard"):
        orig = getattr(L, cls_name)

        def make(orig, cls_name):
            def f(*args, **kw):
                delta("other")
                obj = orig(*args, **kw)
                delta({"Hc": "hc", "GdnShard": "gdn_mixer", "QsaShard": "qsa_mixer", "MoeShard": "moe"}[cls_name])
                return obj

            return f

        wrapped[cls_name] = orig
        setattr(L, cls_name, make(orig, cls_name))
    rec = {"event": "start", "chip": a.chip, "context": a.context, "layers": a.layers, "trace_mb": a.trace_mb,
           "hc_wdtype": MB.hc_wdtype(), "env": {k: v for k, v in os.environ.items() if k.startswith("QWEN4_")}}  # fmt: skip
    out = open(a.out, "a")

    def emit(d):
        out.write(json.dumps(d) + "\n")
        out.flush()
        print(json.dumps(d), flush=True)

    emit(rec)
    opts = M.ModelOptions.best(context=a.context)
    hooks = M.SliceGatherHooks(a.chip) if opts.device_feed else M.Hooks()
    t0 = time.time()
    try:
        model = M.Qwen4Model(
            mesh,
            CFG,
            a.root,
            chip=a.chip,
            layer_ids=list(range(a.layers)),
            options=opts,
            hooks=hooks,
            log=lambda s: None,
        )
        delta("other")
        build = view("after_build", build_s=round(time.time() - t0, 1))
        fams = dict(fam)
        # ``other`` holds the global parts (embedding, LM head shard, final mixer, PLE, residual / state scratch, shared buffers) and whatever the
        # pieces allocate outside their constructors (GDN state / QSA KV are inside the shard constructors)
        emit(dict(event="families", bytes=fams, gib={k: round(v / GIB, 3) for k, v in fams.items()}))
        emit(build)
        if a.steps:
            prompts = torch.randint(0, CFG.vocab_size, (32, 8)).tolist()
            model.generate(prompts, a.steps - 7, pipelined=False)
            emit(view("after_steps", steps=a.steps))
        model.close()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
