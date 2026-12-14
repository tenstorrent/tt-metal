# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-free build of the prefill tilized weight cache (the MoE FFN tensorbins), for a hold-start /scratch build.

Each worker process opens a MOCK [sp, 1] mesh (no hardware, TT_METAL_MOCK_CLUSTER_DESC_PATH) and runs the same
layer.build_moe_ffn the runtime runs, with the same cache directory (the adapter's weight_cache_key), so a later
device start with M4_WCACHE_CACHE_ONLY=1 reads these files instead of building them. Weights come from the active
weights mode: HF_MODEL / M4_WEIGHTS (the checkpoint, through keymap_dequant) or the synthetic seed.

    # this host's layers of the production split (12 ranks, 4 per host), into node-local /scratch:
    python -m models.demos.minimax_m4.tt.wcache_builder --ranks 4-7 --out /scratch/$USER/m4-prefill/wcache

First use on a new build path: run tests/test_m4_cache_only_vs_bank.py on silicon against a device-built layer
(155/155 tensors identical) before trusting a CPU-built cache.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DEFAULT_OUT = "/scratch/{user}/m4-prefill/wcache"
PROD_COUNTS = "5,5,5,5,6,6,6,6,6,6,6,6"
MOCK_DESC = "tests/tt_metal/tt_fabric/inter_domain/cluster_descriptors/bh_galaxy_half_a_cluster_desc.yaml"


def _span(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def layers_for(ranks: list[int], counts: str = PROD_COUNTS) -> list[int]:
    """Global layers owned by `ranks` under the pipeline split `counts` (PREFILL_PP_LAYER_COUNTS)."""
    c = [int(x) for x in counts.split(",")]
    starts = [sum(c[:r]) for r in range(len(c))]
    return [l for r in ranks for l in range(starts[r], starts[r] + c[r])]


def _build_one(args) -> tuple[int, str, float]:
    layer, root, sp, chunk, over = args
    import ttnn
    from models.demos.minimax_m3.config import MeshConfig
    from models.demos.minimax_m3.tt.ccl import CCLManager
    from models.demos.minimax_m4.reference.weights_source import load_config, load_weights
    from models.demos.minimax_m4.tt.expert_bank import mark_wcache_layer_complete, wcache_layer_complete
    from models.demos.minimax_m4.tt.layer import build_moe_ffn
    from models.demos.minimax_m4.tt.weights import m3_hf_config

    if wcache_layer_complete(f"{root}/layer{layer}"):
        return layer, "present", 0.0
    t0 = time.time()
    cfg = load_config(**over)
    weights = load_weights(cfg, [layer])
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(sp, 1))
    try:
        build_moe_ffn(
            mesh,
            cfg,
            weights,
            layer,
            hf=m3_hf_config(cfg),
            ccl=CCLManager(mesh, num_links=1, topology=ttnn.Topology.Ring),
            mesh_config=MeshConfig((sp, 1), tp=1, tp_axis=1),
            seq_len_per_chip=chunk // sp,
            cache_path=str(root),
        )
    finally:
        ttnn.close_mesh_device(mesh)
    mark_wcache_layer_complete(f"{root}/layer{layer}")
    return layer, "built", time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--layers", help="global layers, e.g. 4-9,12")
    sel.add_argument("--ranks", help="pipeline ranks, e.g. 4-7 (with --counts)")
    ap.add_argument("--counts", default=os.environ.get("PREFILL_PP_LAYER_COUNTS", PROD_COUNTS))
    ap.add_argument(
        "--out", default=os.environ.get("PREFILL_TTNN_CACHE") or DEFAULT_OUT.format(user=os.environ["USER"])
    )
    ap.add_argument("--sp", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=int(os.environ.get("PREFILL_CHUNK_SIZE", "5120")))
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("M4_WCACHE_WORKERS", "4")),
        help="layers built at once (each holds one layer's bf16 experts in host RAM)",
    )
    ap.add_argument("--config", default="", help="test only: M4Config overrides, e.g. hidden=1024,n_experts=16")
    a = ap.parse_args(argv)
    over = {k: int(v) for k, v in (kv.split("=") for kv in a.config.split(",") if kv)}

    os.environ.setdefault("TT_METAL_MOCK_CLUSTER_DESC_PATH", str(Path(os.environ["TT_METAL_HOME"]) / MOCK_DESC))
    from models.demos.minimax_m4.reference.weights_source import load_config
    from models.demos.minimax_m4.tt.runners.adapters.minimax_m4 import weight_cache_key

    cfg = load_config(**over)
    wanted = _span(a.layers) if a.layers else layers_for(_span(a.ranks), a.counts)
    moe = [l for l in wanted if cfg.is_moe(l)]
    root = Path(a.out) / weight_cache_key(a.sp, 1)
    root.mkdir(parents=True, exist_ok=True)
    print(f"[wcache_builder] {len(moe)} MoE layers {moe} -> {root} ({a.workers} workers)", flush=True)
    t0, fails = time.time(), 0
    # ProcessPoolExecutor workers are not daemonic, so a worker may start its own pool (the synthetic expert bank).
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as pool:
        futs = {pool.submit(_build_one, (l, str(root), a.sp, a.chunk, over)): l for l in moe}
        for f in as_completed(futs):
            try:
                layer, what, dt = f.result()
                print(f"[wcache_builder] layer {layer}: {what} {dt:.0f}s", flush=True)
            except Exception as e:  # noqa: BLE001 - report every layer, fail at the end
                fails += 1
                print(f"[wcache_builder] layer {futs[f]} FAILED: {e!r}", flush=True)
    print(f"[wcache_builder] done in {time.time() - t0:.0f}s, {fails} failed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
