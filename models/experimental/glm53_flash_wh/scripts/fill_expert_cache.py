# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fill the routed-expert part of the PP weight cache on the host, without a device.

A cold ``MoEEP`` build converts each layer's experts to bfloat4_b twice (the expert-parallel tensor, then the
expert-sliced one it relays out on the device) and is most of a cold model build. ``MoEEP._sliced`` loads the
expert-sliced file directly whenever it exists, so this script writes exactly those two files per MoE layer:

* ``L{i}.experts.gate_up_tp.tp4d-1`` -- chip q: ``[gate[:, q s:(q+1) s] | up[:, q s:(q+1) s]]`` of every expert,
  ``[1, E, D, 2 s]`` (``s = I / tp``);
* ``L{i}.experts.down_tp.tp4d2``     -- chip q: ``down[q s:(q+1) s, :]`` of every expert, ``[1, E, s, D]``;

each as ``ttnn.from_host_shards`` of per-chip ``from_torch(bf16, bfloat4_b, TILE)`` tensors, as ``_relayout_experts``
builds them. bfloat4_b shares exponents within tile rows only, so quantizing a tile-aligned slice gives the same bits
as slicing the quantized whole (checked); validate against a device-built layer with ``--compare``.

The host conversion still initializes the tt-metal runtime, so the script runs on a mock WH cluster
(``TT_METAL_MOCK_CLUSTER_DESC_PATH``) and needs no healthy device.

    python models/experimental/glm53_flash_wh/scripts/fill_expert_cache.py --workers 4 [--layers 3-44] [--mtp]
    python .../fill_expert_cache.py --compare /path/to/device_built_cache --layers 4
"""

from __future__ import annotations

import argparse
import filecmp
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_TT_METAL = Path(__file__).resolve().parents[4]
_MOCK = _TT_METAL / "tt_metal/third_party/tt-cluster-descriptors/wormhole/n300_cluster_desc/n300_cluster_desc.yaml"
os.environ.setdefault("TT_METAL_MOCK_CLUSTER_DESC_PATH", str(_MOCK))

TP = 4
DEFAULT_CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))
SUFFIX = "_dtype_BFLOAT4_B_layout_TILE.tensorbin"


def paths(cache: Path, idx: int) -> dict[str, Path]:
    return {
        "gate_up": cache / f"L{idx}.experts.gate_up_tp.tp{TP}d-1{SUFFIX}",
        "down": cache / f"L{idx}.experts.down_tp.tp{TP}d2{SUFFIX}",
    }


def _dump(host, path: Path) -> None:
    import ttnn

    tmp = path.with_name(f".tmp{os.getpid()}.{path.name}")  # dump_tensor wants the .tensorbin suffix
    try:
        ttnn.dump_tensor(str(tmp), host)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def fill_layer(idx: int, cache: str, threads: int) -> str:
    import torch

    torch.set_num_threads(threads)
    import ttnn

    from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.weights import ModelSource

    out = paths(Path(cache), idx)
    if all(p.is_file() for p in out.values()):
        return f"L{idx}: cached"
    t0 = time.perf_counter()
    src = ModelSource().layer(idx)
    ex = src.experts()  # bf16 (the loader dequantizes fp8 to bf16), as MoEEP's build hands it to as_tensor
    gate_up, down = ex["gate_up"][None], ex["down"][None]  # [1, E, D, 2I], [1, E, I, D]
    assert gate_up.dtype == torch.bfloat16 and down.dtype == torch.bfloat16, (gate_up.dtype, down.dtype)
    I = down.shape[2]
    s = I // TP
    assert s % 32 == 0
    t_load = time.perf_counter() - t0

    def put(name, shard):
        shards = [ttnn.from_torch(shard(q), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT) for q in range(TP)]
        _dump(ttnn.from_host_shards(shards, ttnn.MeshShape(1, TP)), out[name])

    if not out["gate_up"].is_file():
        put(
            "gate_up",
            lambda q: torch.cat(
                [gate_up[..., q * s : (q + 1) * s], gate_up[..., I + q * s : I + (q + 1) * s]], dim=-1
            ).contiguous(),
        )
    if not out["down"].is_file():
        put("down", lambda q: down[:, :, q * s : (q + 1) * s, :].contiguous())
    src.release()
    return f"L{idx}: load {t_load:.0f}s, total {time.perf_counter() - t0:.0f}s"


def _layers(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    from models.experimental.glm53_flash_wh.tt.config import Glm5NextTextConfig
    from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.weights import ModelSource

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--layers", default=None, help="e.g. 3-44 or 3,4 (default: every MoE layer)")
    ap.add_argument("--mtp", action="store_true", help="also the MTP layer (index num_hidden_layers)")
    ap.add_argument("--workers", type=int, default=4, help="layers converted at once (~35 GB host RAM each)")
    ap.add_argument("--compare", type=Path, default=None, help="byte-compare --layers against this cache dir")
    args = ap.parse_args()

    cfg = Glm5NextTextConfig.from_json(str(ModelSource().snapshot))
    if args.layers:
        layers = _layers(args.layers)
    else:
        layers = [i for i in range(cfg.num_hidden_layers) if cfg.mlp_layer_types[i] == "sparse"]
    if args.mtp:
        layers.append(cfg.num_hidden_layers)

    if args.compare is not None:
        bad = 0
        for i in layers:
            for name, p in paths(args.cache, i).items():
                q = paths(args.compare, i)[name]
                same = p.is_file() and q.is_file() and filecmp.cmp(p, q, shallow=False)
                bad += not same
                print(f"L{i} {name}: {'identical' if same else 'DIFFERENT or missing'}  ({p} vs {q})")
        sys.exit(1 if bad else 0)

    args.cache.mkdir(parents=True, exist_ok=True)
    threads = max(1, (os.cpu_count() or 8) // args.workers)
    print(f"filling {len(layers)} layers into {args.cache} with {args.workers} workers x {threads} threads", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(fill_layer, i, str(args.cache), threads): i for i in layers}
        for n, f in enumerate(as_completed(futs), 1):
            print(f"[{n}/{len(layers)} {time.perf_counter() - t0:6.0f}s] {f.result()}", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
