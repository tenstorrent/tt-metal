# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Write the persistent TP16 MoE server's routed-expert cache (``tt/pmoe_cache.py``) from the TP8 stage cache.

Host only: the workers run tt-metal in mock mode, as ``fill_expert_cache.py``'s do. The TP8 files must exist (that
script writes them). Layers already cached are skipped.

    python models/experimental/glm53/tools/fill_pmoe_cache.py --layers 3 4 5 --mesh 8x2
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from loguru import logger

_ROOT = Path(__file__).resolve().parents[4]
_MOCK_CLUSTER_DESC = _ROOT / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/wormhole_N150.yaml"
E = 256


def _fill(cache_dir: Path, layer: int, mesh_shape: tuple[int, int], scratch: str) -> tuple[int, float]:
    import torch

    from models.experimental.glm53.tt import pmoe_cache

    torch.set_num_threads(2)
    t0 = time.monotonic()
    for e in range(E):
        pmoe_cache.write_expert(cache_dir, f"L{layer}", e, mesh_shape, scratch)
    return layer, time.monotonic() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--mesh", default="8x2", choices=["8x2", "4x4"])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()
    from models.experimental.glm53.tt import pmoe_cache

    cache_dir = args.cache_dir or Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_pp"))
    mesh_shape = tuple(int(x) for x in args.mesh.split("x"))
    todo = [i for i in args.layers if not pmoe_cache.layer_cached(cache_dir, i, E, mesh_shape)]
    logger.info(f"{len(todo)} of {len(args.layers)} layers to convert ({args.mesh})")
    if not todo:
        return
    os.environ.setdefault("TT_METAL_MOCK_CLUSTER_DESC_PATH", str(_MOCK_CLUSTER_DESC))
    os.environ.pop("TT_VISIBLE_DEVICES", None)
    scratch = tempfile.mkdtemp(prefix=".fill_pmoe_cache.", dir=cache_dir)
    start = time.monotonic()
    try:
        with ProcessPoolExecutor(min(args.workers, len(todo)), mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_fill, cache_dir, i, mesh_shape, scratch) for i in todo]
            for n, f in enumerate(as_completed(futures), 1):
                layer, dt = f.result()
                logger.info(f"{n}/{len(todo)}: layer {layer} in {dt:.0f} s ({time.monotonic() - start:.0f} s total)")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
