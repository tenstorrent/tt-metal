# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Build the Mistral Large 4 TTNN weight cache of a list of layers for a stage mesh, host-only.

Reads each layer from the consolidated fp8 checkpoint, one layer in host memory at a time, and writes its tensorbins
(tt/runners/mistral_large_4_weights.py) where the adapter's weight_cache_path puts them:
``<cache root>/mistral_large_4_<arch>_<N>dev/<mesh key>``. Layers whose cache is complete are skipped.

The tensorbins are converted on the host; the mesh only places them. Run it on a mock cluster so it holds no device:

    TT_METAL_MOCK_CLUSTER_DESC_PATH=$PWD/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml \\
    TT_VISIBLE_DEVICES=0,4,12,8,1,5,13,9,2,6,14,10,3,7,15,11 \\
    TT_MESH_GRAPH_DESC_PATH=$PWD/models/demos/common/prefill/runners/topology_configuration/single_4x4_sp1_mgd.textproto \\
    TT_METAL_HOME=$PWD PYTHONPATH=$PWD python_env/bin/python \\
        models/demos/deepseek_v3_d_p/scripts/prepare_mistral_large_4_cache.py --mesh 4x4 --sp-axis 0 --layers 0 1 3 \\
        --cache-root $HOME/ml4-cache

``--embedding`` also writes the token-embedding table a first stage loads (skipped when it is in the cache).
Use an empty cache directory for a new checkpoint or format. For serving set PREFILL_HF_MODEL to the checkpoint
selected here with --checkpoint. Keep source files immutable. The read-only published 4x4 cache predates
identity files and requires the original Hugging Face download metadata for the index and every shard.
"""

import argparse
import os
import threading
import time
from datetime import datetime, timezone

from loguru import logger


def _heartbeat(stop: threading.Event, started: float, state: dict) -> None:
    """A timestamped stage line every 30 s, so a long layer build is visibly alive."""
    while not stop.wait(30):
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"[{stamp}] heartbeat: {state['stage']} ({time.time() - started:.0f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, nargs="*", default=[])
    parser.add_argument("--embedding", action="store_true", help="also build the token-embedding table")
    parser.add_argument("--mesh", default="4x4", help="stage mesh, rows x cols (axis 0 x axis 1)")
    parser.add_argument("--sp-axis", type=int, default=0, choices=(0, 1))
    parser.add_argument(
        "--cache-root",
        default=os.environ.get("TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE") or os.environ.get("PREFILL_TTNN_CACHE"),
        help="root of the TTNN cache (default $TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE, else $PREFILL_TTNN_CACHE)",
    )
    parser.add_argument("--checkpoint", default=None, help="default: the adapter's hf_model_path")
    args = parser.parse_args()
    if not args.layers and not args.embedding:
        parser.error("nothing to build: pass --layers and/or --embedding")
    if not args.cache_root:
        parser.error("no cache root: pass --cache-root or set TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE")
    # The adapter's weight_cache_path is the one rule for where a model's cache lives; it reads this variable.
    os.environ["PREFILL_TTNN_CACHE"] = args.cache_root

    import ttnn
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter
    from models.demos.deepseek_v3_d_p.tt.runners.mistral_large_4_weights import (
        build_missing_embedding_cache,
        build_missing_layer_caches,
    )

    rows, cols = (int(n) for n in args.mesh.split("x"))
    adapter = MistralLarge4Adapter()
    checkpoint = ML4Checkpoint(args.checkpoint or adapter.hf_model_path)
    hf_config = adapter.load_hf_config()
    state = {"stage": "opening the mesh"}
    started = time.time()
    stop = threading.Event()
    threading.Thread(target=_heartbeat, args=(stop, started, state), daemon=True).start()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(rows, cols))
    try:
        cache_path = adapter.weight_cache_path((rows, cols), args.sp_axis)
        logger.info(f"checkpoint {checkpoint.directory}, cache {cache_path}")
        if args.embedding:
            state["stage"] = "embedding"
            stage_started = time.time()
            built = build_missing_embedding_cache(checkpoint, cache_path, mesh, hf_config, sp_axis=args.sp_axis)
            verdict = "built" if built else "already complete"
            logger.info(f"embedding: {verdict} in {time.time() - stage_started:.0f} s")
        for layer_idx in args.layers:
            state["stage"] = f"layer {layer_idx}"
            layer_started = time.time()
            built = build_missing_layer_caches(
                checkpoint, [layer_idx], cache_path, mesh, hf_config, sp_axis=args.sp_axis
            )
            verdict = "built" if built else "already complete"
            logger.info(f"layer {layer_idx}: {verdict} in {time.time() - layer_started:.0f} s")
    finally:
        stop.set()
        ttnn.close_mesh_device(mesh)
    logger.info(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
