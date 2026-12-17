# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Build the Ergo prefill weight cache for a range of layers, without a galaxy.

Run it on a CPU host against the mock Blackhole galaxy, several processes in parallel over disjoint layer ranges:

    TT_METAL_MOCK_CLUSTER_DESC_PATH=$TT_METAL_HOME/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/\
blackhole_galaxy.yaml python models/demos/ergo_d_p/scripts/fill_weight_cache.py --first 1 --last 16

Every unit goes through the same ``ErgoModel`` build the galaxy runs, so the files are the ones a galaxy build would
write; a unit whose cache is already complete is skipped.
"""

import argparse
import time

from loguru import logger

import ttnn
from models.demos.ergo_d_p.tests.common import CACHE_ROOT, CHUNK_SIZE, DEVICE_PARAMS, MESH_SHAPE, MODEL_DIR
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.model import ErgoModel
from models.demos.gpt_oss_d_p.tt.ccl import CCLManager


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True, help="inclusive")
    ap.add_argument("--ends", action="store_true", help="also build the embedding and the head")
    ap.add_argument("--expert-dtype", default="bfloat4_b", choices=["bfloat4_b", "bfloat8_b"])
    args = ap.parse_args()
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    checkpoint = ErgoCheckpoint(MODEL_DIR)
    # The fused norms size their stats buffers from the fabric.
    ttnn.set_fabric_config(DEVICE_PARAMS["fabric_config"])
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE))
    try:
        ccl = CCLManager(mesh, num_links=1)
        if args.ends:
            ErgoModel(mesh, config, checkpoint, ccl, CHUNK_SIZE, CACHE_ROOT, layer_ids=[])
        for layer_idx in range(args.first, args.last + 1):
            t0 = time.time()
            ErgoModel(
                mesh,
                config,
                checkpoint,
                ccl,
                CHUNK_SIZE,
                CACHE_ROOT,
                layer_ids=[layer_idx],
                with_embedding=False,
                with_head=False,
                expert_dtype=getattr(ttnn, args.expert_dtype),
            )
            logger.info(f"[ergo-pf] layer {layer_idx} cache built in {time.time() - t0:.0f} s")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
