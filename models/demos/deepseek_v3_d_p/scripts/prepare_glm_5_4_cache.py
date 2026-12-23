# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the GLM-5.4 text prefill and MTP weights for an 8x4 Blackhole stage on the host.

From the tt-metal checkout, with its Python environment active:

    python -m models.demos.deepseek_v3_d_p.scripts.prepare_glm_5_4_cache \
        --checkpoint /path/to/GLM-5.4 --cache-root /path/to/GLM-5.4-Cache-prefill

Use an immutable local snapshot and a new cache location for each revision. The command opens a
mock Galaxy and publishes the mesh directory only after the runtime's completeness checks pass.
Serve with GLM54_HF_MODEL and PREFILL_TTNN_CACHE set to the same checkpoint and cache root.
"""

import argparse
import fcntl
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from loguru import logger


def source_generation(checkpoint: Path) -> dict:
    """Identify the generation of every input used by a local, resumable conversion."""
    index = checkpoint / "model.safetensors.index.json"
    files = {"config.json", index.name, *json.loads(index.read_text())["weight_map"].values()}
    generations = {}
    for name in sorted(files):
        stat = (checkpoint / name).stat()
        generations[name] = [stat.st_ino, stat.st_size, stat.st_ctime_ns]
    return {"version": 1, "checkpoint": str(checkpoint.resolve()), "files": generations}


def build_part(work: Path, name: str, writer: Callable[[Path], None]) -> None:
    """Commit a complete component directory so a retry can reuse it."""
    target = work / name
    if target.is_dir():
        logger.info("Reusing completed {}", name)
        return
    logger.info("Preparing {}", name)
    with tempfile.TemporaryDirectory(dir=work, prefix=".building-") as temporary:
        part = Path(temporary) / name
        part.mkdir()
        writer(part)
        part.rename(target)


def build(checkpoint_dir: Path, cache_root: Path) -> Path:
    import ttnn
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config, glm_5_4_hf_config
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping
    from models.demos.deepseek_v3_d_p.tt.mtp_prefill.mtp_config import MTPConfig
    from models.demos.deepseek_v3_d_p.tt.mtp_prefill.tt_mtp import TtFusedMTP, TtMTPPredictor
    from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import (
        MTP_CACHE_PREFIX,
        MTP_TENSOR_SUFFIXES,
        enable_mtp_indexer_slot,
    )
    from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
    from models.demos.deepseek_v3_d_p.tt.tt_lm_head import TtLMHead
    from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
    from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, mesh_cache_key

    checkpoint = GLM54Checkpoint(checkpoint_dir)
    config = glm_5_4_hf_config()
    for key in (
        "num_hidden_layers",
        "hidden_size",
        "vocab_size",
        "n_routed_experts",
        "first_k_dense_replace",
        "indexer_types",
    ):
        if checkpoint.config[key] != getattr(config, key):
            raise ValueError(f"Checkpoint {key} does not match the GLM-5.4 runtime")
    mtp_config = MTPConfig.from_hf_config(checkpoint.config)
    enable_mtp_indexer_slot(config, mtp_config.mtp_layer_idx)
    shape = (8, 4)
    destination = cache_root / "glm_5_4_bh_32dev" / mesh_cache_key(shape)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            raise FileExistsError(f"Cache destination {destination} already exists. Choose a new cache root.")
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
        try:
            if mesh.arch() != ttnn.Arch.BLACKHOLE or mesh.get_num_devices() != 32:
                raise ValueError("GLM-5.4 SC4 stages require a mock 32-chip Blackhole Galaxy")
            work = destination.parent / ("." + destination.name + ".incomplete")
            work.mkdir(exist_ok=True)
            generation = source_generation(checkpoint_dir)
            identity = work / "source.json"
            if identity.exists():
                if json.loads(identity.read_text()) != generation:
                    raise ValueError(f"Checkpoint changed since conversion began at {work}; use a new cache root")
            else:
                if any(work.iterdir()):
                    raise ValueError(f"Missing checkpoint identity in nonempty work directory {work}")
                identity.write_text(json.dumps(generation))

            def embedding_and_head(part: Path) -> None:
                embed = checkpoint.tensors({"weight": "model.language_model.embed_tokens.weight"})["weight"]
                TtParallelEmbedding.build_ttnn_cache(embed, config.vocab_size, config.hidden_size, mesh, part)
                del embed
                tail = checkpoint.tensors({"norm": "model.language_model.norm.weight", "head": "lm_head.weight"})
                TtDistributedRmsNorm.build_ttnn_cache(tail["norm"], config.hidden_size, mesh, part, "norm")
                TtLMHead.build_ttnn_cache(
                    tail["head"], config.vocab_size, config.hidden_size, mesh, part, is_column_parallel=True
                )

            def mtp_head(part: Path) -> None:
                prefix = f"model.language_model.layers.{mtp_config.mtp_layer_idx}."
                weights = checkpoint.tensors({alias: prefix + suffix for suffix, alias in MTP_TENSOR_SUFFIXES.items()})
                TtFusedMTP.build_ttnn_cache(weights, mtp_config, mesh, part)
                TtDistributedRmsNorm.build_ttnn_cache(
                    weights["shared_head_norm"], config.hidden_size, mesh, part, MTP_CACHE_PREFIX + ".shared_head_norm"
                )

            build_part(work, "embedding_and_head", embedding_and_head)
            build_part(work, "mtp_head", mtp_head)
            for idx in range(config.num_hidden_layers + 1):

                def write_layer(part: Path, layer_idx: int = idx) -> None:
                    TtPrefillBlock.build_ttnn_cache(
                        checkpoint.layer(layer_idx), layer_idx, part, mesh, config, GLM54Config
                    )

                build_part(work, f"layer_{idx}", write_layer)

            if generation != source_generation(checkpoint_dir):
                raise ValueError("Checkpoint changed during conversion; use a new cache root")
            # Hard links assemble the runtime's flat layout without duplicating the weight data.
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".publish-") as temporary:
                cache = Path(temporary) / destination.name
                mtp = cache / "mtp"
                mtp.mkdir(parents=True)
                for part in work.iterdir():
                    if not part.is_dir() or part.name.startswith("."):
                        continue
                    target = mtp if part.name in ("mtp_head", f"layer_{mtp_config.mtp_layer_idx}") else cache
                    for tensorbin in part.glob("*.tensorbin"):
                        os.link(tensorbin, target / tensorbin.name)
                local_experts = ExpertMapping.local_expert_count(config.n_routed_experts, mesh.get_num_devices())
                if not TtPrefillTransformer.check_cache_complete(
                    cache,
                    config.num_hidden_layers,
                    local_experts,
                    config.first_k_dense_replace,
                    model_cfg=GLM54Config,
                    mtp_levels=1,
                    hf_config=config,
                ):
                    raise RuntimeError("Incomplete GLM-5.4 trunk cache")
                init_checker(mtp)
                if not TtMTPPredictor.check_cache_complete(
                    mtp, mtp_config.mtp_layer_idx, experts_per_chip=local_experts, model_cfg=GLM54Config
                ):
                    raise RuntimeError("Incomplete GLM-5.4 MTP cache")
                shutil.copyfile(identity, cache / identity.name)
                cache.rename(destination)
            shutil.rmtree(work)
            logger.info("Published {}", destination)
        finally:
            ttnn.close_mesh_device(mesh)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    # Set before importing TTNN, so driver calls during discovery are also mocked.
    root = Path(__file__).resolve().parents[4]
    os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = str(
        root / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml"
    )
    build(args.checkpoint, args.cache_root)


if __name__ == "__main__":
    main()
