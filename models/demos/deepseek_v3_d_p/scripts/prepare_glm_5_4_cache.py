# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the GLM-5.4 text prefill and MTP weights for an 8x4 or 4x4 Blackhole stage on the host.

From the tt-metal checkout, with its Python environment active:

    python -m models.demos.deepseek_v3_d_p.scripts.prepare_glm_5_4_cache \
        --checkpoint /path/to/GLM-5.4 --cache-root /path/to/GLM-5.4-Cache-prefill

Use an immutable local snapshot and a new cache location for each revision. The command opens a
mock Galaxy and publishes the mesh directory only after the runtime's completeness checks pass.
Pass --mesh-shape 4x4 for the stages that take half a Galaxy.
Pass --workers 2 or 3 to prepare independent layers concurrently (allow about 30 GiB RAM per worker).
Serve with GLM54_HF_MODEL and PREFILL_TTNN_CACHE set to the same checkpoint and cache root.
"""

import argparse
import fcntl
import json
import multiprocessing
import os
import shutil
import signal
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing.reduction import DupFd
from pathlib import Path

from loguru import logger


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


def _write_layer(checkpoint, config, mesh, idx: int, part: Path) -> None:
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock

    TtPrefillBlock.build_ttnn_cache(checkpoint.layer(idx), idx, part, mesh, config, GLM54Config)


def _watch_publisher() -> None:
    """Exit even an idle pool process if its publishing parent is killed."""
    parent = multiprocessing.parent_process()

    def watch() -> None:
        parent.join()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _worker_layer(checkpoint_dir: Path, work: Path, idx: int, publisher_lock, shape: tuple[int, int]) -> None:
    """Spawned workers own their reader and mesh. Only the parent assembles and publishes."""
    import ttnn
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
    from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import enable_mtp_indexer_slot

    # SCM_RIGHTS duplicates the same open file description and hence the parent's flock.
    # An immediate retry cannot enter while a previous publisher's child can still rename a part.
    with os.fdopen(publisher_lock.detach(), "a"):
        checkpoint = GLM54Checkpoint(checkpoint_dir)
        config = glm_5_4_hf_config()
        enable_mtp_indexer_slot(config, config.num_hidden_layers)
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
        try:
            build_part(work, f"layer_{idx}", partial(_write_layer, checkpoint, config, mesh, idx))
        finally:
            ttnn.close_mesh_device(mesh)


def _parallel_layers(
    checkpoint_dir: Path, work: Path, pending: list[int], workers: int, lock_fd: int, shape: tuple[int, int]
) -> None:
    # Submit at most one layer per process at a time. A failure drains only the bounded active batch;
    # exiting the pool joins the children before the parent releases its publication lock.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_watch_publisher
    ) as pool:
        for start in range(0, len(pending), workers):
            futures = [
                pool.submit(_worker_layer, checkpoint_dir, work, idx, DupFd(lock_fd), shape)
                for idx in pending[start : start + workers]
            ]
            for job in futures:
                job.result()


def build(checkpoint_dir: Path, cache_root: Path, workers: int = 1, shape: tuple[int, int] = (8, 4)) -> Path:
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
    num_devices = shape[0] * shape[1]
    destination = cache_root / f"glm_5_4_bh_{num_devices}dev" / mesh_cache_key(shape)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            raise FileExistsError(f"Cache destination {destination} already exists. Choose a new cache root.")
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
        try:
            if mesh.arch() != ttnn.Arch.BLACKHOLE or mesh.get_num_devices() != num_devices:
                raise ValueError(f"GLM-5.4 stages need {num_devices} chips of a mock Blackhole Galaxy")
            work = destination.parent / ("." + destination.name + ".incomplete")
            work.mkdir(exist_ok=True)
            identity = work / "source.json"
            if identity.exists():
                generation = json.loads(identity.read_text())
                checkpoint.assert_generation(generation)
            else:
                if any(work.iterdir()):
                    raise ValueError(f"Missing checkpoint identity in nonempty work directory {work}")
                generation = checkpoint.generation()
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
            pending = [idx for idx in range(config.num_hidden_layers + 1) if not (work / f"layer_{idx}").is_dir()]
            if workers == 1:
                for idx in pending:
                    build_part(work, f"layer_{idx}", partial(_write_layer, checkpoint, config, mesh, idx))
            else:
                _parallel_layers(checkpoint_dir, work, pending, workers, lock.fileno(), shape)

            checkpoint.assert_generation(generation)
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
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1, help="concurrent layer conversions")
    parser.add_argument("--mesh-shape", choices=("8x4", "4x4"), default="8x4", help="chips of one stage (SP x TP)")
    args = parser.parse_args()
    # Set before importing TTNN, so driver calls during discovery are also mocked.
    root = Path(__file__).resolve().parents[4]
    os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = str(
        root / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml"
    )

    # Unwind the pool and join current writers on a scheduler cancellation, just as on Ctrl-C.
    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    build(args.checkpoint, args.cache_root, args.workers, tuple(map(int, args.mesh_shape.split("x"))))


if __name__ == "__main__":
    main()
