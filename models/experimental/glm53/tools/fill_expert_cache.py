# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Fill the GLM-5.3 weight cache with MoE layers' routed experts, spread over worker processes.

The routed experts are nearly all of a MoE layer's weights (256 x 3 x 6144 x 2048 values, ~5.4 GB in bfloat4_b).
``GLM53MoE`` loads them through ``FusedExperts.from_cache``: one file per expert and part, already in the
``fused_experts`` layout, read straight into its ND-sharded DRAM spec (``tt/fused_expert_cache.py``). A missing file is
made from the checkpoint on the host during the stage build, one layer after another; this script writes them ahead of
time, layers in parallel. The layers' other weights are small and are still converted on the first stage build.

The files are the ones a stage of ``--tp`` chips reads: ``L{i}.experts.{e}.gate_up_fe.tp{N}d-1`` (chip ``q``: columns
``q I / N ..`` of gate.T and up.T, interleaved one 32-column tile at a time, ``[D, 2 I / N]``) and
``L{i}.experts.{e}.down_fe.tp{N}d0`` (rows ``q I / N ..`` of down.T, ``[I / N, D]``), for an ``8 x 1`` column stage
(``--tp 8``, the default) or a ``1 x 4`` row stage (``--tp 4``), as ``test_full_model_decode_demo`` builds them. Every
slice boundary is a multiple of 32, so each bfloat4_b tile packs the same 32 x 32 values as the device path's.

It runs on the host only. Packing bfloat4_b reads the L1 alignment from the HAL, which otherwise brings up the real
cluster in every worker, so the workers run tt-metal in mock mode (``TT_METAL_MOCK_CLUSTER_DESC_PATH``, a Wormhole
N150 unless already set) and never touch the Galaxy. Layers already cached are skipped. Each file is written to a
scratch directory inside the cache and renamed into place, so an interrupted run leaves no truncated entries.

A worker holds one layer's dequantized gate and up (~13 GB bf16) at a time, so ``--workers`` defaults to what the
available memory allows (~28 GB a worker), at most 16.

    python models/experimental/glm53/tools/fill_expert_cache.py --all-layers
    python models/experimental/glm53/tools/fill_expert_cache.py --layers 12 13 14 --tp 4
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

import torch
from loguru import logger

_ROOT = Path(__file__).resolve().parents[4]
_MOCK_CLUSTER_DESC = _ROOT / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/wormhole_N150.yaml"
_WORKER_GB = 28  # peak resident memory of one worker (one layer's gate + up in bf16, a shard, its packed copy)
_MESH = {4: (1, 4), 8: (8, 1)}  # TP -> the stage submesh test_full_model_decode_demo builds (row / column)


def _default_cache_dir() -> Path:
    return Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_pp"))


def _files(cache_dir: Path, layer: int, tp: int, E: int) -> list[str]:
    """Every per-expert file ``FusedExperts.from_cache`` reads for ``layer`` at ``tp``."""
    from models.experimental.glm53.tt.fused_expert_cache import fe_paths

    return [f for e in range(E) for f in fe_paths(cache_dir, f"L{layer}", e, tp)]


class _LayerWriter:
    """Writes one MoE layer's expert-sliced routed experts at ``tp``, laid out as ``GLM53MoE`` regathers them."""

    def __init__(self, snapshot: Path, cache_dir: Path, scratch: Path, tp: int):
        from models.experimental.glm53.reference.checkpoint import shard_headers
        from models.experimental.glm53.tt.config import Glm53Config

        self.snapshot, self.cache_dir, self.scratch, self.tp = snapshot, cache_dir, scratch, tp
        self.headers = shard_headers(snapshot)
        cfg = Glm53Config.from_json(snapshot)
        self.E, self.I, self.D = cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size
        assert self.I % (tp * 32) == 0, f"intermediate {self.I} is not a multiple of {tp} x 32"
        self.s = self.I // tp

    def _experts(self, layer: int, projs: tuple[str, ...]) -> dict[int, dict[str, torch.Tensor]]:
        """``{expert: {proj: weight}}`` for the ``projs`` of ``layer``'s routed experts (fp8 dequantized to bf16)."""
        from models.experimental.glm53.reference.checkpoint import load_layer_raw

        wanted = tuple(f".{p}.weight" for p in projs)
        raw = load_layer_raw(
            self.snapshot,
            layer,
            self.headers,
            name_filter=lambda n: n.startswith("mlp.experts.") and n.endswith(wanted),
        )
        per: dict[int, dict[str, torch.Tensor]] = {}
        for k, t in raw.items():
            _, _, e, proj, _ = k.split(".")  # mlp.experts.<e>.<proj>.weight
            per.setdefault(int(e), {})[proj] = t
        assert sorted(per) == list(range(self.E)), f"layer {layer}: expected experts 0..{self.E - 1}"
        return per

    def __call__(self, layer: int) -> float:
        from models.experimental.glm53.tt import fused_expert_cache as fec

        t0 = time.monotonic()
        mesh, scratch = _MESH[self.tp], str(self.scratch)
        paths = [fec.fe_paths(self.cache_dir, f"L{layer}", e, self.tp) for e in range(self.E)]
        per = self._experts(layer, ("gate_proj", "up_proj"))
        for e in range(self.E):
            shards = fec.gate_up_shards(per[e]["gate_proj"].t(), per[e]["up_proj"].t(), self.tp)
            fec.dump_atomic(fec.host_mesh_tensor(shards, mesh), paths[e][0], scratch)
        del per
        per = self._experts(layer, ("down_proj",))
        for e in range(self.E):
            fec.dump_atomic(
                fec.host_mesh_tensor(fec.down_shards(per[e]["down_proj"].t(), self.tp), mesh), paths[e][1], scratch
            )
        return time.monotonic() - t0


_writer = None


def _init_worker(snapshot: Path, cache_dir: Path, scratch: Path, tp: int, threads: int) -> None:
    global _writer
    torch.set_num_threads(threads)
    _writer = _LayerWriter(snapshot, cache_dir, scratch, tp)


def _fill(layer: int) -> tuple[int, float]:
    return layer, _writer(layer)


def _available_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 64.0


def fill_expert_cache(
    snapshot: Path | None = None,
    cache_dir: Path | None = None,
    *,
    layers: list[int] | None = None,
    tp: int = 8,
    workers: int | None = None,
    force: bool = False,
) -> int:
    """Write the per-expert fused-layout cache files of ``layers`` (default: every MoE layer) at ``tp``,
    skipping layers already cached. Returns how many layers were converted. Host only (mock cluster)."""
    from models.experimental.glm53.reference.checkpoint import default_snapshot_dir
    from models.experimental.glm53.tt.config import Glm53Config

    if tp not in _MESH:
        raise ValueError(f"tp {tp}: one of {sorted(_MESH)}")
    snapshot = Path(snapshot) if snapshot is not None else default_snapshot_dir()
    cache_dir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cfg = Glm53Config.from_json(snapshot)
    moe_layers = list(range(cfg.first_k_dense_replace, cfg.num_hidden_layers))
    if layers is None:
        layers = moe_layers
    bad = [i for i in layers if i not in moe_layers]
    if bad:
        raise ValueError(f"layers {bad} are not MoE layers ({moe_layers[0]}..{moe_layers[-1]})")
    todo = [
        i for i in layers if force or not all(os.path.isfile(f) for f in _files(cache_dir, i, tp, cfg.n_routed_experts))
    ]
    if workers is None:
        workers = max(1, min(16, int(_available_gb() // _WORKER_GB)))
    workers = max(1, min(workers, len(todo) or 1))
    logger.info(f"{len(todo)} of {len(layers)} MoE layers to convert into {cache_dir} (TP{tp}), {workers} workers")
    if not todo:
        return 0

    # Set only for the workers, which inherit it at spawn before importing ttnn; a caller that opens the real device
    # next must not keep it. TT_VISIBLE_DEVICES names real chips the mock cluster lacks: hidden, then put back.
    owned_mock = "TT_METAL_MOCK_CLUSTER_DESC_PATH" not in os.environ
    os.environ.setdefault("TT_METAL_MOCK_CLUSTER_DESC_PATH", str(_MOCK_CLUSTER_DESC))
    visible = os.environ.pop("TT_VISIBLE_DEVICES", None)
    scratch = None
    start = time.monotonic()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=".fill_expert_cache.", dir=cache_dir))
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(snapshot, cache_dir, scratch, tp, max(1, (os.cpu_count() or 1) // workers)),
        ) as pool:
            futures = [pool.submit(_fill, i) for i in todo]
            try:
                for n, future in enumerate(as_completed(futures), 1):
                    layer, dt = future.result()
                    logger.info(
                        f"{n}/{len(todo)}: layer {layer} in {dt:.0f} s ({time.monotonic() - start:.0f} s total)"
                    )
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        if owned_mock:
            os.environ.pop("TT_METAL_MOCK_CLUSTER_DESC_PATH", None)
        if visible is not None:
            os.environ["TT_VISIBLE_DEVICES"] = visible
    return len(todo)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--layers", type=int, nargs="+", help="MoE decoder layer ids")
    which.add_argument("--all-layers", action="store_true", help="every MoE layer of the checkpoint")
    parser.add_argument("--tp", type=int, default=8, choices=sorted(_MESH), help="chips of the stage (default 8)")
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: by available memory)")
    parser.add_argument(
        "--cache-dir", type=Path, default=None, help="default: $GLM_PP_CACHE or ~/.cache/ttnn/models/glm53_pp"
    )
    parser.add_argument("--snapshot", type=Path, default=None, help="checkpoint snapshot (default: the HF cache's)")
    parser.add_argument("--force", action="store_true", help="rewrite layers that are already cached")
    args = parser.parse_args()
    try:
        fill_expert_cache(
            args.snapshot,
            args.cache_dir,
            layers=None if args.all_layers else args.layers,
            tp=args.tp,
            workers=args.workers,
            force=args.force,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
