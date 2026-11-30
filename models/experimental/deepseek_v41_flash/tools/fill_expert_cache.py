# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Fill the weight cache with decoder layers' routed experts, spread over worker processes.

The routed experts are nearly all of a layer's weights (384 x 3 x 5120 x 2304 values, against ~0.3 B
for the attention, shared expert, router, hyper-connections and Engram ``wkv``), and
``DeepSeekV41PreloadedExperts`` converts them one after another. This script writes the same
``layers.N.ffn.experts.E.{gate_up,down}_fused.tp4`` files ahead of time, so the TP4 decoder-layer
test loads every expert from the cache. The layer's other weights are small and are still converted
on the test's first run.

It runs on the host only. Packing bfloat4_b / bfloat8_b reads the L1 alignment from the HAL, which
otherwise brings up the real cluster in every worker, so the workers run tt-metal in mock mode
(``TT_METAL_MOCK_CLUSTER_DESC_PATH``, a Blackhole P150 unless already set) and never touch the
card. Experts already cached are skipped. Each file is written to a scratch directory inside the
cache and renamed into place, so an interrupted run leaves no truncated entries.

``--model-dir`` chooses the checkpoint and the cache subdirectory it is written under. A HuggingFace
``models--*`` checkout and a ``snapshots/<hash>`` inside it share that subdirectory, the same one the
server reads. The default checkpoint keeps ``../cache/models--deepseek-ai--DeepSeek-V4.1-Flash-1017``.

The files are the ones experts built for a 1x4 mesh read, one per expert and part holding all four
ranks' shards. ``--tp-size N`` writes a 1xN mesh's instead, and ``--tp-size 1`` the single-chip
files ``test_moe.py`` and the TP1 decoder-layer test read. A file records its mesh's shape, so a TP
mesh of several rows needs ``--mesh-rows``: ``--tp-size 12 --mesh-rows 3`` for the persistent MoE's 3x4. By default the gate_up is the K-split one
(``gate_up_fused.tp4.k4``) that the model's experts read (``balance_dram_banks``, on by default, for both
decode and prefill); ``--no-balance-dram-banks`` writes the whole-K files the block tests build with
``balance_dram_banks=False``. Down is the same file either way.

    python models/experimental/deepseek_v41_flash/tools/fill_expert_cache.py --layers 20 21 24
    python models/experimental/deepseek_v41_flash/tools/fill_expert_cache.py --layers 1 2 --tp-size 1 --no-balance-dram-banks
    python models/experimental/deepseek_v41_flash/tools/fill_expert_cache.py --all-layers
    python models/experimental/deepseek_v41_flash/tools/fill_expert_cache.py --all-layers --tp-size 12 --mesh-rows 3
    python models/experimental/deepseek_v41_flash/tools/fill_expert_cache.py --dspark
"""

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

import ttnn
from models.experimental.deepseek_v41_flash.tt.config import (
    DEFAULT_MODEL_DIR,
    cache_model_name,
    dspark_expert_provider,
    expert_provider,
    load_config,
)
from models.experimental.deepseek_v41_flash.tt.decode.moe import fused_experts_config, padded_expert_provider
from models.experimental.deepseek_v4_flash.tt.decode.moe import (
    _FUSED_TILE,
    _fused_nd_dram_config,
    _gate_up_k_shards,
    _interleave_gate_up,
    _interleave_gate_up_tp,
    _load_fused_weight,
    _swiglu_cols_per_core,
)
from models.experimental.deepseek_v4_flash.tt.weight_cache import WeightCache
from models.experimental.deepseek_v4_flash.tt.weight_loader import DeepseekV4WeightLoader, resolve_snapshot_dir

_MOCK_CLUSTER_DESC = (
    Path(__file__).resolve().parents[4]
    / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
)


def _layout(config, tp_size: int, balance_dram_banks: bool):
    """``(padded I, local I, swiglu_cols, k_shards, sys_cfg)`` as ``DeepSeekV41PreloadedExperts`` lays a
    rank's experts out at ``tp_size``."""
    fused_config, sys_cfg = fused_experts_config(config, tp_size=tp_size)
    padded = fused_config.moe_intermediate_size
    local = padded // tp_size
    swiglu_cols = _swiglu_cols_per_core(local, sys_cfg.moe.fused_num_cores)
    k_shards = (
        _gate_up_k_shards(local // swiglu_cols, config.hidden_size // _FUSED_TILE, sys_cfg.moe.fused_dram_banks)
        if balance_dram_banks
        else 1
    )
    return padded, local, swiglu_cols, k_shards, sys_cfg


def _part_names(tp_size: int, k_shards: int) -> tuple[str, str]:
    """The gate_up / down cache-name suffixes after ``experts.E.``, as the experts' constructor names them."""
    tp_tag = f".tp{tp_size}" if tp_size > 1 else ""
    k_tag = f".k{k_shards}" if k_shards > 1 else ""
    return f"gate_up_fused{tp_tag}{k_tag}", f"down_fused{tp_tag}"


class _ExpertWriter:
    """Writes routed experts into the cache files ``DeepSeekV41PreloadedExperts`` reads, converted
    the way its constructor converts them at ``tp_size`` and ``balance_dram_banks``."""

    def __init__(
        self,
        snapshot: Path,
        dtype: ttnn.DataType,
        cache_dir: str,
        scratch: str,
        tp_size: int,
        mesh_rows: int,
        balance_dram_banks: bool,
    ):
        self.config = load_config(snapshot)
        self.loader = DeepseekV4WeightLoader(snapshot)
        self.dtype = dtype
        self.cache = WeightCache(cache_dir)
        self.scratch = scratch
        self.tp_size = tp_size
        self.padded, local, self.swiglu_cols, k_shards, sys_cfg = _layout(self.config, tp_size, balance_dram_banks)
        self.parts = _part_names(tp_size, k_shards)
        hidden, num_cores, banks = self.config.hidden_size, sys_cfg.moe.fused_num_cores, sys_cfg.moe.fused_dram_banks
        self.gate_up_nd = _fused_nd_dram_config(hidden // k_shards, 2 * local, 2 * self.swiglu_cols, banks)
        self.down_nd = _fused_nd_dram_config(local, hidden, hidden // num_cores, banks)
        self.gate_up_mapper = self.down_mapper = None
        if tp_size > 1:
            # The shards ``ShardTensorToMesh`` cuts for a mesh_rows x (TP / mesh_rows) mesh, built without one.
            self.gate_up_mapper, self.down_mapper = (
                ttnn.create_mesh_mapper(
                    ttnn.MeshShape(mesh_rows, tp_size // mesh_rows),
                    ttnn.MeshMapperConfig([ttnn.PlacementShard(dim)], ttnn.MeshShape([tp_size])),
                )
                for dim in (1, 0)
            )

    def __call__(self, group: str, e: int) -> None:
        """Convert expert ``e`` of ``group``: ``layers.N`` (decoder layer N) or ``mtp.S`` (DSpark stage S)."""
        kind, index = group.split(".")
        source = (expert_provider if kind == "layers" else dspark_expert_provider)(self.loader, int(index))
        provider = padded_expert_provider(source, self.config.moe_intermediate_size, self.padded)
        gate_up, down = provider(e)
        if self.tp_size > 1:
            gate_up = _interleave_gate_up_tp(gate_up, self.tp_size, self.swiglu_cols)
        else:
            gate_up = _interleave_gate_up(gate_up.t().contiguous(), self.swiglu_cols)
        gate_up_part, down_part = self.parts
        self._write(group, f"experts.{e}.{gate_up_part}", gate_up, self.gate_up_nd, self.gate_up_mapper)
        self._write(group, f"experts.{e}.{down_part}", down.t().contiguous(), self.down_nd, self.down_mapper)

    def _write(self, group: str, name: str, weight: torch.Tensor, nd_config: ttnn.MemoryConfig, mapper) -> None:
        scratch_file = os.path.join(self.scratch, f"{group}.ffn.{name}")
        _load_fused_weight(weight, None, nd_config, cache_file_name=scratch_file, dtype=self.dtype, mesh_mapper=mapper)
        suffix = f"_dtype_{self.dtype.name}_layout_{ttnn.TILE_LAYOUT.name}.tensorbin"
        os.replace(scratch_file + suffix, self.cache.sub(f"{group}.ffn").file(name) + suffix)


_writer = None


def _init_worker(
    snapshot: Path,
    dtype_name: str,
    cache_dir: str,
    scratch: str,
    threads: int,
    tp_size: int,
    mesh_rows: int,
    balance_dram_banks: bool,
) -> None:
    global _writer
    torch.set_num_threads(threads)
    _writer = _ExpertWriter(
        snapshot, getattr(ttnn, dtype_name), cache_dir, scratch, tp_size, mesh_rows, balance_dram_banks
    )


def _fill(group: str, e: int) -> None:
    _writer(group, e)


def fill_expert_cache(
    model_dir,
    cache_dir: str,
    *,
    layers: list[int] | None = None,
    all_layers: bool = False,
    dspark: bool = False,
    workers: int | None = None,
    dtype: str = "bfloat4_b",
    tp_size: int = 4,
    mesh_rows: int = 1,
    balance_dram_banks: bool = True,
    force: bool = False,
) -> int:
    """Write the routed-expert cache files ``DeepSeekV41PreloadedExperts`` reads, skipping ones already there.

    ``cache_dir`` is the checkpoint's own directory (``<root>/<cache_model_name>``), not the cache root.
    Returns how many experts were converted. Host only: workers pack tiles against a mock cluster and never
    open the device. The mock-cluster env is set for those workers and removed again afterwards, so a caller
    that opens the real device next (the server) is not left on the mock cluster.
    """
    if tp_size % mesh_rows != 0:
        raise ValueError(f"mesh_rows {mesh_rows} does not divide tp_size {tp_size}")
    if workers is None:
        workers = min(32, os.cpu_count() or 1)
    snapshot = resolve_snapshot_dir(Path(model_dir).expanduser())
    config = load_config(snapshot)
    if dspark:
        groups = {f"mtp.{s}": config.dspark_n_routed_experts for s in range(config.num_nextn_predict_layers)}
    else:
        if all_layers or not layers:
            layers = list(range(config.num_hidden_layers))
        bad = [i for i in layers if not 0 <= i < config.num_hidden_layers]
        if bad:
            raise ValueError(f"layers {bad} outside [0, {config.num_hidden_layers})")
        groups = {f"layers.{i}": config.num_local_experts for i in layers}
    tt_dtype = getattr(ttnn, dtype)
    cache = WeightCache(cache_dir)
    k_shards = _layout(config, tp_size, balance_dram_banks)[3]
    if balance_dram_banks and k_shards == 1:
        logger.warning(f"TP{tp_size}'s gate_up already covers every DRAM bank; writing the whole-K files")
    parts = _part_names(tp_size, k_shards)
    todo = [
        (group, e)
        for group, count in groups.items()
        for e in range(count)
        if force or not all(cache.sub(f"{group}.ffn").hit(f"experts.{e}.{p}", tt_dtype) for p in parts)
    ]
    total = sum(groups.values())
    logger.info(f"{len(todo)} of {total} experts to convert into {cache_dir} ({', '.join(parts)}), {workers} workers")
    if not todo:
        return 0

    # Set only for the workers. They inherit it at spawn, before importing ttnn; the caller must not keep it,
    # or its own later device open comes up as the mock cluster.
    owned_mock = "TT_METAL_MOCK_CLUSTER_DESC_PATH" not in os.environ
    os.environ.setdefault("TT_METAL_MOCK_CLUSTER_DESC_PATH", str(_MOCK_CLUSTER_DESC))
    # A tt-run rank's TT_VISIBLE_DEVICES names chips of the real cluster, which the mock one lacks ("Invalid chip ID in
    # TT_VISIBLE_DEVICES"): hidden from the workers, put back for the caller.
    visible = os.environ.pop("TT_VISIBLE_DEVICES", None)
    scratch = None
    start = time.monotonic()
    try:
        os.makedirs(cache_dir, exist_ok=True)
        scratch = tempfile.mkdtemp(prefix=".fill_expert_cache.", dir=cache_dir)
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(
                snapshot,
                dtype,
                cache_dir,
                scratch,
                max(1, (os.cpu_count() or 1) // workers),
                tp_size,
                mesh_rows,
                balance_dram_banks,
            ),
        ) as pool:
            futures = [pool.submit(_fill, group, e) for group, e in todo]
            try:
                for n, future in enumerate(as_completed(futures), 1):
                    future.result()
                    if n % 64 == 0 or n == len(todo):
                        logger.info(f"{n}/{len(todo)} experts, {time.monotonic() - start:.0f} s")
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
    layers = parser.add_mutually_exclusive_group(required=True)
    layers.add_argument("--layers", type=int, nargs="+", help="decoder layer ids")
    layers.add_argument("--all-layers", action="store_true", help="every decoder layer of the checkpoint")
    layers.add_argument("--dspark", action="store_true", help="the DSpark drafter's stages (mtp.*)")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1), help="worker processes")
    parser.add_argument("--dtype", default="bfloat4_b", help="ttnn dtype of the experts, as the test builds them")
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="directory to write (default: $DEEPSEEK_V4_CACHE_DIR or ../cache, plus the checkpoint's cache name)",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--tp-size", type=int, default=4, help="TP ranks of the mesh the experts are built for")
    parser.add_argument("--mesh-rows", type=int, default=1, help="rows of that mesh, which spans tp-size chips")
    parser.add_argument(
        "--balance-dram-banks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="K-split gate_up shards over every DRAM bank, as the model's experts read them (default)",
    )
    parser.add_argument("--force", action="store_true", help="rewrite experts that are already cached")
    args = parser.parse_args()
    cache_dir = args.cache_dir
    if cache_dir is None:
        root = os.environ.get("DEEPSEEK_V4_CACHE_DIR", "../cache")
        cache_dir = os.path.join(root, cache_model_name(args.model_dir))
    try:
        fill_expert_cache(
            args.model_dir,
            cache_dir,
            layers=None if args.all_layers or args.dspark else args.layers,
            all_layers=args.all_layers,
            dspark=args.dspark,
            workers=args.workers,
            dtype=args.dtype,
            tp_size=args.tp_size,
            mesh_rows=args.mesh_rows,
            balance_dram_banks=args.balance_dram_banks,
            force=args.force,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
