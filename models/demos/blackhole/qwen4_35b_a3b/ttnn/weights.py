# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-MODEL: lazy per-unit loader of the b2-wconv converter files onto ONE chip (manifest -> device tensors).

``<root>/<unit>/<tensor>/{manifest.json, chip<k>.tensorbin}``; unit = ``global`` | ``layerNN`` | ``mtpN``. ``chip`` = the mesh position k of
the TP4 design whose slice is wanted (replicated tensors: any chip holds the same bytes). Nothing is read until ``load``; a unit's tensors
are loaded only when its layer is built, so peak host RSS is one tensor (the experts, 83 MB bfp4) not the model.

Memory config at ``to_device`` follows the manifest ``device_memory`` tag (b2-wconv RESULT s6.6): ``dram_interleaved`` -> DRAM,
``dram_sharded_weight`` -> ``decode_matmul.dram_sharded_weight_memory_config`` (1 reader/bank, as b4-layer0's ``Lin``),
``moe_ring_dram_sharded`` -> ``moe_compute_utils.get_weight_mem_configs`` (the converter packs ring 8: asserted against the live chip).
The file is read with ``ttnn.load_tensor`` (host, already tiled/packed): there is no mmap-backed safetensors view anywhere in this path,
so the slow ``from_torch``-on-mmap case of b2-embhead does not occur. Tensors that need a torch view (PLE adapter) use ``Unit.torch``.

This module does NOT import ``convert.store`` (it forces the mock cluster descriptor): device processes read the manifests themselves.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.ttnn import page_cache

WEIGHTS_ROOT = Path(os.environ.get("QWEN4_WEIGHTS_ROOT", "/home/ttuser/ssinghal/qwen4_weights"))
EP4_RING = 8  # converter ring (live DRAM banks); asserted on load


def unit_names(cfg: Qwen4Config, *, mtp: bool = True) -> list[str]:
    """Converter units in the order the model needs them: global, layer00.., mtp0.. (``convert.recipes.units`` naming)."""
    out = ["global"] + [f"layer{i:02d}" for i in range(cfg.num_hidden_layers)]
    return out + ([f"mtp{j}" for j in range(cfg.mtp_layers)] if mtp else [])


class Unit:
    """One converter unit directory (host side only, no device)."""

    def __init__(self, unit: int | str, root: str | Path = WEIGHTS_ROOT):
        self.name = f"layer{unit:02d}" if isinstance(unit, int) else unit
        self.dir = Path(root) / self.name

    def names(self) -> list[str]:
        return sorted(p.name for p in self.dir.iterdir() if (p / "manifest.json").is_file())

    def entry(self, name: str) -> dict:
        return json.loads((self.dir / name / "manifest.json").read_text())

    def path(self, name: str, chip: int) -> Path:
        e = self.entry(name)
        k = str(chip)
        if k not in e["files"]:
            raise KeyError(f"{self.name}/{name} has no file for chip {chip} (chips {sorted(e['files'])})")
        return self.dir / name / e["files"][k]["file"]

    def host(self, name: str, chip: int = 0):
        """The HOST ttnn tensor of the file (no device needed)."""
        path = self.path(name, chip)
        host = ttnn.load_tensor(str(path))
        page_cache.note(
            path
        )  # QWEN4_DROP_WEIGHT_CACHE: dropped from the page cache by the model build once the host tensor is gone
        return host

    def torch(self, name: str, chip: int = 0):
        """Dequantized torch view of the file (what the device holds)."""
        return ttnn.to_torch(self.host(name, chip))

    def bytes_on_disk(self, chip: int = 0) -> int:
        return sum(self.entry(n)["files"][str(chip)]["bytes"] for n in self.names())


def _view4(host, shape):
    """Rank < 4 host tensor -> ``[1,..,1,*shape]`` (4-D, what the stock/fused programs take); rank >= 4 unchanged."""
    return host if len(shape) >= 4 else ttnn.reshape(host, (1,) * (4 - len(shape)) + tuple(shape))


class WeightLoader:
    """``load(unit, name)`` -> device tensor for chip slice ``chip`` on ``mesh`` (a 1x1 mesh, or the chip's member of the real mesh)."""

    def __init__(
        self, mesh, cfg: Qwen4Config, root: str | Path = WEIGHTS_ROOT, chip: int = 0, ep: int = 4, chips: int = 4
    ):
        self.mesh, self.cfg, self.root, self.chip = mesh, cfg, Path(root), chip
        self.ep, self.chips = ep, chips
        self._moe = None
        self.loaded: dict[str, int] = {}  # "unit/name" -> file bytes (for the capacity report)

    # ---- memory configs --------------------------------------------------------------------------------------------------
    def _moe_cfgs(self):
        if self._moe is None:
            from ttnn.experimental.moe_compute_utils import get_weight_core_shard_maps, get_weight_mem_configs

            lay = self.cfg.moe_layout(self.chips, self.ep)
            h, n = self.cfg.hidden_size, lay.inter_per_chip
            w01_map, w2_map, dram_crs = get_weight_core_shard_maps(self.mesh, h, n)
            ring = len(w01_map)
            if ring != EP4_RING:
                raise RuntimeError(f"live DRAM ring {ring} != converter ring {EP4_RING}: re-convert with --ring {ring}")
            w01, w2, _, _ = get_weight_mem_configs(
                1, lay.experts_per_group, h, n, w01_map, w2_map, dram_crs, has_bias=False
            )
            self._moe = (w01, w2)
        return self._moe

    def memory_config(self, entry: dict):
        tag = entry["device_memory"]
        if tag == "dram_interleaved":
            return ttnn.DRAM_MEMORY_CONFIG
        if tag == "dram_sharded_weight":
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import dm

            k, n = entry["shape"][-2:]
            return dm.dram_sharded_weight_memory_config(self.mesh, k, n)
        if tag == "moe_ring_dram_sharded":
            w01, w2 = self._moe_cfgs()
            if entry["meta"]["ring"] != EP4_RING:
                raise RuntimeError(f"{entry['tensor']}: converter ring {entry['meta']['ring']} != {EP4_RING}")
            return w01 if entry["meta"]["kind"] == "w0_w1" else w2
        raise ValueError(f"unknown device_memory tag {tag!r} for {entry['tensor']}")

    # ---- loading ---------------------------------------------------------------------------------------------------------
    def load(self, unit: Unit | str | int, name: str):
        u = unit if isinstance(unit, Unit) else Unit(unit, self.root)
        e = u.entry(name)
        shape = e["shape"]
        host = _view4(u.host(name, self.chip), shape)  # a [K, N] weight becomes [1,1,K,N]
        dev = ttnn.to_device(host, self.mesh, memory_config=self.memory_config(e))
        self.loaded[f"{u.name}/{name}"] = e["files"][str(self.chip)]["bytes"]
        return dev

    def load_unit(self, unit: Unit | str | int, names: list[str] | None = None) -> dict:
        u = unit if isinstance(unit, Unit) else Unit(unit, self.root)
        return {n: self.load(u, n) for n in (names if names is not None else u.names())}
