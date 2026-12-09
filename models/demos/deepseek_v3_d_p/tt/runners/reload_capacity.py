# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Capacity probe for the reload pipeline's resident alternative (Mode C): does a 36-layer Mistral Large 4 rank fit
one 4x4 tray half, two ranks per Galaxy?

Two steps, host before device:

* ``layer_specs`` (host only, no device): every tensor of a layer in the model's TTNN weight cache with its per-chip
  shard spec and bytes, read from the tensorbins (``ttnn.load_tensor`` maps the file; ``ttnn.get_device_tensors``
  gives the per-chip shards; a replicated tensor is stored once and occupies a full copy on every chip). The cache
  holds one layer of each kind; ``layer_kind`` maps every layer of the model onto one of them.
* ``allocate_rank`` (device): stand-in tensors of those shapes for a whole rank, allocated without data, then the
  rank's KV caches through the model's own cache constructors, and the DRAM view per bank (``dram_view``). The free
  space left is what the rank's forward-time buffers can use; the largest free block per bank bounds the largest of
  them.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import ttnn

_TILE_BYTES = {"DataType.BFLOAT8_B": 1088, "DataType.BFLOAT4_B": 576}
_ELEM_BYTES = {"DataType.BFLOAT16": 2, "DataType.FLOAT32": 4, "DataType.UINT32": 4, "DataType.UINT8": 1}
_FILE = re.compile(r"^(?P<stem>.+)_dtype_(?P<dtype>[A-Z0-9_]+)_layout_(?P<layout>[A-Z_]+)\.tensorbin$")


@dataclass(frozen=True)
class TensorSpec:
    """One cached tensor as one chip holds it."""

    name: str  # the stem with the layer index dropped (``mla.q_proj``, ``routed_expert.local_3_gate``)
    shape: tuple  # per-chip padded shape
    dtype: str
    layout: str
    bytes_per_chip: int


def shard_bytes(shape: tuple, dtype: str, layout: str) -> int:
    """Bytes of one chip's shard as stored: whole tiles for TILE layout (block-float formats per tile)."""
    *outer, h, w = shape
    n_outer = 1
    for d in outer:
        n_outer *= d
    if "TILE" in layout:
        tiles = n_outer * (-(-h // 32)) * (-(-w // 32))
        if dtype in _TILE_BYTES:
            return tiles * _TILE_BYTES[dtype]
        return tiles * 1024 * _ELEM_BYTES[dtype]
    if dtype in _TILE_BYTES:
        raise ValueError(f"{dtype} is a tile format, stored {layout}")
    return n_outer * h * w * _ELEM_BYTES[dtype]


def tensorbin_spec(path: Path, name: str) -> TensorSpec:
    host = ttnn.load_tensor(path)
    shard = ttnn.get_device_tensors(host)[0]
    shape = tuple(int(d) for d in shard.padded_shape)
    dtype, layout = str(shard.dtype), str(shard.layout)
    return TensorSpec(name, shape, dtype, layout, shard_bytes(shape, dtype, layout))


def layer_specs(cache: Path, layer: int) -> list:
    """Every cached tensor of ``layer`` (all of its files, the ``mla_repl.*`` replicas included: an upper bound by
    at most a few MB a layer, as a runtime loads one wkv_b variant or the other)."""
    specs = []
    prefix = f"layer_{layer}."
    for path in sorted(Path(cache).glob(f"{prefix}*.tensorbin")):
        m = _FILE.match(path.name)
        assert m, path.name
        specs.append(tensorbin_spec(path, m["stem"][len(prefix) :]))
    return specs


def global_specs(cache: Path, names=("embed_weight",)) -> list:
    out = []
    for name in names:
        (path,) = sorted(Path(cache).glob(f"{name}_dtype_*.tensorbin"))
        out.append(tensorbin_spec(path, name))
    return out


def layer_kind(config, layer: int) -> tuple:
    """What sets a layer's weight footprint: dense or MoE FFN, own indexer or the previous layer's indices, own KV
    branch or another layer's KV, NoPE (wider q). One cached layer of each kind measures every layer of it."""
    dense = layer < getattr(config, "first_k_dense_replace", 0)
    indexer_types = getattr(config, "indexer_types", None)
    full_indexer = indexer_types is None or indexer_types[layer] == "full"
    sources = getattr(config, "kv_source_layers", None)
    owns_kv = sources is None or sources[layer] == layer
    no_rope = getattr(config, "no_rope_layers", None)
    nope = no_rope is not None and not no_rope[layer]
    return ("dense" if dense else "moe", "indexer" if full_indexer else "shared", "kv" if owns_kv else "no_kv", nope)


def total_bytes(specs) -> int:
    return sum(s.bytes_per_chip for s in specs)


def kind_bytes(config, cache: Path, cached_layers) -> dict:
    """Per-chip bytes of each layer kind present among ``cached_layers``, measured from the cache."""
    out = {}
    for layer in cached_layers:
        out.setdefault(layer_kind(config, layer), (layer, total_bytes(layer_specs(cache, layer))))
    return out


def rank_weight_bytes(config, kinds: dict, layers: range, extra: int = 0) -> tuple:
    """(bytes, how) of a rank's layer weights per chip. A layer whose exact kind is not cached is charged as the
    closest cached kind that is at least as large (``_upper_kind``); ``how`` lists the substitutions."""
    total, how = extra, Counter()
    for layer in layers:
        kind = layer_kind(config, layer)
        src = kind if kind in kinds else _upper_kind(kind, kinds)
        total += kinds[src][1]
        how[(kind, kinds[src][0])] += 1
    return total, how


def _upper_kind(kind, kinds):
    """A cached kind that holds at least what ``kind`` holds: same FFN, own indexer and own KV (each a superset of the
    shared / no-KV variant), NoPE if this layer is NoPE (the wider q)."""
    ffn, idx, kv, nope = kind
    for cand in ((ffn, "indexer", "kv", nope), (ffn, "indexer", "kv", True)):
        if cand in kinds:
            return cand
    raise KeyError(f"no cached layer at least as large as {kind}; cached: {sorted(kinds)}")


def write_specs(path: Path, specs_by_key: dict) -> None:
    path.write_text(json.dumps({k: [asdict(s) for s in v] for k, v in specs_by_key.items()}, indent=1))


def read_specs(path: Path) -> dict:
    raw = json.loads(Path(path).read_text())
    return {
        k: [TensorSpec(s["name"], tuple(s["shape"]), s["dtype"], s["layout"], s["bytes_per_chip"]) for s in v]
        for k, v in raw.items()
    }


def main(argv=None) -> None:
    """Host step: per-chip specs of every cached layer kind and of the embedding, written as json for the device
    probe, and each 36-layer rank's weight bytes per chip."""
    import argparse

    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--layers", default="0,1,3,17,35,39")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    cfg = mistral_large_4_hf_config()
    out, kinds = {}, {}
    for layer in (int(x) for x in args.layers.split(",")):
        kind = layer_kind(cfg, layer)
        if kind in kinds:
            continue
        specs = layer_specs(args.cache, layer)
        kinds[kind] = (layer, total_bytes(specs))
        out[json.dumps(list(kind))] = specs
        groups = Counter()
        for s in specs:
            groups[s.name.split(".")[0] if not s.name.startswith("mla.indexer") else "mla.indexer"] += s.bytes_per_chip
        print(
            f"layer {layer} {kind}: {total_bytes(specs) / 2**20:.1f} MiB/chip "
            + ", ".join(f"{g} {b / 2**20:.1f}" for g, b in sorted(groups.items()))
        )
    out["globals"] = global_specs(args.cache)
    print(f"globals: {total_bytes(out['globals']) / 2**20:.1f} MiB/chip")
    for rank, layers in enumerate((range(0, 36), range(36, 72))):
        extra = total_bytes(out["globals"]) if rank == 0 else 0
        total, how = rank_weight_bytes(cfg, kinds, layers, extra)
        print(
            f"rank {rank} layers [{layers.start}, {layers.stop}): {total / 2**30:.2f} GiB/chip cached weights; charged as {dict(how)}"
        )
    write_specs(args.out, out)


if __name__ == "__main__":
    main()
