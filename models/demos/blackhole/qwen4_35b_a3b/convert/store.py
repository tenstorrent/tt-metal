# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Per-chip ``.tensorbin`` store, written and read WITHOUT a device.

``<root>/<unit>/<tensor>/chip<k>.tensorbin`` + ``<root>/<unit>/<tensor>/manifest.json`` (the commit marker: written last,
atomically, so a killed run resumes at the first tensor whose manifest is missing or stale).

Host-only: ``ttnn.from_torch(host tensor, dtype, layout)`` + ``ttnn.dump_tensor`` need no device, but the BFP tile
packers still construct tt-metal's ``MetalContext`` (for the L1 alignment). ``TT_METAL_MOCK_CLUSTER_DESC_PATH`` turns that
context into a mock one, so this process never opens ``/dev/tenstorrent*`` (checked once with ``strace``, see RESULT.md);
it is forced on before ``import ttnn`` and re-checked at every write.

Loading on a device: ``host = ttnn.load_tensor(path)`` gives a HOST tensor (any device memory config such as the DRAM-sharded
weight layout is applied by ``ttnn.to_device(host, device, memory_config=...)`` at load time, because the bank layout is a
property of the chip, not of the bytes), ``ttnn.from_host_shards([host_chip0, ..., host_chip3], mesh_shape)`` builds the
per-chip-different mesh tensor.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

_MOCK = (
    Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
    / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
)
os.environ.setdefault("TT_METAL_MOCK_CLUSTER_DESC_PATH", str(_MOCK))

import ttnn  # noqa: E402  (after the mock cluster descriptor is in the environment)

FORMAT = 1
CHIPS = 4
DTYPES = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
TORCH_IN = {"bf16": torch.bfloat16, "fp32": torch.float32, "bfp8": torch.bfloat16, "bfp4": torch.bfloat16}
LAYOUTS = {"tile": ttnn.TILE_LAYOUT, "row_major": ttnn.ROW_MAJOR_LAYOUT}
# max |dequantized - source| / (max |source| of the aligned 16-element group along the last dim), measured on the host packers
GROUP = 16
QUANT_BOUND = {"bf16": 0.0, "fp32": 0.0, "bfp8": 2.0**-7, "bfp4": 2.0**-3}


@dataclass
class Out:
    """One tensor a recipe produces. ``tensor`` = one torch tensor (replicated on every chip) or ``{chip: tensor}``."""

    name: str
    tensor: torch.Tensor | dict[int, torch.Tensor]
    dtype: str
    ttnn_layout: str = "tile"
    sources: tuple[str, ...] = ()
    meta: dict = field(default_factory=dict)
    # how the consumer should place the host tensor on a chip (a property of the chip, so not part of the bytes):
    # dram_sharded_weight = decode_matmul.dram_sharded_weight_memory_config(device, K, N); moe_ring_dram_sharded =
    # ttnn.experimental.moe_compute_utils.get_weight_mem_configs; dram_interleaved = default
    device_memory: str = "dram_interleaved"

    @property
    def replicated(self) -> bool:
        return isinstance(self.tensor, torch.Tensor)

    def per_chip(self, chips: int = CHIPS) -> dict[int, torch.Tensor]:
        return {c: self.tensor for c in range(chips)} if self.replicated else dict(self.tensor)


def assert_host_only() -> None:
    if not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        raise RuntimeError(
            "TT_METAL_MOCK_CLUSTER_DESC_PATH is unset: refusing to build tensors where a device may be opened"
        )


def to_host(tensor: torch.Tensor, dtype: str, layout: str):
    assert_host_only()
    if tensor.dtype != TORCH_IN[dtype]:
        tensor = tensor.to(TORCH_IN[dtype])
    return ttnn.from_torch(tensor.contiguous(), dtype=DTYPES[dtype], layout=LAYOUTS[layout])


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _payload_bytes(path: Path) -> int:
    with open(path, "rb") as stream:
        header = int.from_bytes(stream.read(8), "little")
    return path.stat().st_size - 8 - header


def _atomic_json(path: Path, document: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=1, sort_keys=True))
    os.replace(tmp, path)


def chip_path(unit_dir: Path, name: str, chip: int) -> Path:
    return unit_dir / name / f"chip{chip}.tensorbin"


def manifest_path(unit_dir: Path, name: str) -> Path:
    return unit_dir / name / "manifest.json"


def write_out(unit_dir: Path, out: Out, identity: dict, chips: int = CHIPS, *, roundtrip: bool = True) -> dict:
    """Write every chip file of ``out`` then its manifest; returns the manifest entry. ``roundtrip``: reload each file and
    require the dequantized tensor to equal the in-memory host tensor bit for bit."""

    start = time.time()
    directory = unit_dir / out.name
    directory.mkdir(parents=True, exist_ok=True)
    per_chip = out.per_chip(chips)
    if sorted(per_chip) != list(range(chips)):
        raise ValueError(f"{out.name}: tensors for chips {sorted(per_chip)}, need 0..{chips - 1}")
    files, hashes, host_shape = {}, {}, None
    for chip, tensor in sorted(per_chip.items()):
        final = chip_path(unit_dir, out.name, chip)
        tmp = final.with_name(f"chip{chip}.tmp.tensorbin")  # ttnn insists on the .tensorbin extension
        if out.replicated and chip > 0:  # one file, hard-linked: the bytes are identical by construction
            if tmp.exists():
                tmp.unlink()  # our own leftover from a killed run
            os.link(chip_path(unit_dir, out.name, 0), tmp)
            os.replace(tmp, final)
            files[str(chip)] = {**files["0"], "file": final.name, "hardlink_of": "chip0.tensorbin"}
            continue
        host = to_host(tensor, out.dtype, out.ttnn_layout)
        host_shape = tuple(host.shape)
        ttnn.dump_tensor(tmp, host)
        os.replace(tmp, final)
        if roundtrip:
            same = torch.equal(ttnn.to_torch(ttnn.load_tensor(final)), ttnn.to_torch(host))
            if not same:
                raise RuntimeError(f"{final}: load-back differs from the in-memory host tensor")
        del host
        digest = sha256_file(final)
        hashes[chip] = digest
        files[str(chip)] = {
            "file": final.name,
            "bytes": final.stat().st_size,
            "payload_bytes": _payload_bytes(final),
            "sha256": digest,
        }
    entry = {
        "format": FORMAT,
        **identity,
        "tensor": out.name,
        "dtype": out.dtype,
        "ttnn_layout": out.ttnn_layout,
        "shape": list(host_shape),
        "chips": chips,
        "replicated": out.replicated,
        "sources": list(out.sources),
        "meta": out.meta,
        "device_memory": out.device_memory,
        "files": files,
        "disk_bytes": sum(f["bytes"] for k, f in files.items() if "hardlink_of" not in f),
        "secs": round(time.time() - start, 3),
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _atomic_json(manifest_path(unit_dir, out.name), entry)
    return entry


def read_entry(unit_dir: Path, name: str) -> dict | None:
    path = manifest_path(unit_dir, name)
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def entry_ok(unit_dir: Path, name: str, identity: dict, *, verify: bool = False) -> bool:
    """True when the manifest matches ``identity`` (recipe, version, layout, flags, ckpt) and every file is intact."""

    entry = read_entry(unit_dir, name)
    if entry is None or entry.get("format") != FORMAT or any(entry.get(k) != v for k, v in identity.items()):
        return False
    for chip, info in entry["files"].items():
        path = unit_dir / name / info["file"]
        if not path.is_file() or path.stat().st_size != info["bytes"]:
            return False
        if verify and sha256_file(path) != info["sha256"]:
            return False
    return True


def load_chips(unit_dir: Path, name: str, *, verify: bool = False) -> dict[int, "ttnn.Tensor"]:
    """HOST ttnn tensors of every chip (``ttnn.load_tensor`` without a device)."""

    assert_host_only()
    entry = read_entry(unit_dir, name)
    if entry is None:
        raise FileNotFoundError(f"no manifest for {unit_dir / name}")
    out = {}
    for chip, info in sorted(entry["files"].items(), key=lambda kv: int(kv[0])):
        path = unit_dir / name / info["file"]
        if verify and sha256_file(path) != info["sha256"]:
            raise ValueError(f"sha256 mismatch: {path}")
        out[int(chip)] = ttnn.load_tensor(path)
    return out


def load_torch(unit_dir: Path, name: str, *, verify: bool = False) -> dict[int, torch.Tensor]:
    """Dequantized torch view of every chip's file (float32 for bfp dtypes, the stored dtype otherwise)."""

    return {c: ttnn.to_torch(t) for c, t in load_chips(unit_dir, name, verify=verify).items()}


def load_mesh_host(unit_dir: Path, name: str, mesh_shape=(1, CHIPS)):
    """One HOST tensor whose shard ``k`` is chip ``k``'s file (``ttnn.from_host_shards``); the consumer then does
    ``ttnn.to_device(t, mesh_device, memory_config=...)``. Replicated tensors give 4 identical shards (hard-linked files).
    """

    chips = load_chips(unit_dir, name)
    return ttnn.from_host_shards([chips[c] for c in sorted(chips)], ttnn.MeshShape(*mesh_shape))
