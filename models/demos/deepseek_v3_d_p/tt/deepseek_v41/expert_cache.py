# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Read the frozen Flash [N,K] MSE bank files selected by the checkpoint and native plan."""

import hashlib
import json
from pathlib import Path

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import EXPERTS, REVISION, FlashCheckpoint

MESH = (8, 4)
LOCAL = EXPERTS // 32

# Frozen 554541d aliases its pre-P1.7 filename only for this precise rotation layout.
_LAYOUT_KEY = "pe43c82f09b5"
_FILE_KEY = "d6c46dc980bc"
_PACKING = (
    "dram_banks",
    "gate_up_weight_slots",
    "column_groups_per_weight_slot",
    "gate_up_pairs_per_core",
    "units_per_core",
    "gate_up_k_blocks",
    "down_core_count",
    "down_columns_per_core",
    "down_first_columns",
    "down_weight_region_tiles",
)


def check_expert_layout(plan, dtype):
    if plan.get("weights_nk") is not True:
        raise ValueError("Frozen Flash expert banks require weights_nk=True")
    banks, cores = plan["dram_banks"], plan["down_core_count"]
    rotation = [[(core + k) % banks for k in range(banks)] for core in range(cores)]
    facts = tuple((key, repr(plan[key])) for key in _PACKING)
    digest = hashlib.sha1(repr((facts, "nk", str(dtype))).encode()).hexdigest()
    if not (
        dtype == ttnn.bfloat4_b
        and "p" + digest[:11] == _LAYOUT_KEY
        and [list(row) for row in plan["down_bank_patterns"]] == rotation
        and list(plan["down_weight_region_bases"]) == list(range(cores))
        and plan["down_weight_regions_per_bank"] == cores
    ):
        raise ValueError("Native expert packing differs from frozen Flash MSE bank files")


def expert_cache(checkpoint: FlashCheckpoint, cache: Path, layer: int) -> tuple[Path, Path]:
    """Match DJ's tensor metadata fingerprint before allowing the two [N,K] bank files."""
    if checkpoint.identity["revision"] != REVISION:
        raise ValueError("Unexpected Flash checkpoint revision")
    mapping = json.loads((checkpoint.root / "model.safetensors.index.json").read_bytes())["weight_map"]
    headers = {}
    digest = hashlib.sha1()
    dtype = {"I8": "torch.int8", "F8_E8M0": "torch.float8_e8m0fnu"}
    for expert in range(EXPERTS):
        for proj in ("w1", "w3", "w2"):
            for part in ("weight", "scale"):
                name = f"layers.{layer}.ffn.experts.{expert}.{proj}.{part}"
                filename = mapping[name]
                if filename not in headers:
                    with (checkpoint.root / filename).open("rb") as stream:
                        length = int.from_bytes(stream.read(8), "little")
                        headers[filename] = (json.loads(stream.read(length)), length + 8)
                header, base = headers[filename]
                tensor = header[name]
                start, end = tensor["data_offsets"]
                record = (name, Path(filename).name, dtype[tensor["dtype"]], tensor["shape"], base + start, end - start)
                digest.update(repr(record).encode())
    root = Path(cache) / f"experts-{REVISION[:12]}" / "8x4"
    prefix = f"L{layer:02d}.bfp4_mse.{digest.hexdigest()[:12]}.moe_blk.{_FILE_KEY}"
    gate_up, down = (root / f"{prefix}.{name}.tensorbin" for name in ("w_gu", "w_d"))
    for path in (gate_up, down):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing frozen Flash routed expert weights: {path}")
    return gate_up, down
