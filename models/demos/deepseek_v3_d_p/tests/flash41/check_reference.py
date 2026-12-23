# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check the fixed Flash SC1 reference fixture before reserving the Galaxy."""

import json
import os
from pathlib import Path

from safetensors import safe_open

from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint


def check_reference(chunk, roles):
    golden = chunk.parent
    ids = json.loads((golden / "metadata.json").read_text())["token_ids"]
    if chunk.name != "chunk_10" or not chunk.is_dir() or len(ids) != 56320:
        raise ValueError("Expected the last chunk of a 56,320-token reference")
    drift = json.loads((golden / "drift-s56320.json").read_text())
    for role in roles:
        layer = role.layer_id
        for suffix in ["", "_at_51200"] if not role.kv_only else [""]:
            expected = {}
            if not role.kv_only:
                expected["window_kv"] = [128, 512]
            if role.writes_compressed_kv and not suffix:
                n = 56320 // role.compress_ratio
                expected.update(compress_kv=[n, 512], index_k=[n, 128])
            with safe_open(golden / "kv_cache" / f"layer_{layer}{suffix}.safetensors", framework="pt") as f:
                for kind, shape in expected.items():
                    actual = f.get_slice(f"{kind}_cache_layer_{layer}").get_shape()
                    if actual != shape or "pcc" not in drift[f"state_{kind}_L{layer:02d}"]:
                        raise ValueError(f"Invalid reference {kind}, layer {layer}, suffix {suffix}")


if __name__ == "__main__":
    checkpoint = FlashCheckpoint(Path(os.environ["DSV41_HF"]))
    check_reference(Path(os.environ["DSV41_GOLDEN_CHUNK"]), checkpoint.roles)
