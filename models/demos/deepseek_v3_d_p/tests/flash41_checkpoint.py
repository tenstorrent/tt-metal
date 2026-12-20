# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Guard the native Flash 1017 reference against a different checkpoint with identical shard metadata."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

REVISION = "5254448103b6254fc646dacbca1cbbf20e9216c1"
# Small content sentinels from the calibration checkpoint. These distinguish
# the known revision collision, but do not authenticate the complete model.
_SENTINELS = {
    "layers.1.hc_attn_scale": "c64ba77478e3624fe91a69b078839ff2accb8e6b4abb2e843b82a8857a8f8ae9",
    "layers.0.ffn.experts.0.w1.weight": "84c55fa21fcbf91d97372c49ab1556220d50fd613219b9fe975da493e071d9a4",
}


def check_flash_reference(root: Path) -> None:
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    for name, digest in _SENTINELS.items():
        with safe_open(root / index[name], framework="pt") as shard:
            data = shard.get_tensor(name).view(torch.uint8).contiguous().numpy()
            actual = hashlib.sha256(data).hexdigest()
            if actual != digest:
                raise ValueError(f"{name} differs from the Flash reference at {REVISION}, got SHA-256 {actual}")


if __name__ == "__main__":
    import sys

    check_flash_reference(Path(sys.argv[1]))
    print(f"Flash reference sentinels match {REVISION}")
