# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Pack the immutable Flash 1017 tables outside the device lock. No model data enters git."""
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from models.demos.deepseek_v41_flash_d_p.reference.weights import Checkpoint
from models.demos.deepseek_v41_flash_d_p.tt.engram_bfp8 import pack_into


def prepare(root: Path, cache: Path) -> None:
    ck = Checkpoint(str(root))
    cache.mkdir(parents=True, exist_ok=True)
    for layer, count in [(1, 384006168), (14, 384016682)]:
        dest = cache / f"1017-L{layer}.bin"
        if dest.exists() and dest.stat().st_size == count * 272:
            continue
        w, scale = [ck.view(f"layers.{layer}.engram.embed.{k}").view(torch.uint8) for k in ("weight", "scale")]
        assert w.shape == (count, 256) and scale.shape == (count, 8)
        tmp = dest.with_suffix(".part")
        block = 2**21
        out = np.empty((block, 272), dtype=np.uint8)
        with tmp.open("wb") as stream:
            for i in range(0, count, block):
                n = min(count - i, block)
                pack_into(w[i : i + n], scale[i : i + n], out[:n], 16)
                out[:n].tofile(stream)
                if i % (8 * block) == 0:
                    print(datetime.now(timezone.utc), layer, i + n, count, flush=True)
        tmp.replace(dest)


if __name__ == "__main__":
    prepare(Path(os.environ["W"]), Path(os.environ["C"]))
