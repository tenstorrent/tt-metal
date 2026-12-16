# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Local continuation at the final pair of a native prefill chunk.

Compare FP32 mHC and BF16 local sublayers (BFP4 compressed KV and index scoring)
to Frozen native FP32 taps. The replay supplies looked-up Engram rows, runs no
network transport, and does not emulate native FP8 activation round trips.
"""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from models.demos.deepseek_v3_d_p.tests.v4.dsv41_replay import compare_taps, load_taps
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_block import TtV41LocalBlock
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import WINDOW_SIZE


@pytest.mark.parametrize("layer", [0, 1, 2, 3, 14, 20])
def test_local_block(device, layer: int) -> None:
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK and DSV41_HF for local continuation")
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    size = json.loads((chunk.parent / "manifest.json").read_text())["chunk"]
    offset = size - 2
    start = int(chunk.name.removeprefix("chunk_")) * size + offset

    def tap(name: str, source: int = layer) -> torch.Tensor:
        return load_taps(chunk, source, name, start=offset, stop=size)[name]

    inputs = {}
    expected = {}
    if layer != 20:
        inputs["window"] = load_taps(chunk, layer, "kv", start=offset - WINDOW_SIZE + 1, stop=offset)["kv"]
        expected.update(window=tap("kv"), hidden=tap("out")[:, :-4], pre=tap("out")[:, -4:])
    if layer in (1, 14):
        inputs["engram_rows"] = tap("engram_rows")
    if layer in (2, 3, 14):
        # A reader consumes the source's already completed pair and selection.
        # An owner gets only the strict prefix, so it must add its own pair.
        source = 2 if layer == 3 else layer
        with safe_open(chunk.parent / f"kv_cache/layer_{source}.safetensors", framework="pt") as cache:
            stop = start // 2 + int(layer == 3)
            inputs["compressed"] = cache.get_slice(f"compress_kv_cache_layer_{source}")[:stop]
            if layer == 3:
                inputs["selected"] = tap("topk", source)
            else:
                inputs["keys"] = cache.get_slice(f"index_k_cache_layer_{source}")[:stop]
    if layer in (2, 14, 20):
        expected["compressed"], expected["keys"] = tap("compressed").split((512, 128), dim=1)

    block = TtV41LocalBlock(device, Path(os.environ["DSV41_HF"]), layer)
    result = block.forward(*tap("in").split((20480, 4), dim=1), start=start, **inputs)
    if layer in (2, 14):
        # BF16 scores with BFP4 query/key operands can change the winning set.
        overlap = [torch.isin(ids, ref).sum().item() for ids, ref in zip(result.selected, tap("topk"), strict=True)]
        print(f"L{layer} selection overlap /512: {overlap}")
        # Native chunk 10, four queries, L2 423/422 and L14 444/460 matches.
        assert result.selected.shape == (2, 512)
        assert (result.selected.diff(dim=1) > 0).all()
        assert min(overlap) >= 400
    else:
        assert result.selected is None
    actual = {k: v.float() for k, v in vars(result).items() if k != "selected" and v is not None}
    # Local diagnostics on Blackhole, b0820a264b7 tree, chunk 10, device.0CmWMa + device.ctdSHS.
    # Worst per-row PCC / NRMSE / relative Linf. Owner hidden includes drift from recomputed selection.
    limits = {
        "window": (0.99998, 0.006, 0.08),  # 10 rows .999991 / .00410 / .0589
        "pre": (0.99994, 0.01, 0.02),  # 10 rows .999971 / .00643 / .0126
        "compressed": (0.99, 0.14, 0.4),  # 4 rows .992343 / .12361 / .3435
        "keys": (0.99998, 0.006, 0.03),  # 4 rows .999993 / .00366 / .0176
        "hidden": (0.99995, 0.01, 0.25),  # 6 non-owner rows .999976 / .00692 / .1940
    }
    if layer == 2:
        limits["hidden"] = (0.9994, 0.035, 0.27)  # 2 rows .999692 / .02482 / .1965
    if layer == 14:
        limits["hidden"] = (0.995, 0.09, 0.7)  # 2 rows .997562 / .06990 / .5299
    for name, score in compare_taps(expected, actual).items():
        print(f"L{layer} {name}: {score}")
        pcc, nrmse, linf = limits[name]
        assert score.pcc >= pcc and score.nrmse <= nrmse and score.linf <= linf, (layer, name, score)
