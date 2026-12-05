# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-tinytile T0: HOST-ONLY probe of tiny-tile tensors (no device; TT_METAL_MOCK_CLUSTER_DESC_PATH set before ``import ttnn``).
What it settles on the host: padded shapes / tile bytes / loopback exactness per tile height x dtype, and which host conversions reject.
usage: env -u TT_VISIBLE_DEVICES python -I host_tile_probe.py [json_out]"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)
import torch  # noqa: E402

import ttnn  # noqa: E402

rows_out = []


def rec(**k):
    rows_out.append(k)
    print(json.dumps(k))


torch.manual_seed(0)
for h in (32, 16, 8, 4, 2, 1):
    for dname, dt in (
        ("bf16", ttnn.bfloat16),
        ("bfp8", ttnn.bfloat8_b),
        ("bfp4", ttnn.bfloat4_b),
        ("fp32", ttnn.float32),
    ):
        for B, W in ((h, 2048), (32, 2048)):
            x = torch.randn(1, 1, B, W).bfloat16() if dname != "fp32" else torch.randn(1, 1, B, W)
            try:
                t = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile((h, 32)))
                y = ttnn.to_torch(t)
                ok = bool(torch.equal(y.float(), x.float())) if dname in ("bf16", "fp32") else None
                err = float((y.float() - x.float()).abs().max())
                tile = t.tile
                rec(
                    h=h,
                    dtype=dname,
                    logical=[B, W],
                    status="ok",
                    padded=list(t.padded_shape),
                    tile=list(tile.tile_shape),
                    faces=list(tile.face_shape),
                    exact=ok,
                    max_abs_err=round(err, 6),
                    out_shape=list(y.shape),
                )
            except Exception as e:  # noqa: BLE001
                rec(h=h, dtype=dname, logical=[B, W], status="reject", msg=str(e).strip().splitlines()[0][:200])
if len(sys.argv) > 1:
    json.dump(rows_out, open(sys.argv[1], "w"), indent=1)
