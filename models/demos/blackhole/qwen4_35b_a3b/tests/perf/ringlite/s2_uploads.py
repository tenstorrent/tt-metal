# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-RINGLITE S2a: the record/replay upload (``mesh_slices.MeshSlices``) puts slice d's bytes on device d, for the dtypes / layouts / memory
configs the model uses.  Reference = the normal replicated upload of slice d read back from device d.  No kernel runs (writes / reads only).
Run: chips.sh run b5-ringlite -- timeout -s TERM 120 python s2_uploads.py
"""

import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-ringlite/logs")
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import dm  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
fo = open(OUT / "s2_uploads.jsonl", "w")


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=16 << 20)
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)
    K, N = 2048, 1024
    cases = {
        "bf16_tile_dram": dict(shape=(1, 1, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG, mapper=rep),
        "bf16_tile_nomapper_l1": dict(shape=(1, 1, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.L1_MEMORY_CONFIG, mapper=None),
        "fp32_rm_dram": dict(shape=(1, 1, 1, 128), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG, mapper=rep),
        "bf8_tile_dram_sharded": dict(shape=(1, 1, K, N), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mc=dm.dram_sharded_weight_memory_config(mesh, K, N), mapper=None),
        "bf4_tile_dram": dict(shape=(1, 8, 64, 128), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG, mapper=rep),
        "u16_rm_dram": dict(shape=(1, 256), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG, mapper=rep),
    }  # fmt: skip
    data = {
        n: [(torch.randn(*c["shape"], generator=torch.Generator().manual_seed(7 + s)) * 4).to(torch.int32 if c["dtype"] == ttnn.uint16 else torch.bfloat16 if c["dtype"] != ttnn.float32 else torch.float32) for s in range(2)]
        for n, c in cases.items()
    }  # fmt: skip

    def up(name, t, replay=False):
        c = cases[name]
        kw = dict(dtype=c["dtype"], layout=c["layout"], device=mesh, memory_config=c["mc"])
        if c["mapper"] is not None:
            kw["mesh_mapper"] = c["mapper"]
        return ttnn.from_torch(t, **kw)

    ref = {}  # normal replicated uploads of slice s: device s's read-back is the reference of slice s
    for n in cases:
        ref[n] = []
        for s in range(2):
            ref[n].append(ttnn.to_torch(ttnn.get_device_tensors(up(n, data[n][s]))[s]))
    ms = msl.MeshSlices(mesh, (0, 1)).install()
    try:
        out = {}
        for k in (1,):
            with ms.collect(k):
                for n in cases:
                    up(n, data[n][1])
        with ms.build():
            for n in cases:
                out[n] = up(n, data[n][0])
    finally:
        ms.uninstall()
    ok = True
    for n in cases:
        got = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out[n])]
        eq = [bool(torch.equal(got[d].reshape(ref[n][d].shape), ref[n][d])) for d in range(2)]
        ok &= all(eq)
        rec(ev="case", name=n, per_device_equal_to_slice_upload=eq, topology=str(out[n].tensor_topology())[:140])
    rec(ev="verdict", ok=ok, stats=ms.stats)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    rec(ev="done")
