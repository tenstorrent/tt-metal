# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only JIT compile of the F-HC kernel variants on the MOCK Blackhole device (no /dev/tenstorrent open, no chip, no claim): one variant per
process (a fresh JIT cache), prints COMPILED / the compiler error.  What it proves: the kernels build (syntax, templates, includes, CB / arg counts
the JIT checks); it does NOT run them (the mock device executes nothing).

    env -u TT_VISIBLE_DEVICES python mock_compile.py {gr_read | gr_read_absorb | gr_read_absorb_packed | gr_write | gr_write_packed | pack_copy | xt_pack_writer} [--users 4]
"""
import argparse
import os
import tempfile

os.environ[
    "TT_METAL_MOCK_CLUSTER_DESC_PATH"
] = "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ["TT_METAL_CACHE"] = tempfile.mkdtemp(prefix="fhc_jit_")

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import ar_pack  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_write import gr_write  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_host_weights  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument(
    "what",
    choices=[
        "gr_read",
        "gr_read_absorb",
        "gr_read_absorb_packed",
        "gr_write",
        "gr_write_packed",
        "pack_copy",
        "xt_pack_writer",
    ],
)
ap.add_argument("--users", type=int, default=4)
ap.add_argument("--wdtype", default="bf8")
a = ap.parse_args()
dev = ttnn.open_device(device_id=0)
try:
    up = lambda shape, layout=ttnn.TILE_LAYOUT: ttnn.from_torch(  # noqa: E731
        torch.randn(*shape).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    R = up((1, 4, 32, 2048))
    coef = up((1, 1, 1, 128), ttnn.ROW_MAJOR_LAYOUT)
    if (
        a.what == "xt_pack_writer"
    ):  # the R1 tail's packing writer on its own (cb_out = c_16, one tile per core), compile only
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import hc_program as fp

        out = fp.allocate((1, 1, 32, 64 * a.users), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev)
        core = ttnn.CoreCoord(0, 0)
        cs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        src = fp.kernel_source("experts_tail", "xt_pack_writer.cpp")
        k = fp.writer_kernel(src, cs, [16, a.users] + fp.accessor_args(out), [(core, [0, out.buffer_address()])])
        fp.run_program([out, out], fp.program_descriptor([k], cbs=[fp.cb_descriptor(16, ttnn.bfloat16, 2048, 2, cs)]))
    elif a.what == "pack_copy":
        ar_pack.pack_copy(up((1, 1, 32, 2048)), a.users, ttnn.L1_MEMORY_CONFIG)
    elif a.what.startswith("gr_write"):
        blk = up((1, 1, 32, 64 * a.users if a.what.endswith("packed") else 2048))
        gr_write(blk, R, coef)
    else:
        w = prepare_host_weights(
            torch.randn(8192), torch.randn(256, 8192) * 0.02, torch.randn(8192, 256) * 0.02, torch.randn(4, 8192) * 0.02
        )
        state = grr.prepare(dev, w, a.wdtype)
        layout = grr.Layout(dev)
        if a.what == "gr_read":
            grr.gr_read(R, state, layout=layout)
        else:
            red = up((1, 1, 32, 64 * a.users if a.what.endswith("packed") else 2048))
            grr.gr_read(R, state, layout=layout, absorb=(red, coef))
    ttnn.synchronize_device(dev)
    print("COMPILED", a.what, a.users, flush=True)
finally:
    ttnn.close_device(dev)
