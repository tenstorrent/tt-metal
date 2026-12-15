# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0b variant of rows_stub_mock_compile.py: ``--variants rows:R:full:replay[:chunked],...`` (rows = lanes B; R rows per lane; ``QWEN4_GDN_ROWS_FULL`` bits; replay passes; the optional
``QWEN4_GDN_ROWS_CHUNKED_STUB`` value of G-A0c, which implies full 3 / replay 1; then the optional G-A1 ``real`` flag = ``QWEN4_GDN_CHUNK_REAL``, e.g. ``4:8:0:0:1:1``), e.g. ``4:8:1:0,4:8:3:0,4:8:5:0,4:8:3:3,4:8:0:0:1,4:4:0:0:2``.
``gdn_step`` with ``QWEN4_GDN_ROWS_STUB`` on the MOCK device: JIT-compiles the three kernels of every (rows, R) variant (no hardware, no /dev/tenstorrent open).

``python rows_stub_mock_compile.py [--rows 4,8] [--reps 1,2,4,8] [--cache DIR]``: the mock cluster descriptor is put in the environment BEFORE ``import ttnn`` and ``TT_VISIBLE_DEVICES`` is
unset; ``--cache`` (default: a private temp dir) is the ``TT_METAL_CACHE``, so the binaries of one run can be listed and hashed (``--elfs`` prints the sha256 of every compute-kernel TRISC ELF
the run produced, per variant: the stub off (R = 1) must hash EXACTLY like the unmodified kernel, see ``rows_stub_offpath.sh``).  Programs do not run on the mock device: this checks syntax,
linking, kernel / CB / runtime-argument consistency of the stub, not behaviour.  Prints ``COMPILED rows=.. R=..`` per variant or the failure.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.environ.get(
    "GS_MOCK_DESC",
    "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml",
)
os.environ.pop("TT_VISIBLE_DEVICES", None)
ap = argparse.ArgumentParser()
ap.add_argument("--variants", default="4:8:1:0,4:8:3:0,4:8:5:0,4:8:3:3,8:4:7:0")
ap.add_argument("--cache", default=None)
ap.add_argument(
    "--elfs", action="store_true", help="print the sha256 of the compute-kernel ELFs each variant added to the cache"
)
args = ap.parse_args()
os.environ["TT_METAL_CACHE"] = args.cache or tempfile.mkdtemp(prefix="gs_stub_jit_")
assert os.path.isfile(
    os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"]
), "the mock cluster descriptor must exist (never open a real chip from here)"
# the stub's host checks (gdn_step.check_rows_stub): one item per core, every state CB one item deep
os.environ.setdefault("QWEN4_GDN_DEPTH_OUT", "1")
os.environ.setdefault("QWEN4_GDN_DEPTH_IN_ITEMS", "1")

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402


def elf_hashes(cache: Path) -> dict[str, str]:
    """sha256 of every TRISC ELF of the gdn_step compute kernel under the cache (key: kernel dir name / risc / elf name)."""
    out = {}
    for elf in sorted(cache.rglob("*.elf")):
        parts = elf.parts
        if "compute" not in "/".join(parts[-5:]) and not any(p.startswith("trisc") for p in parts[-3:]):
            continue
        out["/".join(parts[-3:])] = hashlib.sha256(elf.read_bytes()).hexdigest()
    return out


def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    rep = ttnn.ReplicateTensorToMesh(mesh)
    L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    up = lambda t, dt, mem=DRAM: ttnn.from_torch(  # noqa: E731
        t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep
    )
    weights = H.make_layer(7)
    taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
    constants = gs.constant_tiles(
        mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
    )
    taps_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
    norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
    cache = Path(os.environ["TT_METAL_CACHE"])
    seen, report = set(), {}
    for variant in args.variants.split(","):
        rows, R, full, replay, chunked, real = (int(x) for x in (variant.split(":") + ["0", "0"])[:6])
        if real:  # G-A1: the real chunked round (needs the chunk variant with the writer-built inputs)
            os.environ["QWEN4_GDN_CHUNK_REAL"] = "1"
            os.environ.setdefault("QWEN4_GDN_CHUNK_OPT", "127")
            os.environ.setdefault("QWEN4_GDN_OUTLINE", "1")
        else:
            os.environ.pop("QWEN4_GDN_CHUNK_REAL", None)
        if chunked:
            full, replay = 3, 1
            os.environ["QWEN4_GDN_ROWS_CHUNKED_STUB"] = str(chunked)
        else:
            os.environ.pop("QWEN4_GDN_ROWS_CHUNKED_STUB", None)
        pr_rows = rows * R
        ring = [up(torch.zeros(1, 1, pr_rows, D.QKV_WIDTH), ttnn.bfloat16, L1) for _ in range(3)]
        newest = up(torch.zeros(1, 1, pr_rows, D.QKV_WIDTH), ttnn.bfloat16, L1)
        proj = up(torch.zeros(1, 1, pr_rows, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
        state = gdn_p3.alloc_state(mesh, rows)
        out = fp.allocate((1, 1, pr_rows, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
        rec = ttnn.from_torch(
            torch.zeros(rows * D.HEADS * R, 1, 1, gs.REC_PAGE_ELEMS), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh, memory_config=DRAM, mesh_mapper=rep,
        )  # fmt: skip
        snaps = [gdn_p3.alloc_state(mesh, rows) for _ in range(R - 1)] if full & 4 else None
        os.environ["QWEN4_GDN_ROWS_STUB"] = str(R)
        os.environ["QWEN4_GDN_ROWS_FULL"] = str(full)
        os.environ["QWEN4_GDN_ROWS_REPLAY"] = str(replay)
        if full & 4 and not replay:
            os.environ[
                "QWEN4_GDN_DEPTH_OUT"
            ] = "2"  # V1: snew and outs advance together, the output CBs may double buffer
            gs.DEPTH_OUT = 2
        else:
            os.environ["QWEN4_GDN_DEPTH_OUT"] = "1"
            gs.DEPTH_OUT = 1
        extra = {}
        if real:
            extra = dict(
                ring_stack=ttnn.from_torch(
                    torch.zeros(1, 1, 32 * (R + 3), D.QKV_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                    device=mesh, memory_config=DRAM, mesh_mapper=rep,
                ),
                table=ttnn.from_torch(
                    torch.zeros(1, 1, 1, 152, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh, memory_config=DRAM, mesh_mapper=rep,
                ),
            )  # fmt: skip
            ring = newest = None
        gs.run(
            proj,
            ring,
            newest,
            taps_dev,
            constants,
            norm_dev,
            state,
            out,
            rec=rec if (full & 2 or replay) else None,
            snaps=snaps,
            **extra,
        )
        print(f"COMPILED rows={rows} R={R} full={full} replay={replay} chunked={chunked} real={real}", flush=True)
        if args.elfs:
            now = elf_hashes(cache)
            report[f"rows{rows}_R{R}_f{full}_p{replay}_c{chunked}"] = {k: v for k, v in now.items() if k not in seen}
            seen |= set(now)
    if args.elfs:
        print("ELFS " + json.dumps(report), flush=True)
    os._exit(0)  # the mock device's teardown can hang or crash after programs that never ran: skip it


if __name__ == "__main__":
    main()
