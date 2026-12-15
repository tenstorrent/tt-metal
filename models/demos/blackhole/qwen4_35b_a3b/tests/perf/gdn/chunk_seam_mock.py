# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-A (D-722) ``QWEN4_WIDE_GDN=chunk`` seam on the MOCK device: the real ``GdnShard.enable_chunk`` / ``mixer_chunk`` and K-B1's ``GdnCommitWide`` (PENDING) on the production environment, every served (B, W).

``python chunk_seam_mock.py [--cells 4:4,4:5,4:6,4:8,8:4] [--layers 2] [--cache DIR] [--elfs]``: the mock cluster descriptor is put in the environment BEFORE ``import ttnn``; ``TT_VISIBLE_DEVICES`` is unset (no
/dev/tenstorrent is opened).  The environment is ``chunk_plan.apply_env`` of the wide flag + ``QWEN4_WIDE_GDN=chunk`` (DEPTH_OUT 1, DEPTH_IN_ITEMS 1, TAPS_PACKED 1, CHUNK_OPT 127, F1, OUTLINE) on top of the p3 preset, set
before ``gdn_step`` is imported (DEPTH_OUT is an import-time constant).  Per cell (B users, W rows): ``enable_chunk`` allocates ``ring_stack`` / ``rec`` (shapes, dtype, layout checked against ``chunk_plan``);
``chunk_plan.check_build`` (the static L1 CBs); ``mixer_chunk`` for the widths W, W - 2 and 4 (``W - 2`` / 4 = the narrow compile targets, ONE program per (B, width): the JIT-compiles of the stub with
``GDN_REC_STRIDE`` 8); ``GdnCommitWide`` in PENDING mode builds and compiles its program over the layers; the buffer addresses are re-verified after the rounds (the committer table names them: a reallocation would move
them, which is exactly what a trace capture after allocation must never see).  Programs do not run on the mock device: this checks syntax, linking, CB / runtime-argument consistency, the shapes and the
lifetimes, not behaviour (ttsim: ``rows_full_chunk_sim.sh``).  ``--elfs`` prints the sha256 of the compute ELFs per cell.  Prints ``SEAM OK B=.. W=..`` per cell or the failure."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.environ.get(
    "GS_MOCK_DESC",
    "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml",
)
os.environ.pop("TT_VISIBLE_DEVICES", None)
ap = argparse.ArgumentParser()
ap.add_argument("--cells", default="4:4,4:5,4:6,4:8,8:4")
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--cache", default=None)
ap.add_argument("--elfs", action="store_true")
args = ap.parse_args()
os.environ["TT_METAL_CACHE"] = args.cache or tempfile.mkdtemp(prefix="gs_seam_jit_")
assert os.path.isfile(
    os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"]
), "the mock cluster descriptor must exist (never open a real chip from here)"

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

# the production environment of the chunked wide round: the flags a launch sets (wide width + the chunk flag + K-B1 + the timing acknowledgement), then the lever table's contract, BEFORE gdn_step is imported
for k, v in (
    ("QWEN4_WIDE", "8"),
    ("QWEN4_WIDE_GDN", "chunk"),
    ("QWEN4_GDN_COMMIT_WIDE", "1"),
    ("QWEN4_WIDE_TIMING_ONLY", "1"),
    ("QWEN4_GDN_TAPS_ROW", "1"),
    ("QWEN4_GDN_CONV_AHEAD", "3"),
):
    os.environ.setdefault(k, v)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan as CP  # noqa: E402

SET_BY_PLAN = CP.apply_env(os.environ)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_wide  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit.wide import GdnCommitWide  # noqa: E402


def elf_hashes(cache: Path) -> dict[str, str]:
    out = {}
    for elf in sorted(cache.rglob("*.elf")):
        parts = elf.parts
        if "compute" not in "/".join(parts[-5:]) and not any(p.startswith("trisc") for p in parts[-3:]):
            continue
        out["/".join(parts[-3:])] = hashlib.sha256(elf.read_bytes()).hexdigest()
    return out


def addresses(shards):
    return [(s.ring_stack.buffer_address(), s.rec.buffer_address(), s.state.buffer_address()) for s in shards]


def main():
    # the contract, as the model's constructor checks it (WideMixers.check, CP.check_build) -- before any allocation
    mtp_wide.WideMixers.check()
    assert gs.DEPTH_OUT == 1 and gs.taps_packed_enabled(), (gs.DEPTH_OUT, gs.taps_packed_enabled())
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
    packed = ttnn.from_torch(  # pack_taps without reading the (mock) device back: the host image of the same taps
        gs.tap_image(taps.reshape(4, D.QKV_WIDTH).bfloat16()).reshape(1, 1, D.HEADS, gs.TAP_IMAGE_BYTES // 2),
        dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM, mesh_mapper=rep,
    )  # fmt: skip
    norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
    cache = Path(os.environ["TT_METAL_CACHE"])
    seen, report = set(), {}
    for cell in args.cells.split(","):
        B, W = (int(x) for x in cell.split(":"))
        facts = CP.check_build(gs, B, W)
        fresh_proj = lambda: up(
            torch.zeros(1, 1, L.ROWS, gs.PROJECTION_WIDTH), ttnn.bfloat16, L1
        )  # noqa: E731  (mixer_chunk deallocates it, as with the real in-projection's output)
        shards = []
        for _ in range(args.layers):
            sh = L.GdnShard.__new__(L.GdnShard)
            sh.mesh, sh.chip, sh.rows = mesh, 0, B
            sh.ring = [up(torch.zeros(1, 1, B, D.QKV_WIDTH), ttnn.bfloat16, L1) for _ in range(4)]
            sh.taps, sh.packed_taps, sh.constants, sh.norm = taps_dev, packed, constants, norm_dev
            sh.state = gdn_p3.alloc_state(mesh, B)
            sh.out = fp.allocate((1, 1, L.ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
            sh.project = lambda block: fresh_proj()
            sh.out_project = lambda both=None, sh=sh: sh.out
            vk = SimpleNamespace(W=W, k=W - 1)
            sh.enable_chunk(vk)
            shards.append(sh)
        for sh in shards:  # the buffers the committer and the kernel share: shapes / dtypes / layouts of chunk_plan
            assert tuple(sh.ring_stack.shape) == CP.ring_stack_shape(W) and sh.ring_stack.dtype == ttnn.bfloat16
            assert tuple(sh.rec.shape) == CP.rec_shape(B) and sh.rec.dtype == ttnn.float32
            assert sh.rec.layout == ttnn.ROW_MAJOR_LAYOUT and sh.snaps is None
        commit = GdnCommitWide(shards, mesh, W, mode=C.PENDING)  # PENDING: the table names ring_stack + state only
        before = addresses(shards)
        widths = sorted({W, max(W - 2, 2), 4} & set(range(2, W + 1)), reverse=True)
        for w in widths:  # ONE program per (B, w); the layers of one width share it (same program cache key)
            for sh in shards:
                assert sh.mixer_chunk("blk", w) is sh.out
            assert not any(k in os.environ for k in CP.OWNED), "chunk_round leaked a row-stub flag"
        commit.set_adv(torch.full((B,), min(W, 3)).tolist())
        commit.run()
        assert addresses(shards) == before, "a persistent buffer moved during the rounds"
        commit.check_addresses()
        print(
            f"SEAM OK B={B} W={W} widths={widths} layers={args.layers} cb_bytes={facts['cb_bytes']} margin={facts['margin']} "
            f"rec_bytes={CP.buffer_bytes(B, W)['rec']} ring_stack_bytes={CP.buffer_bytes(B, W)['ring_stack']}",
            flush=True,
        )
        if args.elfs:
            now = elf_hashes(cache)
            report[f"B{B}_W{W}"] = {k: v for k, v in now.items() if k not in seen}
            seen |= set(now)
    print("ENV " + json.dumps({k: os.environ.get(k) for k in sorted(set(CP.REQUIRED) | set(CP.DEFAULTS))}), flush=True)
    print("SET_BY_PLAN " + json.dumps(SET_BY_PLAN), flush=True)
    if args.elfs:
        print("ELFS " + json.dumps(report), flush=True)
    os._exit(0)  # the mock device's teardown can hang or crash after programs that never ran: skip it


if __name__ == "__main__":
    main()
