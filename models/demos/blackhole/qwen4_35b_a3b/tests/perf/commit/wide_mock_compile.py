# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``gdn_commit`` WIDE on the MOCK device (K-B1): JIT-compiles both kernels (ring = BRISC, state = NCRISC) and checks the program plan (no hardware, no /dev/tenstorrent).

``python wide_mock_compile.py [rows] [layers] [W] [snapshot|pending]``: the mock cluster descriptor is put in the environment BEFORE ``import ttnn`` and ``TT_VISIBLE_DEVICES`` is unset; a private ``TT_METAL_CACHE`` keeps stale
binaries out.  Programs do not run on the mock device: this checks syntax, linking and kernel / CB / runtime-argument consistency, not behaviour.  Prints ``PLAN OK`` and ``COMPILED`` or the failures."""

import os
import re
import sys
import tempfile

os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.environ.get(
    "GC_MOCK_DESC",
    "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml",
)
os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault("TT_METAL_CACHE", tempfile.mkdtemp(prefix="gcw_jit_"))
assert os.path.isfile(
    os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"]
), "the mock cluster descriptor must exist (never open a real chip from here)"

import torch  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 7))

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import wide as gw  # noqa: E402


def cores_of(rangeset):
    return {
        (x, y) for r in rangeset.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)
    }


def check_plan(program, commit):
    problems = []
    seen = []
    for k in program.kernels:
        src = open(
            os.path.join(REPO, k.kernel_source)
        ).read()  # repo-root-relative (an absolute path wins in os.path.join)
        role = dict(k.defines)["COMMIT_ROLE"]
        kcores = cores_of(k.core_ranges)
        seen.append((role, type(k.config).__name__, kcores))
        literal = [int(v) for v in re.findall(r"get_arg_val<uint32_t>\((\d+)\)", src)]
        ra = k.runtime_args
        counted = 0
        for x in range(16):
            for y in range(16):
                try:
                    args = list(ra[x][y])
                except IndexError:
                    continue
                if not args and (x, y) not in kcores:
                    continue
                counted += 1
                if (x, y) not in kcores:
                    problems.append(f"role {role}: runtime args for a core outside the kernel's set {(x, y)}")
                if len(args) != 2 or max(literal) >= len(args):
                    problems.append(
                        f"role {role}: {len(args)} runtime args on {(x, y)}, the kernel reads index {max(literal)}"
                    )
        if counted != len(kcores):
            problems.append(f"role {role}: runtime args on {counted} cores, kernel on {len(kcores)}")
        if len(k.compile_time_args) < 10:
            problems.append(f"role {role}: {len(k.compile_time_args)} compile-time args")
        elif list(k.compile_time_args)[7:9] != [commit.W, 1 if commit.mode == C.SNAPSHOT else 0]:
            problems.append(
                f"role {role}: CTA 7, 8 = {list(k.compile_time_args)[7:9]}, expected W {commit.W}, state_mode"
            )
    if {r for r, _, _ in seen} != {"0", "1"} or len({frozenset(c) for _, _, c in seen}) != 1:
        problems.append(f"the two roles must run on the same cores: {[(r, len(c)) for r, _, c in seen]}")
    if len({t for _, t, _ in seen}) != 2:
        problems.append(f"the two roles must use different RISCs (reader / writer config): {[t for _, t, _ in seen]}")
    per_core = {}
    for cb in program.cbs:
        for c in cores_of(cb.core_ranges):
            per_core[c] = per_core.get(c, 0) + cb.total_size
    if set(per_core.values()) != {gw.l1_bytes(commit.W)}:
        problems.append(f"CB bytes per core {sorted(set(per_core.values()))}, expected {gw.l1_bytes(commit.W)}")
    ids = sorted(fd.buffer_index for cb in program.cbs for fd in cb.format_descriptors)
    if ids != [0, 1, 2, 3]:
        problems.append(f"CB ids {ids}")
    return problems, max(per_core.values())


def main(argv):
    rows = int(argv[0]) if argv else 4
    layers = int(argv[1]) if len(argv) > 1 else 2
    W = int(argv[2]) if len(argv) > 2 else 8
    mode = argv[3] if len(argv) > 3 else C.SNAPSHOT
    try:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    except Exception as e:  # noqa: BLE001
        print(f"open_mesh_device failed on the mock cluster ({e!r}), trying open_device", flush=True)
        mesh = ttnn.open_device(device_id=0)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    up = lambda shape, dtype: ttnn.from_torch(  # noqa: E731
        torch.zeros(*shape),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )

    class Layer:
        def __init__(self):
            self.rows = rows
            self.ring_stack = up((1, 1, 32 * (W + 3), gw.QKV_WIDTH), ttnn.bfloat16)
            self.snaps = (
                up((rows * (W - 1) * gw.HEADS * gw.HEAD_DIM, gw.HEAD_DIM), ttnn.float32) if mode == C.SNAPSHOT else None
            )
            self.state = gdn_p3.alloc_state(mesh, rows)

    commit = gw.GdnCommitWide([Layer() for _ in range(layers)], mesh, W, mode)
    program = commit._build_program()
    problems, worst = check_plan(program, commit)
    for p in problems:
        print("PLAN PROBLEM:", p, flush=True)
    if problems:
        os._exit(1)
    print(
        f"PLAN OK (rows {rows}, layers {layers}, W {W}, {mode}, {commit.cores} cores, CB bytes per core {worst})",
        flush=True,
    )
    commit.set_adv(torch.full((rows,), W).tolist())
    commit.run()  # JIT-compiles both kernels (the program does not run on the mock device)
    print("COMPILED", flush=True)
    os._exit(0)  # the mock device's teardown can hang or crash after programs that never ran: skip it


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
