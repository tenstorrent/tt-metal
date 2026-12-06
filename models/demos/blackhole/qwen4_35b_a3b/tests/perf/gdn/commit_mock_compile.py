# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``gdn_commit`` on the MOCK device: JIT-compiles both kernels (ring = BRISC, state = NCRISC) and checks the program plan (no hardware, no /dev/tenstorrent).

``python commit_mock_compile.py [rows] [layers]``: the mock cluster descriptor is put in the environment BEFORE ``import ttnn`` and ``TT_VISIBLE_DEVICES`` is unset; a
private ``TT_METAL_CACHE`` keeps stale binaries out.  Programs do not run on the mock device: this checks syntax, linking and kernel / CB / runtime-argument
consistency, not behaviour.  Prints ``PLAN OK`` and ``COMPILED`` or the failures."""

import os
import re
import sys
import tempfile

os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.environ.get(
    "GC_MOCK_DESC",
    "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml",
)
os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault("TT_METAL_CACHE", tempfile.mkdtemp(prefix="gc_jit_"))
assert os.path.isfile(
    os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"]
), "the mock cluster descriptor must exist (never open a real chip from here)"

import torch  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 7))

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit as gc  # noqa: E402


def cores_of(rangeset):
    return {
        (x, y) for r in rangeset.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)
    }


def check_plan(program, commit):
    problems = []
    kernels = {os.path.basename(k.kernel_source): [] for k in program.kernels}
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
        if len(k.compile_time_args) < 7:
            problems.append(f"role {role}: {len(k.compile_time_args)} compile-time args")
    if {r for r, _, _ in seen} != {"0", "1"} or len({c for _, _, cs in seen for c in [frozenset(cs)]}) != 1:
        problems.append(f"the two roles must run on the same cores: {[(r, len(c)) for r, _, c in seen]}")
    if len({t for _, t, _ in seen}) != 2:
        problems.append(f"the two roles must use different RISCs (reader / writer config): {[t for _, t, _ in seen]}")
    per_core = {}
    for cb in program.cbs:
        for c in cores_of(cb.core_ranges):
            per_core[c] = per_core.get(c, 0) + cb.total_size
    if set(per_core.values()) != {gc.l1_bytes()}:
        problems.append(f"CB bytes per core {sorted(set(per_core.values()))}, expected {gc.l1_bytes()}")
    ids = sorted(fd.buffer_index for cb in program.cbs for fd in cb.format_descriptors)
    if ids != [0, 1, 2, 3]:
        problems.append(f"CB ids {ids}")
    return problems, max(per_core.values())


def main(argv):
    rows = int(argv[0]) if argv else 4
    layers = int(argv[1]) if len(argv) > 1 else 2
    try:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    except Exception as e:  # noqa: BLE001
        print(f"open_mesh_device failed on the mock cluster ({e!r}), trying open_device", flush=True)
        mesh = ttnn.open_device(device_id=0)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    z = torch.zeros(1, 1, rows, gc.QKV_WIDTH)
    up = lambda mem: ttnn.from_torch(
        z, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep
    )  # noqa: E731

    class Layer:
        def __init__(self):
            self.rows = rows
            self.ring = [up(ttnn.L1_MEMORY_CONFIG) for _ in range(4)]
            self.w2 = up(ttnn.DRAM_MEMORY_CONFIG)
            self.snap, self.state = gdn_p3.alloc_state(mesh, rows), gdn_p3.alloc_state(mesh, rows)

    commit = gc.GdnCommit([Layer() for _ in range(layers)], mesh)
    program = commit._build_program()
    problems, worst = check_plan(program, commit)
    for p in problems:
        print("PLAN PROBLEM:", p, flush=True)
    if problems:
        os._exit(1)
    print(f"PLAN OK (rows {rows}, layers {layers}, {commit.cores} cores, CB bytes per core {worst})", flush=True)
    commit.set_accept(torch.ones(rows))
    commit.run()  # JIT-compiles both kernels (the program does not run on the mock device)
    print("COMPILED", flush=True)
    os._exit(0)  # the mock device's teardown can hang or crash after programs that never ran: skip it


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
