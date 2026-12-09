# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX W1 audit A-6 on the MOCK device: the default ``index_tail4`` (``tile_ids=None``, the per-user slab path) builds the SAME program descriptor pieces as before W1 (the P1 commit
``fc3d5f01841^``): kernel names, defines (``[]``), compile-time / runtime args of every core (the mock allocator is deterministic for the same tensors), CB sizes / page sizes / cores,
semaphores, io shapes.  ``test_w1_default_build_is_the_base_kernel`` pins the kernel TEXT; this pins the host factory.  The golden is recorded WITH THE SAME DESCRIBER in the P1 tree:

    git archive fc3d5f01841^ models | tar -x -C /tmp/p1_tree      # then copy this file into the P1 tree's tests/ and run, in that tree:
    PYTHONPATH=/tmp/p1_tree <python> models/demos/blackhole/qwen4_35b_a3b/tests/test_idx_w1_default_descriptor_mock_device.py --dump > tests/idx_w1_default_descriptors.golden.json

The CB data formats are not readable from python on this build (the binding cannot convert ``tt::DataFormat``): the page size of every format descriptor stands for it (bf16 2048 B / bfp8 1088 B).
The paged build (``tile_ids`` given) must differ (``IDX_PAGED`` define): the comparator sees defines.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_idx_w1_default_descriptor_mock_device.py
"""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests import test_qsa_tailfuse_mock_device as base
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

GOLDEN = Path(__file__).with_name("idx_w1_default_descriptors.golden.json")
# (lanes, users, rows_per_user, query, heads): the shapes of the production slab path and its short forms
CASES = [
    (4, 4, 1, True, 4),
    (8, 8, 1, True, 4),
    (16, 16, 1, True, 4),
    (8, 4, 2, True, 4),
    (4, 4, 1, False, 1),
    (3, 3, 1, True, 4),
]


def cores_of(item):
    return sorted(
        (x, y)
        for r in item.core_ranges.ranges()
        for x in range(r.start.x, r.end.x + 1)
        for y in range(r.start.y, r.end.y + 1)
    )


def describe(parts):
    d = dict(io=[list(t.shape) for t in parts.io], kernels=[], cbs=[], semaphores=[])
    for k in parts.kernels:
        cores = cores_of(k)
        d["kernels"].append(
            dict(
                source=Path(k.kernel_source).name,
                defines=[list(x) for x in k.defines],
                compile_args=[int(v) for v in k.compile_time_args],
                named_args={str(a): int(b) for a, b in dict(k.named_compile_time_args).items()},
                common_args=[int(v) for v in k.common_runtime_args],
                runtime_args={f"{x},{y}": [int(v) for v in k.runtime_args[x][y]] for x, y in cores},
                config=type(k.config).__name__,
                cores=cores,
            )
        )
    for c in parts.cbs:
        d["cbs"].append(
            dict(
                total_size=int(c.total_size),
                formats=[(int(f.buffer_index), int(f.page_size)) for f in c.format_descriptors],
                cores=cores_of(c),
            )
        )
    for s in parts.semaphores:
        d["semaphores"].append(dict(id=int(s.id), initial_value=int(s.initial_value), cores=cores_of(s)))
    return json.loads(json.dumps(d))  # tuples -> lists


def digest(d):
    """The golden form: readable source / defines / CB sizes / semaphores, one sha256 per kernel's full args (the runtime args of every core are most of the bytes)."""
    d = dict(d)
    d["kernels"] = [
        dict(
            source=k["source"],
            defines=k["defines"],
            cores=len(k["cores"]),
            sha=hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:16],
        )
        for k in d["kernels"]
    ]
    return d


def build_all(mesh):
    out = {}
    for lanes, users, rpu, query, heads in CASES:
        ia, kw, _, _ = base.calls(mesh, lanes, users, rpu=rpu, query=query)
        kw = dict(kw, heads=heads, rows_per_user=rpu, lanes=[i * rpu for i in range(users)], user_of=range(users))
        out[f"l{lanes}u{users}r{rpu}q{int(query)}h{heads}"] = digest(
            describe(qsa_q4.index_tail4(*ia, build_only=True, **kw))
        )
    return out


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def test_default_index_tail4_descriptors_equal_the_p1_golden(mesh):
    golden = json.loads(GOLDEN.read_text())
    mine = build_all(mesh)
    assert sorted(mine) == sorted(golden)
    for name in golden:
        assert mine[name] == golden[name], (
            name,
            [(a, b) for a, b in zip(mine[name]["kernels"], golden[name]["kernels"]) if a != b][:2],
        )
    assert all(
        k["defines"] == [] for d in mine.values() for k in d["kernels"]
    ), "the default build carries no IDX define"


def test_paged_build_differs_so_the_comparator_sees_it(mesh):
    ia, kw, _, _ = base.calls(mesh, 4, 4)
    pool = base.up(mesh, torch.zeros(8, 1, 32, 128).bfloat16(), base.BF, base.TILE)
    tiles = base.up(mesh, base.u32t(torch.arange(32).reshape(1, 1, 1, 32)), base.U32, base.RM)
    paged = digest(describe(qsa_q4.index_tail4(*ia[:-1], pool, build_only=True, tile_ids=tiles, **kw)))
    default = digest(describe(qsa_q4.index_tail4(*ia, build_only=True, **kw)))
    assert paged != default
    assert any(k["defines"] for k in paged["kernels"]), "the paged build defines IDX_PAGED"


if __name__ == "__main__" and "--dump" in sys.argv:
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        print(json.dumps(build_all(m), indent=1, sort_keys=True))
    finally:
        ttnn.close_mesh_device(m)
