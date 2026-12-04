# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GP.2 (PACKED_GLUE_BATCH=multi): the batched glue calls' byte checks, on the resident runner's held mesh (0 model
loads; only model test files share a batch process, core/batch.shareable):
- ttnn.bringup.ds41.unpack_fp8_rows_targets == the per-segment unpack_fp8_rows calls, byte for byte, one program for
  every value set and count (ttnn/ttnn/bringup/ds41/unpack_fp8_rows/tests/unit/test_unpack_fp8_rows_targets.py),
  and the fork's own regression (test_unpack_fp8_rows.py) with the option off;
- the compressor's served fp8 encode of every segment in ONE stock cast past the core count (tt/compressor.fp8_rows
  loop_blocks, tt/packed_glued._glued_write outside a region) == the per_segment side's encode groups
  (cast_core_limit // blocks segments a cast), byte for byte, at the 8 x 1k layer-2 and layer-20 geometries.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_gp2_glue_batch.py"
"""

import importlib.util
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

_ROOT = Path(__file__).resolve().parents[4]
BATCH_SHARED = True  # (mesh-only op tests: 0 model loads)


def _fork_test(rel: str, name: str):
    # (loaded by path: importing ttnn.bringup.ds41.<op>.tests would make the folder shadow the op, DS41-474)
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_unpack = _fork_test(
    "ttnn/ttnn/bringup/ds41/unpack_fp8_rows/tests/unit/test_unpack_fp8_rows_targets.py",
    "ds41_fork_test_unpack_targets",
)
test_unpack_fp8_rows_targets = _unpack.test_unpack_fp8_rows_targets
test_unpack_fp8_rows_targets_refusals = _unpack.test_unpack_fp8_rows_targets_refusals

# the fork's own regression with the option off (its module opens a mesh of its own through a ``mesh`` fixture: here
# its tests are called on the held mesh instead, 0 device opens)
_reg = _fork_test("ttnn/ttnn/bringup/ds41/unpack_fp8_rows/tests/unit/test_unpack_fp8_rows.py", "ds41_fork_test_unpack")


@mesh_parametrize
@pytest.mark.parametrize("sharded", [True, False], ids=["nd_sharded", "interleaved"])
def test_fork_unpack_fp8_rows(mesh_device, sharded):
    if mesh_device is None:
        pytest.skip("device test")
    _reg.test_unpack_fp8_rows(mesh_device, sharded)


@mesh_parametrize
def test_fork_unpack_fp8_rows_whole_grid(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    _reg.test_unpack_fp8_rows_whole_grid(mesh_device)


@mesh_parametrize
def test_fork_unpack_fp8_rows_common_values(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    _reg.test_unpack_fp8_rows_common_values(mesh_device)


@mesh_parametrize
def test_fork_unpack_fp8_rows_refusals(mesh_device, expect_error):
    if mesh_device is None:
        pytest.skip("device test")
    _reg.test_unpack_fp8_rows_refusals(mesh_device, expect_error)


@mesh_parametrize
def test_fork_unpack_fp8_rows_many_bands(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    _reg.test_unpack_fp8_rows_many_bands(mesh_device)


def _bytes(t) -> list:
    return [ttnn.to_torch(d).view(torch.uint8).reshape(-1, int(t.shape[-1])) for d in ttnn.get_device_tensors(t)]


# (segments, compressed rows a segment): 8 x 1k at layers 2 / 8 / 14 (ratio 4: 512 rows, groups of 7 + 1) and at
# layer 20 (1024 rows, groups of 3 + 3 + 2); 4 x 2k at layer 20 (2048 rows: groups of 1)
GEOS = [(8, 512), (8, 1024), (4, 2048)]


@mesh_parametrize
@pytest.mark.parametrize("geo", GEOS, ids=[f"{n}x{cr}" for n, cr in GEOS])
def test_encode_one_cast(mesh_device, geo):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt.compressor import cast_core_limit, fp8_rows

    mesh = mesh_device
    cores.init_caps(mesh)
    n, cr = geo
    g = torch.Generator().manual_seed(n * cr)
    x = torch.randn(n * cr, 128, generator=g) * torch.pow(2.0, torch.randint(-10, 6, (n * cr, 1), generator=g).float())
    x[5] = 0.0  # a zeroed pad row
    x[cr : cr + 32] = 0.0  # a zeroed band (incomplete groups)
    flat = ttnn.from_torch(
        x.reshape(1, 1, n * cr, 128).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    blocks = -(-cr // 32)
    gs = cast_core_limit(mesh) // blocks
    groups = []  # the per_segment side: _write_lanes_multi's encode groups
    for j0 in range(0, n, gs):
        m = min(gs, n - j0)
        if m == n:
            groups.append(fp8_rows(mesh, flat))
            continue
        src = ttnn.slice(flat, [0, 0, j0 * cr, 0], [1, 1, (j0 + m) * cr, 128], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        groups.append(fp8_rows(mesh, src))
        ttnn.deallocate(src)
    one = fp8_rows(mesh, flat, loop_blocks=True)
    want = [torch.cat(parts, 0) for parts in zip(*[_bytes(t) for t in groups])]
    got = _bytes(one)
    print(f"encode {n} x {cr} rows: {len(groups)} group(s) of <= {gs} segments vs one cast of {n * blocks} blocks")
    for d, (a, b) in enumerate(zip(want, got)):
        assert torch.equal(a, b), f"chip {d}: {int((a != b).any(-1).sum())} of {a.shape[0]} rows differ"
    again = _bytes(fp8_rows(mesh, flat, loop_blocks=True))
    assert all(torch.equal(a, b) for a, b in zip(got, again)), "not deterministic"
