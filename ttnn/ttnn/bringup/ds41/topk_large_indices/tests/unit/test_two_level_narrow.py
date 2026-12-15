# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41.topk_large_indices two-level selection (block_max_tensor) at k <= 512: the narrow program (TK.1:
512 blocks selected, 16,384 candidates sorted at K' 512), on the spec's mesh (the resident runner's held mesh, 0 model
loads). Per case, chip 0's rows against torch: the k values the ids point at == the k largest values of the searched
prefix (ties aside: values, not ids), ids in range and distinct, -inf rows / short prefixes -> 0xFFFFFFFF tails.
Shapes: DeepSeek-V4.1's index top-k (256 rows a chip, the 1M slot's capacity 524288 = the narrow program's widest row,
search lengths of the 1M / 262k / 131k positions, a partial last block), the narrowest width (16416), whole rows only,
split pairs only, both; a valid_length_tensor; k 256; a K' 2048 (k 1024) case unchanged; and bit-repeatability.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile ttnn/ttnn/bringup/ds41/topk_large_indices/tests/unit/test_two_level_narrow.py"
"""

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)
BLOCK = 32
SENTINEL = 0xFFFFFFFF


def _put(mesh, x, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        x.contiguous(),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _chip0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _maxima(x: torch.Tensor) -> torch.Tensor:
    """The caller's block maxima (indexer_score's block_max_output): [.., W / 32] bf16, the max of each whole block."""
    return x.float().unflatten(-1, (-1, BLOCK)).amax(-1).bfloat16()


def _check(x: torch.Tensor, idx: torch.Tensor, k: int, n: int) -> None:
    xs = x.float()[0, 0, :, :n]
    rows = xs.shape[0]
    ids = idx[0, 0].to(torch.int64) & 0xFFFFFFFF
    live = min(k, n)
    assert int(ids[:, :live].max()) < n, "index out of range"
    got = torch.gather(xs, -1, ids[:, :live]).sort(-1, descending=True).values
    ref = xs.topk(live, dim=-1).values
    bad = (got != ref).any(-1).nonzero().flatten()
    assert bad.numel() == 0, f"{bad.numel()} of {rows} rows wrong, first {bad[:8].tolist()}"
    if live < k:
        assert bool((ids[:, live:] == SENTINEL).all()), "tail past the search length is not the sentinel"
    for r in range(0, rows, max(1, rows // 16)):
        assert torch.unique(ids[r, :live]).numel() == live, f"row {r}: duplicate ids"


CASES = [
    # rows, width, search length (None = width), k, stale tail (keys past the search length larger than any live one)
    (256, 524288, 522240, 512, True),  # 1M slot capacity, 1M positions (ratio 2)
    (256, 524288, 131072, 512, True),  # 262k positions
    (256, 524288, 65536, 512, True),  # 131k positions
    (256, 524288, 200001, 512, True),  # partial last block
    (256, 524288, None, 512, False),  # the widest row: 32 stage-2 chunks
    (256, 16416, None, 512, False),  # the narrowest width: 33 chunks
    (240, 65536, None, 512, False),  # whole rows only (2 a core on 120 cores)
    (50, 131072, None, 512, False),  # split pairs only
    (256, 131072, 100000, 256, True),  # k 256 (K' 512)
    (256, 65536, 1000, 512, True),  # fewer keys than k: sentinel tail
]


@mesh_parametrize
@pytest.mark.parametrize("rows, width, valid, k, stale", CASES, ids=[f"{c[0]}x{c[1]}-v{c[2]}-k{c[3]}" for c in CASES])
def test_two_level_narrow(mesh_device, rows, width, valid, k, stale):
    if mesh_device is None:
        pytest.skip("device test")
    if not ttnn.device.is_blackhole():
        pytest.skip("topk_large_indices is Blackhole-only")
    g = torch.Generator().manual_seed(rows * 7 + width + (valid or 0) + k)
    x = torch.randn(1, 1, rows, width, generator=g).bfloat16()
    n = width if valid is None else valid
    if stale and n < width:
        x[..., n:] = 100.0  # stale cache tail: must never be ranked
    t = _put(mesh_device, x)
    bm = _put(mesh_device, _maxima(x))
    kw = {} if valid is None else {"valid_length": valid}
    out = ttnn.bringup.ds41.topk_large_indices(t, k=k, block_max_tensor=bm, two_level_cutover=0, **kw)
    _check(x, _chip0(out), k, n)


@mesh_parametrize
def test_two_level_narrow_tensor_length_and_repeat(mesh_device):
    """valid_length_tensor (the packed model's per-chip length) and bit-repeatability (another input between)."""
    if mesh_device is None:
        pytest.skip("device test")
    if not ttnn.device.is_blackhole():
        pytest.skip("topk_large_indices is Blackhole-only")
    rows, width, n = 256, 524288, 300032
    x = torch.randn(1, 1, rows, width, generator=torch.Generator().manual_seed(5)).bfloat16()
    y = torch.randn(1, 1, rows, width, generator=torch.Generator().manual_seed(6)).bfloat16()
    tx, ty = _put(mesh_device, x), _put(mesh_device, y)
    bx, by = _put(mesh_device, _maxima(x)), _put(mesh_device, _maxima(y))
    vl = _put(mesh_device, torch.tensor([n], dtype=torch.int32), dtype=ttnn.uint32)

    def run(t, b):
        return ttnn.bringup.ds41.topk_large_indices(
            t, k=512, block_max_tensor=b, two_level_cutover=0, valid_length_tensor=vl
        )

    first = _chip0(run(tx, bx))
    _check(x, first, 512, n)
    _check(y, _chip0(run(ty, by)), 512, n)
    for _ in range(3):
        again = _chip0(run(tx, bx))
        assert torch.equal(again, first), "not bit-repeatable"


@mesh_parametrize
def test_two_level_wide_unchanged(mesh_device):
    """k 1024 still runs the K' 2048 program (2048 blocks, 65,536 candidates)."""
    if mesh_device is None:
        pytest.skip("device test")
    if not ttnn.device.is_blackhole():
        pytest.skip("topk_large_indices is Blackhole-only")
    rows, width, n = 256, 262144, 200000
    x = torch.randn(1, 1, rows, width, generator=torch.Generator().manual_seed(9)).bfloat16()
    out = ttnn.bringup.ds41.topk_large_indices(
        _put(mesh_device, x),
        k=1024,
        block_max_tensor=_put(mesh_device, _maxima(x)),
        two_level_cutover=0,
        valid_length=n,
    )
    _check(x, _chip0(out), 1024, n)
