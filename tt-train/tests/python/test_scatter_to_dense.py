# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

import ttml
import ttnn


def _bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float32 array to bfloat16 (round-to-nearest-even) and back to float32."""
    u = x.astype(np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u & np.uint32(0xFFFF0000)).view(np.float32)


def _reference_scatter(
    ids: np.ndarray,
    local_v: int,
    values: np.ndarray | None = None,
    first_v: int = 0,
) -> np.ndarray:
    """Host reference matching ttml.ops.metal.scatter_to_dense (including duplicate-id bf16 accumulation)."""
    n, s, k = ids.shape
    out = np.zeros((n, 1, s, local_v), dtype=np.float32)
    last_v = first_v + local_v
    vals_bf16 = _bf16_round(values) if values is not None else None
    for b in range(n):
        for r in range(s):
            for j in range(k):
                tok = int(ids[b, r, j])
                if first_v <= tok < last_v:
                    c = tok - first_v
                    v = float(vals_bf16[b, 0, r, j]) if vals_bf16 is not None else 1.0
                    cur = out[b, 0, r, c]
                    out[b, 0, r, c] = float(_bf16_round(np.array([cur + v], dtype=np.float32))[0]) if cur != 0.0 else v
    return out


def _ids_tensor(ids_n_s_k: np.ndarray, mapper=None) -> ttnn.Tensor:
    n, s, k = ids_n_s_k.shape
    arr = np.ascontiguousarray(ids_n_s_k.reshape(n, s * k), dtype=np.uint32)
    if mapper is None:
        return ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32).get_value()
    return ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper).get_value()


def _values_tensor(vals: np.ndarray, mapper=None) -> ttnn.Tensor:
    arr = np.ascontiguousarray(vals, dtype=np.float32)
    if mapper is None:
        return ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
    return ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper).get_value()


def _to_f32(t: ttnn.Tensor) -> np.ndarray:
    return np.asarray(ttml.autograd.Tensor(t, False).to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32)


@pytest.mark.requires_device
@pytest.mark.parametrize("n, s, k, local_v", [(1, 32, 1, 64), (2, 64, 4, 128), (1, 32, 8, 2048)])
def test_scatter_to_dense_one_hot_and_duplicates(n, s, k, local_v):
    rng = np.random.default_rng(100 + k + local_v)
    # Include in-window, below-window, above-window, and forced duplicate ids.
    first_v = 32
    ids = rng.integers(0, first_v + local_v + 64, size=(n, s, k), dtype=np.uint32)
    if k >= 4:
        ids[0, 0, 0] = first_v + 5
        ids[0, 0, 1] = first_v + 5
        ids[0, 0, 2] = first_v + 5

    out = ttml.ops.metal.scatter_to_dense(_ids_tensor(ids), k, local_v, first_v=first_v)
    got = _to_f32(out)
    want = _reference_scatter(ids, local_v, values=None, first_v=first_v)
    np.testing.assert_array_equal(got, want)


@pytest.mark.requires_device
@pytest.mark.parametrize("n, s, k, local_v", [(1, 32, 1, 64), (2, 64, 4, 128), (1, 32, 32, 2048)])
def test_scatter_to_dense_with_values_and_cache_hit(n, s, k, local_v):
    rng = np.random.default_rng(200 + k + local_v)
    first_v = 64

    # Run twice with distinct tensors of identical shapes to exercise buffer re-patching on program cache hit.
    for _ in range(2):
        ids = rng.integers(0, first_v + local_v + 64, size=(n, s, k), dtype=np.uint32)
        if k >= 2:
            ids[0, 3, 0] = first_v + 17
            ids[0, 3, 1] = first_v + 17
        vals = rng.uniform(-3.0, 3.0, size=(n, 1, s, k)).astype(np.float32)

        out = ttml.ops.metal.scatter_to_dense(
            _ids_tensor(ids),
            k,
            local_v,
            values=_values_tensor(vals),
            first_v=first_v,
        )
        got = _to_f32(out)
        want = _reference_scatter(ids, local_v, values=vals, first_v=first_v)
        np.testing.assert_allclose(got, want, atol=1e-2, rtol=1e-2)


@pytest.mark.requires_device
def test_scatter_to_dense_tp_mesh_windows(tp_mesh):
    device = ttml.autograd.AutoContext.get_instance().get_device()
    tp_size = tp_mesh.axis_size("tp")
    n, s, k, local_v, first_v = 2, 64, 4, 128, 32
    rng = np.random.default_rng(42)
    ids = rng.integers(0, first_v + tp_size * local_v + 32, size=(n, s, k), dtype=np.uint32)
    vals = rng.uniform(-2.0, 2.0, size=(n, 1, s, k)).astype(np.float32)

    mapper = ttml.core.distributed.replicate_tensor_to_mesh_mapper(device)
    ids_tt = _ids_tensor(ids, mapper=mapper)
    vals_tt = _values_tensor(vals, mapper=mapper)

    out = ttml.ops.metal.scatter_to_dense(ids_tt, k, local_v, values=vals_tt, cluster_axis=1, first_v=first_v)
    placements = out.tensor_topology().placements()
    assert len(placements) == 2
    assert isinstance(placements[1], ttnn.PlacementShard) and placements[1].dim == 3
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 3)
    got_full = np.asarray(ttml.autograd.Tensor(out, False).to_numpy(ttnn.DataType.FLOAT32, composer), dtype=np.float32)
    want_full = np.concatenate(
        [_reference_scatter(ids, local_v, values=vals, first_v=first_v + rank * local_v) for rank in range(tp_size)],
        axis=3,
    )
    np.testing.assert_allclose(got_full, want_full, atol=1e-2, rtol=1e-2)

    # Sequence-sharded rank-2 ids without cluster_axis must remap Shard(1) -> Shard(2) on output [N, 1, S, local_V].
    seq_mapper = ttml.core.distributed.shard_tensor_to_mesh_mapper(device, 1)
    ids_seq = _ids_tensor(ids, mapper=seq_mapper)
    out_seq = ttml.ops.metal.scatter_to_dense(ids_seq, k, local_v, first_v=first_v)
    seq_placements = out_seq.tensor_topology().placements()
    assert len(seq_placements) == 2
    assert isinstance(seq_placements[1], ttnn.PlacementShard) and seq_placements[1].dim == 2
    seq_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 2)
    got_seq = np.asarray(
        ttml.autograd.Tensor(out_seq, False).to_numpy(ttnn.DataType.FLOAT32, seq_composer), dtype=np.float32
    )
    want_seq = _reference_scatter(ids, local_v, values=None, first_v=first_v)
    np.testing.assert_array_equal(got_seq, want_seq)


@pytest.mark.requires_device
def test_scatter_to_dense_validation(expect_error):
    ids_ok = _ids_tensor(np.zeros((1, 32, 4), dtype=np.uint32))

    with expect_error(RuntimeError, "k must be in"):
        ttml.ops.metal.scatter_to_dense(ids_ok, 0, 64)
    with expect_error(RuntimeError, "k must be in"):
        ttml.ops.metal.scatter_to_dense(ids_ok, 33, 64)
    with expect_error(RuntimeError, "positive multiple of 32"):
        ttml.ops.metal.scatter_to_dense(ids_ok, 4, 48)
    with expect_error(RuntimeError, "overflows uint32_t"):
        ttml.ops.metal.scatter_to_dense(ids_ok, 4, 64, first_v=0xFFFFFFE0)
    with expect_error(RuntimeError, "cluster_axis"):
        ttml.ops.metal.scatter_to_dense(ids_ok, 4, 64, cluster_axis=5)

    bad_vals = _values_tensor(np.ones((1, 1, 32, 2), dtype=np.float32))
    with expect_error(RuntimeError, "values must be"):
        ttml.ops.metal.scatter_to_dense(ids_ok, 4, 64, values=bad_vals)
