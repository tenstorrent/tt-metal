# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.core.distributed.borrowed_shards_to_device`` / ``borrowed_shards_host``: one bf16 numpy array per mesh
device, uploaded without a host copy, lands on its device unchanged."""

import numpy as np
import pytest

import ttml
import ttnn

pytestmark = pytest.mark.requires_device


def _bf16_bits(x: np.ndarray) -> np.ndarray:
    """bf16 bits (truncation) of a float32 array, as the uint16 arrays the bindings take."""
    return np.ascontiguousarray((x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))


def _bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize("shape", [(1, 2), (1, 1)])
def test_borrowed_shards_round_trip(fresh_device_mesh, shape):
    with fresh_device_mesh(shape, what="borrowed shards"):
        n = shape[0] * shape[1]
        rng = np.random.default_rng(0)
        shards = [_bf16_bits(rng.standard_normal((1, 1, 32, 64), dtype=np.float32)) for _ in range(n)]
        want = [_bits_to_f32(s) for s in shards]

        device = ttml.core.distributed.borrowed_shards_to_device(shards)
        host = ttml.core.distributed.borrowed_shards_host(shards)
        for t in (device, host):
            got = [np.asarray(ttnn.to_torch(s).float().numpy()) for s in ttnn.get_device_tensors(t)]
            assert len(got) == n
            for i in range(n):
                np.testing.assert_array_equal(got[i].reshape(want[i].shape), want[i])


BINDINGS = ["borrowed_shards_to_device", "borrowed_shards_host"]


@pytest.mark.parametrize("binding", BINDINGS)
def test_borrowed_shards_reject_arrays_that_need_a_copy(fresh_device_mesh, expect_error, binding):
    """A strided or differently typed array would be converted into a temporary that the borrowed tensor outlives."""
    with fresh_device_mesh((1, 1), what="borrowed shards"):
        upload = getattr(ttml.core.distributed, binding)
        strided = np.zeros((1, 1, 32, 128), dtype=np.uint16)[..., ::2]
        with expect_error(TypeError, "incompatible function arguments"):
            upload([strided])
        with expect_error(TypeError, "incompatible function arguments"):
            upload([np.zeros((1, 1, 32, 64), dtype=np.float32)])


@pytest.mark.parametrize("binding", BINDINGS)
def test_borrowed_shards_reject_bad_shard_lists(fresh_device_mesh, expect_error, binding):
    with fresh_device_mesh((1, 2), what="borrowed shards"):
        upload = getattr(ttml.core.distributed, binding)
        shard = np.zeros((1, 1, 32, 64), dtype=np.uint16)
        # The same number of elements in another shape.
        with expect_error(RuntimeError, "every shard must have the first one's shape"):
            upload([shard, np.zeros((1, 1, 64, 32), dtype=np.uint16)])
        # One shard for two devices must not be broadcast.
        with expect_error(RuntimeError, "Number of tensor shards must match mesh size"):
            upload([shard])
