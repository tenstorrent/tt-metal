# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Reading canonical arrays from a checkpoint on the host, device-free.

``FakeCheckpoint`` writes real checkpoint directories from device-layout arrays built by slicing
(``device_global``), so every case checks ``read_canonical`` against the canonical array it started from: a fused
weight sharded over TP, a padded vocab weight whose padding must not come back, and a weight sharded on two dims.
"""

import numpy as np
from dcp_oracle import R, S, FakeCheckpoint, arange, device_global, world

import ttml.distributed_checkpointing as dcp
from ttml.distributed_checkpointing._canonical import to_canonical
from ttml.distributed_checkpointing._errors import CheckpointError, LayoutError, MissingKeyError
from ttml.distributed_checkpointing._layouts import Identity, Pad, fused_segments

TP2_ROWS = world([R(), S(2)], (1, 2))  # a column-parallel weight: rows split over two devices
ROWS2_COLS2 = world([S(2), S(3)], (2, 2))


def _write(tmp_path, tensors):
    """``tensors[key] = (canonical array, label, transform, global shape)`` -> a checkpoint directory."""
    ckpt = FakeCheckpoint()
    ckpt.save(
        {
            key: (device_global(canonical, transform, shape, pad_value=7.0), label, transform)
            for key, (canonical, label, transform, shape) in tensors.items()
        }
    )
    ckpt.write(str(tmp_path))
    return str(tmp_path)


def test_a_fused_weight_saved_over_two_shards_reads_back_in_segment_order(tmp_path):
    sizes = (64, 32, 32)  # [Q; K; V]
    canonical = arange((1, 1, sum(sizes), 32))
    transform = fused_segments(2, sizes, 2)
    path = _write(tmp_path, {"model/qkv": (canonical, TP2_ROWS, transform, canonical.shape)})
    np.testing.assert_array_equal(dcp.read_canonical(path, "model/qkv"), canonical)


def test_vocab_padding_is_left_out(tmp_path):
    canonical = arange((1, 1, 50, 32))
    transform = Pad(2, 50, 64)
    path = _write(tmp_path, {"model/fc": (canonical, TP2_ROWS, transform, (1, 1, 64, 32))})
    out = dcp.read_canonical(path, "model/fc")
    assert out.shape == (1, 1, 50, 32)
    np.testing.assert_array_equal(out, canonical)


def test_a_weight_sharded_on_two_dims_reads_back_whole(tmp_path):
    canonical = arange((1, 1, 64, 64))
    path = _write(tmp_path, {"model/w": (canonical, ROWS2_COLS2, Identity(), canonical.shape)})
    np.testing.assert_array_equal(dcp.read_canonical(path, "model/w"), canonical)


def test_iter_canonical_yields_the_prefix_in_key_order(tmp_path):
    a, b, c = arange((1, 1, 32, 32)), arange((1, 1, 32, 64)) + 1, arange((1, 1, 64, 32)) + 2
    path = _write(
        tmp_path,
        {
            "model/b": (b, TP2_ROWS, Identity(), b.shape),
            "model/a": (a, TP2_ROWS, Identity(), a.shape),
            "other/c": (c, TP2_ROWS, Identity(), c.shape),
        },
    )
    out = list(dcp.iter_canonical(path))
    assert [name for name, _ in out] == ["a", "b"]
    np.testing.assert_array_equal(out[0][1], a)
    np.testing.assert_array_equal(out[1][1], b)


def test_a_damaged_chunk_fails_its_checksum(tmp_path, expect_error):
    canonical = arange((1, 1, 64, 32))
    path = _write(tmp_path, {"model/w": (canonical, TP2_ROWS, Identity(), canonical.shape)})
    data_file = sorted((tmp_path / "data").rglob("*.safetensors"))[0]
    raw = bytearray(data_file.read_bytes())
    raw[-1] ^= 0xFF
    data_file.write_bytes(bytes(raw))
    with expect_error(CheckpointError, "checksum"):
        dcp.read_canonical(path, "model/w")


def test_an_unknown_key_is_named(tmp_path, expect_error):
    canonical = arange((1, 1, 32, 32))
    path = _write(tmp_path, {"model/w": (canonical, TP2_ROWS, Identity(), canonical.shape)})
    with expect_error(MissingKeyError, "model/nope"):
        dcp.read_canonical(path, "model/nope")


def test_a_canonical_shape_the_transform_does_not_fill_is_refused(expect_error):
    with expect_error(LayoutError, "canonical"):
        to_canonical(arange((1, 1, 32, 32)), Identity(), (1, 1, 64, 32))


class _Params(dict):
    """A stand-in for a model: ``parameters()`` is a dict of fake tensors."""

    def __init__(self, **requires_grad):
        super().__init__({name: _FakeTensor(flag) for name, flag in requires_grad.items()})

    def parameters(self):
        return self


class _FakeTensor:
    def __init__(self, requires_grad):
        self._requires_grad = requires_grad

    def get_requires_grad(self):
        return self._requires_grad


def test_a_subset_names_only_parameters_the_model_has(expect_error):
    model = _Params(a=True, b=False)
    with expect_error(MissingKeyError, "'c'"):
        dcp.ModelSubset(model, ["a", "c"])
    with expect_error(ValueError, "at least one parameter"):
        dcp.ModelSubset(model, [])
    assert dcp.ModelSubset(model, ["b", "a", "b"]).names == ("b", "a")


def test_trainable_keeps_the_parameters_that_require_a_gradient(expect_error):
    assert dcp.trainable(_Params(a=True, b=False, c=True)).names == ("a", "c")
    with expect_error(ValueError, "require a gradient"):
        dcp.trainable(_Params(a=False))
