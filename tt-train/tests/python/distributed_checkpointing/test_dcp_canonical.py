# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Reading canonical arrays from a checkpoint on the host, device-free.

``FakeCheckpoint`` writes real checkpoint directories from device-layout arrays built by slicing
(``device_global``), so every case checks ``iter_canonical`` against the canonical array it started from: a fused
weight sharded over TP, a padded vocab weight whose padding must not come back, and a weight sharded on two dims.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from dcp_oracle import R, S, FakeCheckpoint, arange, device_global, world

import ttml.distributed_checkpointing as dcp
from ttml.distributed_checkpointing._canonical import to_canonical
from ttml.distributed_checkpointing._errors import CheckpointError, LayoutError
from ttml.distributed_checkpointing._layouts import Identity, Pad, fused_segments
from ttml.distributed_checkpointing._state_dict import only_trainable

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


def _read(path, name):
    return dict(dcp.iter_canonical(path))[name]


def test_a_fused_weight_saved_over_two_shards_reads_back_in_segment_order(tmp_path):
    sizes = (64, 32, 32)  # [Q; K; V]
    canonical = arange((1, 1, sum(sizes), 32))
    transform = fused_segments(2, sizes, 2)
    path = _write(tmp_path, {"model/qkv": (canonical, TP2_ROWS, transform, canonical.shape)})
    np.testing.assert_array_equal(_read(path, "qkv"), canonical)


def test_vocab_padding_is_left_out(tmp_path):
    canonical = arange((1, 1, 50, 32))
    transform = Pad(2, 50, 64)
    path = _write(tmp_path, {"model/fc": (canonical, TP2_ROWS, transform, (1, 1, 64, 32))})
    out = _read(path, "fc")
    assert out.shape == (1, 1, 50, 32)
    np.testing.assert_array_equal(out, canonical)


def test_a_weight_sharded_on_two_dims_reads_back_whole(tmp_path):
    canonical = arange((1, 1, 64, 64))
    path = _write(tmp_path, {"model/w": (canonical, ROWS2_COLS2, Identity(), canonical.shape)})
    np.testing.assert_array_equal(_read(path, "w"), canonical)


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
        list(dcp.iter_canonical(path))


def test_the_identity_hands_back_the_array_it_was_given():
    array = arange((1, 1, 32, 32))
    assert to_canonical(array, Identity(), array.shape) is array


def test_a_canonical_shape_the_transform_does_not_fill_is_refused(expect_error):
    with expect_error(LayoutError, "canonical"):
        to_canonical(arange((1, 1, 32, 32)), Identity(), (1, 1, 64, 32))
    with expect_error(LayoutError, "canonical"):
        to_canonical(arange((1, 1, 64, 32)), Pad(2, 50, 64), (1, 1, 60, 32))


def _live(role, requires_grad=False):
    """A stand-in for a ``LiveTensor``: ``only_trainable`` reads its role and whether its tensor requires a gradient."""
    return SimpleNamespace(
        info=SimpleNamespace(role=role), tensor=SimpleNamespace(get_requires_grad=lambda: requires_grad)
    )


def test_only_trainable_keeps_trained_parameters_and_every_buffer():
    trained, frozen, buffer = _live("param", True), _live("param", False), _live("buffer")
    assert only_trainable([frozen, trained, buffer]) == [trained, buffer]


def test_only_trainable_refuses_a_model_with_nothing_to_train():
    with pytest.raises(CheckpointError, match="requires a gradient"):
        only_trainable([_live("param", False), _live("buffer")])
