# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only (run it under the mock Galaxy or with ttnn's host side): the BFP8 shared-order container of
fused/moe/prepare.py (``--dtype bfloat8_b``, a diagnostic) and its selection in fused/moe/shared.py
(HY4_SHARED_BFP8_LAYERS). The default container's stamp is unchanged; a BFP4 reader refuses BFP8 files and the
reverse; the env names layers of the list only and needs the BFP8 root; the decode side's accessors refuse a BFP8
layer."""

import json
import os

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.experimental.hy4_preview.fused.moe import prepare, shared  # noqa: E402

SPLIT = "tp8g4"
KINDS = ("gate_up", "down")


def test_default_stamp_unchanged():
    default = prepare.shared_stamp(SPLIT, kinds=KINDS)
    assert default == prepare.shared_stamp(SPLIT, kinds=KINDS, dtype="bfloat4_b")
    assert default["dtype"] == "bfloat4_b" and default["format"] == prepare.FORMAT_SHARED
    assert default["entry_bytes_per_bank"] == {"gate_up": 221184, "down": 110592}
    assert default["rounding"] == "host, once: BFP4 of the source value"


def test_bfp8_stamp_differs_in_dtype_only():
    a, b = prepare.shared_stamp(SPLIT, kinds=KINDS), prepare.shared_stamp(SPLIT, kinds=KINDS, dtype="bfloat8_b")
    assert {k for k in a if a[k] != b[k]} == {"dtype", "rounding", "entry_bytes_per_bank"}
    assert b["dtype"] == "bfloat8_b"
    assert b["entry_bytes_per_bank"] == {"gate_up": 221184 // 576 * 1088, "down": 110592 // 576 * 1088}


def _manifest(root, layer, dtype):
    path = prepare.shared_manifest_path(root, layer, SPLIT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"layer": layer, "stamp": prepare.shared_stamp(SPLIT, kinds=KINDS, dtype=dtype)}))


@pytest.mark.parametrize("on_disk, reader", [("bfloat8_b", "bfloat4_b"), ("bfloat4_b", "bfloat8_b")])
def test_reader_refuses_the_other_dtype(tmp_path, on_disk, reader, expect_error):
    _manifest(tmp_path, 7, on_disk)
    with expect_error(AssertionError, "another shared-order container"):
        prepare.load_shared(None, tmp_path, 7, SPLIT, kinds=KINDS, dtype=reader)


def test_host_stream_bfp8_is_closer():
    # ttnn.from_torch of a BFP tile tensor opens the board without the mock (its siblings' guard, test_prerounded_host)
    if not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        pytest.skip("host arithmetic: run under the mock Galaxy")
    torch.manual_seed(0)
    w = torch.randn(64, 256) * torch.rand(64, 1) * 0.05
    err = {}
    for name, dt in prepare.SHARED_DTYPES.items():
        t = prepare.host_stream(w, dt)
        assert t.dtype == dt
        err[name] = ((ttnn.to_torch(t).float().reshape(w.shape) - w).norm() / w.norm()).item()
    assert err["bfloat8_b"] < err["bfloat4_b"] / 8, err


def test_layer_set():
    assert shared.layer_set("16-19,30") == {16, 17, 18, 19, 30}
    assert shared.layer_set("") == set()


def test_bfp8_env(monkeypatch, expect_error):
    monkeypatch.delenv(shared.BFP8_LAYERS_ENV, raising=False)
    monkeypatch.delenv(shared.BFP8_ROOT_ENV, raising=False)
    assert shared.bfp8_layers(range(1, 52)) == ((), None)
    monkeypatch.setenv(shared.BFP8_LAYERS_ENV, "16-18")
    with expect_error(AssertionError, shared.BFP8_ROOT_ENV):
        shared.bfp8_layers(range(1, 52))
    monkeypatch.setenv(shared.BFP8_ROOT_ENV, "/x")
    assert shared.bfp8_layers(range(1, 52)) == ((16, 17, 18), "/x")
    with expect_error(AssertionError, "not shared layers"):
        shared.bfp8_layers(range(1, 17))


def test_decode_side_refuses_bfp8_layer(expect_error):
    s = object.__new__(shared.SharedLayers)
    s.bfp8, s.tensors = (16,), {15: {"gate_up": "g15", "down": "d15"}, 16: {"gate_up": "g16", "down": "d16"}}
    assert s.gate_up(15) == "g15" and s.down(15) == "d15"
    for get in (s.gate_up, s.down):
        with expect_error(AssertionError, "decode reads BFP4"):
            get(16)
