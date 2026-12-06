# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC PACK (no device): the packed all-reduce payload layout of ``ttnn/fused/ar_pack`` and the byte addresses the kernels use.

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest models/demos/blackhole/qwen4_35b_a3b/tests/test_ar_pack_no_device.py
"""

import os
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

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import ar_pack as ap

USERS = ap.USERS


def tile_byte(row: int, col: int) -> int:
    """Byte offset of bf16 element (row, col) of a 32 x (32 n) TILE tensor (n tiles side by side, tile = 4 faces of 16 x 16)."""
    tile, c = divmod(col, 32)
    return tile * 2048 + ((row >> 4) * 2 + (c >> 4)) * 512 + (row & 15) * 32 + (c & 15) * 2


@pytest.mark.parametrize("users", USERS)
def test_layout_is_a_bijection_onto_the_payload(users):
    rows, cols = ap.layout_index(users)
    assert rows.shape == (users, 2048)
    pos = (rows * ap.packed_width(users) + cols).flatten()
    assert pos.unique().numel() == users * 2048 == 32 * ap.packed_width(users)  # dense: no dead row, nothing unused


@pytest.mark.parametrize("users", USERS)
def test_pack_unpack_roundtrip_live_rows_exact_dead_rows_zero(users):
    x = torch.randn(1, 1, 32, 2048).bfloat16()
    packed = ap.pack_torch(x, users)
    assert tuple(packed.shape) == (1, 1, 32, 64 * users) and ap.is_packed(packed) == users
    back = ap.unpack_torch(packed, users)
    assert torch.equal(back[0, 0, :users], x[0, 0, :users])
    assert not back[0, 0, users:].any()


@pytest.mark.parametrize("users", USERS)
def test_pack_commutes_with_the_sum(users):
    xs = [torch.randn(1, 1, 32, 2048).float() for _ in range(4)]  # a "ring" of 4 partials, summed in a fixed order
    plain = sum(xs[1:], xs[0])
    packed = sum((ap.pack_torch(x, users) for x in xs[1:]), ap.pack_torch(xs[0], users))
    assert torch.equal(ap.unpack_torch(packed, users)[0, 0, :users], plain[0, 0, :users])


@pytest.mark.parametrize("users", USERS)
def test_kernel_addresses_match_the_layout(users):
    """``ar_pack::group`` (page, offset of the rows of group 2 g + f) + 32 B per user + 2 B per element is the tile byte of the layout."""
    rows, cols = ap.layout_index(users)
    for h in range(2048):
        g, f, k = h >> 5, (h >> 4) & 1, h & 15
        page, offset = ap.group(users, g, f)
        assert offset % 64 == 0 and (users * 32) % 64 == 0  # aligned for DRAM too
        assert offset + users * 32 <= (offset // 512 + 1) * 512  # the B rows stay inside one face
        for u in range(users):
            assert page * 2048 + offset + u * 32 + k * 2 == tile_byte(int(rows[u, h]), int(cols[u, h]))


@pytest.mark.parametrize("users", USERS)
def test_consumer_tile_is_two_runs_into_faces_0_and_1(users):
    """A consumer tile g gets rows 0..B-1 of faces 0 / 1 as 2 runs of B * 32 B: row u of face f holds hidden 32 g + 16 f + k of user u."""
    x = torch.randn(1, 1, 32, 2048).bfloat16()
    payload = ap.pack_torch(x, users).reshape(32, -1)
    rows, cols = ap.layout_index(users)
    flat = torch.zeros(2 * users * 1024, dtype=torch.bfloat16)  # the payload as bytes-in-order (bf16 words), tile-major
    for r in range(32):
        for c in range(payload.shape[1]):
            flat[tile_byte(r, c) // 2] = payload[r, c]
    for g in (0, 1, 31, 63):
        tile = torch.zeros(1024, dtype=torch.bfloat16)  # one consumer tile in word order
        for f in range(2):
            page, offset = ap.group(users, g, f)
            run = flat[(page * 2048 + offset) // 2 : (page * 2048 + offset) // 2 + users * 16]
            tile[f * 256 : f * 256 + users * 16] = run
        for u in range(users):
            for f in range(2):
                got = tile[f * 256 + u * 16 : f * 256 + u * 16 + 16]
                assert torch.equal(got, x[0, 0, u, 32 * g + 16 * f : 32 * g + 16 * f + 16])


def test_is_packed_only_for_supported_widths():
    class T:
        def __init__(self, w):
            self.shape = (1, 1, 32, w)

    assert [ap.is_packed(T(64 * b)) for b in (2, 4, 8, 16, 32)] == [2, 4, 8, 16, None]
    assert ap.is_packed(T(2048)) is None and ap.is_packed(T(192)) is None


def test_converter_layer_moe_sets_the_tail_pack_only_around_one_call_and_only_if_the_tail_has_it():
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model_build import ConverterLayer

    seen = []
    tail = SimpleNamespace(pack=None)
    shard = SimpleNamespace(
        blk=SimpleNamespace(tail=tail), partial=lambda block: seen.append(tail.pack) or ("partial", block)
    )
    layer = SimpleNamespace(moe_shard=shard)
    assert ConverterLayer.moe(layer, "x", None, pack=4) == ("partial", "x") and seen == [4] and tail.pack is None
    ConverterLayer.moe(layer, "x", None)
    assert seen == [4, None]  # no pack requested: the tail is left alone
    old = SimpleNamespace()  # a tail without the packing writer (R1 off / not merged): the partial stays unpacked
    layer = SimpleNamespace(
        moe_shard=SimpleNamespace(blk=SimpleNamespace(tail=old), partial=lambda block: seen.append("plain"))
    )
    ConverterLayer.moe(layer, "x", None, pack=4)
    ConverterLayer.moe(
        SimpleNamespace(moe_shard=SimpleNamespace(blk=SimpleNamespace(tail=None), partial=lambda b: None)),
        "x",
        None,
        pack=4,
    )
    assert seen[-1] == "plain" and not hasattr(old, "pack")


class _FakeTensor:
    def __init__(self, shape, addr, layout=None):
        self.shape, self._addr, self.layout = tuple(shape), addr, layout

    def buffer_address(self):
        return self._addr


def test_routed_tail_with_pack_writes_the_packed_payload_and_not_tail_out(monkeypatch):
    """The seam of QWEN4_AR_PACK on the R1 tail: with ``pack`` set the packing writer replaces the stock one and the output tensor of the
    program is the packed payload (``tail.out`` is NOT written, so every consumer must read the payload); with pack = None nothing changed.
    """
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et

    allocated = []

    def fake_from_torch(t, **kw):
        allocated.append(tuple(t.shape))
        return _FakeTensor(t.shape, 4096 * len(allocated))

    calls = []
    monkeypatch.setattr(et.ttnn, "from_torch", fake_from_torch)
    monkeypatch.setattr(et.ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    monkeypatch.setattr(
        et.ttnn, "TensorAccessorArgs", lambda t: SimpleNamespace(get_compile_time_args=lambda: [len(t.shape), 7])
    )
    monkeypatch.setattr(et.ttnn, "generic_op", lambda io, program: calls.append((io, program)) or io[-1])
    geo = SimpleNamespace(tokens=32, hidden=2048, top_k=8, local_lo=0, local_experts=64)
    tail = et.RoutedTail(object(), geo, with_shared=True)
    assert allocated == [(1, 1, 32, 2048)] and tail.pack is None
    ins = [
        _FakeTensor((256, 2048), 1, et.ttnn.TILE_LAYOUT),
        _FakeTensor((32, 8), 2),
        _FakeTensor((32, 8), 3),
        _FakeTensor((1, 1, 32, 2048), 4),
    ]

    out = tail(*ins)  # stock
    io, program = calls[-1]
    writer = program.kernels[1]
    assert (
        out is tail.out
        and io[-1] is tail.out
        and writer.kernel_source == et.STOCK_WRITER
        and allocated == [(1, 1, 32, 2048)]
    )

    tail.pack = 4  # the packed payload of 4 live rows
    out = tail(*ins)
    io, program = calls[-1]
    writer = program.kernels[1]
    assert out is not tail.out and tail.out not in io and tuple(out.shape) == (1, 1, 32, 256) and io[-1] is out
    assert writer.kernel_source == et.PACK_WRITER and list(writer.compile_time_args)[:2] == [16, 4]
    assert allocated == [(1, 1, 32, 2048), (1, 1, 32, 256)]
    assert tail(*ins) is out  # persistent: allocated once per B
    tail.pack = None
    assert tail(*ins) is tail.out
