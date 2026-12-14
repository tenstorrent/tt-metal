# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU run of the halo row split in `_t_neighbor_pad`: a row wider than a fabric packet goes in pieces."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[2] / "layers" / "audio_ops.py"


class Chips:
    """A mesh tensor on a line of chips: `data` is (chips, B, T, C), `shape` is one chip's."""

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        return tuple(self.data.shape[1:])

    def element_size(self):
        return self.data.element_size()


class Ttnn:
    def __init__(self, payload):
        self.payload = payload

    def get_tt_fabric_max_payload_size_bytes(self):
        return self.payload

    def slice(self, x, begins, ends):
        return Chips(x.data[(slice(None), *(slice(b, e) for b, e in zip(begins, ends)))].clone())

    def concat(self, tensors, dim):
        return Chips(torch.cat([t.data for t in tensors], dim=dim + 1))

    def deallocate(self, x):
        x.data = None


class Manager:
    """The halo exchange of a line, written into two buffers per output shape used in turn, as CCLManager's."""

    num_links = 1

    def __init__(self, payload):
        self.payload, self.buffers, self.calls = payload, {}, 0

    def get_np_ping_pong_semaphore(self, axis):
        return axis

    def neighbor_pad_persistent_buffer(self, x, *, dims, pad_left, pad_right, **_):
        assert x.shape[2] * x.element_size() <= self.payload, "a row wider than a fabric packet"
        self.calls += 1
        d, (left, right) = x.data, (pad_left[0], pad_right[0])
        edge = torch.zeros_like(d[:1])
        before = torch.cat([edge, d[:-1]])[:, :, d.shape[2] - left :]
        after = torch.cat([d[1:], edge])[:, :, :right]
        out = torch.cat([before, d, after], dim=2)
        pair = self.buffers.setdefault(tuple(out.shape), [Chips(torch.empty_like(out)), Chips(torch.empty_like(out))])
        pair.reverse()
        pair[0].data.copy_(out)
        return pair[0]


class TwoAxes(SimpleNamespace):
    factor = 4


def halo(channels, payload, config):
    tree = ast.parse(SOURCE.read_text())
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_row_pieces", "_t_neighbor_pad")]
    names = {"ttnn": Ttnn(payload), "AudioTParallelConfig": TwoAxes}
    exec(
        compile("from __future__ import annotations\n" + ast.unparse(ast.Module(wanted, [])), str(SOURCE), "exec"),
        names,
    )
    manager = Manager(payload)
    x = Chips(torch.randn(4, 1, 6, channels, generator=torch.Generator().manual_seed(channels)))
    out = names["_t_neighbor_pad"](x, pad_left=2, pad_right=1, parallel_config=config, ccl_manager=manager)
    return out, manager, names["_row_pieces"]


ONE_AXIS = SimpleNamespace(factor=4, mesh_axis=1)
TWO_AXES = TwoAxes(axis0=SimpleNamespace(mesh_axis=0), axis1=SimpleNamespace(mesh_axis=1))


@pytest.mark.parametrize("config", [ONE_AXIS, TWO_AXES], ids=["one_axis", "two_axes"])
@pytest.mark.parametrize("channels, pieces", [(1024, 1), (2048, 2), (3072, 3)])
def test_split_halo_equals_the_unsplit_one(channels, pieces, config):
    """4 B values on the fabric's default 4352 B payload: 1024 channels fit, 2048 and 3072 go in pieces."""
    exchanges = 2 if config is TWO_AXES else 1
    whole, unsplit, _ = halo(channels, 1 << 20, config)
    assert unsplit.calls == exchanges
    out, manager, _ = halo(channels, 4352, config)
    assert manager.calls == pieces * exchanges
    assert out.data.numpy().tobytes() == whole.data.numpy().tobytes()


def test_row_pieces(expect_error):
    _, _, row_pieces = halo(1024, 4352, ONE_AXIS)
    assert row_pieces(2048, 4, 8192) == 1
    assert row_pieces(2048, 4, 4352) == 2
    assert row_pieces(2048, 4, 4000) == 4
    with expect_error(ValueError, "no equal cut"):
        row_pieces(1090, 4, 4352)
