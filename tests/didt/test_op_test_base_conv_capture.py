# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""OpTestBase nd_core_capture: only the reference run is graph captured, and its slices give the conv layout. No
device: ttnn is faked where these paths need it."""

from types import SimpleNamespace

import pytest

import tt_py_test_utils_common.op_test_base as otb
from tt_py_test_utils_common.op_test_base import OpTestBase

# argument text as graph capture recorded it on bh-43 (trimmed), as in test_nd_core_map.py
_MC = (
    "MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,"
    'shard_spec=ShardSpec{grid=[{"start":{"x":0,"y":0},"end":{"x":7,"y":9}], shape=[3296, 64], '
    "orientation=ShardOrientation::ROW_MAJOR},nd_shard_spec=std::nullopt)"
)
GRAPH = [
    {"node_type": "function_start", "counter": 1, "params": {"name": "Conv2dDeviceOperation"}, "arguments": []}
] + [
    {
        "node_type": "function_start",
        "counter": 2 + n,
        "params": {"name": "SliceWriteDeviceOperation"},
        "arguments": [
            f"SliceWriteParams(Shape([0, 0, {lo}, 0]), Shape([1, 256, {hi}, 512]), Shape([1, 1, 1, 1]))",
            "{Tensor(storage=DeviceStorage(),tensor_spec=TensorSpec(logical_shape=Shape([1, 1, 32768, 512]),"
            f"tensor_layout=TensorLayout(memory_config={_MC})))}}",
        ],
    }
    for n, (lo, hi) in enumerate(((0, 128), (128, 256)))
]


class FakeGraph:
    RunMode = SimpleNamespace(NORMAL="NORMAL")

    def __init__(self):
        self.captures = 0

    def begin_graph_capture(self, mode):
        self.captures += 1

    def end_graph_capture(self):
        return GRAPH


class Conv(OpTestBase):
    nd_core_capture = "conv2d"
    nd_conv_out_hw = (256, 256)  # set by test_sdxl_conv's run_device_operation from conv2d's output dims

    def __init__(self):  # skips OpTestBase.__init__: these tests need only the attribution state
        self._init_nd_state()
        self.runs = 0

    def run_device_operation(self):
        self.runs += 1
        return SimpleNamespace(shape=(1, 1, 256 * 256, 512))


@pytest.fixture
def graph(monkeypatch):
    g = FakeGraph()
    monkeypatch.setattr(otb, "ttnn", SimpleNamespace(graph=g))
    return g


def test_reference_run_is_captured_and_checks_are_not(graph):
    conv = Conv()
    out, captured = conv._run_reference(True)
    assert (graph.captures, conv.runs, captured) == (1, 1, GRAPH)
    out, captured = conv._run_reference(False)  # attribution off: plain run
    assert (graph.captures, conv.runs, captured) == (1, 2, None)
    assert conv.nd_attribution_enabled()


def test_captured_slices_give_the_conv_layout(graph):
    conv = Conv()
    out, captured = conv._run_reference(True)
    layout = conv._layout_for(out, captured)
    assert layout["kind"] == "owner" and layout["signature"].startswith("conv2d n0-1 h0-256 w0-128 BLOCK (3296, 64)")
    assert len(layout["cores"]) == 80


def test_unknown_capture_mode_is_refused(graph, expect_error):
    conv = Conv()
    conv.nd_core_capture = "matmul_config"
    with expect_error(ValueError, "unknown nd_core_capture"):
        conv._run_reference(True)


def test_check_iterations_reuse_the_reference_layout(graph):
    conv = Conv()
    out, captured = conv._run_reference(True)
    conv.nd_reference_layouts[0] = conv._layout_for(out, captured)
    assert conv._check_layout(out, 0) is conv.nd_reference_layouts[0]
    assert graph.captures == 1  # the check itself captures nothing
    unknown = conv._check_layout(out, 1)  # no reference layout for that activation
    assert unknown["kind"] == "none" and "captured layout is unknown" in unknown["reason"]


class Sharded:
    """A conv output left sharded in L1: no SliceWrite / ShardedToInterleaved in its graph."""

    shape = (1, 1, 1024, 1280)

    def memory_config(self):
        return SimpleNamespace(is_sharded=lambda: True)


def test_conv_left_sharded_uses_its_own_shard_spec(graph, monkeypatch):
    conv = Conv()
    monkeypatch.setattr(Conv, "_shard_layout", staticmethod(lambda shape, mc: {"kind": "owner", "signature": "shard"}))
    assert conv._layout_for(Sharded(), GRAPH[:1])["signature"] == "shard"


def test_capture_that_cannot_start_runs_plainly(graph, monkeypatch):
    def refuse(mode):
        raise RuntimeError("graph capture already active")

    monkeypatch.setattr(graph, "begin_graph_capture", refuse)
    conv = Conv()
    out, captured = conv._run_reference(True)
    assert (conv.runs, captured) == (1, None)
