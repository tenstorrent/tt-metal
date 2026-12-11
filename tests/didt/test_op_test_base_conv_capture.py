# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""OpTestBase nd_core_capture: only the reference run is graph captured, and its slices give the conv layout. No
device: ttnn is faked where these paths need it."""

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import tt_py_test_utils_common.op_test_base as otb
from tests.didt.test_op_test_base_min_loop import FAKE_TTNN, REFERENCE_RUNS, FakeOp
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


# Through run_op_test: a conv2d output of 2 x 32 positions x 64 channels written in two DRAM slices (one image row
# each), each slice block-sharded [32, 32] over two cores, so the four 32x32 tiles have four owners.
def _slice_write(n, row):
    mc = (
        "MemoryConfig(memory_layout=TensorMemoryLayout::BLOCK_SHARDED,buffer_type=BufferType::L1,"
        f'shard_spec=ShardSpec{{grid=[{{"start":{{"x":0,"y":{row}}},"end":{{"x":1,"y":{row}}}], shape=[32, 32], '
        "orientation=ShardOrientation::ROW_MAJOR},nd_shard_spec=std::nullopt)"
    )
    return {
        "node_type": "function_start",
        "counter": 2 + n,
        "params": {"name": "SliceWriteDeviceOperation"},
        "arguments": [
            f"SliceWriteParams(Shape([0, {row}, 0, 0]), Shape([1, {row + 1}, 32, 64]), Shape([1, 1, 1, 1]))",
            f"{{Tensor(storage=DeviceStorage(),tensor_layout=TensorLayout(memory_config={mc}))}}",
        ],
    }


LOOP_GRAPH = GRAPH[:1] + [_slice_write(n, row) for n, row in enumerate((0, 1))]
LOOP_WRONG = {2: (40, 40)}  # loop iteration -> wrong element: row 40 = image row 1 (slice 2), col 40 = shard column 1


class LoopGraph(FakeGraph):
    def __init__(self):
        super().__init__()
        self.active = False

    def begin_graph_capture(self, mode):
        super().begin_graph_capture(mode)
        self.active = True

    def end_graph_capture(self):
        self.active = False
        return LOOP_GRAPH


class LoopOut:
    shape = (1, 1, 64, 64)

    def __init__(self, iteration):
        self.tensor = torch.zeros(self.shape)
        if iteration in LOOP_WRONG:
            self.tensor[(0, 0) + LOOP_WRONG[iteration]] = 1.0

    def cpu(self):
        return [self.tensor]

    def deallocate(self, force):
        pass


class LoopConv(FakeOp):
    nd_core_capture = "conv2d"
    nd_conv_out_hw = (2, 32)

    def __init__(self, graph):
        super().__init__(loop_count=4, interval=1, op_seconds=0)
        self.graph, self.captured_runs = graph, []

    def run_device_operation(self):
        self.ops += 1
        if self.graph.active:
            self.captured_runs.append(self.ops)
        return LoopOut(self.ops - REFERENCE_RUNS - 1)


def test_run_op_test_captures_only_the_last_reference_run(monkeypatch, expect_error):
    graph = LoopGraph()
    monkeypatch.setattr(otb, "ttnn", SimpleNamespace(**vars(FAKE_TTNN), graph=graph))
    monkeypatch.delenv("DIDT_MIN_LOOP_SECONDS", raising=False)  # exactly loop_count iterations
    conv = LoopConv(graph)
    log = []
    sink = logger.add(lambda m: log.append(str(m)), level="DEBUG")
    try:
        with expect_error(AssertionError, ""):  # the injected mismatch fails the ND verdict
            conv.run_op_test()
    finally:
        logger.remove(sink)
    text = "".join(log)
    assert "Number of non-deterministic outputs on device 16 is 1" in text
    assert "ND core attribution failed" not in text and "ND layout lookup failed" not in text
    # one capture, on the last reference run; no check iteration is captured
    assert (graph.captures, conv.captured_runs, conv.ops) == (1, [REFERENCE_RUNS], REFERENCE_RUNS + 4)
    # every activation's reference reuses that one layout, and the failing check was attributed with it
    layouts = conv.nd_reference_layouts
    assert sorted(layouts) == list(range(REFERENCE_RUNS)) and all(l is layouts[0] for l in layouts.values())
    assert layouts[0]["kind"] == "owner" and layouts[0]["signature"].startswith("conv2d n0-1 h0-1 w0-32 BLOCK (32, 32)")
    assert conv.nd_core_layouts[16] is layouts[0]
    # the mismatch at loop iteration 2 lands on the core that wrote it
    assert conv.nd_core_hits == {16: {(1, 1): 1}} and conv.checks == 4
