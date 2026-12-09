"""Refinement 5: gen_reshape, gen_unsqueeze and gen_pad launch no device program exactly where native ttnn launches none
(native serves those calls as a view of the input's buffer, or returns the input itself), and their output equals the
native output: values (bit for bit), shape, padded shape, dtype, layout, memory config, buffer and tensor topology.

Cases: every reshape / unsqueeze / pad form of FLUX.2-dev in flux_gen_call_forms.json, plus the FLUX unsqueeze forms the
op refuses (front axis; the shim falls back to native, which is the same zero-program view), and a few view-rule edges.
"""
import importlib

import pytest
import torch
import ttnn

from .test_flux_noc_trid_hygiene import FORMS, _build, _id, gen_available

VIEW_OPS = ("reshape", "unsqueeze", "pad")
VIEW_FORMS = [e for e in FORMS if e["op"] in VIEW_OPS]

_DRAM = "MemoryConfig(memory_layout=TensorMemoryLayout::INTERLEAVED,buffer_type=BufferType::DRAM)"


def _t(shape, dtype="DataType.BFLOAT16", layout="Layout.TILE"):
    return ["T", list(shape), dtype, layout, _DRAM]


# (op, args) beyond the json: the view rule's edges, each on both sides of it.
EDGE_FORMS = [
    ("reshape", [_t((1, 1, 64, 96)), [64, 96]]),  # TILE, H unchanged: view
    ("reshape", [_t((2, 64, 96)), [1, 128, 96]]),  # TILE, H 64 -> 128, both tile multiples: view
    ("reshape", [_t((2, 16, 96)), [1, 32, 96]]),  # TILE, H 16 -> 32, 16 is not a tile multiple: copy
    ("reshape", [_t((2, 64, 96)), [2, 96, 64]]),  # last dim changes: copy
    ("reshape", [_t((2, 7, 96), layout="Layout.ROW_MAJOR"), [14, 96]]),  # ROW_MAJOR, last dim unchanged: view
    ("reshape", [_t((2, 7, 96), layout="Layout.ROW_MAJOR"), [2, 96, 7]]),  # ROW_MAJOR, last dim changes: copy
    ("reshape", [_t((1, 512, 128)), [1, 512, 128]]),  # identity: the input itself
    ("unsqueeze", [_t((1, 1), dtype="DataType.FLOAT32"), 2]),  # single element, new last axis: view
    ("unsqueeze", [_t((1, 256), dtype="DataType.FLOAT32"), -1]),  # W > 1, new last axis: copy
    ("pad", [_t((1, 4, 512, 128)), [[0, 0], [0, 0], [0, 0], [0, 0]], 0.0]),  # zero padding, every dim: the input
    ("pad", [_t((1, 4, 512, 128)), [[0, 0], [0, 32]], 0.0]),  # real padding: copy
]
EDGE_FORMS = [f for f in EDGE_FORMS if gen_available(f[0])]

# FLUX.2-dev unsqueeze forms gen_unsqueeze refuses (front axis; its golden validation test pins the refusal). Native
# serves them as views, which is what the G6 shim's fallback runs: the pass ties stock on them.
REFUSED_UNSQUEEZE_FORMS = [
    [_t((512,), dtype="DataType.FLOAT32"), 0],
    [_t((1, 512, 3072)), 1],
    [_t((1, 2048, 3072)), 0],
    [_t((1, 64, 128, 32), layout="Layout.ROW_MAJOR"), 0],
]
if not gen_available("unsqueeze"):
    REFUSED_UNSQUEEZE_FORMS = []


def _programs(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn()
    finally:
        graph = ttnn.graph.end_graph_capture()
    progs = [
        n["params"].get("name", "?")
        for n in graph
        if n.get("node_type") == "function_start" and "program_factory_type" in n.get("params", {})
    ]
    return out, progs


def _bits(t):
    t = ttnn.to_torch(t)
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def _check(device, op, raw_args, raw_kwargs=()):
    torch.manual_seed(0)
    args = [_build(a, device, 1) for a in raw_args]
    kwargs = {k: _build(v, device, 1) for k, v in raw_kwargs}
    x = args[0]
    g6 = getattr(importlib.import_module("ttnn.operations.gen_" + op), "gen_" + op)

    ref, ref_progs = _programs(lambda: getattr(ttnn, op)(*args, **kwargs))
    got, got_progs = _programs(lambda: g6(*args, **kwargs))

    stock_view = not ref_progs
    if stock_view:
        assert not got_progs, f"native launches no program, gen_{op} launched {got_progs}"
        assert got.buffer_address() == x.buffer_address(), "native returns a view of the input's buffer; g6 copied"
        # (Object identity / tensor_id are not compared: the ttnn op wrapper re-stamps the id of whatever native
        # returns, the input itself included. The buffer, spec and topology below are what a consumer sees.)
    else:
        assert len(got_progs) == 1, f"native launches {ref_progs}; gen_{op} must launch one program, got {got_progs}"
        assert got.buffer_address() != x.buffer_address()

    assert list(got.shape) == list(ref.shape)
    assert list(got.padded_shape) == list(ref.padded_shape)
    assert got.dtype == ref.dtype and got.layout == ref.layout
    assert got.memory_config() == ref.memory_config()
    assert str(got.tensor_topology()) == str(ref.tensor_topology())
    g, r = _bits(got), _bits(ref)
    assert g.shape == r.shape and torch.equal(g, r), "values differ from native"
    return stock_view


@pytest.mark.parametrize("entry", VIEW_FORMS, ids=[_id(e) for e in VIEW_FORMS])
def test_flux_form_no_program_where_stock_views(device, entry):
    _, args, kwargs = entry["form"]
    _check(device, entry["op"], args, kwargs)


@pytest.mark.parametrize("op,args", EDGE_FORMS, ids=[f"{o}-{i}" for i, (o, _) in enumerate(EDGE_FORMS)])
def test_view_rule_edges(device, op, args):
    _check(device, op, args)


@pytest.mark.parametrize(
    "args", REFUSED_UNSQUEEZE_FORMS, ids=[str(a[0][1]) + f"-dim{a[1]}" for a in REFUSED_UNSQUEEZE_FORMS]
)
def test_flux_unsqueeze_forms_are_accepted_and_are_a_view(device, args):
    # Before the widening of gen_unsqueeze (Refinement 4, 2026-12-02) these forms (a new axis that is not the last) were
    # refused and the model ran native; they are accepted now and must return the same view native returns.
    from ttnn.operations.gen_unsqueeze import gen_unsqueeze

    x = _build(args[0], device, 1)
    ref, ref_progs = _programs(lambda: ttnn.unsqueeze(x, args[1]))
    assert not ref_progs and ref.buffer_address() == x.buffer_address()
    out, out_progs = _programs(lambda: gen_unsqueeze(x, args[1]))
    assert not out_progs, "the op launched a program where native returns a view"
    assert out.buffer_address() == x.buffer_address()
    assert list(out.shape) == list(ref.shape) and list(out.padded_shape) == list(ref.padded_shape)
    assert out.dtype == ref.dtype and out.layout == ref.layout and out.memory_config() == ref.memory_config()
