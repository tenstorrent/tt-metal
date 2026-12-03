"""CPU (no ttnn): pone_argdiff's normalization and diff (value / address / sequence classes)."""

import importlib.util
import os

_P = os.path.join(os.path.dirname(__file__), "pone_argdiff.py")
_spec = importlib.util.spec_from_file_location("pone_argdiff", _P)
AD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AD)


class Tensor:  # (the recorder recognizes ttnn's Tensor by type name)
    def __init__(self, shape, addr):
        self.shape, self.dtype, self.layout, self._a = shape, "BFLOAT16", "TILE", addr

    def is_allocated(self):
        return True

    def buffer_address(self):
        return self._a

    def memory_config(self):
        class M:
            buffer_type = "DRAM"

            def is_sharded(self):
                return False

        return M()


def _row(op, args, kw, caller="attention.py:1:f"):
    addrs = []
    return dict(phase="fwd", op=op, args=AD.norm(args, addrs), kw=AD.norm(kw, addrs), addrs=addrs, caller=caller)


def test_norm_keeps_values_drops_addresses():
    addrs = []
    n = AD.norm([Tensor([1, 1, 32, 64], 0x100), 5, [1, 2], {"k": 3.0}], addrs)
    assert n[0] == ["T", [1, 1, 32, 64], "BFLOAT16", "TILE", "DRAM"] and n[1:] == [5, [1, 2], {"k": 3.0}]
    assert addrs == [0x100]


def test_diff_classes():
    a = [
        _row("ttnn.matmul", [Tensor([1, 32], 1), Tensor([32, 32], 2)], {}),
        _row("ttnn.bringup.run_prepared", ["pp", [Tensor([4], 3)], [160, 0, 5]], {}, "rope.py:9:_rows"),
        _row("ttnn.slice", [Tensor([8], 4)], {"start": 0}, "attention.py:7:g"),
        _row("ttnn.add", [Tensor([8], 5)], {}),
    ]
    b = [
        _row("ttnn.matmul", [Tensor([1, 32], 1), Tensor([32, 32], 2)], {}),
        _row("ttnn.bringup.run_prepared", ["pp", [Tensor([4], 9)], [4096, 0, 5]], {}, "rope.py:9:_rows"),
        _row("ttnn.slice", [Tensor([8], 4)], {"start": 0}, "attention.py:7:g"),
        _row("ttnn.typecast", [Tensor([8], 5)], {}),
        _row("ttnn.add", [Tensor([8], 5)], {}),
    ]
    d = AD.diff(a, b)
    assert [r["op"] for r in d["value"]] == ["ttnn.bringup.run_prepared"]
    assert d["value"][0]["diffs"][0][1:] == (160, 4096)
    assert [r["op"] for r in d["address"]] == ["ttnn.bringup.run_prepared"]
    assert len(d["sequence"]) == 1 and d["sequence"][0]["tag"] == "insert"
    s = AD.summary(d)
    assert list(s)[0] == "ttnn.bringup.run_prepared @ rope.py:9:_rows"
    assert s["ttnn.bringup.run_prepared @ rope.py:9:_rows"] == {"value": 1, "address": 1}


def test_shape_change_is_a_value_diff():
    a = [_row("ttnn.slice", [Tensor([1, 1, 1024, 64], 1)], {})]
    b = [_row("ttnn.slice", [Tensor([1, 1, 2048, 64], 1)], {})]
    d = AD.diff(a, b)
    assert len(d["value"]) == 1 and d["value"][0]["diffs"][0][0].endswith(".tensor")


def test_kept_and_attribution():
    def node(kind, addr, size=0, typ="DRAM"):
        return dict(node_type=kind, params=dict(device_id=0, address=addr, size=size, type=typ))

    g = [
        node("buffer_allocate", 100, 64),
        node("buffer_allocate", 200, 32),
        dict(node_type="function_start", params={}),
        node("buffer_deallocate", 100),
        node("buffer_allocate", 300, 16, "L1"),
    ]
    k = AD.kept(g)
    assert k == [("DRAM", 200, 32), ("L1", 300, 16)]
    rows = [dict(op="ttnn.add", caller="model.py:1:f", out_addrs=[200])]
    assert AD.attribute(k, rows) == [("DRAM", 200, 32, "ttnn.add@model.py:1:f"), ("L1", 300, 16, "?")]
