import json, os, threading, traceback

_tl = threading.local()


def _mc(mc):
    import ttnn

    if mc is None:
        return None
    d = {"layout": str(mc.memory_layout).split(".")[-1], "buffer": str(mc.buffer_type).split(".")[-1], "str": str(mc)}
    s = mc.shard_spec
    if s is not None:
        d["shard"] = {
            "grid": [[[r.start.x, r.start.y], [r.end.x, r.end.y]] for r in s.grid.ranges()],
            "shape": list(s.shape),
            "orientation": str(s.orientation).split(".")[-1],
        }
    nd = getattr(mc, "nd_shard_spec", None)
    if nd is not None and s is None:
        d["nd"] = str(nd)
    return d


def _val(x):
    import ttnn

    if isinstance(x, ttnn.Tensor):
        return _tensor(x)
    if isinstance(x, ttnn.Shape):
        return {"Shape": [int(d) for d in x]}
    if isinstance(x, ttnn.MemoryConfig):
        return {"MemoryConfig": _mc(x)}
    if isinstance(x, ttnn.CoreRangeSet):
        return {"CoreRangeSet": [[[r.start.x, r.start.y], [r.end.x, r.end.y]] for r in x.ranges()]}
    if isinstance(x, (list, tuple)):
        return [_val(i) for i in x]
    if isinstance(x, (int, float, str, bool, type(None))):
        return x
    return {"repr": repr(x)}


def _tensor(t):
    d = {
        "T": True,
        "shape": [int(i) for i in t.shape],
        "padded": [int(i) for i in t.padded_shape],
        "dtype": str(t.dtype).split(".")[-1],
        "layout": str(t.layout).split(".")[-1],
        "storage": str(t.storage_type()).split(".")[-1],
    }
    try:
        d["tile"] = [int(v) for v in t.tile.tile_shape]
    except Exception:
        pass
    try:
        d["mc"] = _mc(t.memory_config())
    except Exception:
        pass
    try:
        d["pages"] = t.buffer_num_pages()
        d["topology"] = str(t.tensor_topology())
    except Exception:
        pass
    return d


def install():
    import ttnn

    native = ttnn.reshape
    out = os.environ["G6_CAPTURE"]

    def wrapper(*args, **kwargs):
        if getattr(_tl, "inside", False):
            return native(*args, **kwargs)
        _tl.inside = True
        try:
            rec = {
                "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0],
                "args": _val(list(args)),
                "kwargs": {k: _val(v) for k, v in kwargs.items()},
            }
            try:
                import importlib, sys

                importlib.import_module("ttnn.operations.gen_reshape")
                m = sys.modules["ttnn.operations.gen_reshape.gen_reshape"]
                g6 = m.gen_reshape
                if hasattr(m, "NATIVE_FALLBACK"):
                    m.NATIVE_FALLBACK = False
                if os.environ.get("G6_CAPTURE_TRY") == "1":
                    try:
                        g6(*args, **kwargs)
                        rec["g6"] = "ok"
                    except Exception as e:
                        rec["g6"] = "%s: %s" % (type(e).__name__, str(e).splitlines()[0][:200] if str(e) else "")
            except Exception as e:
                rec["g6"] = "import %r" % e
            try:
                res = native(*args, **kwargs)
                rec["native"] = _val(res) if isinstance(res, ttnn.Tensor) else repr(res)[:100]
                try:
                    rec["native_view"] = res.buffer_address() == args[0].buffer_address()
                except Exception:
                    pass
            except Exception as e:
                rec["native"] = "RAISE %s: %s" % (type(e).__name__, str(e).splitlines()[0][:300] if str(e) else "")
                raise
            finally:
                with open(out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            return res
        finally:
            _tl.inside = False

    wrapper.__name__ = "reshape"
    wrapper.__doc__ = native.__doc__
    ttnn.reshape = wrapper
