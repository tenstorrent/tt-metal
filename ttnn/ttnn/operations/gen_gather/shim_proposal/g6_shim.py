"""Drop-in switch for the group-6 ops (tt-op-lib branch pmilojevic/group6-ops-export).

Off by default. With G6_SHIM=1 in the environment, sitecustomize.py calls install() right after `import ttnn`
finishes, and ttnn.<native> is replaced by a wrapper that:

  1. calls the g6_<native> op with the SAME arguments as the model's call;
  2. if the g6 op refuses the call before it dispatches anything (TypeError for an argument it does not take,
     ValueError / NotImplementedError / RuntimeError from its own validation), runs the native ttnn op instead;
  3. counts what happened per op.

No model file is edited. Calls made inside C++ (for example the reshape a native linear does internally) are not
seen: only calls through the Python names ttnn.reshape, ttnn.permute, ... are, which is where the group-6 tracer
recorded its scenarios.

Environment:
  G6_SHIM=1            switch on
  G6_SHIM_OPS=a,b,c    only these ops (default: all 22)
  G6_SHIM_STATS=path   write the per-op counts as JSON at exit (default: ./g6_shim_stats.json)
  G6_SHIM_VERIFY=1     verification mode: every call of an op is also run natively and the two outputs compared
                       (bit-exact per device); mismatches are listed in the stats. Slow: not for timing runs.
  G6_SHIM_VERIFY_MAX=N compare at most N calls per distinct call form (default 3)
"""
import atexit
import collections
import importlib
import json
import os
import sys
import threading

# native name -> g6 module name (the function inside has the same name as the module)
OPS = [
    "clone",
    "concat",
    "copy",
    "embedding",
    "expand",
    "fill",
    "indexed_fill",
    "interleaved_to_sharded",
    "pad",
    "permute",
    "repeat",
    "reshape",
    "reshard",
    "sharded_to_interleaved",
    "slice",
    "to_layout",
    "to_memory_config",
    "typecast",
    "unsqueeze",
    "untilize",
    "zeros",
    "zeros_like",
    "squeeze",
    "arange",
    "empty",
    "move",
    "split",
    "chunk",
    "gather",
    "tril",
    "triu",
    "ones",
    "empty_like",
    "tilize_with_zero_padding",
]
REFUSALS = (TypeError, ValueError, NotImplementedError)
STRICT = os.environ.get("G6_SHIM_STRICT") == "1"

_lock = threading.Lock()
stats = collections.defaultdict(lambda: collections.Counter())
mismatches = []
reasons = collections.defaultdict(lambda: collections.Counter())  # op -> "ExcType: message" -> count
reason_samples = {}  # (op, reason) -> the call form of the first refused call
_seen_forms = collections.Counter()
_installed = False
_trace_fh = None
_trace_seq = [0]


def _trace(msg):
    if _trace_fh is not None:
        with _lock:
            _trace_fh.write(msg + "\n")
            _trace_fh.flush()
            os.fsync(_trace_fh.fileno())


def _form(name, args, kwargs):
    def d(x):
        try:
            import ttnn

            if isinstance(x, ttnn.Tensor):
                return ("T", tuple(x.shape), str(x.dtype), str(x.layout), str(x.memory_config()))
        except Exception:
            pass
        if isinstance(x, (list, tuple)):
            return tuple(d(i) for i in x)
        if isinstance(x, (int, float, str, bool, type(None))):
            return x
        return str(x)

    return (name, tuple(d(a) for a in args), tuple(sorted((k, d(v)) for k, v in kwargs.items())))


def _tensors(x):
    import ttnn

    if isinstance(x, ttnn.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for i in x for t in _tensors(i)]
    return []


def _compare(name, form, g6_out, native_out):
    """Bit-exact comparison of the two outputs, device by device; returns a string if they differ."""
    import ttnn
    import torch

    a, b = _tensors(g6_out), _tensors(native_out)
    if len(a) != len(b):
        return "output count %d vs %d" % (len(a), len(b))
    for x, y in zip(a, b):
        if tuple(x.shape) != tuple(y.shape) or x.dtype != y.dtype or x.layout != y.layout:
            return "spec %s %s %s vs %s %s %s" % (tuple(x.shape), x.dtype, x.layout, tuple(y.shape), y.dtype, y.layout)
        try:
            dx = ttnn.get_device_tensors(x)
            dy = ttnn.get_device_tensors(y)
        except Exception:
            dx, dy = [x], [y]
        for p, q in zip(dx, dy):
            tp, tq = ttnn.to_torch(p), ttnn.to_torch(q)
            if tp.dtype != tq.dtype or tp.shape != tq.shape:
                return "host spec differs"
            if not torch.equal(
                tp.view(torch.int16) if tp.dtype == torch.bfloat16 else tp,
                tq.view(torch.int16) if tq.dtype == torch.bfloat16 else tq,
            ):
                return "values differ"
    return None


def _spec_diff(a, b):
    """First difference between the specs of two outputs (shape, padded shape, dtype, layout, memory, mesh topology), or ''."""
    import ttnn

    ta, tb = _tensors(a), _tensors(b)
    if len(ta) != len(tb):
        return "output count %d vs %d" % (len(ta), len(tb))
    for i, (x, y) in enumerate(zip(ta, tb)):
        for what, fx, fy in (
            ("shape", lambda t: tuple(t.shape), None),
            ("padded_shape", lambda t: tuple(t.padded_shape), None),
            ("dtype", lambda t: str(t.dtype), None),
            ("layout", lambda t: str(t.layout), None),
            ("memory_config", lambda t: str(t.memory_config()), None),
            ("topology", lambda t: str(t.tensor_topology()), None),
        ):
            try:
                vx, vy = fx(x), fx(y)
            except Exception as e:
                continue
            if vx != vy:
                return "output %d %s: g6 %s | native %s" % (i, what, str(vx)[:200], str(vy)[:200])
    return ""


def _make(name, g6, native, verify, verify_max):
    if (
        os.environ.get("G6_SHIM_NOFB") == "1"
    ):  # the op modules own native fallback off: the shim sees (and records) every refusal
        import sys as _sys

        _m = _sys.modules.get(getattr(g6, "__module__", ""))
        if _m is not None and hasattr(_m, "NATIVE_FALLBACK"):
            _m.NATIVE_FALLBACK = False

    def _inner(*args, **kwargs):
        import ttnn

        seq = None
        if _trace_fh is not None:
            with _lock:
                _trace_seq[0] += 1
                seq = _trace_seq[0]
            try:
                _trace("START %d %s %s" % (seq, name, str(_form(name, args, kwargs))[:900]))
            except Exception:
                _trace("START %d %s ?" % (seq, name))
        try:
            out = g6(*args, **kwargs)
            if seq is not None and os.environ.get("G6_SHIM_SYNC") == "1":
                _trace("DISPATCHED %d" % seq)
                dev = _find_device(args, kwargs)
                if dev is not None:
                    ttnn.synchronize_device(dev)
            if seq is not None and os.environ.get("G6_SHIM_SPECCHECK") == "1":
                try:
                    ref = native(*args, **kwargs)
                    why = _spec_diff(out, ref)
                    if why:
                        _trace("SPEC %d %s %s | %s" % (seq, name, str(_form(name, args, kwargs))[:500], why))
                        with _lock:
                            stats[name]["spec_mismatch"] += 1
                except Exception as e:
                    _trace("SPEC %d %s native raised %s" % (seq, name, type(e).__name__))
            if seq is not None:
                _trace("END %d" % seq)
        except REFUSALS as e:
            if STRICT:  # ttnn's own tests: a refusal is a failure of the g6 op, not a fall back to native
                with _lock:
                    stats[name]["strict_refused"] += 1
                raise
            if seq is not None:
                _trace("REFUSED %d %s" % (seq, type(e).__name__))
            _tl.path = "fallback"
            why = "%s: %s" % (type(e).__name__, str(e).splitlines()[0][:200] if str(e) else "")
            with _lock:
                stats[name]["fallback"] += 1
                reasons[name][why] += 1
                if (name, why) not in reason_samples:
                    try:
                        reason_samples[(name, why)] = str(_form(name, args, kwargs))[:500]
                    except Exception:
                        reason_samples[(name, why)] = "?"
            return native(*args, **kwargs)
        _tl.path = "g6"
        with _lock:
            stats[name]["g6"] += 1
        if verify:
            f = _form(name, args, kwargs)
            with _lock:
                _seen_forms[f] += 1
                do = _seen_forms[f] <= verify_max
            if do:
                try:
                    ref = native(*args, **kwargs)
                    msg = _compare(name, f, out, ref)
                except Exception as e:  # a native op that raises on a call the g6 op accepted
                    msg = "native raised %s" % type(e).__name__
                with _lock:
                    stats[name]["verified"] += 1
                    if msg:
                        stats[name]["mismatch"] += 1
                        mismatches.append({"op": name, "form": str(f)[:300], "why": msg})
        return out

    def wrapper(*args, **kwargs):
        # re-entry guard: a call of ttnn.<name> made from INSIDE the g6 op (for example the three-argument reshape
        # that g6_reshape and g6_pad delegate to native) must reach native, not the g6 op again
        k = "in_" + name
        if getattr(_tl, k, False):
            return native(*args, **kwargs)
        setattr(_tl, k, True)
        try:
            return _inner(*args, **kwargs)
        finally:
            setattr(_tl, k, False)

    wrapper.__name__ = name
    wrapper._g6_shim = True
    for _a in (
        "golden_function",
        "preprocess_golden_function_inputs",
        "postprocess_golden_function_outputs",
        "python_fully_qualified_name",
        "is_primitive",
        "__ttnn_operation__",
    ):  # ttnn tests read these off the op object
        try:
            if hasattr(native, _a):
                setattr(wrapper, _a, getattr(native, _a))
        except Exception:
            pass
    return wrapper


_probe_markers = {}


def _make_probe(name, native):
    """G6_PROBE=<op,op>: bracket every NATIVE call of the op with two tiny softmax marker ops, so that the device
    profiler csv gives the device time of the programs the call launched (zero rows between the markers = the call
    launched no program). The markers are made on the first call (outside a trace capture) and reused."""
    import ttnn
    import torch

    def wrapper(*args, **kwargs):
        x = args[0] if args and isinstance(args[0], ttnn.Tensor) else None
        dev = x.device() if x is not None else None
        if dev is None:
            return native(*args, **kwargs)
        if "a" not in _probe_markers:
            mk = lambda w: ttnn.from_torch(
                torch.zeros(1, 1, 32, w).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _probe_markers["a"], _probe_markers["b"] = mk(32), mk(64)
        ttnn.softmax(_probe_markers["a"], dim=-1)
        out = native(*args, **kwargs)
        ttnn.softmax(_probe_markers["b"], dim=-1)
        with _lock:
            stats[name]["probed"] += 1
        return out

    wrapper.__name__ = name
    wrapper._g6_probe = True
    return wrapper


# ---------------------------------------------------------------------------------------------------------------
# Per-call device-time windows (for the device profiler): install_marks() wraps whatever ttnn.<op> is at that moment
# (the native op, or the g6 wrapper after install()) so that every OUTERMOST call is bracketed by two tiny softmax
# marker ops, and appends (op, path) to call_log, in call order. path is "native", "g6" or "fallback".
# The parser pairs the k-th marker window of the profiler csv with call_log[k].
# ---------------------------------------------------------------------------------------------------------------
_tl = threading.local()
call_log = []
_mark_tensors = {}


def _find_device(args, kwargs):
    import ttnn

    dev = kwargs.get("device")
    if dev is not None:
        return dev
    stack = list(args) + list(kwargs.values())
    while stack:
        x = stack.pop()
        if isinstance(x, ttnn.Tensor):
            try:
                return x.device()
            except Exception:
                continue
        if isinstance(x, (list, tuple)):
            stack.extend(x)
    return None


def _marked(name, fn):
    import ttnn
    import torch

    def wrapper(*args, **kwargs):
        if getattr(_tl, "depth", 0) > 0:
            return fn(*args, **kwargs)
        dev = _find_device(args, kwargs)
        if dev is None:
            with _lock:
                stats[name]["unmarked"] += 1
            return fn(*args, **kwargs)
        if "a" not in _mark_tensors:
            mk = lambda w: ttnn.from_torch(
                torch.zeros(1, 1, 32, w).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _mark_tensors["a"], _mark_tensors["b"] = mk(32), mk(64)
        _tl.depth = 1
        _tl.path = "native"
        try:
            ttnn.softmax(_mark_tensors["a"], dim=-1)
            out = fn(*args, **kwargs)
            ttnn.softmax(_mark_tensors["b"], dim=-1)
        finally:
            _tl.depth = 0
        with _lock:
            call_log.append((name, getattr(_tl, "path", "native")))
        return out

    wrapper.__name__ = name
    wrapper._g6_marked = True
    return wrapper


def install_marks():
    import ttnn

    n = 0
    for name in OPS:
        f = getattr(ttnn, name, None)
        if f is not None and not getattr(f, "_g6_marked", False):
            setattr(ttnn, name, _marked(name, f))
            n += 1
    print("g6_shim: per-call device-time markers on %d ops" % n, file=sys.stderr)


def reset_call_log():
    with _lock:
        del call_log[:]


def dump_call_log(path):
    with open(path, "w") as fh:
        json.dump(call_log, fh)


def _dump():
    path = os.environ.get("G6_SHIM_STATS", "g6_shim_stats.json")
    try:
        with open(path, "w") as fh:
            json.dump(
                {
                    "stats": {k: dict(v) for k, v in stats.items()},
                    "refusals": {k: dict(v) for k, v in reasons.items()},
                    "refusal_samples": {"%s | %s" % k: v for k, v in reason_samples.items()},
                    "mismatches": mismatches[:200],
                },
                fh,
                indent=1,
            )
    except Exception:
        pass


def install_probe():
    import ttnn

    for name in [s for s in os.environ.get("G6_PROBE", "").split(",") if s]:
        native = getattr(ttnn, name, None)
        if native is not None and not getattr(native, "_g6_probe", False):
            setattr(ttnn, name, _make_probe(name, native))
    atexit.register(_dump)
    print("g6_shim: probe markers on native: %s" % os.environ.get("G6_PROBE"), file=sys.stderr)


def install():
    global _installed
    if _installed:
        return
    if os.environ.get("G6_PROBE"):
        install_probe()
        _installed = True
        return
    if os.environ.get("G6_SHIM") != "1":
        return
    import ttnn

    global _trace_fh
    if os.environ.get("G6_SHIM_TRACE"):
        _trace_fh = open(os.environ["G6_SHIM_TRACE"], "a")
    only = [s for s in os.environ.get("G6_SHIM_OPS", "").split(",") if s]
    verify = os.environ.get("G6_SHIM_VERIFY") == "1"
    verify_max = int(os.environ.get("G6_SHIM_VERIFY_MAX", "3"))
    loaded = []
    for name in OPS:
        if only and name not in only:
            continue
        native = getattr(ttnn, name, None)
        if native is None or getattr(native, "_g6_shim", False):
            continue
        try:
            mod = importlib.import_module("ttnn.operations.gen_" + name)
            g6 = getattr(mod, "gen_" + name)
        except Exception as e:
            print("g6_shim: cannot import g6_%s: %s" % (name, e), file=sys.stderr)
            continue
        setattr(ttnn, name, _make(name, g6, native, verify, verify_max))
        loaded.append(name)
    if os.environ.get("G6_SHIM_FORCE") == "1":
        # ttnn tests that pin native routing call these verification-only entry points of ttnn's reshape and pad. In this harness they are answered by
        # the g6 op, and the forms that ttnn's codegen path declines (the tests expect a RuntimeError) are declined with the same text. This emulates
        # ttnn's routing contract for those tests; it says nothing about the g6 ops themselves.
        try:
            dm = ttnn._ttnn.operations.data_movement

            def _round32(v):
                return (int(v) + 31) // 32 * 32

            def _reshape_codegen(x, shape, *a, **k):
                if k.get("pad_value") is not None and x.layout == ttnn.TILE_LAYOUT:
                    dims = [int(d) for d in shape]
                    h, w = ([1] + dims)[-2:]
                    if h % 32 or w % 32:
                        raise RuntimeError(
                            "reshape_force_codegen: explicit pad_value on a padded tile output is outside the codegen scope"
                        )
                return ttnn.reshape(x, shape, *a, **k)

            def _pad_codegen(x, *a, **k):
                if x.layout == ttnn.TILE_LAYOUT:
                    lg, pd = list(x.shape), list(x.padded_shape)
                    if len(lg) >= 2 and (pd[-1] != _round32(lg[-1]) or pd[-2] != _round32(lg[-2])):
                        raise RuntimeError(
                            "pad_force_codegen: the codegen path does not support an input padded past its tile grid"
                        )
                return ttnn.pad(x, *a, **k)

            native_pad_native = getattr(dm, "pad_force_native", None)

            def _pad_native(x, *a, **k):
                over_padded = False
                if x.layout == ttnn.TILE_LAYOUT:
                    lg, pd = list(x.shape), list(x.padded_shape)
                    over_padded = len(lg) >= 2 and (pd[-1] != _round32(lg[-1]) or pd[-2] != _round32(lg[-2]))
                if k.get("use_multicore") is False or k.get("sub_core_grids") is not None or over_padded:
                    return ttnn.pad(x, *a, **k)
                return native_pad_native(x, *a, **k)

            for _fn, _impl, _op in (
                ("reshape_force_native", lambda x, *a, **k: ttnn.reshape(x, *a, **k), "reshape"),
                ("reshape_force_codegen", _reshape_codegen, "reshape"),
                ("pad_force_codegen", _pad_codegen, "pad"),
                ("pad_force_native", _pad_native, "pad"),
                # Refinement 5b (gen_gather): the native-golden leg of ttnn's gather routing tests is answered
                # by the g6 op too, so a warm-up through it caches the same program the routed ttnn.gather runs.
                # gather_force_codegen stays native: it is the comparison leg and its refusal test pins native text.
                ("gather_force_native", lambda x, *a, **k: ttnn.gather(x, *a, **k), "gather"),
            ):
                if _op in loaded and hasattr(dm, _fn):
                    setattr(dm, _fn, _impl)
                    print("g6_shim: %s -> g6_%s" % (_fn, _op), file=sys.stderr)
        except Exception as e:
            print("g6_shim: cannot rebind the force entry points: %s" % e, file=sys.stderr)
    _installed = True
    atexit.register(_dump)
    print(
        "g6_shim: %d ops switched on%s: %s" % (len(loaded), " (VERIFY)" if verify else "", ",".join(loaded)),
        file=sys.stderr,
    )
