"""Shared code of the op inventory collectors.

A collector runs one model of a pipeline on the TT-NN stand-in and records every op one call
issues: its name and its arguments, with each tensor's shape, dtype, layout and mesh distribution,
its source location and the tt_dit call chain. It records the second call at each input, since the
first also issues the ops of what the model code prepares once and keeps, such as conv weights.
The integers in a record are the only parts that depend on the input. ``record`` stores the
recordings of every input, ``build_part`` turns them into inventory entries, each a template whose
varying integers are expressions in the input's variables or tables, and ``match_part`` checks that
the entries reproduce each input's recording.
"""

from __future__ import annotations

import contextlib
import difflib
import functools
import itertools
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "matmul_specs"))
import mmcommon  # noqa: E402


def setup(**kwargs: Any) -> None:  # noqa: ANN401
    """``mmcommon.setup``, with one torch thread per process: a check runs many processes at once."""
    import os  # noqa: PLC0415

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    tree = kwargs.get("tree")
    if tree is not None and not (Path(tree) / "models" / "tt_dit").is_dir():
        # mmcommon.setup would put the missing path on sys.path, and tt_dit would come from
        # whatever checkout the venv points at.
        msg = f"--tree {tree} is not a tt-metal checkout"
        raise ValueError(msg)
    mmcommon.setup(**kwargs)
    _record_table_lookups()
    _track_live_tensors()


_LIVE: Any = None


def _track_live_tensors() -> None:
    """Keep a weak set of the stand-in's tensors, so that ``trim_graph`` knows which are alive."""
    import weakref  # noqa: PLC0415

    import ttnn  # noqa: PLC0415

    global _LIVE  # noqa: PLW0603
    _LIVE = weakref.WeakSet()
    init = ttnn.Tensor.__init__

    def tracked(self: Any, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        init(self, *args, **kwargs)
        _LIVE.add(self)

    ttnn.Tensor.__init__ = tracked


def trim_graph() -> None:
    """Forget the recorded ops, and the tensors no longer alive, after an input is recorded.

    The graph keeps every op and tensor it has seen, which a worker recording thousands of inputs
    would not fit in memory. A live tensor, such as a weight or a buffer kept across calls, keeps
    its record, since later ops read their inputs' shapes from it.
    """
    import ttnn_graph  # noqa: PLC0415

    graph = ttnn_graph.GRAPH
    live = {t.id for t in _LIVE}
    graph.tensors = {i: t for i, t in graph.tensors.items() if i in live}
    for t in graph.tensors.values():
        t.consumers.clear()
        t.producer = None
    graph.ops.clear()
    mmcommon._CALLERS.clear()  # noqa: SLF001


# -- choices tt_dit looks up in hand-written tables or finds by a search ---------------------------
#
# Some per-op choices are not a function of the input that a formula can state: tt_dit looks them up
# in a hand-written table keyed by the op's shape, falling back to a default for a shape that is not
# in it, or searches for them, as GroupNorm does for its core grid. A record names the lookup instead of the value it gave, so the inventory states the
# lookup (whose key is a formula like any other number) and not thousands of looked-up values. The
# value is replaced only where it is what the lookup gives, so a choice made some other way stays
# as it was and shows up in the check.


def _record_table_lookups() -> None:
    import ttnn  # noqa: PLC0415
    import ttnn_graph  # noqa: PLC0415
    from models.tt_dit.layers import conv2d  # noqa: PLC0415
    from models.tt_dit.utils import conv3d  # noqa: PLC0415
    from ttnn_graph.graph import _structured, jsonable  # noqa: PLC0415

    forward = conv2d.Conv2d.forward

    def conv2d_forward(self: Any, x: Any, /, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        # As Conv2d.forward: the DRAM width slices of the input shape, unsliced for one not listed.
        _, h, w, _ = x.shape
        mesh = tuple(self.mesh_device.shape)
        key = (h, w, self.in_channels, self.out_channels)
        n = self.slice_params.get(mesh, self.slice_default).get(key)
        value = None if n is None else ttnn.Conv2dSliceConfig(num_slices=n, slice_type=ttnn.Conv2dDRAMSliceWidth)
        table = "model.slice_params" if "slice_params" in self.__dict__ else "Conv2d.slice_params"
        # None where the table has no entry for the key: then the conv is not sliced.
        lookup = {"lookup": table, "mesh": list(mesh), "key": list(key), "absent": None}
        start = len(ttnn_graph.GRAPH.ops)
        out = forward(self, x, *args, **kwargs)
        for o in ttnn_graph.GRAPH.ops[start:]:
            if o.attrs.get("slice_config", lookup) == jsonable(value):
                o.attrs["slice_config"] = lookup
        return out

    conv2d.Conv2d.forward = conv2d_forward

    get_config = conv3d.get_conv3d_config

    def get_conv3d_config(
        in_channels: int,
        out_channels: int,
        kernel_size: Any,
        weights_dtype: Any,
        grid_size: Any,
        **kw: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        # The blocking of the exact shape in _BLOCKINGS, else of the mesh split in _SPLIT_BLOCKINGS,
        # else of the channels in _DEFAULT_BLOCKINGS, else a default.
        config = get_config(in_channels, out_channels, kernel_size, weights_dtype, grid_size, **kw)
        state = dict(vars(config))
        config.__class__ = _LookedUp
        lookup = {
            "lookup": "get_conv3d_config",
            "args": jsonable([in_channels, out_channels, kernel_size, weights_dtype, grid_size]),
            "kwargs": jsonable(dict(sorted(kw.items()))),
        }
        config._lookup = (lookup, state)  # noqa: SLF001
        return config

    class _LookedUp(ttnn.Conv3dConfig):
        """A Conv3dConfig recorded as the lookup that gave it, as long as nothing changed it since."""

        def to_json(self) -> dict[str, Any]:
            lookup, state = self._lookup
            if {k: v for k, v in vars(self).items() if k != "_lookup"} != state:
                return _structured(self)
            return {"type": "Conv3dConfig", **lookup}

    _LookedUp.__name__ = _LookedUp.__qualname__ = "Conv3dConfig"
    conv3d.get_conv3d_config = get_conv3d_config
    # tt_dit compares blockings by their repr (conv3d_configs, to share modules between sizes); it
    # gets the blockings themselves, as without the lookup in the repr.
    conv3d.conv3d_configs = lambda module: tuple(
        ttnn.Conv3dConfig.__repr__(m.conv_config) for m in conv3d._walk_conv3d_modules(module)  # noqa: SLF001
    )

    from models.tt_dit.layers import normalization  # noqa: PLC0415

    op_core_grid = normalization.GroupNorm._op_core_grid  # noqa: SLF001

    def group_norm_core_grid(self: Any, batch_size: int, spatial_size: int) -> Any:  # noqa: ANN401
        # The largest grid within self.core_grid that dram_group_norm_core_grid finds valid for the input.
        grid = op_core_grid(self, batch_size, spatial_size)
        computed = _Computed(grid.x, grid.y)
        computed._call = {  # noqa: SLF001
            "type": "CoreGrid",
            "lookup": "GroupNorm._op_core_grid",
            "batch_size": batch_size,
            "spatial_size": spatial_size,
            "within": jsonable(self.core_grid),
            "num_channels": self.num_padded_channels,
            "num_groups": self.num_padded_groups,
            "num_virtual_cols": self.num_virtual_cols,
        }
        return computed

    class _Computed(ttnn.CoreGrid):
        """A CoreGrid recorded as the search that gave it."""

        def to_json(self) -> dict[str, Any]:
            return self._call

    normalization.GroupNorm._op_core_grid = group_norm_core_grid  # noqa: SLF001


def commit(tree: str | None) -> str:
    """The commit of the tt-metal tree that is recorded, with ``-dirty`` if it has changes."""
    import subprocess

    path = str(Path(tree or mmcommon.DEFAULT_TREE))
    if not (Path(path) / "models" / "tt_dit").is_dir():
        # mmcommon.setup would then import tt_dit from whatever checkout the venv points at.
        msg = f"--tree {path} is not a tt-metal checkout"
        raise ValueError(msg)
    rev = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
    if rev.returncode != 0:
        msg = f"--tree {path} is not a git checkout: {rev.stderr.strip()}"
        raise ValueError(msg)
    head = rev.stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
    )
    return head + ("-dirty" if dirty.stdout.strip() else "")


_MARK = ""
_INT = re.compile(r"(?<![A-Za-z_\d.])-?\d+(?![\d.]|e-)")


# -- recording -------------------------------------------------------------------------------------


def _short(path: str | None) -> str | None:
    if path is None:
        return None
    return re.sub(r"^.*?/models/tt_dit/", "", path)


def record_ops(start: int, end: int) -> list[str]:
    """The ops recorded from ``start`` to ``end``, each as a canonical JSON string."""
    import ttnn_graph

    graph = ttnn_graph.GRAPH

    def tensor(tid: int) -> dict[str, Any]:
        t = graph.tensors[tid]
        return {
            "shape": list(t.shape),
            "dtype": t.dtype,
            "layout": t.layout,
            "device": t.device is not None,
            "mesh_axes": list(t.mesh_axes) if t.mesh_axes is not None else None,
            "memory_config": t.memory_config,
            **({"values": list(t.values)} if t.values is not None else {}),
        }

    def sub(v: Any) -> Any:  # noqa: ANN401
        if isinstance(v, dict) and "__tensor__" in v:
            return tensor(v["__tensor__"])
        if isinstance(v, list):
            return [sub(x) for x in v]
        if isinstance(v, dict):
            return {k: sub(x) for k, x in v.items()}
        return v

    out = []
    for o in graph.ops[start:end]:
        rec = {
            "op": o.op,
            "attrs": sub(o.attrs),
            # Every tensor the op returns, in the order it returns them, nested or not.
            "outputs": [tensor(t) for t in o.outputs if t in graph.tensors],
            "location": _short(o.location),
            "callers": mmcommon._CALLERS.get(o.id, []),  # noqa: SLF001
        }
        out.append(_ADDRESSES.sub(">", json.dumps(rec, sort_keys=True)))
    return out


# Memory addresses in a default repr, ``<X object at 0x...>``: they differ between processes.
_ADDRESSES = re.compile(r" at 0x[0-9a-f]+>")


def run_ops(fn: Callable[[], Any]) -> list[str]:
    """Run ``fn`` and return the ops it records."""
    import ttnn_graph

    start = len(ttnn_graph.GRAPH.ops)
    fn()
    return record_ops(start, len(ttnn_graph.GRAPH.ops))


# -- templates -------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def mask(rec: str) -> tuple[str, tuple[int, ...]]:
    """A record with each integer replaced by a numbered mark, and the integers.

    Cached, since the inputs of a section share most of their records."""
    values: list[int] = []

    def walk(v: Any) -> Any:  # noqa: ANN401
        if isinstance(v, bool) or v is None or isinstance(v, float):
            return v
        if isinstance(v, int):
            values.append(v)
            return f"{_MARK}{len(values) - 1}{_MARK}"
        if isinstance(v, str):

            def one(m: re.Match[str]) -> str:
                values.append(int(m.group()))
                return f"{_MARK}{len(values) - 1}{_MARK}"

            return _INT.sub(one, v)
        if isinstance(v, list):
            return [walk(x) for x in v]
        return {k: walk(x) for k, x in v.items()}

    return json.dumps(walk(json.loads(rec)), sort_keys=True), tuple(values)


_SLOT = re.compile(f"{_MARK}(\\d+){_MARK}")


def render(template: str, values: Sequence[int]) -> str:
    def walk(v: Any) -> Any:  # noqa: ANN401
        if isinstance(v, str):
            whole = _SLOT.fullmatch(v)
            if whole:
                return values[int(whole.group(1))]
            return _SLOT.sub(lambda m: str(values[int(m.group(1))]), v)
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        return v

    return json.dumps(walk(json.loads(template)), sort_keys=True)


def readable(template: str, exprs: Sequence[str | None]) -> Any:  # noqa: ANN401
    """The template with each mark replaced by its expression (None for a slot with a table): a
    JSON value. An integer that stood alone becomes the integer if it is constant, else ``"=expr"``
    or ``"=table:N"``. One inside a string becomes its digits if constant, else ``${expr}`` or
    ``${table:N}``. ``fill`` reverses it."""

    def text(i: int) -> str:
        e = exprs[i]
        return f"table:{i}" if e is None else e

    def inline(m: re.Match[str]) -> str:
        i = int(m.group(1))
        e = exprs[i]
        return e if e is not None and _CONSTANT.fullmatch(e) else f"${{{text(i)}}}"

    def walk(v: Any) -> Any:  # noqa: ANN401
        if isinstance(v, str):
            whole = _SLOT.fullmatch(v)
            if whole:
                i = int(whole.group(1))
                e = exprs[i]
                return int(e) if e is not None and _CONSTANT.fullmatch(e) else f"={text(i)}"
            return _SLOT.sub(inline, v)
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        return v

    return walk(json.loads(template))


_CONSTANT = re.compile(r"-?\d+")
# In a readable record's string: a varying integer, or an integer as mask finds it.
# A `}` ends a varying integer that was digits, so a `-` after it is not a sign, as after a digit.
_INLINE = re.compile(r"\$\{[^}]*\}|(?<![A-Za-z_\d.}])-?\d+(?![\d.]|e-)")


def fill(record: Any, values: Sequence[int]) -> str:  # noqa: ANN401
    """The recorded op, as a canonical JSON string, from its readable record (``readable``) and the
    values of its slots at an input, in slot order: the reverse of ``readable``."""
    it = iter(values)

    def walk(v: Any) -> Any:  # noqa: ANN401
        if isinstance(v, bool) or v is None or isinstance(v, float):
            return v
        if isinstance(v, int):
            return next(it)
        if isinstance(v, str):
            if v.startswith("="):
                return next(it)
            return _INLINE.sub(lambda _m: str(next(it)), v)
        if isinstance(v, list):
            return [walk(x) for x in v]
        return {k: walk(v[k]) for k in sorted(v)}

    out = json.dumps(walk(record), sort_keys=True)
    if next(it, None) is not None:
        msg = "more slot values than the record has slots"
        raise ValueError(msg)
    return out


# -- expressions -----------------------------------------------------------------------------------


_FLOORS = (2, 4, 8, 16, 32, 64)


def _atom(env: dict[str, int], a: str) -> int:
    if "//" in a:
        v, k = a.split("//")
        return env[v] // int(k)
    if a.endswith(">0"):
        return int(env[a[:-2]] > 0)
    if a.endswith("==0"):
        v, k = a[:-3].split("%")
        return int(env[v] % int(k) == 0)
    return env[a]


@dataclass(frozen=True)
class Expr:
    """An integer expression: a sum of rational multiples of terms, each a product of atoms. An atom
    is a variable, a variable divided by a power of two and rounded down (``h//4``), or a condition
    on a variable that counts as 1 or 0 (``R>0``, ``s%32==0``)."""

    terms: tuple[tuple[Fraction, tuple[str, ...]], ...]

    def __call__(self, env: dict[str, int]) -> Fraction:
        return sum((c * math.prod(_atom(env, a) for a in t) for c, t in self.terms), Fraction(0))

    def __str__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for c, t in self.terms:
            name = "*".join(a if a.isidentifier() else f"({a})" for a in t)
            if not t:
                s = str(c)
            elif c == 1:
                s = name
            elif c == -1:
                s = f"-{name}"
            elif c.denominator == 1:
                s = f"{c.numerator}*{name}"
            else:
                s = f"{c.numerator}*{name}/{c.denominator}" if c.numerator != 1 else f"{name}/{c.denominator}"
            parts.append(s)
        return " + ".join(parts).replace("+ -", "- ")


def basis(names: Sequence[str], products: bool) -> list[tuple[str, ...]]:
    """The terms an expression may use: the variables, then each rounded-down division by a power of
    two, and with ``products`` the products of two variables, divided alike or not, and last the
    conditions that a variable is positive or divisible by a power of two."""
    terms: list[tuple[str, ...]] = [(n,) for n in names]
    if products:
        terms += [tuple(p) for p in itertools.combinations_with_replacement(names, 2)]
    for k in _FLOORS:
        terms += [(f"{n}//{k}",) for n in names]
        if products:
            terms += [tuple(f"{n}//{k}" for n in p) for p in itertools.combinations_with_replacement(names, 2)]
    terms += [(f"{n}>0",) for n in names]
    terms += [(f"{n}%{k}==0",) for k in _FLOORS for n in names]
    return terms


def fit(
    columns: Any, terms: Sequence[tuple[str, ...]], envs: Sequence[dict[str, int]], ys: Sequence[int]
) -> Expr | None:  # noqa: ANN401
    """The simplest expression that gives ``ys`` exactly at every env: a constant, or an intercept
    plus up to three terms. ``columns`` holds each term's value at each env. An expression needs two
    more points than parameters, and coefficients with denominators of at most 64, so that it does
    not just pass through a few points. The search is numerical, the result checked exactly."""
    import numpy as np

    if len(set(ys)) == 1:
        return Expr(((Fraction(ys[0]), ()),) if ys[0] else ())
    y = np.asarray(ys, dtype=float)
    ones = np.ones(len(ys))
    # An input of each distinct value first, so that a rare value is not left out and the filter
    # does not see a constant, then the rest at random, not evenly over the sorted inputs, whose
    # first variable then takes only a few values.
    first = list(dict.fromkeys({v: i for i, v in reversed(list(enumerate(ys)))}.values()))[: _FILTER_ROWS // 2]
    rest = [i for i in np.random.default_rng(0).permutation(len(ys)) if i not in set(first)]
    rows = np.sort(np.asarray(first + rest[: _FILTER_ROWS - len(first)], dtype=int))
    for k in (1, 2, 3):
        combos = list(itertools.combinations(range(len(terms)), k))
        if not combos:
            continue
        passes = {i: _filter(columns[rows], y[rows], combos, i) for i in (False, True)}
        for c, combo in enumerate(combos):
            for intercept in (False, True):
                if len(ys) < k + intercept + 2 or not passes[intercept][c]:
                    continue
                a = columns[:, combo]
                if intercept:
                    a = np.column_stack([a, ones])
                sol, *_ = np.linalg.lstsq(a, y, rcond=None)
                # A quick test before the exact one below; relative, as values reach billions.
                if not np.allclose(a @ sol, y, rtol=1e-9, atol=1e-6):
                    continue
                coefs = [Fraction(float(c)).limit_denominator(64) for c in sol]
                if any(c == 0 for c in coefs):
                    continue
                cols = [terms[i] for i in combo] + ([()] if intercept else [])
                expr = Expr(tuple(zip(coefs, cols)))
                if all(expr(e) == v for e, v in zip(envs, ys)):
                    return expr
    return None


# How many inputs, spread over them, ``_filter`` solves on.
_FILTER_ROWS = 32


def _filter(columns: Any, y: Any, combos: Sequence[tuple[int, ...]], intercept: bool) -> Any:  # noqa: ANN401
    """Per combination of terms, whether a least squares fit on these few rows (``columns`` and
    ``y``) gives them, in one batched solve. An expression that gives every input gives these, so
    this only rules out combinations that ``fit`` would reject on all inputs, and saves it a solve
    each. The tolerance is looser than ``fit``'s; ``fit`` decides."""
    import numpy as np

    a = columns[:, np.asarray(combos)].transpose(1, 0, 2)  # combination, row, term
    if intercept:
        a = np.concatenate([a, np.ones((*a.shape[:2], 1))], axis=2)
    # Scaled per column, as values reach billions next to conditions of 0 or 1.
    scale = np.abs(a).max(axis=1, keepdims=True)
    scale[scale == 0] = 1
    a = a / scale
    sol = np.linalg.pinv(a) @ y
    err = np.abs(np.einsum("crt,ct->cr", a, sol) - y)
    return np.all(err <= 1e-3 + 1e-6 * np.abs(y), axis=1)


_EXPRS: dict[str, Any] = {}


def parse_expr(s: str) -> Callable[[dict[str, int]], int]:
    """An expression as written by ``Expr.__str__``, evaluated exactly."""
    code = _EXPRS.get(s)
    if code is None:
        # Without a true division the expression is exact in plain integers, which is much faster.
        exact = re.search(r"(?<!/)/(?!/)", s) is None
        code = _EXPRS[s] = (exact, compile(s if exact else re.sub(r"(?<![\w.])(\d+)", r"F(\1)", s), "<expr>", "eval"))
    exact, code = code
    if exact:
        return lambda env: int(eval(code, {"__builtins__": {}}, env))  # noqa: S307

    def ev(env: dict[str, int]) -> int:
        v = eval(code, {"__builtins__": {}, "F": Fraction}, env)  # noqa: S307
        v = Fraction(v)
        if v.denominator != 1:
            msg = f"{s} is not an integer at {env}"
            raise ValueError(msg)
        return int(v)

    return ev


# -- inventory -------------------------------------------------------------------------------------


@dataclass
class _Entry:
    key: str
    values: dict[int, list[list[int]]] = field(default_factory=dict)  # input index -> occurrences


def _align(entries: list[_Entry], seq: list[tuple[str, list[int]]], index: int) -> list[_Entry]:
    """Add one input's ops to the entries, matching them by their masked records in order, and
    return the entry of each op."""
    keys = [e.key for e in entries]
    m = difflib.SequenceMatcher(a=keys, b=[k for k, _ in seq], autojunk=False)
    inserted: list[tuple[int, list[_Entry]]] = []
    assigned: list[_Entry | None] = [None] * len(seq)
    for tag, i1, i2, j1, j2 in m.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                entries[i].values.setdefault(index, []).append(seq[j][1])
                assigned[j] = entries[i]
        elif tag in ("insert", "replace"):
            new = []
            for j in range(j1, j2):
                e = _Entry(seq[j][0])
                e.values[index] = [seq[j][1]]
                new.append(e)
                assigned[j] = e
            inserted.append((i2, new))
    for at, new in sorted(inserted, key=lambda x: -x[0]):
        entries[at:at] = new
    assert all(e is not None for e in assigned)
    return assigned  # type: ignore[return-value]


def build_part(
    calls: Sequence[Sequence[str]], envs: Sequence[dict[str, int]], names: Sequence[str], products: bool
) -> list[dict[str, Any]]:
    """The inventory entries of one part from its recorded calls, one per sample input."""
    entries: list[_Entry] = []
    # Inputs whose ops have the same templates in the same order take the entries of the first
    # one: aligning thousands of ops costs their product, and most inputs repeat a sequence.
    aligned: dict[tuple[str, ...], list[_Entry]] = {}
    for i, call in enumerate(calls):
        seq = [mask(r) for r in call]
        keys = tuple(k for k, _ in seq)
        if keys in aligned:
            for e, (_, v) in zip(aligned[keys], seq):
                e.values.setdefault(i, []).append(v)
        else:
            aligned[keys] = _align(entries, seq, i)

    # One entry per distinct op: fit each integer, then merge the entries that render alike.
    import numpy as np

    terms = basis(names, products)
    columns = np.array([[math.prod(_atom(e, a) for a in t) for t in terms] for e in envs], dtype=float).reshape(
        len(envs), len(terms)
    )
    cache: dict[tuple[tuple[int, ...], tuple[int, ...]], Expr | None] = {}

    def fit_cached(present: list[int], ys: list[int]) -> Expr | None:
        k = (tuple(present), tuple(ys))
        if k not in cache:
            cache[k] = fit(columns[present], terms, [envs[i] for i in present], ys)
        return cache[k]

    # A slot or count no expression fits gets a table per input, which ``fit_inventory`` fills in.
    fitted: dict[tuple[str, tuple[str | None, ...]], list[int]] = {}
    order: list[tuple[str, tuple[str | None, ...]]] = []
    for e in entries:
        present = sorted(e.values)
        nslots = len(next(iter(e.values.values()))[0])
        exprs: list[str | None] = []
        for s in range(nslots):
            ex = fit_cached(present, [e.values[i][0][s] for i in present])
            exprs.append(str(ex) if ex is not None else None)
        k = (e.key, tuple(exprs))
        if k not in fitted:
            fitted[k] = [0] * len(calls)
            order.append(k)
        for i in present:
            fitted[k][i] += len(e.values[i])
    out = []
    for k in order:
        ex = fit_cached(list(range(len(calls))), fitted[k])
        out.append(
            {
                "count": str(ex) if ex is not None else None,
                "record": readable(k[0], k[1]),
                "template": k[0],
                "slots": list(k[1]),
            }
        )
    return out


def input_key(x: Sequence[int]) -> str:
    return ",".join(str(v) for v in x)


def _assign(wants: list[int], fits: list[list[int]], have: list[int]) -> list[dict[int, int]]:
    """Give each of some entries ``wants[i]`` ops out of values that it fits (``fits[i]``, indices
    into ``have``, how many ops of each value there are), as many as can be given in all: a max
    flow by augmenting paths. Returns per entry how many ops of each value it takes."""
    flow: list[dict[int, int]] = [{} for _ in wants]
    used = [0] * len(have)
    got = [0] * len(wants)

    def augment(i: int, seen: set[int]) -> bool:
        # Give entry i one more op: of a value with ops left, or of one another entry gives up for
        # a value it also fits.
        for v in fits[i]:
            if v in seen:
                continue
            seen.add(v)
            if used[v] < have[v]:
                used[v] += 1
                flow[i][v] = flow[i].get(v, 0) + 1
                return True
            for j in range(len(wants)):
                if flow[j].get(v, 0) and augment(j, seen):
                    flow[j][v] -= 1
                    flow[i][v] = flow[i].get(v, 0) + 1
                    return True
        return False

    for i, want in enumerate(wants):
        while got[i] < want and augment(i, set()):
            got[i] += 1
    return flow


def match_part(
    entries: Sequence[dict[str, Any]], env: dict[str, int], recorded: Iterable[str]
) -> tuple[list[str], list[str], dict[int, dict[str, Any]]]:
    """Match one call's recorded ops to an inventory part.

    Returns the recorded ops no entry predicts, the predicted ops not recorded, and per entry with
    a table its count and the values of its table slots at this input.

    Per template, entries whose every slot is known take their ops first, as many as their count
    or, if their count is a table, every op of their values. Entries with a known count and table
    slots then take theirs so that as many as possible get their count, whichever fitting values
    each takes. Entries whose count and some slots are tables take every op left that fits them,
    in their order, so of two such entries that fit the same op, the first takes it.
    """
    left: dict[str, Counter[tuple[int, ...]]] = {}
    for r in recorded:
        k, v = mask(r)
        left.setdefault(k, Counter())[v] += 1
    missing: list[str] = []
    tables: dict[int, dict[str, Any]] = {}
    # Each entry's count and slots at this input, by template.
    by_template: dict[str, list[tuple[int, int | None, list[int | None]]]] = {}
    for i, e in enumerate(entries):
        try:
            want = None if e["count"] is None else parse_expr(e["count"])(env)
        except ValueError as err:
            missing.append(f"{e['record']}: {err}")
            continue
        if want is not None and want < 0:
            missing.append(f"{e['record']}: count {e['count']} is {want} at {env}")
            continue
        if want == 0:
            # The op does not occur here, so its slots need not hold at this input.
            continue
        try:
            expect = [None if x is None else parse_expr(x)(env) for x in e["slots"]]
        except ValueError as err:
            if want is None:
                # Its count is a table, and a slot has no value here: the op cannot occur here.
                tables[i] = {"count": 0, "slots": {s: [] for s, x in enumerate(e["slots"]) if x is None}}
            else:
                missing.append(f"{e['record']}: {err}")
            continue
        by_template.setdefault(e["template"], []).append((i, want, expect))

    def fits(expect: list[int | None], v: tuple[int, ...]) -> bool:
        return all(x is None or x == y for x, y in zip(expect, v))

    for template, part in by_template.items():
        pool = left.get(template, Counter())
        taken: dict[int, list[tuple[int, ...]]] = {}
        # Entries whose every slot is known take their exact values first, also when their count
        # is a table, so that an entry with table slots cannot take an op only they fit; those
        # with a known count before those whose count is a table, which take all that is left.
        exact = [p for p in part if None not in p[2]]
        for i, want, expect in sorted(exact, key=lambda p: p[1] is None):
            if None not in expect:
                v = tuple(expect)
                n = pool[v] if want is None else min(pool[v], want)
                pool[v] -= n
                taken[i] = [v] * n
        flexible = [(i, want, expect) for i, want, expect in part if want is not None and None in expect]
        if flexible:
            values = sorted(v for v in pool if pool[v] > 0)
            flow = _assign(
                [want for _, want, _ in flexible],
                [[j for j, v in enumerate(values) if fits(expect, v)] for _, _, expect in flexible],
                [pool[v] for v in values],
            )
            for (i, _, _), f in zip(flexible, flow):
                taken[i] = [values[j] for j, n in sorted(f.items()) for _ in range(n)]
                for j, n in f.items():
                    pool[values[j]] -= n
        for i, want, expect in part:
            if want is None and None in expect:
                taken[i] = []
                for v in sorted(pool):
                    if pool[v] > 0 and fits(expect, v):
                        taken[i] += [v] * pool[v]
                        pool[v] = 0
        pool += Counter()  # drop the used up values
        for i, want, expect in part:
            if want is not None and len(taken[i]) < want:
                vals = [x if x is not None else 0 for x in expect]
                missing += [render(template, vals)] * (want - len(taken[i]))
            if want is None or None in expect:
                tables[i] = {
                    "count": len(taken[i]),
                    "slots": {s: [v[s] for v in taken[i]] for s, x in enumerate(expect) if x is None},
                }
    extra_ops = [render(k, list(v)) for k, pool in left.items() for v in pool.elements()]
    return sorted(extra_ops), sorted(missing), tables


# -- driver ----------------------------------------------------------------------------------------


@dataclass
class Section:
    """One model of a pipeline: how to build it and run one call at an input.

    ``inputs`` are all target inputs, ``env`` gives an input's variables, of which ``names`` are the
    ones expressions use (with their pairwise products if ``products``), and ``calls`` says how often
    a request calls it. ``build`` returns a model, ``prepare(model, input)`` makes a call's inputs,
    outside the recording, and ``call(model, prepared)`` runs the call.

    When the target inputs are many more than the ops tell apart, ``inputs`` holds one input per
    ``key``, what the ops depend on, and ``every()`` gives all target inputs. ``record`` then also
    records some of the others, and checks that each records what its key's input does.
    """

    name: str
    inputs: list[tuple[int, ...]]
    env: Callable[[tuple[int, ...]], dict[str, int]]
    names: list[str]
    build: Callable[[], Any]
    call: Callable[[Any, Any], None]
    prepare: Callable[[Any, tuple[int, ...]], Any] = lambda model, x: x  # noqa: E731
    calls: str = "1"
    products: bool = False
    key: Callable[[tuple[int, ...]], Any] | None = None
    every: Callable[[], list[tuple[int, ...]]] | None = None

    def run(self, model: Any, x: tuple[int, ...]) -> list[str]:  # noqa: ANN401
        args = self.prepare(model, x)
        return run_ops(lambda: self.call(model, args))


def one_per_key(key: Callable[[tuple[int, ...]], Any], xs: Iterable[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """The smallest of ``xs`` with each key, sorted."""
    one: dict[Any, tuple[int, ...]] = {}
    for x in sorted(xs):
        one.setdefault(key(x), x)
    return sorted(one.values())


def sample(inputs: Sequence[tuple[int, ...]], n: int | None = None) -> list[tuple[int, ...]]:
    """The inputs in a fixed random order, the first ``n`` of them if given."""
    import random

    xs = sorted(set(inputs))
    random.Random(0).shuffle(xs)
    return xs if n is None else xs[:n]


def error_type(e: BaseException) -> str:
    """An exception's type and message, with its numbers left out, so that one cause counts once."""
    return re.sub(r"-?\d+", "#", f"{type(e).__name__}: {e}")[:200]


# What an input the model does not take raises: tt_dit's checks and the stand-in's sharding rules.
# Anything else, such as a NotImplementedError for an op the stand-in lacks or a TypeError for an
# argument it does not know, is a gap in the stand-in and stops the run instead of losing inputs.
FAILURES = (ValueError, AssertionError)


def record_section(sec: Section, inputs: Sequence[tuple[int, ...]]) -> dict[str, Any]:
    """The ops of the second call at each input, and how many inputs failed, by error."""
    model = sec.build()
    out: dict[str, Any] = {"inputs": [], "failed": Counter()}
    for x in inputs:
        try:
            sec.run(model, x)
            ops = sec.run(model, x)
        except FAILURES as e:
            out["failed"][error_type(e)] += 1
            continue
        finally:
            trim_graph()
        out["inputs"].append({"input": list(x), "ops": ops})
    return out


_stored = itertools.count()


def _store(path: Path, rec: dict[str, Any]) -> None:
    """One gzipped JSON lines file: first the distinct records, then per input the indices of its
    records in that list, in the order they ran."""
    import gzip  # noqa: PLC0415

    index: dict[str, int] = {}
    rows = [{"input": r["input"], "ops": [index.setdefault(op, len(index)) for op in r["ops"]]} for r in rec["inputs"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        f.write(json.dumps({"records": list(index)}) + "\n")
        for row in rows:
            f.write(json.dumps(row) + "\n")


_SECTIONS: list[Section] = []


def _record_chunk(name: str, xs: list[tuple[int, ...]], run_dir: str) -> dict[str, Any]:
    """A worker: record a chunk of one section's inputs into ``run_dir``."""
    import os  # noqa: PLC0415

    sec = next(s for s in _SECTIONS if s.name == name)
    rec = record_section(sec, xs)
    if rec["inputs"]:
        _store(Path(run_dir) / f"{os.getpid()}-{next(_stored)}.jsonl.gz", rec)
    return {"recorded": len(rec["inputs"]), "failed": dict(rec["failed"])}


def _latest_run(root: str | Path, name: str) -> Path | None:
    """The newest run directory of section ``name`` under ``root``; runs are never mixed."""
    runs = sorted(p for p in (Path(root) / name).glob("*") if (p / "summary.json").exists())
    if len(runs) > 1:
        print(f"{name}: {len(runs)} runs under {root}, using the newest, {runs[-1].name}", flush=True)
    return runs[-1] if runs else None


def load_recordings(run: Path) -> dict[tuple[int, ...], list[str]]:
    """The recorded ops per input of one run."""
    import gzip  # noqa: PLC0415

    out: dict[tuple[int, ...], list[str]] = {}
    for path in sorted(run.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            records = json.loads(f.readline())["records"]
            for line in f:
                row = json.loads(line)
                out[tuple(row["input"])] = [records[i] for i in row["ops"]]
    return out


def record(secs: Sequence[Section], root: str, meta: dict[str, Any], workers: int, limit: int | None) -> None:
    """Record every input of each section (or ``limit`` of them) in parallel, into a new run."""
    import multiprocessing  # noqa: PLC0415
    import time  # noqa: PLC0415
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

    run = time.strftime("%Y%m%d-%H%M%S")
    # Spawned, not forked: a fork copies locks that the parent's threads hold, which deadlocks.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for sec in secs:
            xs = sample(sec.inputs, limit)
            extra = _key_check_inputs(sec) if limit is None else []
            run_dir = Path(root) / sec.name / run
            check_dir = run_dir / "key-check"
            n = max(1, min(workers * 4, len(xs)))
            futures = [pool.submit(_record_chunk, sec.name, xs[i::n], str(run_dir)) for i in range(n)]
            futures += [pool.submit(_record_chunk, sec.name, [x], str(check_dir)) for x in extra]
            parts = [f.result() for f in futures[:n]]
            for f in futures[n:]:
                f.result()
            failed: Counter[str] = Counter()
            for part in parts:
                failed.update(part["failed"])
            recorded = sum(part["recorded"] for part in parts)
            summary = {
                **meta,
                "inputs": len(sec.inputs),
                "tried": len(xs),
                "recorded": recorded,
                "failed": dict(failed),
            }
            if sec.key is not None and sec.every is not None:
                summary["key_check"] = _check_keys(sec, run_dir, check_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
            print(f"{sec.name}: recorded {recorded} of {len(xs)} inputs", flush=True)
            for why, count in failed.most_common():
                print(f"    {count} failed: {why}", flush=True)
            if "key_check" in summary:
                kc = summary["key_check"]
                print(
                    f"    key check: {kc['checked']} other inputs, {len(kc['conflicts'])} record differently "
                    f"from their key's input",
                    flush=True,
                )


KEY_CHECKS = 16


def _key_check_inputs(sec: Section) -> list[tuple[int, ...]]:
    """Up to KEY_CHECKS target inputs that ``sec.inputs`` leaves out, from as many keys as can be."""
    if sec.key is None or sec.every is None:
        return []
    chosen = set(sec.inputs)
    rest = [x for x in sample(sec.every()) if x not in chosen]
    out, seen = [], set()
    for x in rest:  # one per key first, then any
        k = sec.key(x)
        if k not in seen:
            seen.add(k)
            out.append(x)
        if len(out) == KEY_CHECKS:
            return out
    return (out + [x for x in rest if x not in out])[:KEY_CHECKS]


def _check_keys(sec: Section, run_dir: Path, check_dir: Path) -> dict[str, Any]:
    """Compare each key-check input's recording with that of its key's input."""
    assert sec.key is not None
    recorded = load_recordings(run_dir)
    by_key = {sec.key(x): recorded[x] for x in recorded}
    checked, conflicts, unmatched = 0, [], []
    for x, ops in load_recordings(check_dir).items() if check_dir.exists() else []:
        k = sec.key(x)
        if k not in by_key:
            # Its key's input failed or was not recorded; nothing to compare with.
            unmatched.append(list(x))
            continue
        checked += 1
        if ops != by_key[k] and _without_values(ops) != _without_values(by_key[k]):
            conflicts.append(list(x))
    return {"checked": checked, "conflicts": conflicts, "unmatched": unmatched}


def _without_values(ops: Sequence[str]) -> list[str]:
    """The recorded ops without the tensors' values: a token count an op reads at run time differs
    between inputs of one key, but the ops and their programs do not."""

    def strip(v: Any) -> Any:  # noqa: ANN401
        if isinstance(v, dict):
            return {k: strip(x) for k, x in v.items() if k != "values"}
        if isinstance(v, list):
            return [strip(x) for x in v]
        return v

    return [json.dumps(strip(json.loads(o)), sort_keys=True) for o in ops]


def fit_inventory(secs: Sequence[Section], root: str, meta: dict[str, Any]) -> dict[str, Any]:
    """The inventory, fitted on the recordings of every recorded input and checked on them.

    An expression is fitted on all inputs that ran, so it holds wherever the model runs; the
    tables are filled from the same recordings. ``meta`` describes this preset and checkout; a run
    recorded for another raises ValueError, since the inputs' variables come from the current one.
    The sections are fitted in parallel, a process each, since a fit runs on one core.
    """
    import multiprocessing  # noqa: PLC0415
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

    if len(secs) <= 1:
        parts = [fit_section(sec, root, meta) for sec in secs]
    else:
        # Spawned, as record's workers, which then register the sections by importing the collector.
        with _workers_offline(), ProcessPoolExecutor(
            len(secs), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [pool.submit(_fit_section_named, sec.name, root, meta) for sec in secs]
            parts = [f.result() for f in futures]
    return {**meta, "sections": {sec.name: part for sec, part in zip(secs, parts) if part is not None}}


@contextlib.contextmanager
def _workers_offline() -> Iterator[None]:
    """Let the fit workers about to be spawned read Hugging Face only from its cache.

    Each worker imports the collector, which reads the model's config from Hugging Face. The parent
    has done so already, so the cache holds it, and a hundred workers asking the Hub at once hit
    its rate limit (1000 requests per 5 minutes), which fails their import and breaks the pool. Not
    for recording workers, which build models and so read files the parent never fetched.
    """
    import os  # noqa: PLC0415

    before = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if before is None:
            del os.environ["HF_HUB_OFFLINE"]
        else:
            os.environ["HF_HUB_OFFLINE"] = before


def _fit_section_named(name: str, root: str, meta: dict[str, Any]) -> dict[str, Any] | None:
    """A worker: fit one section, found by name among those the collector registered."""
    return fit_section(next(s for s in _SECTIONS if s.name == name), root, meta)


def fit_section(sec: Section, root: str, meta: dict[str, Any]) -> dict[str, Any] | None:
    """One section of the inventory (see ``fit_inventory``), or None if it has no recordings."""
    run = _latest_run(root, sec.name)
    if run is None:
        print(f"{sec.name}: no recordings under {root}", flush=True)
        return None
    summary = json.loads((run / "summary.json").read_text())
    differ = {k: (summary.get(k), v) for k, v in meta.items() if summary.get(k) != json.loads(json.dumps(v))}
    if differ:
        msg = f"{sec.name}: {run} was recorded for another preset or checkout (recorded, now): {differ}"
        raise ValueError(msg)
    if summary.get("key_check", {}).get("conflicts"):
        msg = (
            f"{sec.name}: inputs that the section's key leaves out record differently from their key's "
            f"input, so the key misses something the ops depend on: {summary['key_check']['conflicts'][:4]}"
        )
        raise ValueError(msg)
    recs = load_recordings(run)
    xs = sorted(recs)
    envs = [sec.env(x) for x in xs]
    ops = build_part([recs[x] for x in xs], envs, sec.names, sec.products)
    bad = 0
    fills: dict[int, dict[str, dict[str, Any]]] = {}
    for x, env in zip(xs, envs):
        unpredicted, unrecorded, tables = match_part(ops, env, recs[x])
        bad += bool(unpredicted or unrecorded)
        for i, t in tables.items():
            f = fills.setdefault(i, {})
            if ops[i]["count"] is None:
                f.setdefault("count", {})[input_key(list(x))] = t["count"]
            for slot, vals in t["slots"].items():
                f.setdefault(str(slot), {})[input_key(list(x))] = vals
    for i, f in fills.items():
        ops[i]["tables"] = {slot: compact(v) for slot, v in f.items()}
    # Every recorded op must come back from its entries' readable record, which consumers read.
    record_of = {op["template"]: op["record"] for op in ops}
    for r in {r for x in xs for r in recs[x]}:
        t, v = mask(r)
        if t in record_of and fill(record_of[t], v) != r:
            msg = f"{sec.name}: the readable record does not give back the recorded op {r[:300]}"
            raise ValueError(msg)
    # With a key, each other target input runs as the recorded input with its key does.
    covered = {}
    if sec.key is not None and sec.every is not None:
        by_key = {sec.key(x): input_key(list(x)) for x in xs}
        for y in sec.every():
            rep = by_key.get(sec.key(y))
            if rep is not None and rep != input_key(list(y)):
                covered[input_key(list(y))] = rep
    out = {
        "calls_per_request": sec.calls,
        "variables": sec.names,
        "inputs": len(sec.inputs),
        "recorded": len(xs),
        "recorded_inputs": [input_key(list(x)) for x in xs],
        # The variables at each recorded input, which the expressions take.
        "envs": {input_key(list(x)): env for x, env in zip(xs, envs)},
        **({"covered_inputs": covered} if sec.key is not None else {}),
        "failed": summary["failed"],
        "all_inputs": summary["tried"] == len(sec.inputs),
        "run": run.name,
        "mismatches": bad,
        # The template is the matching's key, unreadable as JSON in JSON; ``fill`` renders the record.
        "ops": [{k: v for k, v in op.items() if k != "template"} for op in ops],
    }
    print(
        f"{sec.name}: fitted on {len(xs)} inputs, {len(ops)} distinct, {len(fills)} with tables, " f"{bad} mismatches",
        flush=True,
    )
    return out


def compact(table: dict[str, Any]) -> dict[str, Any]:
    """A table per input as its most common value and the inputs that differ from it."""
    values = Counter(json.dumps(v) for v in table.values())
    default = json.loads(values.most_common(1)[0][0])
    return {"default": default, "except": {k: v for k, v in sorted(table.items()) if v != default}}


# -- command line ----------------------------------------------------------------------------------


def parse_sizes(s: str) -> list[tuple[int, int]]:
    """``"1024x1184,1536x1536"`` as [(height, width), ...]."""
    out = []
    for part in s.split(","):
        h, w = part.lower().split("x")
        out.append((int(h), int(w)))
    return out


def restrict_sizes(args: Any, served: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:  # noqa: ANN401
    """The served (width, height) sizes, or with --sizes only those, which must be served."""
    if not args.sizes:
        return list(served)
    unknown = [f"{h}x{w}" for h, w in args.sizes if (w, h) not in set(served)]
    if unknown:
        msg = f"--sizes {','.join(unknown)} are not sizes the pipeline serves"
        raise SystemExit(msg)
    return [(w, h) for h, w in args.sizes]


def size_meta(args: Any) -> dict[str, Any]:  # noqa: ANN401
    """With --sizes, the sizes for the run's metadata, so that a fit refuses to mix a run of some
    sizes with one of all."""
    return {"sizes": [f"{h}x{w}" for h, w in args.sizes]} if args.sizes else {}


def parse_args(*, arch: bool = True) -> Any:  # noqa: ANN401
    """The command line all collectors share; ``arch`` adds ``--arch``."""
    import argparse  # noqa: PLC0415

    p = argparse.ArgumentParser()
    if arch:
        p.add_argument("--arch", required=True)
    p.add_argument("--mesh", required=True)
    p.add_argument("--tree", help="tt-metal checkout whose models are recorded (default: the one next to ttnn-graph)")
    p.add_argument("--sections", help="comma separated; default all")
    p.add_argument(
        "--sizes", type=parse_sizes, help="only these output sizes, as HxW in pixels, comma separated, for a quick run"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record every input, in parallel, into a new run under RECORDINGS")
    r.add_argument("recordings")
    r.add_argument("--workers", type=int, default=32)
    r.add_argument("--limit", type=int, help="record only this many inputs per section, spread over them")
    f = sub.add_parser("fit", help="fit the inventory on the newest run under RECORDINGS and check it on it")
    f.add_argument("recordings")
    f.add_argument("--out", required=True)
    return p.parse_args()


def main(args: Any, secs: Sequence[Section], meta: dict[str, Any], *, is_main: bool) -> None:  # noqa: ANN401
    """Run the command. In a spawned worker (``is_main`` false) only register the sections."""
    if args.sections:
        keep = args.sections.split(",")
        secs = [s for s in secs if s.name in keep]
    _SECTIONS[:] = secs
    if not is_main:
        return
    if args.cmd == "record":
        record(secs, args.recordings, {"commit": commit(args.tree), **meta}, args.workers, args.limit)
    else:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                fit_inventory(secs, args.recordings, {"commit": commit(args.tree), **meta}), separators=(",", ":")
            )
        )
        print("wrote", args.out)
