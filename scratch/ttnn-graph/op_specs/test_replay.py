"""Run the ops of a fitted op spec on a device, at the spec's recorded inputs, and check each against the recording.

The spec (`<OP_SPECS_DIR>/<OP_SPEC>.json`, any model) gives each op call site as a record whose numbers are
expressions in a section's variables. This test evaluates them at each recorded input of the section
(`recorded_inputs`, with their variables in `envs`), the only inputs where they are known to hold, and runs the op
there: first at the warm inputs, then at the others. It fails if any later input compiles a kernel, adds a
program cache entry or keeps DRAM allocated after its inputs and outputs are freed, or if an output differs from
the recorded one in shape, dtype, layout, placement or memory config. It prints the host memory the later inputs
keep. It needs neither the model nor its weights. Float inputs are left uninitialized and integer ones are zeros;
only the programs matter.

Run it from tt-metal with tt-metal's Python, on a host with the spec's mesh:

    cd tt-metal && OP_SPEC=klein_wh_2x4 OP=conv2d pytest -q -s ../ttnn-graph/op_specs/test_replay.py

Environment:

- `OP_SPEC`: the spec's file name (`klein_wh_2x4`). Required.
- `OP`: the op as recorded (`conv2d`, `experimental.all_gather_async`, `getitem`), or `all` for every op that runs
  on the device. Required.
- `SECTION`: only this section (`vae_decoder`). Default: every section that runs the op.
- `LOCATION`: only call sites whose `file:line` contains this.
- `INPUTS`: at most this many recorded inputs per section, evenly spread, always with the first. Default: all,
  which suits a spec recorded at a few sizes (`--sizes`); a full spec has thousands.
- `WARM`: the warm inputs per section, `section=key;key` with keys as in `recorded_inputs`, sections separated by
  spaces. They always run, and first. Default: each section's first recorded input. An op that first occurs at
  another input fails on its first compile.
- `OP_SPECS_DIR`: where the specs are. Default `~/.cache/op-specs`.
- `REPLAY_KERNEL_CACHE`: `keep` to use the usual kernel cache instead of an empty one per run. Faster, but a kernel an
  earlier run built is then not counted.

Inputs the recorder failed on (`failed`, such as a ring SDPA sequence that is not whole tiles per device) are not in
the spec, so they cannot be replayed; `test_no_failed_inputs` fails for each section of the run that has any.

Where it differs from the pipeline:
- The spec carries the tt_dit choices of the commit it was recorded at (`commit` in it). To check a tt_dit change,
  record and fit again.
- Every input tensor is zero, and DRAM interleaved where the spec records no memory config (specs fitted before
  memory configs were recorded).
- conv2d's weights are prepared once per key as tt_dit does, and its slicing is the slice table lookup the spec
  names. Slicing that tt_dit computes otherwise (such as `Conv2d.dram_slice_area`) is not in the spec, and where
  the spec has none, conv2d picks its slicing from the free L1, which on a near empty device can differ.
- Each run starts from an empty kernel cache and builds every kernel it needs, which the pipeline only does on a new
  host. A kernel counts where it is built, so one the warm inputs already built never counts.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import pathlib
import re
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

# Each run builds its kernels into an empty cache of its own, so that a kernel the later inputs need but the warm
# inputs did not build is counted even when an earlier run built it. tt-metal reads TT_METAL_CACHE when ttnn loads.
# REPLAY_KERNEL_CACHE=keep uses the usual cache instead: faster, but it counts only kernels new to that cache.
if os.environ.get("REPLAY_KERNEL_CACHE") != "keep":
    import atexit
    import shutil
    import tempfile

    _KERNEL_CACHE_DIR = tempfile.mkdtemp(prefix="test-replay-kernels-")
    os.environ["TT_METAL_CACHE"] = _KERNEL_CACHE_DIR
    atexit.register(shutil.rmtree, _KERNEL_CACHE_DIR, ignore_errors=True)

import ttnn  # noqa: E402

# opcommon only puts the ttnn stand-in on the path in its setup(), which this does not call.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import opcommon  # noqa: E402

SPECS_DIR = pathlib.Path(os.environ.get("OP_SPECS_DIR", "~/.cache/op-specs")).expanduser()
SPEC = os.environ.get("OP_SPEC", "")
OP = os.environ.get("OP", "")
SECTION = os.environ.get("SECTION")
LOCATION = os.environ.get("LOCATION")
INPUTS = int(os.environ["INPUTS"]) if os.environ.get("INPUTS") else None
# Input keys contain commas, so a section's keys are separated by semicolons.
WARM = {section: keys.split(";") for section, keys in (w.split("=", 1) for w in os.environ.get("WARM", "").split())}
STAND_IN = pathlib.Path(__file__).resolve().parent.parent / "src" / "ttnn"


def _positional_parameters() -> dict[str, list[str]]:
    """Each stand-in op's parameters that can be passed by position, in order, read from the source, since the
    stand-in cannot be imported beside the real ttnn."""
    out: dict[str, list[str]] = {}
    for path in STAND_IN.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.FunctionDef):
                continue
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "id", None) == "op" and d.args:
                    name = d.args[0]
                    if isinstance(name, ast.Constant) and isinstance(name.value, str):
                        out[name.value] = [a.arg for a in node.args.posonlyargs + node.args.args]
    return out


POSITIONAL = _positional_parameters()


def _split_parameters(text: str) -> list[str]:
    """The parameters of a signature's parameter list, split at the commas outside brackets."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i].strip())
            start = i + 1
    out.append(text[start:].strip())
    return [p for p in out if p]


def _ttnn_overloads(fn: Any) -> list[tuple[list[str], list[str]]]:  # noqa: ANN401
    """Each overload of a ttnn op as its parameters that can be passed by position and its keyword-only ones."""
    function = getattr(fn, "function", None)
    signatures = getattr(type(function).__call__, "__nb_signature__", None) if function is not None else None
    if not signatures:
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):  # a nanobind function without a readable signature
            return []
        return [
            (
                [p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)],
                [p.name for p in params if p.kind is p.KEYWORD_ONLY],
            )
        ]
    out = []
    for sig in signatures:
        m = re.match(r"def __call__\((.*)\)(?: ->|$)", sig[0], re.DOTALL)
        if m is None:
            continue
        positional, keyword, kw_only = [], [], False
        for p in _split_parameters(m.group(1)):
            name = p.split(":")[0].split("=")[0].strip()
            if name == "*":
                kw_only = True
            elif name not in ("self", "/") and not name.startswith("*"):
                (keyword if kw_only else positional).append(name)
        out.append((positional, keyword))
    return out


def ttnn_args(op: str, fn: Any, kwargs: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:  # noqa: ANN401
    """The recorded arguments as ttnn takes them: the leading parameters ttnn takes by position passed by position,
    as tt_dit passes them, since ttnn's overloads name them differently (`slice`'s `starts` or `slice_start`), and
    the rest by keyword.

    The stand-in names a parameter that ttnn takes by position as it likes (`tensor` for ttnn's `input_tensor`), so
    such a name is mapped by its position in the stand-in's signature. An op the stand-in builds from a factory has
    no signature to read; its unknown names are given to ttnn's positional parameters in sorted order
    (`input_tensor_a`, `input_tensor_b`). Where ttnn's signature cannot be read, the stand-in's positional
    parameters are passed by position."""
    stand_in = POSITIONAL.get(op, [])
    best: tuple[int, list[str], dict[str, Any]] | None = None
    for positional, keyword in _ttnn_overloads(fn):
        if not positional and not keyword:
            continue
        names = set(positional) | set(keyword)
        renamed = {}
        for k, v in kwargs.items():
            if k not in names and k in stand_in and stand_in.index(k) < len(positional):
                k = positional[stand_in.index(k)]
            renamed[k] = v
        free = [p for p in positional if p not in renamed]
        for k in sorted(k for k in renamed if k not in names):
            if free:
                renamed[free.pop(0)] = renamed.pop(k)
        unknown = sum(k not in names for k in renamed)
        if best is None or unknown < best[0]:
            best = (unknown, positional, renamed)
    if best is None:
        rest = dict(kwargs)
        return [rest.pop(k) for k in stand_in if k in rest], rest
    unknown, positional, renamed = best
    if unknown:
        msg = f"{op}: no ttnn signature takes the recorded arguments {sorted(kwargs)}"
        raise TypeError(msg)
    args = []
    for p in positional:
        if p not in renamed:
            break
        args.append(renamed.pop(p))
    return args, renamed


# Calls that move data to or from the host or only query the device: no device program to check.
HOST_OPS = {
    "cpu",
    "create_mesh_mapper",
    "to_torch",
    "from_torch",
    "get_device_tensors",
    "ReadDeviceProfiler",
    "synchronize_device",
    "using_distributed_env",
}

# -- the spec's ops at its recorded inputs -----------------------------------------------------------------------


@dataclass
class Entry:
    section: str
    index: int
    op: str
    location: str
    # Distinct concrete records at the inputs, in input order, each with the first input (its key) that makes it.
    calls: dict[str, str] = field(default_factory=dict)
    # The section's warm inputs.
    warm: set[str] = field(default_factory=set)

    @property
    def name(self) -> str:
        return f"{self.section}-{self.index}-{self.op}-{self.location}"


def _at(op: dict[str, Any], key: str, env: dict[str, int]) -> list[str]:
    """The entry's distinct records at one recorded input, none if it does not occur there. As in
    opcommon.match_part, an op whose count is a table does not occur where a slot is not an integer; for one
    whose count is an expression that is a mistake in the spec."""
    tables = op.get("tables", {})

    def table(slot: str) -> Any:  # noqa: ANN401
        t = tables[slot]
        return t["except"].get(key, t["default"])

    count = opcommon.parse_expr(op["count"])(env) if op["count"] is not None else table("count")
    if count <= 0:
        return []
    try:
        fixed = [None if s is None else opcommon.parse_expr(s)(env) for s in op["slots"]]
    except ValueError:
        if op["count"] is None:
            return []
        raise
    # A slot that no expression fits has a table of its values, one per occurrence of the op at the input.
    free = [i for i, s in enumerate(op["slots"]) if s is None]
    occurrences = list(zip(*(table(str(i)) for i in free))) if free else [()]
    out = []
    for occ in occurrences:
        values = list(fixed)
        for i, v in zip(free, occ):
            values[i] = v
        out.append(opcommon.fill(op["record"], values))
    return list(dict.fromkeys(out))


def _spread(keys: list[str], n: int | None) -> list[str]:
    """`n` of the keys, evenly spread and always with the first; all of them without `n`."""
    if n is None or n >= len(keys):
        return keys
    if n <= 1:
        return keys[:1]
    return list(dict.fromkeys(keys[round(i * (len(keys) - 1) / (n - 1))] for i in range(n)))


def load_entries(spec: str, op: str, section: str | None, location: str | None) -> list[Entry]:
    """The op's entries with their records at the section's recorded inputs (`recorded_inputs`, each with its
    variables in `envs`), the only inputs where the spec's expressions are known to hold."""
    inventory = json.loads((SPECS_DIR / f"{spec}.json").read_text())
    entries: list[Entry] = []
    for sec_name, sec in inventory["sections"].items():
        if section is not None and sec_name != section:
            continue
        ops = [
            (i, o)
            for i, o in enumerate(sec["ops"])
            if o["record"]["op"] == op or (op == "all" and o["record"]["op"] not in HOST_OPS)
        ]
        ops = [(i, o) for i, o in ops if location is None or location in o["record"]["location"]]
        if not ops:
            continue
        if "recorded_inputs" not in sec or "envs" not in sec:
            msg = f"{spec}: section {sec_name} lacks recorded_inputs or envs; fit it again"
            raise ValueError(msg)
        keys = _spread(sec["recorded_inputs"], INPUTS)
        warm_keys = WARM.get(sec_name, keys[:1])
        unknown = [k for k in warm_keys if k not in sec["envs"]]
        if unknown:
            msg = f"{spec}: WARM names inputs that section {sec_name} did not record: {unknown}"
            raise ValueError(msg)
        # The warm inputs run first, whether or not the spread picked them, so that a record they share with a
        # later input is credited to them.
        warm = set(warm_keys)
        keys = [*warm_keys, *(k for k in keys if k not in warm)]
        for i, o in ops:
            e = Entry(sec_name, i, o["record"]["op"], o["record"]["location"], warm=warm)
            for key in keys:
                for rec in _at(o, key, sec["envs"][key]):
                    e.calls.setdefault(rec, key)
            if e.calls:
                entries.append(e)
    return entries


# -- arguments -------------------------------------------------------------------------------------------------------

_DTYPES = {
    "bfloat16": (ttnn.bfloat16, torch.bfloat16),
    "float32": (ttnn.float32, torch.float32),
    "bfloat8_b": (ttnn.bfloat8_b, torch.bfloat16),
    "bfloat4_b": (ttnn.bfloat4_b, torch.bfloat16),
    "uint32": (ttnn.uint32, torch.int32),
    "int32": (ttnn.int32, torch.int32),
    "uint16": (ttnn.uint16, torch.int32),
    "uint8": (ttnn.uint8, torch.uint8),
}
_LAYOUTS = {"tile": ttnn.TILE_LAYOUT, "row_major": ttnn.ROW_MAJOR_LAYOUT}


class Replayer:
    """Turns recorded arguments into ttnn values on `mesh`, and recorded ops into calls."""

    def __init__(self, mesh: ttnn.MeshDevice) -> None:
        self.mesh = mesh
        self.mesh_shape = tuple(mesh.shape)
        # The device tensors made for the current call, freed after it.
        self.made: list[ttnn.Tensor] = []
        # The global semaphores made for the current call, in L1 on every core; released after it, as an op's
        # circular buffers can take nearly all of L1.
        self.semaphores: list[Any] = []
        self.containers: list[Any] = []

    def free(self) -> None:
        for t in self.made:
            ttnn.deallocate(t)
        self.made = []
        self.semaphores = []
        for c in self.containers:
            c.clear()
        self.containers = []

    def tensor(self, spec: dict[str, Any]) -> ttnn.Tensor:
        ttnn_dtype, torch_dtype = _DTYPES[spec["dtype"]]
        layout = _LAYOUTS[spec["layout"]]
        if spec.get("values") is not None and spec["device"]:
            # A tensor whose values the op reads, such as ring SDPA's token count (`logical_n`).
            memory_config = self.memory_config(spec.get("memory_config")) or ttnn.DRAM_MEMORY_CONFIG
            data = torch.tensor(spec["values"], dtype=torch_dtype).reshape(spec["shape"])
            t = ttnn.from_torch(
                data, dtype=ttnn_dtype, layout=layout, device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=memory_config,
            )  # fmt: skip
            self.made.append(t)
            return t
        if spec["device"]:
            # Tensors of the per-device shape on every device, replicated whatever the recorded split over the mesh
            # (`mesh_axes`). The specs' ops do not depend on it (ring SDPA over the whole mesh would), and the output
            # check does not compare it.
            # Recordings before memory configs were recorded have none: DRAM interleaved.
            memory_config = self.memory_config(spec.get("memory_config")) or ttnn.DRAM_MEMORY_CONFIG
            if torch_dtype.is_floating_point:
                # Uninitialized: no program depends on the data, and nothing is written.
                t = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(spec["shape"]), ttnn_dtype, layout, self.mesh, memory_config
                )
            else:
                # Integer tensors can be indices (embedding, gather), which must stay in bounds, so they are zeros,
                # made on the host: ttnn.fill or ttnn.zeros on the device would add cache entries of their own.
                t = ttnn.from_torch(
                    torch.zeros(spec["shape"], dtype=torch_dtype), dtype=ttnn_dtype, layout=layout, device=self.mesh,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=memory_config,
                )  # fmt: skip
            self.made.append(t)
            return t
        shape = list(spec["shape"])
        dims: list[int | None] = [None] * len(self.mesh_shape)
        for axis, dim in enumerate(spec["mesh_axes"] or ()):
            if dim is not None:
                shape[dim] *= self.mesh_shape[axis]
                dims[axis] = dim
        mapper = (
            ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=self.mesh_shape, dims=tuple(dims))
            if any(d is not None for d in dims)
            else ttnn.ReplicateTensorToMesh(self.mesh)
        )
        return ttnn.from_torch(
            torch.zeros(shape, dtype=torch_dtype), dtype=ttnn_dtype, layout=layout, mesh_mapper=mapper
        )

    @staticmethod
    def memory_config(spec: dict[str, Any] | None) -> ttnn.MemoryConfig | None:
        """A recorded memory config, `{"memory_layout", "buffer_type", "shard_spec"}`."""
        if spec is None:
            return None
        shard = spec["shard_spec"]
        shard_spec = None
        if shard is not None:
            grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b)) for a, b in shard["grid"]})
            shard_spec = ttnn.ShardSpec(grid, shard["shape"], getattr(ttnn.ShardOrientation, shard["orientation"]))
        return ttnn.MemoryConfig(
            getattr(ttnn.TensorMemoryLayout, spec["memory_layout"]),
            getattr(ttnn.BufferType, spec["buffer_type"]),
            shard_spec,
        )

    def value(self, v: Any) -> Any:  # noqa: ANN401
        """A recorded argument as a ttnn value. Tensors and memory configs are dicts of their own shape; any other
        object is a dict with its `type` and fields, or a lookup tt_dit makes (`lookup`); an enum is `Class.NAME`."""
        if isinstance(v, list):
            return [self.value(x) for x in v]
        if isinstance(v, str):
            return self._enum(v)
        if not isinstance(v, dict):
            return v
        if "device" in v and "shape" in v and "type" not in v:
            return self.tensor(v)
        if set(v) == {"memory_layout", "buffer_type", "shard_spec"}:
            return self.memory_config(v)
        if "lookup" in v:
            return self._lookup(v)
        kind = v.get("type")
        fields = {k: self.value(x) for k, x in v.items() if k != "type"}
        if kind is None:
            return fields
        if kind == "MeshDevice":
            return self.mesh
        if kind == "Ellipsis":
            return Ellipsis
        if kind == "slice":
            return slice(fields["start"], fields["stop"], fields["step"])
        if kind == "torch.Tensor":
            return torch.zeros(v["shape"], dtype=getattr(torch, v["dtype"].removeprefix("torch.")))
        if kind == "GlobalSemaphore":
            self.semaphores.append(ttnn.create_global_semaphore(self.mesh, fields["cores"], fields["initial_value"]))
            return self.semaphores[-1]
        if kind == "CoreRangeSet":
            return ttnn.CoreRangeSet(set(fields["ranges"]))
        if kind == "SubDeviceId":
            # The spec names its field `index`; the constructor takes it by position.
            return ttnn.SubDeviceId(fields["index"])
        if kind == "CoreCoord":
            # Its constructor takes the coordinates by position only.
            return ttnn.CoreCoord(fields["x"], fields["y"])
        if kind == "CoreRange":
            return ttnn.CoreRange(fields["start"], fields["end"])
        if kind == "ComputeKernelConfig":
            # Its arch is the device's, which init_device_compute_kernel_config takes instead.
            fields.pop("arch", None)
            return ttnn.init_device_compute_kernel_config(self.mesh.arch(), **fields)
        if kind == "MeshMapperConfig":
            return ttnn.MeshMapperConfig(fields["placements"], fields.get("mesh_shape_override"))
        if kind in ("PlacementShard", "PlacementReplicate"):
            return getattr(ttnn, kind)(*fields.values())
        if kind in ("MeshMapper", "MeshComposer"):
            msg = f"{kind} belongs to a host op, which the replay leaves out"
            raise ValueError(msg)
        cls = getattr(ttnn, kind, None)
        if cls is None:
            msg = f"cannot rebuild a recorded {kind}: ttnn has no such type"
            raise ValueError(msg)
        args = fields.pop("args", [])
        return cls(*args, **fields)

    @staticmethod
    def _enum(v: str) -> Any:  # noqa: ANN401
        """`DataType.BFLOAT16` and the like as the ttnn enum value; any other string as is. A repr, which specs
        fitted before arguments were recorded as JSON hold, is an error."""
        if (
            v in ("GlobalSemaphore", "Ellipsis")
            or re.match(r"^[A-Za-z_][\w.]*\(", v)
            or "<" in v
            or "slice_params[" in v
        ):
            msg = f"the spec records {v!r} as a repr; fit it again"
            raise ValueError(msg)
        cls, dot, name = v.partition(".")
        enum = getattr(ttnn, cls, None) if dot and cls.isidentifier() and name.isidentifier() else None
        member = getattr(enum, name, None) if enum is not None and isinstance(enum, type) else None
        return member if member is not None else v

    def _lookup(self, v: dict[str, Any]) -> Any:  # noqa: ANN401
        """A choice tt_dit makes by looking it up, made again with tt_dit's own table."""
        if v["lookup"] == "get_conv3d_config":
            from models.tt_dit.utils.conv3d import get_conv3d_config

            # The kernel size is a tuple in tt_dit's tables.
            args = [tuple(a) if isinstance(a, list) else a for a in self.value(v["args"])]
            return get_conv3d_config(*args, **self.value(v["kwargs"]))
        if v["lookup"] == "Conv2d.slice_params":
            from models.tt_dit.layers.conv2d import Conv2d

            table = Conv2d.slice_params.get(tuple(v["mesh"]), Conv2d.slice_default)
            num_slices = table.get(tuple(v["key"]), v["absent"])
            if num_slices is None:
                return None
            return ttnn.Conv2dSliceConfig(num_slices=num_slices, slice_type=ttnn.Conv2dDRAMSliceWidth)
        msg = f"cannot rebuild the lookup {v['lookup']}"
        raise ValueError(msg)

    def prepare(self, op: str, attrs: dict[str, Any], state: dict[str, Any]) -> Callable[[], Any]:
        """The call, with its arguments already on the device, so that their uploads, which run device ops of
        their own, are not counted with it."""
        kwargs = {k: self.value(v) for k, v in attrs.items()}
        # free() empties the call's argument containers, since a failed call's traceback keeps the closure, and
        # with it the semaphores, alive into later tests.
        self.containers.append(kwargs)
        if op == "getitem":
            key = kwargs["key"]
            return lambda: kwargs["tensor"][tuple(key) if isinstance(key, list) else key]
        if op == "conv2d":
            return lambda: self._conv2d(kwargs, state)
        if op == "allocate_tensor_on_device":
            # ttnn_args would pick its TensorSpec overload; the recorded names are its other overload's.
            shape = ttnn.Shape(kwargs["shape"])
            return lambda: ttnn.allocate_tensor_on_device(
                shape, kwargs["dtype"], kwargs["layout"], kwargs["mesh_device"], kwargs.get("memory_config")
            )
        fn: Any = ttnn
        for part in op.split("."):
            fn = getattr(fn, part)
        args, named = ttnn_args(op, fn, kwargs)
        args = list(args)
        self.containers += [args, named]
        return lambda: fn(*args, **named)

    def _conv2d(self, kwargs: dict[str, Any], state: dict[str, Any]) -> Any:  # noqa: ANN401
        # tt_dit (Conv2d.forward) prepares a call site's weights once per key and passes them prepared: per slice
        # count or per fixed slice shape where the prepared layout does not depend on the size, per size otherwise.
        # The replay keeps the prepared weights conv2d returns under the same key. Its inputs are always interleaved.
        stride, kernel = tuple(kwargs["stride"]), tuple(kwargs["kernel_size"])
        may_fold = stride == kernel and stride != (1, 1)
        slices = kwargs.get("slice_config")
        # Fixed slices (slice_height and slice_width) have the same shape at every size, so one prepared set
        # serves every size unless the conv folds its stride or gets a sharded input.
        fixed_hw = (getattr(slices, "slice_height", 0), getattr(slices, "slice_width", 0)) if slices else (0, 0)
        if all(fixed_hw):
            size_free = not may_fold and not kwargs["input_tensor"].is_sharded()
            key = ("fixed", *fixed_hw)
        else:
            # Before fixed slices: per slice count where conv2d was given a shard layout.
            size_free = (
                kwargs["conv_config"].shard_layout is not None
                and not may_fold
                and kwargs["in_channels"] % ttnn.TILE_SIZE == 0
            )
            key = (slices.num_slices if slices is not None else None,)
        if not size_free:
            key = (kwargs["batch_size"], kwargs["input_height"], kwargs["input_width"], *key)
        weights = state.setdefault("weights", {})
        if key not in weights:
            kh, kw = kwargs["kernel_size"]
            kwargs["weight_tensor"] = ttnn.from_torch(
                torch.zeros(kwargs["out_channels"], kwargs["in_channels"], kh, kw, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
            )
            if kwargs.get("bias_tensor") is not None:
                kwargs["bias_tensor"] = ttnn.from_torch(
                    torch.zeros(1, 1, 1, kwargs["out_channels"], dtype=torch.bfloat16), dtype=ttnn.bfloat16
                )
        else:
            kwargs["weight_tensor"], kwargs["bias_tensor"] = weights[key]
        result = ttnn.conv2d(**kwargs)
        weights[key] = result[2]
        return result


# -- outputs -------------------------------------------------------------------------------------------------------

_OUTPUT_FIELDS = ("shape", "dtype", "layout", "device", "memory_config")


def _tensors(result: Any) -> list[ttnn.Tensor]:  # noqa: ANN401
    """The tensors an op returned, in order, nested tuples and lists flattened."""
    if isinstance(result, ttnn.Tensor):
        return [result]
    if isinstance(result, (list, tuple)):
        return [t for r in result for t in _tensors(r)]
    return []


def _memory_config_json(mc: ttnn.MemoryConfig) -> dict[str, Any]:
    """A memory config in the form the stand-in records (`MemoryConfig.to_json` in ttnn-graph's `_core.py`)."""
    shard = mc.shard_spec
    return {
        "memory_layout": str(mc.memory_layout).split(".")[-1],
        "buffer_type": str(mc.buffer_type).split(".")[-1],
        "shard_spec": None
        if shard is None
        else {
            "grid": sorted([[r.start.x, r.start.y], [r.end.x, r.end.y]] for r in shard.grid.ranges()),
            "shape": [int(d) for d in shard.shape],
            "orientation": str(shard.orientation).split(".")[-1],
        },
    }


def describe(t: ttnn.Tensor) -> dict[str, Any]:
    """A tensor as the spec describes one: its per-device shape, dtype, layout, whether on device and memory
    config."""
    on_device = t.storage_type() == ttnn.StorageType.DEVICE
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).split(".")[-1].lower(),
        "layout": str(t.layout).split(".")[-1].lower(),
        "device": on_device,
        "memory_config": _memory_config_json(t.memory_config()) if on_device else None,
    }


def output_mismatches(recorded: list[dict[str, Any]], result: Any) -> list[str]:  # noqa: ANN401
    """How the op's returned tensors differ from its recorded outputs, compared in order, by the fields the record
    has."""
    got = _tensors(result)
    if len(got) < len(recorded):
        return [f"{len(got)} tensors returned, {len(recorded)} recorded"]
    out = []
    for i, (want, t) in enumerate(zip(recorded, got)):
        have = describe(t)
        for f in _OUTPUT_FIELDS:
            if f in want and want[f] != have[f]:
                out.append(f"output {i} {f}: recorded {want[f]}, got {have[f]}")
    return out


# -- the test ----------------------------------------------------------------------------------------------------


def _entries() -> list[Entry]:
    if not SPEC or not OP:
        return []
    return load_entries(SPEC, OP, SECTION, LOCATION)


ENTRIES = _entries()


def _failed_inputs() -> list[tuple[str, dict[str, int]]]:
    """The sections of the run that have inputs tt_dit or the stand-in rejected, with the count per error. The
    spec leaves those inputs out of `recorded_inputs`, so nothing else here runs them."""
    if not SPEC or not OP:
        return []
    inventory = json.loads((SPECS_DIR / f"{SPEC}.json").read_text())
    sections = {e.section for e in ENTRIES} | ({SECTION} if SECTION else set())
    return [(s, sec["failed"]) for s, sec in inventory["sections"].items() if s in sections and sec.get("failed")]


FAILED = _failed_inputs()


@pytest.mark.skipif(not FAILED, reason="no section of the run has failed inputs")
@pytest.mark.parametrize("section, errors", FAILED, ids=[s for s, _ in FAILED])
def test_no_failed_inputs(section: str, errors: dict[str, int]) -> None:
    """An input the recorder failed on is most likely an input where the pipeline crashes (such as a ring SDPA
    sequence that is not whole tiles per device), so it fails the run."""
    lines = [f"{n} x {err}" for err, n in errors.items()]
    pytest.fail(f"{SPEC} {section}: {sum(errors.values())} inputs fail to record: " + "; ".join(lines))


def _mesh_shapes(spec: str) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """The spec's mesh, and the submesh its ops run on if it names one: a model that runs its CFG branches on
    separate submeshes is recorded on one of them."""
    inventory = json.loads((SPECS_DIR / f"{spec}.json").read_text())
    mesh_shape = tuple(inventory["mesh"])
    sub = inventory.get("submesh")
    return mesh_shape, tuple(sub) if sub is not None and tuple(sub) != mesh_shape else None


@pytest.fixture(scope="module")
def mesh() -> Iterator[ttnn.MeshDevice]:
    shape, sub = _mesh_shapes(SPEC)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(ttnn.MeshShape(*shape), l1_small_size=65536, trace_region_size=0)
    try:
        yield device.create_submesh(ttnn.MeshShape(*sub)) if sub is not None else device
    finally:
        ttnn.close_mesh_device(device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


class KernelCache:
    """Counts the kernel binaries built since the last count. tt-metal keeps one directory per kernel name under
    `<cache>/<build>/kernels/` with one subdirectory per binary, in `$TT_METAL_CACHE/tt-metal-cache`. The cache holds
    over 100,000 binaries, so instead of listing them only the name directories are checked: a new binary changes
    its name directory's mtime, and only a changed directory is listed. A binary built by an earlier run is not
    built again, so this counts only kernels new to the cache, which is empty at the start of a run unless
    REPLAY_KERNEL_CACHE=keep."""

    def __init__(self) -> None:
        # With TT_METAL_CACHE set, tt-metal builds into `$TT_METAL_CACHE/tt-metal-cache<build key>/kernels/` (no
        # slash before the key); without it, into `~/.cache/tt-metal-cache/<build key>/kernels/`.
        base = os.environ.get("TT_METAL_CACHE")
        self.pattern = (
            (pathlib.Path(base), "tt-metal-cache*/kernels/*")
            if base
            else (pathlib.Path("~/.cache/tt-metal-cache").expanduser(), "*/kernels/*")
        )
        self.mtimes = self._mtimes()

    def _mtimes(self) -> dict[pathlib.Path, int]:
        root, pattern = self.pattern
        return {p: p.stat().st_mtime_ns for p in root.glob(pattern)}

    def new(self) -> int:
        now = self._mtimes()
        count = 0
        for d, mtime in now.items():
            before = self.mtimes.get(d)
            if before is None:
                count += sum(1 for _ in d.iterdir())
            elif mtime != before:
                count += sum(1 for c in d.iterdir() if c.stat().st_mtime_ns > before)
        self.mtimes = now
        return count


KERNELS: KernelCache | None = None


def _dram_bytes(mesh: ttnn.MeshDevice) -> int:
    """DRAM allocated per chip; the mesh allocates the same on every chip."""
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return view.total_bytes_allocated_per_bank * view.num_banks


def _rss_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("no VmRSS in /proc/self/status")


@pytest.mark.skipif(not SPEC or not OP, reason="set OP_SPEC and OP")
@pytest.mark.skipif(OP in HOST_OPS, reason="host-side call, no device program")
@pytest.mark.parametrize("entry", ENTRIES, ids=[e.name for e in ENTRIES])
def test_replay(mesh: ttnn.MeshDevice, entry: Entry) -> None:
    replayer = Replayer(mesh)
    calls = list(entry.calls.items())
    state: dict[str, Any] = {}
    rows = []
    global KERNELS  # noqa: PLW0603
    if KERNELS is None:
        KERNELS = KernelCache()
    kernels = KERNELS
    kernels.new()
    wrong: list[str] = []
    unchecked = 0
    for n, (rec, inp) in enumerate(calls):
        record = json.loads(rec)
        # Before the arguments, which are freed with the call's outputs; making them runs no device program, so
        # it adds no cache entry and keeps no DRAM.
        ttnn.synchronize_device(mesh)
        dram_before, rss_before = _dram_bytes(mesh), _rss_bytes()
        try:
            prep_start = time.perf_counter()
            run = replayer.prepare(entry.op, record["attrs"], state)
            prep = time.perf_counter() - prep_start
            ttnn.synchronize_device(mesh)
            entries = mesh.num_program_cache_entries()
            start = time.perf_counter()
            result = run()
            # Freed in any case, even if the checks below raise.
            keep = {id(t) for w in state.get("weights", {}).values() for t in _tensors(w)}
            replayer.made += [t for t in _tensors(result) if id(t) not in keep]
            ttnn.synchronize_device(mesh)
            seconds = time.perf_counter() - start
            # The outputs, against the recorded ones; specs recorded before outputs were have none.
            if "outputs" in record:
                wrong += [f"{inp}: {m}" for m in output_mismatches(record["outputs"], result)]
            else:
                unchecked += 1
            del result
        finally:
            # Freed here, since a failed test's traceback would keep them alive for the rest of the session.
            # conv2d's prepared weights stay for the call site's later inputs. The call's closure holds its
            # semaphores, so it goes too.
            run = None
            replayer.free()
        new_entries = mesh.num_program_cache_entries() - entries
        # A kernel compiles only for a new cache entry.
        new_kernels = kernels.new() if new_entries else 0
        # With the call's inputs and outputs freed, the DRAM still allocated is what the op keeps: its cache entry's
        # buffers and tensors it owns (such as the tiled reshape's page maps), and conv2d's prepared weights at a new
        # key. Host memory is the process's resident set, which also grows with the program cache.
        ttnn.synchronize_device(mesh)
        dram_kept = _dram_bytes(mesh) - dram_before
        rss_kept = _rss_bytes() - rss_before
        rows.append((n, inp, new_kernels, new_entries, seconds, dram_kept, rss_kept))
        print(
            f"{entry.name} {inp}: {new_kernels} kernels, {new_entries} entries, {seconds * 1000:.1f} ms"
            f" (arguments {prep * 1000:.0f} ms), DRAM kept {dram_kept / 2**20:.2f} MiB per chip,"
            f" host {rss_kept / 2**20:+.1f} MiB"
        )
    if unchecked:
        print(f"{entry.name}: outputs not checked at {unchecked} calls, the spec records none")
    # What the call site leaves in L1 stays there for every later test, and can clash with an op's circular buffers.
    l1 = ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank
    print(f"{entry.name}: {l1} B of L1 allocated per bank after the call site")
    later = [r for r in rows if r[1] not in entry.warm and (r[2] or r[3])]
    problems = [
        f"built programs after the warm inputs at {inp}: {k} kernels, {e} entries" for _, inp, k, e, *_ in later
    ]
    problems += [
        f"kept {dram / 2**20:.2f} MiB DRAM per chip after the warm inputs at {inp}"
        for _, inp, _, _, _, dram, _ in rows
        if inp not in entry.warm and dram > 0
    ]
    problems += [f"output differs from the recording at {w}" for w in wrong]
    host = sum(r[6] for r in rows if r[1] not in entry.warm)
    print(f"{entry.name}: host {host / 2**20:+.1f} MiB over the inputs after the warm ones")
    assert not problems, f"{entry.name}: " + "; ".join(problems)
