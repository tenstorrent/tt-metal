# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device ops with a host fallback, so the model runs end to end on Quasar while some of its ops do not.

``qttnn.<op>`` calls the Quasar op where ``ttnn.experimental.quasar`` has one and the ttnn op otherwise.
It computes the op on the host, in torch, instead:

- when ``VIT_HOST_OPS`` names the op (``softmax``) or one of its call sites
  (``to_layout@ttnn_optimized_sharded_vit_quasar.py:280``), in a comma-separated list. A device op that hangs needs this, as
  nothing catches a hang.
- when the device op raises, as an op Quasar does not run yet does (a ttnn op whose kernels have no
  Quasar port raises as its program is built), and ``VIT_HOST_FALLBACK=1``. Unset or ``0``,
  the default, the error is raised.

Each host run is logged as it happens, and at exit the log lists every op that ran on the host, with
its call sites and why: the ops Quasar still lacks for this model.

The host result goes back to the device in the dtype and layout the device op produces, in the memory
config the call asks for, else the input's, else interleaved DRAM when that L1 config has no room for it.

``VIT_RECORD_OPS=<dir>`` writes each distinct call to ``<dir>/index.json`` as Python source: the
op, its arguments, and for each input tensor its spec and the values it had before the op ran. From it
``tests/ops/generate_op_tests.py`` writes a test file per op.
"""

import atexit
import collections
import contextlib
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from loguru import logger

import ttnn

# The model's name: <prefix>_HOST_OPS, <prefix>_HOST_FALLBACK and <prefix>_RECORD_OPS.
_ENV_PREFIX = "VIT"
HOST_OPS_ENV = f"{_ENV_PREFIX}_HOST_OPS"
HOST_OPS = frozenset(filter(None, os.environ.get(HOST_OPS_ENV, "").split(",")))
FALLBACK = os.environ.get(f"{_ENV_PREFIX}_HOST_FALLBACK", "0") == "1"
RECORD_DIR = os.environ.get(f"{_ENV_PREFIX}_RECORD_OPS")

_TORCH_DTYPES = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.uint32: torch.int64,
    ttnn.int32: torch.int32,
    ttnn.uint16: torch.int32,
    ttnn.uint8: torch.uint8,
}

# (op, call site, reason) -> host runs.
_host_runs = collections.Counter()
# The device op of each op that ran on the host, for the exit report.
_device_names = {}
# HOST_OPS entries some call matched.
_matched = set()


def _call_site():
    frame = sys._getframe(1)
    while frame.f_code.co_filename == __file__:
        frame = frame.f_back
    return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"


def _tensors(value):
    if isinstance(value, ttnn.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)


def _on_device(tensor):
    return ttnn.is_tensor_storage_on_device(tensor)


def _to_torch(value):
    if isinstance(value, ttnn.Tensor):
        tensor = ttnn.to_torch(value)
        # Most torch CPU kernels lack torch.uint16 and torch.uint32.
        return tensor.long() if tensor.dtype in (torch.uint16, torch.uint32) else tensor
    if isinstance(value, ttnn.Shape):
        return tuple(value)
    if isinstance(value, (list, tuple)):
        return type(value)(_to_torch(item) for item in value)
    if isinstance(value, dict):
        return {key: _to_torch(item) for key, item in value.items()}
    return value


class Spec:
    """The dtype, layout, memory config and device of an op's output tensor. ``shard_like``: the
    sharded input whose cores a sharded memory config without a shard spec spreads the output over."""

    def __init__(self, dtype, layout, memory_config=None, device=None, shard_like=None):
        self.dtype, self.layout, self.memory_config, self.device = dtype, layout, memory_config, device
        self.shard_like = shard_like


def _like(tensor, kwargs, dtype=None, layout=None):
    """The output of an op on ``tensor``: its dtype and layout unless the op sets them, the call's
    memory config, else ``tensor``'s."""
    device = tensor.device() if _on_device(tensor) else None
    memory_config = kwargs.get("memory_config")
    if memory_config is None and device is not None:
        memory_config = tensor.memory_config()
    shard_like = tensor if device is not None and tensor.is_sharded() else None
    return Spec(
        dtype or kwargs.get("dtype") or tensor.dtype, layout or tensor.layout, memory_config, device, shard_like
    )


def _with_shard_spec(memory_config, shape, layout, shard_like):
    """``memory_config`` with a shard spec for ``shape`` when it has none: a device op derives the shards
    from its program config or its input, the host spreads the output evenly over the input's cores."""
    if not memory_config.is_sharded() or memory_config.shard_spec is not None or shard_like is None:
        return memory_config
    grid = shard_like.memory_config().shard_spec.grid
    orientation = shard_like.memory_config().shard_spec.orientation
    align = ttnn.TILE_SIZE if layout == ttnn.TILE_LAYOUT else 1
    rows = math.prod(shape[:-2]) * math.ceil(shape[-2] / align) * align if len(shape) > 1 else 1
    cols = shape[-1]
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        parts = (grid.num_cores(), 1)
    elif memory_config.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        parts = (1, grid.num_cores())
    else:
        box = grid.bounding_box()
        across, down = box.grid_size().x, box.grid_size().y
        parts = (down, across) if orientation == ttnn.ShardOrientation.ROW_MAJOR else (across, down)
    shard_shape = [math.ceil(math.ceil(n / p) / align) * align for n, p in zip((rows, cols), parts)]
    return ttnn.MemoryConfig(
        memory_config.memory_layout, memory_config.buffer_type, ttnn.ShardSpec(grid, shard_shape, orientation)
    )


def _from_torch(result, spec):
    if result.dtype == torch.bool or result.dtype != _TORCH_DTYPES[spec.dtype]:
        result = result.to(_TORCH_DTYPES[spec.dtype])
    if spec.device is None:
        return ttnn.from_torch(result, dtype=spec.dtype, layout=spec.layout)
    memory_config = spec.memory_config
    if memory_config is not None:
        memory_config = _with_shard_spec(memory_config, tuple(result.shape), spec.layout, spec.shard_like)
    try:
        return ttnn.from_torch(
            result, dtype=spec.dtype, layout=spec.layout, device=spec.device, memory_config=memory_config
        )
    except RuntimeError as error:
        if spec.memory_config is None or spec.memory_config.buffer_type != ttnn.BufferType.L1:
            raise
        # The next device op gets DRAM where the device op gives L1: if it raises, this is why.
        logger.warning(f"[QSR] host result at {_call_site()} in DRAM, not {memory_config}: {_reason(error)}")
        # The input's shards, which the call's output takes by default, need not fit a result of
        # another shape; and L1 need not hold a copy of the input beside it where the device op
        # gives a view of its input, as reshape does.
        return ttnn.from_torch(
            result, dtype=spec.dtype, layout=spec.layout, device=spec.device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )


def _write_into(tensor, result):
    """``result`` written into the device tensor ``tensor``, as an op with an output tensor does."""
    host = _from_torch(result, Spec(tensor.dtype, tensor.layout))
    ttnn.copy_host_to_device_tensor(host, tensor)
    return tensor


def _reason(error):
    """The first sentence of a TT_FATAL's or TT_THROW's message, which follows its ``info:`` line."""
    lines = [line.strip() for line in str(error).strip().splitlines() if line.strip()]
    message = next((line for line in lines if line != "info:" and "@" not in line.split(":")[0]), None)
    if message is None:
        return lines[0] if lines else type(error).__name__
    return message.split(". ")[0]


_HOST = object()


class _Op:
    """``device`` on the device, else ``host`` on the inputs in torch, whose results ``spec`` places.
    An op with ``into`` writes its result into that positional argument."""

    def __init__(self, name, device, host=None, spec=None, into=None):
        self.name, self.device, self.host, self.spec, self.into = name, device, host, spec, into
        self.__name__ = name

    def _device_or_reason(self, *args, **kwargs):
        """The device op's result, or _HOST and why the op runs on the host."""
        if _forced == "host":
            return _HOST, "forced"
        entry = _save_call(self.name, args, kwargs) if _forced is None and RECORD_DIR else None
        if _forced == "device":
            return self.device(*args, **kwargs), None
        if self.name in HOST_OPS:
            _matched.add(self.name)
            return _HOST, HOST_OPS_ENV
        if any("@" in host_op for host_op in HOST_OPS) and f"{self.name}@{_call_site()}" in HOST_OPS:
            _matched.add(f"{self.name}@{_call_site()}")
            return _HOST, HOST_OPS_ENV
        try:
            return self.device(*args, **kwargs), None
        except RuntimeError as error:
            if entry is not None:
                entry["device_error"] = _reason(error)
                _write_index()
            if not FALLBACK:
                raise
            return _HOST, _reason(error)

    @property
    def device_name(self):
        """The device op this one calls, e.g. ``ttnn.experimental.quasar.softmax`` or ``ttnn.concat``:
        which one depends on the build, since a fork op that appears takes over its name."""
        if getattr(self.device, "missing", False):
            return "none"
        for path, module in _device_modules():
            if getattr(module, self.name, None) is self.device:
                return f"{path}.{self.name}"
        return getattr(self.device, "__qualname__", "replaced")

    def _record(self, reason):
        if _forced:
            return
        site = _call_site()
        _device_names[self.name] = self.device_name
        if _host_runs[(self.name, site, reason)] == 0:
            logger.warning(f"[QSR] {self.name} ({self.device_name}) at {site} on the host: {reason}")
        _host_runs[(self.name, site, reason)] += 1

    def __call__(self, *args, **kwargs):
        result, reason = self._device_or_reason(*args, **kwargs)
        if result is not _HOST:
            return result
        self._record(reason)
        result = self.host(*_to_torch(args), **_to_torch(kwargs))
        if self.spec is None:
            return result
        output_tensor = args[self.into] if self.into is not None else kwargs.get("output_tensor")
        if isinstance(output_tensor, ttnn.Tensor):
            return _write_into(output_tensor, result)
        specs = self.spec(*args, **kwargs)
        if isinstance(result, tuple):
            return tuple(_from_torch(r, s) for r, s in zip(result, specs))
        return _from_torch(result, specs)


def _report():
    unmatched = sorted(HOST_OPS - _matched)
    if unmatched:
        # A misspelt op or a stale line number would otherwise leave the op on the device unnoticed.
        logger.warning(f"[QSR] {HOST_OPS_ENV} entries no call matched: {', '.join(unmatched)}")
    if not _host_runs:
        return
    by_op = collections.defaultdict(list)
    for (name, site, reason), runs in _host_runs.items():
        by_op[name].append(f"    {site} x{runs}: {reason}")
    report = "\n".join(
        f"  {name} ({_device_names[name]})\n" + "\n".join(sorted(sites)) for name, sites in sorted(by_op.items())
    )
    logger.warning(f"[QSR] ops that ran on the host:\n{report}")


atexit.register(_report)

# "host" or "device": the side every op runs on, with no fallback, while a test checks one op.
_forced = None


@contextlib.contextmanager
def forced(where):
    global _forced
    _forced = where
    try:
        yield
    finally:
        _forced = None


class Arg:
    """Stands for positional argument ``index`` in a recorded call's keyword arguments: an op that writes
    into its input gets one tensor twice, and two tensors of the same spec would not test that."""

    def __init__(self, index):
        self.index = index


def _shared(args, kwargs):
    """``kwargs`` with each tensor that is also a positional argument as its Arg."""
    positions = {id(arg): i for i, arg in enumerate(args) if isinstance(arg, ttnn.Tensor)}
    return {key: Arg(positions[id(value)]) if id(value) in positions else value for key, value in kwargs.items()}


# Dedup key of a saved call -> its entry in RECORD_DIR/index.json.
_saved_calls = {}
_save_failed = set()


def _source_float(value):
    return repr(value) if math.isfinite(value) else f"float({str(value)!r})"


def _tensor_source(tensor, stats):
    """A ``T(...)`` (tests/ops/op_check.py) that makes a tensor of ``tensor``'s spec, with values like
    its own: its few distinct values, else integers in its range (unique if its are), else floats of its
    mean, spread and range (whole numbers if its are)."""
    memory_config = (
        f"ttnn.MemoryConfig.from_json({tensor.memory_config().to_json()!r})" if _on_device(tensor) else "None"
    )
    source = (
        f"T({tuple(tensor.shape)}, {_source(tensor.dtype, False)}, {_source(tensor.layout, False)}, {memory_config}"
    )
    if not stats:
        return source + ")"
    values = _to_torch(tensor).flatten()
    if values.numel() == 0:
        return source + ")"
    floating = values.is_floating_point()
    values = values.double() if floating else values.long()
    finite = values[torch.isfinite(values)] if floating else values
    special = values[~torch.isfinite(values)] if floating else values[:0]
    # torch.unique counts each nan apart; one nan stands for all.
    specials = torch.unique(special[~special.isnan()]).tolist() + ([math.nan] if special.isnan().any() else [])
    distinct = torch.unique(finite).tolist() + specials
    if len(distinct) <= 8:
        choices = ", ".join(_source_float(v) if floating else str(v) for v in distinct)
        return source + f", choices=[{choices}])"
    low, high = finite.min().item(), finite.max().item()
    if not floating:
        return source + f", low={low}, high={high}, unique={len(distinct) == values.numel()})"
    std = finite.std().item() if finite.numel() > 1 else 0.0
    source += f", low={_source_float(low)}, high={_source_float(high)}"
    rounded = [_source_float(float(f"{v:.4g}")) for v in (finite.mean().item(), std)]
    source += f", mean={rounded[0]}, std={rounded[1]}"
    if torch.equal(finite, finite.round()):
        # Whole-valued floats (indexes, counts) round or truncate alike; fractions would test a cast's
        # rounding mode, which the model never meets.
        source += ", integral=True"
    if specials:
        # Non-finite values (a -inf mask among many finite values) at the share the model had.
        source += f", specials=[{', '.join(map(_source_float, specials))}], special_share={special.numel() / values.numel():.4g}"
    return source + ")"


def _type_source(cls):
    public = getattr(ttnn, cls.__name__, None)
    return f"ttnn.{cls.__name__}" if public is cls else f"{cls.__module__}.{cls.__qualname__}"


def _source(value, stats):
    """Python source that makes ``value`` again, a tensor as a T(...); with ``stats``, a tensor's
    values are described too (_tensor_source)."""
    if isinstance(value, ttnn.Tensor):
        return _tensor_source(value, stats)
    if isinstance(value, Arg):
        return f"Arg({value.index})"
    if isinstance(value, ttnn.MeshDevice):
        return "DEVICE"
    if isinstance(value, list):
        return "[" + ", ".join(_source(item, stats) for item in value) + "]"
    if isinstance(value, tuple):
        return "(" + "".join(_source(item, stats) + ", " for item in value) + ")"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key!r}: {_source(item, stats)}" for key, item in value.items()) + "}"
    if isinstance(value, float):
        return _source_float(value)
    if value is None or isinstance(value, (bool, int, str)):
        return repr(value)
    if isinstance(value, ttnn.Shape):
        return f"ttnn.Shape({list(value)})"
    if isinstance(value, ttnn.UnaryWithParam):
        return f"ttnn.UnaryWithParam({', '.join(_source(item, stats) for item in (value.op_type, *value.params))})"
    if isinstance(value, ttnn.CoreGrid):
        return f"ttnn.CoreGrid(x={value.x}, y={value.y})"
    cls = type(value)
    if hasattr(value, "to_json"):
        return f"{_type_source(cls)}.from_json({value.to_json()!r})"
    if hasattr(value, "name") and hasattr(cls, "__members__"):  # enums
        return f"{_type_source(cls)}.{value.name}"
    # Config structs (Conv2dConfig, compute kernel configs): the fields that differ from the default.
    try:
        default = cls()
    except TypeError:
        default = None
    fields = []
    for name in dir(value):
        field = getattr(value, name)
        if name.startswith("_") or callable(field):
            continue
        if default is not None and _source(getattr(default, name), False) == _source(field, False):
            continue
        fields.append(f"{name}={_source(field, stats)}")
    return f"{_type_source(cls)}({', '.join(fields)})"


def _save_call(name, args, kwargs):
    """Adds the call to RECORD_DIR/index.json unless a call with the same op and specs is in it, and
    returns its entry. index.json is rewritten before a new call runs, so a run that hangs or
    aborts in the call leaves it there with its site."""
    try:
        kwargs = _shared(args, kwargs)
        key = name + _source((args, kwargs), False)
        site = _call_site()
        entry = _saved_calls.get(key)
        changed = entry is None or site not in entry["sites"]
        if entry is None:
            os.makedirs(RECORD_DIR, exist_ok=True)
            entry = {"op": name, "args": _source(args, True), "kwargs": _source(kwargs, True), "sites": {}}
            entry["device_error"] = None
            _saved_calls[key] = entry
        entry["sites"][site] = entry["sites"].get(site, 0) + 1
        if changed:
            _write_index()
        return entry
    except Exception as error:  # A call the recorder cannot describe must not stop the model.
        if name not in _save_failed:
            _save_failed.add(name)
            logger.warning(f"[QSR] {name} at {_call_site()} not recorded: {type(error).__name__}: {error}")
        return None


def _write_index():
    if not _saved_calls:
        return
    with open(os.path.join(RECORD_DIR, "index.json"), "w") as stream:
        json.dump(list(_saved_calls.values()), stream, indent=1)


@atexit.register
def _write_index_at_exit():
    if _saved_calls:
        _write_index()
        logger.info(f"[QSR] {len(_saved_calls)} distinct op calls recorded in {RECORD_DIR}/index.json")


class _Namespace:
    def __getattr__(self, name):
        raise AttributeError(f"qttnn has no op {name!r}; register it in tt_host_fallback")


qttnn = _Namespace()


def _device_modules():
    """Where device ops are looked up, in order, with their paths. ttnn.experimental last: some of its ops
    share a name with a ttnn op and take other arguments."""
    quasar = ttnn.experimental.quasar
    return (
        ("ttnn.experimental.quasar", quasar),
        ("ttnn.experimental.quasar.transformer", quasar.transformer),
        ("ttnn", ttnn),
        ("ttnn.transformer", ttnn.transformer),
        ("ttnn.experimental", ttnn.experimental),
    )


def _device_op(name):
    """The Quasar op ``name`` if there is one, else the ttnn op."""
    for _, module in _device_modules():
        op = getattr(module, name, None)
        if op is not None:
            return op
    return _missing(name)


def _missing(name):
    def device(*args, **kwargs):
        raise RuntimeError(f"ttnn has no op {name}")

    device.missing = True
    return device


def _register(name, host, spec, aliases=(), into=None):
    op = _Op(name, _device_op(name), host, spec, into)
    for attribute in (name, *aliases):
        setattr(qttnn, attribute, op)


def _first_like(*args, **kwargs):
    return _like(next(_tensors(args)), kwargs)


def _activation(result, activation):
    """``result`` through fused activations: a name, a UnaryOpType, a UnaryWithParam or a list of them."""
    if activation is None:
        return result
    if isinstance(activation, (list, tuple)):
        for each in activation:
            result = _activation(result, each)
        return result
    op_type = getattr(activation, "op_type", activation)
    params = list(getattr(activation, "params", ()))
    name = op_type.lower() if isinstance(op_type, str) else op_type.name.lower()
    if name == "hardtanh":
        return result.clamp(*(params or (-1.0, 1.0)))
    activations = {"relu": torch.relu, "gelu": F.gelu, "silu": F.silu, "sigmoid": torch.sigmoid}
    if name not in activations:
        raise NotImplementedError(f"no host version of the fused activation {name}")
    return activations[name](result)


# Elementwise. Binary ops' outputs take the first tensor operand's dtype, as the device ops do.
def _binary(fn):
    def host(a, b, *args, **kwargs):
        a, b = (x.float() if torch.is_tensor(x) else x for x in (a, b))
        return _activation(fn(a, b), kwargs.get("activations"))

    return host


_register("add", _binary(lambda a, b: a + b), _first_like)
_register("multiply_", _binary(lambda a, b: a * b), _first_like, into=0)


def _gelu(x, variant=None, fast_and_approximate_mode=False, **_):
    approximate = "tanh" if variant == ttnn.GeluVariant.Tanh else "none"
    return F.gelu(x.float(), approximate=approximate)


_register("gelu", _gelu, _first_like)

# Normalization.
_register("softmax", lambda x, dim=-1, **_: torch.softmax(x.float(), dim=dim), _first_like)


def _layer_norm(x, residual_input_tensor=None, weight=None, bias=None, epsilon=1e-12, **_):
    x = x.float()
    if residual_input_tensor is not None:
        x = x + residual_input_tensor.float()
    width = x.shape[-1]
    weight = None if weight is None else weight.float().reshape(-1)[:width]
    bias = None if bias is None else bias.float().reshape(-1)[:width]
    return F.layer_norm(x, (width,), weight, bias, epsilon)


_register("layer_norm", _layer_norm, _first_like)

# Data movement.


def _reshape_spec(x, shape, *args, **kwargs):
    return _like(x, kwargs)


_register("reshape", lambda x, shape, *args, **_: x.reshape(tuple(shape)), _reshape_spec)
_register("to_layout", lambda x, layout, **_: x, lambda x, layout, **kwargs: _like(x, kwargs, layout=layout))
_register(
    "to_memory_config",
    lambda x, memory_config, **_: x,
    lambda x, memory_config, **kwargs: _like(x, {**kwargs, "memory_config": memory_config}),
)
_register("reallocate", lambda x, **_: x, _first_like)
_register("permute", lambda x, dims, **_: x.permute(tuple(dims)), _first_like)
_register("concat", lambda tensors, dim=0, **_: torch.cat(list(tensors), dim=dim), _first_like)


def _slice(x, starts, ends, steps=None, **_):
    steps = steps or [1] * len(starts)
    return x[tuple(slice(s, e, st) for s, e, st in zip(starts, ends, steps))]


_register("slice", _slice, _first_like)


def _fold(
    x, stride_h, stride_w, use_transpose_as_fold=False, output_shape=None, padding=(0, 0), input_is_nhwc=False, **_
):
    """[N, H, W, C] to [N, H / stride_h, W / stride_w, stride_h * stride_w * C]: each output pixel holds
    its window's pixels row by row, each with all its channels."""
    if any(padding) or use_transpose_as_fold:
        raise NotImplementedError("host fold has no padding and no transpose fold")
    batch, height, width, channels = x.shape
    if output_shape is not None and output_shape[-1] != stride_h * stride_w * channels:
        raise NotImplementedError(f"host fold keeps every channel, output_shape {output_shape} drops some")
    windows = x.reshape(batch, height // stride_h, stride_h, width // stride_w, stride_w, channels)
    folded = windows.permute(0, 1, 3, 2, 4, 5).reshape(
        batch, height // stride_h, width // stride_w, stride_h * stride_w * channels
    )
    return folded if output_shape is None else folded.reshape(tuple(output_shape))


def _fold_spec(x, *args, override_memory_config=None, input_is_nhwc=False, **_):
    if x.is_sharded() and not input_is_nhwc:
        # The device op then reads the input as NCHW, which _fold does not.
        raise NotImplementedError("host fold of a sharded input takes input_is_nhwc=True only")
    # The input's sharding does not fit the folded shape.
    return _like(x, {"memory_config": override_memory_config or ttnn.DRAM_MEMORY_CONFIG})


_register("fold", _fold, _fold_spec)

# Matmuls and attention.


def _linear(a, b, bias=None, transpose_a=False, transpose_b=False, activation=None, program_config=None, **_):
    a = a.float().transpose(-2, -1) if transpose_a else a.float()
    b = b.float().transpose(-2, -1) if transpose_b else b.float()
    result = a @ b
    if bias is not None:
        result = result + bias.float().reshape(-1)[: result.shape[-1]]
    if activation is None and program_config is not None:
        activation = getattr(program_config, "fused_activation", None)
    return _activation(result, activation)


def _matmul_spec(a, b, *args, memory_config=None, **kwargs):
    return _like(a, {**kwargs, "memory_config": memory_config or ttnn.DRAM_MEMORY_CONFIG}, layout=ttnn.TILE_LAYOUT)


_register("linear", _linear, _matmul_spec)
_register("matmul", lambda a, b, **kwargs: _linear(a, b, **kwargs), _matmul_spec)


def _split_qkv(x, kv_input_tensor=None, *, num_heads, num_kv_heads=None, transpose_key=True, **_):
    """The heads of a sharded input, which create_qkv_heads reads as one group per KV head: the
    group's query heads, then its key head, then its value head."""
    if kv_input_tensor is not None:
        raise NotImplementedError("host split_query_key_value_and_split_heads takes a fused qkv input only")
    batch, seq, width = x.shape
    groups = num_kv_heads or num_heads
    queries_per_group = num_heads // groups
    head_dim = width // (num_heads + 2 * groups)
    grouped = x.reshape(batch, seq, groups, queries_per_group + 2, head_dim)
    q = grouped[:, :, :, :queries_per_group].reshape(batch, seq, num_heads, head_dim).permute(0, 2, 1, 3)
    k, v = (grouped[:, :, :, i].permute(0, 2, 1, 3) for i in (queries_per_group, queries_per_group + 1))
    return q, (k.transpose(-2, -1) if transpose_key else k), v


def _split_qkv_spec(x, *args, **kwargs):
    if not x.is_sharded():
        # nlp_create_qkv_heads splits an interleaved input as [Q | K | V], which _split_qkv does not.
        raise NotImplementedError("host split_query_key_value_and_split_heads takes a sharded input only")
    return (_like(x, kwargs, layout=ttnn.TILE_LAYOUT),) * 3


_register("split_query_key_value_and_split_heads", _split_qkv, _split_qkv_spec)


def _concatenate_heads(x, **_):
    batch, heads, seq, head_dim = x.shape
    return x.permute(0, 2, 1, 3).reshape(batch, seq, heads * head_dim)


_register("concatenate_heads", _concatenate_heads, _first_like)
