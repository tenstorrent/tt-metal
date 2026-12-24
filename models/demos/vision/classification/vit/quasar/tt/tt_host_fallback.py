# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device ops with a host fallback, so the model runs end to end on Quasar while some of its ops do not.

``qttnn.<op>`` calls the Quasar op where ``ttnn.experimental.quasar`` has one and the ttnn op otherwise.
It computes the op on the host instead, with the op's ttnn golden function (``_golden``) or, where ttnn
has none that takes the call, with the torch code below:

- when ``VIT_HOST_OPS`` names the op (``softmax``) or one of its call sites
  (``to_layout@ttnn_optimized_sharded_vit_quasar.py:272``), in a comma-separated list. A device op that hangs needs this, as
  nothing catches a hang.
- when the device op raises, as an op Quasar does not run yet does (a ttnn op whose kernels have no
  Quasar port raises as its program is built), and ``VIT_HOST_FALLBACK=1``. Unset or ``0``,
  the default, the error is raised.

Each host run is logged as it happens, and at exit the log lists every op that ran on the host, with
its call sites and why: the ops Quasar still lacks for this model.

The host result goes back to the device in the dtype and layout the device op produces, in the memory
config the call asks for, else the device op's default (the input's, or DRAM as for matmul), else interleaved DRAM when that L1 config has no room for it.

``VIT_RECORD_OPS=<dir>`` writes each distinct call to ``<dir>/index.json`` as Python source: the
op, its arguments, and for each input tensor its spec and the values it had before the op ran. From it
``tests/ops/generate_op_tests.py`` writes a test file per op.
"""

import atexit
import collections
import contextlib
import json
import math
import numbers
import os
import re
import sys

import torch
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
    ttnn.mxint8: torch.float32,
    ttnn.bfloat8_b: torch.float32,
    ttnn.bfloat4_b: torch.float32,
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


def _height_shards(rows, cols, device, align):
    """L1 height sharding of a (rows, cols) output over the device's grid, shards a multiple of ``align``
    rows, and of whole tiles wide when ``align`` is a tile's (a 1-channel conv output is 32 wide)."""
    grid = device.compute_with_storage_grid_size()
    shard_height = math.ceil(math.ceil(rows / (grid.x * grid.y)) / align) * align
    cols = math.ceil(cols / align) * align
    cores = ttnn.num_cores_to_corerangeset(math.ceil(rows / shard_height), grid, True)
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [shard_height, cols], ttnn.ShardOrientation.ROW_MAJOR),
    )


def _with_shard_spec(memory_config, shape, layout, shard_like, device=None):
    """``memory_config`` with a shard spec for ``shape`` when it has none: a device op derives the shards
    from its program config or its input, the host spreads the output evenly over the input's cores, or
    height-shards it over the device's grid when the input is not sharded."""
    if not memory_config.is_sharded() or memory_config.shard_spec is not None:
        return memory_config
    align = ttnn.TILE_SIZE if layout == ttnn.TILE_LAYOUT else 1
    rows = math.prod(shape[:-2]) * math.ceil(shape[-2] / align) * align if len(shape) > 1 else 1
    cols = shape[-1]
    if shard_like is None:
        if device is None or memory_config.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            return memory_config
        return _height_shards(rows, cols, device, align)
    grid = shard_like.memory_config().shard_spec.grid
    orientation = shard_like.memory_config().shard_spec.orientation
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
        memory_config = _with_shard_spec(memory_config, tuple(result.shape), spec.layout, spec.shard_like, spec.device)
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
    # A program id differs per call: without it, one cause makes one line of the exit report.
    return re.sub(r"\bprogram \d+", "program <id>", message.split(". ")[0])


_HOST = object()


def _freed_input(kwargs):
    """The input a device op frees as it runs: max_pool2d's with deallocate_input, a conv's with
    deallocate_activation unless it is in DRAM, which the conv keeps."""
    config = kwargs.get("conv_config")
    if kwargs.get("deallocate_input"):
        return kwargs.get("input_tensor")
    x = kwargs.get("input_tensor")
    if getattr(config, "deallocate_activation", False) and not (
        _on_device(x) and x.memory_config().buffer_type == ttnn.BufferType.DRAM
    ):
        return x
    return None


def _release_input(kwargs):
    """Frees the input the device op would have freed, which the model's L1 plan counts on."""
    freed = _freed_input(kwargs)
    if freed is not None and _on_device(freed) and freed.is_allocated():
        ttnn.deallocate(freed)


class _Op:
    """``device`` on the device, else ``host`` on the inputs in torch, whose results ``spec`` places.
    An op with ``into`` writes its result into that positional argument."""

    def __init__(self, name, device, host=None, spec=None, into=None):
        self.name, self.device, self.host, self.spec, self.into = name, device, host, spec, into
        self.names = (name,)
        self.__name__ = name

    def _device_or_reason(self, *args, **kwargs):
        """The device op's result, or _HOST and why the op runs on the host; and the op's input in
        torch when the device op frees it (_freed_input), else None."""
        if _forced == "host":
            return _HOST, "forced", None
        entry = _save_call(self.name, args, kwargs) if _forced is None and RECORD_DIR else None
        if _forced == "device":
            return self.device(*args, **kwargs), None, None
        # An alias (mul, sub) names the op as well as its name does.
        for name in self.names:
            if name in HOST_OPS:
                _matched.add(name)
                return _HOST, HOST_OPS_ENV, None
            if any("@" in host_op for host_op in HOST_OPS) and f"{name}@{_call_site()}" in HOST_OPS:
                _matched.add(f"{name}@{_call_site()}")
                return _HOST, HOST_OPS_ENV, None
        freed = _freed_input(kwargs)
        # The device op frees its input after the halo, before the compute step that can raise.
        saved = None if freed is None or not FALLBACK else _to_torch(freed)
        try:
            return self.device(*args, **kwargs), None, saved
        except RuntimeError as error:
            if entry is None and _forced is None and RECORD_DIR:
                entry = _save_call(self.name, args, kwargs, failed=True)
            if entry is not None:
                entry["device_error"] = _reason(error)
                _write_index()
            if not FALLBACK:
                raise
            return _HOST, _reason(error), saved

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
        result, reason, saved = self._device_or_reason(*args, **kwargs)
        if result is not _HOST:
            return result
        self._record(reason)
        torch_kwargs = _to_torch({key: value for key, value in kwargs.items() if key != "input_tensor"})
        if "input_tensor" in kwargs:
            torch_kwargs["input_tensor"] = _to_torch(kwargs["input_tensor"]) if saved is None else saved
        result = self.host(*_to_torch(args), **torch_kwargs)
        _release_input(kwargs)
        if self.spec is None:
            return result
        output_tensor = args[self.into] if self.into is not None else kwargs.get("output_tensor")
        if isinstance(output_tensor, ttnn.Tensor):
            return _write_into(output_tensor, result)
        specs = self.spec(*args, **kwargs)
        if isinstance(result, (list, tuple)):
            placed = [_from_torch(r, s) for r, s in zip(result, specs)]
            return placed if isinstance(result, list) else tuple(placed)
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


# Dedup key of a saved call -> its entry in RECORD_DIR/index.json.
_saved_calls = {}
# Calls one call site makes on tensors of the same specs that differ only in integer arguments (a band
# loop's slice offsets) -> how many of them are recorded; past _MAX_INT_VARIANTS the rest add nothing
# a test would catch and only slow the recording and the per-op runs.
_int_variants = collections.Counter()
_MAX_INT_VARIANTS = 4
# Calls past _MAX_INT_VARIANTS per call site, reported at exit: the recording leaves them out.
_int_dropped = collections.Counter()
# An input drawn from one value (``choices=[v]``): a warm-up on zeros records it so, and a later call
# with the same specs and real values replaces those stats.
_ONE_VALUE = re.compile(r"choices=\[[^\],]+\]")
_save_failed = set()


def _source_float(value):
    return repr(value) if math.isfinite(value) else f"float({str(value)!r})"


# Values this large are fills, not data: finfo.max marking invalid anchors, say.
_FILL_MAGNITUDE = 1e30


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
    # A fill such as finfo.max marking invalid entries is a special value, not part of the spread.
    regular = (torch.isfinite(values) & (values.abs() < _FILL_MAGNITUDE)) if floating else None
    finite = values[regular] if floating else values
    special = values[~regular] if floating else values[:0]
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
        # Non-finite values and fills (a -inf mask among many finite values) at the share the model had.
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
    # A Conv2dConfig gives its activation back as a FloatUnaryWithParam, which ttnn does not export and whose
    # constructor takes no keyword arguments; it is written as the ttnn.UnaryWithParam the config accepts.
    if type(value).__name__ in ("UnaryWithParam", "FloatUnaryWithParam"):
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


def _masked_source(value):
    """``_source(value, False)`` with the integers outside tensor specs masked."""
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(_masked_source(item) for item in value) + ")"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key!r}: {_masked_source(item)}" for key, item in value.items()) + "}"
    if isinstance(value, int) and not isinstance(value, bool):
        return "#"
    return _source(value, False)


def _save_call(name, args, kwargs, failed=False):
    """Adds the call to RECORD_DIR/index.json unless a call with the same op and specs is in it, and
    returns its entry. index.json is rewritten with each new call, so a run that hangs leaves the
    calls before the hang. ``failed``: the device op raised, so the call is recorded past
    _MAX_INT_VARIANTS too."""
    try:
        key = name + _source((args, kwargs), False)
        entry = _saved_calls.get(key)
        if entry is None:
            coarse = (name, _call_site(), _masked_source((args, kwargs)))
            if _int_variants[coarse] >= _MAX_INT_VARIANTS and not failed:
                _int_dropped[(name, _call_site())] += 1
                return None
            _int_variants[coarse] += 1
            os.makedirs(RECORD_DIR, exist_ok=True)
            entry = {"op": name, "args": _source(args, True), "kwargs": _source(kwargs, True), "sites": {}}
            entry["device_error"] = None
            _saved_calls[key] = entry
            _write_index()
        elif _ONE_VALUE.search(entry["args"] + entry["kwargs"]):
            values = _source(args, True), _source(kwargs, True)
            if len(_ONE_VALUE.findall("".join(values))) < len(_ONE_VALUE.findall(entry["args"] + entry["kwargs"])):
                entry["args"], entry["kwargs"] = values
                _write_index()
        site = _call_site()
        entry["sites"][site] = entry["sites"].get(site, 0) + 1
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
    if _int_dropped:
        dropped = ", ".join(f"{name}@{site} x{count}" for (name, site), count in sorted(_int_dropped.items()))
        logger.info(f"[QSR] not recorded, past {_MAX_INT_VARIANTS} calls differing only in integers: {dropped}")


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


def _widened(value):
    if torch.is_tensor(value):
        return value.float() if value.dtype == torch.bfloat16 else value
    if isinstance(value, (list, tuple)):
        return type(value)(_widened(item) for item in value)
    return value


def _golden(name):
    """The torch reference ttnn ships with the op ``name``. It gets bfloat16 inputs as fp32: the device
    accumulates in fp32 and rounds the result once, where torch would round after every step."""

    def host(*args, **kwargs):
        op = next((getattr(m, name) for m in (ttnn, ttnn.transformer, ttnn.experimental) if hasattr(m, name)), None)
        if getattr(op, "golden_function", None) is None:
            raise NotImplementedError(f"ttnn has no golden function for {name}: register it with a host function")
        # Placement is _from_torch's; some goldens (reshape) refuse the argument.
        kwargs.pop("memory_config", None)
        result = op.golden_function(*_widened(args), **{key: _widened(item) for key, item in kwargs.items()})
        if result is None:
            raise NotImplementedError(f"the golden function of {name} skips this variant")
        return result

    host.golden = name
    return host


def _register(name, spec, host=None, aliases=(), into=None):
    """``qttnn.<name>``; without a ``host`` function its host version is the op's golden."""
    op = _Op(name, _device_op(name), host or _golden(name), spec, into)
    op.names = (name, *aliases)
    for attribute in op.names:
        setattr(qttnn, attribute, op)


def _first_tensor(args, kwargs):
    """The op's first tensor argument, given by position or as ``input_tensor=``."""
    return next(_tensors((args, kwargs.get("input_tensor"), kwargs.get("input_tensor_a"))))


def _first_like(*args, **kwargs):
    return _like(_first_tensor(args, kwargs), kwargs)


def _binary_spec(*args, **kwargs):
    """A binary op computes in tiles: its output is tiled unless every tensor operand is row-major
    (a scalar counts as one), which the op converts back to."""
    operands = [*_tensors(args[:2]), *_tensors((kwargs.get("input_tensor_a"), kwargs.get("input_tensor_b")))]
    row_major = all(t.layout == ttnn.ROW_MAJOR_LAYOUT for t in operands)
    return _like(_first_tensor(args, kwargs), kwargs, layout=ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT)


def _binary(name):
    """The golden of a binary op, with a scalar as the device op packs it beside a bfloat16 tensor: in
    bfloat16, so 0.2 compares as 0.2002."""
    golden = _golden(name)

    def host(a, b, *args, **kwargs):
        if torch.is_tensor(a) and a.dtype == torch.bfloat16:
            if isinstance(b, numbers.Real) and not isinstance(b, bool):
                b = torch.tensor(float(b), dtype=torch.bfloat16).item()
        return golden(a, b, *args, **kwargs)

    host.golden = name
    return host


# Binary and ternary: the output takes the first tensor operand's dtype, as the device ops do.
_register("add", _binary_spec, _binary("add"))
_register("multiply_", _binary_spec, _binary("multiply"), aliases=("mul_",), into=0)


# Unary, reductions and data movement whose output is like the input.
for _name in (
    "softmax",
    "reshape",
    "reallocate",
    "permute",
    "concat",
    "slice",
    "concatenate_heads",
):
    _register(_name, _first_like)


def _layer_norm(input_tensor, weight=None, bias=None, **kwargs):
    # The golden takes 1D weights; a row-major tile layout, (32, W / 32), holds them too.
    weight, bias = (None if t is None else t.reshape(-1)[: input_tensor.shape[-1]] for t in (weight, bias))
    return _golden("layer_norm")(input_tensor, weight=weight, bias=bias, **kwargs)


_register("layer_norm", _first_like, _layer_norm)


_register("to_layout", lambda x, layout, **kwargs: _like(x, kwargs, layout=layout))
_register(
    "to_memory_config",
    lambda x, memory_config, **kwargs: _like(x, {**kwargs, "memory_config": memory_config}),
)


def _fold(x, stride_h, stride_w, *args, output_shape=None, **kwargs):
    result = _golden("fold")(x, stride_h, stride_w, *args, **kwargs)
    # The golden knows no output_shape, with which the device op drops padding channels.
    if output_shape is not None and tuple(output_shape) != tuple(result.shape):
        raise NotImplementedError(f"host fold gives {tuple(result.shape)}, not output_shape {tuple(output_shape)}")
    return result


def _fold_spec(x, *args, override_memory_config=None, input_is_nhwc=False, **_):
    if x.is_sharded() and not input_is_nhwc:
        raise NotImplementedError("the device fold reads a sharded input as NCHW without input_is_nhwc=True")
    # The input's shards do not fit the folded shape.
    return _like(x, {"memory_config": override_memory_config or ttnn.DRAM_MEMORY_CONFIG})


_register("fold", _fold_spec, _fold)


# Matmuls and attention.


def _matmul_spec(a, b, *args, memory_config=None, **kwargs):
    return _like(a, {**kwargs, "memory_config": memory_config or ttnn.DRAM_MEMORY_CONFIG}, layout=ttnn.TILE_LAYOUT)


def _linear(a, b, *args, bias=None, **kwargs):
    # The golden takes a (1, N) bias: it adds one of more dims than ``a`` in place, and reads two values in 1D as rows.
    if bias is not None:
        bias = bias.reshape(1, -1)[:, : b.shape[-2] if kwargs.get("transpose_b") else b.shape[-1]]
    return _golden("linear")(a, b, *args, bias=bias, **kwargs)


_register("linear", _matmul_spec, _linear)
_register("matmul", _matmul_spec)


def _split_qkv_spec(x, *args, **kwargs):
    if x.is_sharded():
        # create_qkv_heads splits a sharded input head by head, [q k v] per KV head, which the golden
        # does not.
        raise NotImplementedError("host split_query_key_value_and_split_heads takes an interleaved input only")
    return (_like(x, kwargs, layout=ttnn.TILE_LAYOUT),) * 3


_register("split_query_key_value_and_split_heads", _split_qkv_spec)
