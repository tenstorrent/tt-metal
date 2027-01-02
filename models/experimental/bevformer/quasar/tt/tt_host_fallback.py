# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device ops with a host fallback, so the model runs end to end on Quasar while some of its ops do not.

``qttnn.<op>`` calls the Quasar op where ``ttnn.experimental.quasar`` has one and the ttnn op otherwise.
It computes the op on the host instead, with the op's ttnn golden function (``_golden``) or, where ttnn
has none that takes the call, with the torch code below:

- when ``BEVFORMER_HOST_OPS`` names the op (``conv2d``) or one of its call sites
  (``to_layout@tt_fpn.py:101``), in a comma-separated list. A device op that hangs needs this, as
  nothing catches a hang.
- when the device op raises, as an op Quasar does not run yet does (a ttnn op whose kernels have no
  Quasar port raises as its program is built), and ``BEVFORMER_HOST_FALLBACK=1``. Unset or ``0``,
  the default, the error is raised.

Each host run is logged as it happens, and at exit the log lists every op that ran on the host, with
its call sites and why: the ops Quasar still lacks for this model.

The host result goes back to the device in the dtype and layout the device op produces, in the memory
config the call asks for, else the device op's default (the input's, or DRAM as for matmul), else interleaved DRAM when that L1 config has no room for it.

``BEVFORMER_RECORD_OPS=<dir>`` writes each distinct call to ``<dir>/index.json`` as Python source: the
op, its arguments, and for each input tensor its spec and the values it had before the op ran. From it
``tests/ops/generate_op_tests.py`` writes a test file per op.
"""

import atexit
import collections
import contextlib
import functools
import json
import math
import numbers
import os
import re
import sys

import torch
import torch.nn.functional as F
import torchvision.ops
from loguru import logger

import ttnn

# The model's name: <prefix>_HOST_OPS, <prefix>_HOST_FALLBACK and <prefix>_RECORD_OPS.
_ENV_PREFIX = "BEVFORMER"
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
    ttnn.mxfp8_e4m3: torch.float32,
    ttnn.mxfp4: torch.float32,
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
        # Before the device op: a tensor it frees no longer names its device.
        placed_as = None if self.spec is None or _freed_input(kwargs) is None else self.spec(*args, **kwargs)
        result, reason, saved = self._device_or_reason(*args, **kwargs)
        if result is not _HOST:
            return result
        self._record(reason)
        specs = placed_as if placed_as is not None or self.spec is None else self.spec(*args, **kwargs)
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


# A float32 input an op takes through SrcA or SrcB keeps 10 mantissa bits there: whole numbers are exact up to this.
_TF32_WHOLE = 2**11


def _large_whole(tensor):
    """Whether a float32 tensor holds whole numbers (row indexes, counts) past what TF32 holds exactly."""
    if tensor.dtype != ttnn.float32:
        return False
    values = _to_torch(tensor)
    values = values[torch.isfinite(values) & (values.abs() < 2**24)]
    return bool(values.numel() and values.abs().max() > _TF32_WHOLE and torch.equal(values, values.round()))


def _save_call(name, args, kwargs, failed=False):
    """Adds the call to RECORD_DIR/index.json unless a call with the same op and specs is in it, and
    returns its entry. index.json is rewritten before a new call runs, so a run that hangs or
    aborts in the call leaves it there with its site. ``failed``: the device op raised, so the call
    is recorded past _MAX_INT_VARIANTS too."""
    try:
        kwargs = _shared(args, kwargs)
        # Large whole numbers are a case of their own: a call with the same specs on 0s and 1s does not
        # show the lost bit that reads a neighbouring row.
        key = name + _source((args, kwargs), False) + str([_large_whole(t) for t in _tensors([args, kwargs])])
        site = _call_site()
        entry = _saved_calls.get(key)
        changed = entry is None or site not in entry["sites"]
        if entry is None:
            coarse = (name, site, _masked_source((args, kwargs)))
            if _int_variants[coarse] >= _MAX_INT_VARIANTS and not failed:
                _int_dropped[(name, site)] += 1
                return None
            _int_variants[coarse] += 1
            os.makedirs(RECORD_DIR, exist_ok=True)
            entry = {"op": name, "args": _source(args, True), "kwargs": _source(kwargs, True), "sites": {}}
            entry["device_error"] = None
            _saved_calls[key] = entry
        elif _ONE_VALUE.search(entry["args"] + entry["kwargs"]):
            values = _source(args, True), _source(kwargs, True)
            if len(_ONE_VALUE.findall("".join(values))) < len(_ONE_VALUE.findall(entry["args"] + entry["kwargs"])):
                entry["args"], entry["kwargs"] = values
                changed = True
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


def _add(a, b, *args, input_tensor_b_activations=None, **kwargs):
    # The golden knows no HARDTANH: a KeyError anywhere but on b alone, where a model has it.
    if [getattr(each, "op_type", each) for each in input_tensor_b_activations or ()] == [ttnn.UnaryOpType.HARDTANH]:
        b = b.float().clamp(*(getattr(input_tensor_b_activations[0], "params", None) or (-1.0, 1.0)))
        input_tensor_b_activations = None
    return _binary("add")(a, b, *args, input_tensor_b_activations=input_tensor_b_activations, **kwargs)


# Binary and ternary: the output takes the first tensor operand's dtype, as the device ops do.
_register("add", _binary_spec, _add)
_register("subtract", _binary_spec, _binary("subtract"), aliases=("sub",))
_register("multiply", _binary_spec, _binary("multiply"), aliases=("mul",))
for _name in (
    "divide",
    "maximum",
    "atan2",
    "gt",
    "ge",
    "lt",
    "le",
    "eq",
    "logical_and",
):
    _register(_name, _binary_spec, _binary(_name))
for _name in (
    "div",
    "remainder",
):
    _register(_name, _first_like, _binary(_name))


def _where_spec(condition, a, b, **kwargs):
    values = [x for x in (a, b) if isinstance(x, ttnn.Tensor)]
    if len(values) == 2 and kwargs.get("memory_config") is None and _on_device(condition):
        # With two tensor values the output goes where the condition is, with one where that value is.
        kwargs = {**kwargs, "memory_config": condition.memory_config()}
    return _like(values[0] if values else condition, kwargs)


_register("where", _where_spec)

# Unary, reductions and data movement whose output is like the input.
for _name in (
    "relu",
    "sigmoid",
    "exp",
    "abs",
    "clamp",
    "clone",
    "fill",
    "cumsum",
    "sum",
    "max",
    "softmax",
    "reshape",
    "reallocate",
    "transpose",
    "permute",
    "unsqueeze",
    "squeeze",
    "repeat",
    "slice",
    "upsample",
    "scatter",
    "scaled_dot_product_attention",
    "concatenate_heads",
):
    _register(_name, _first_like)


def _concat_spec(*args, **kwargs):
    """ttnn.concat writes to interleaved DRAM unless the call sets a memory config."""
    if kwargs.get("memory_config") is None:
        kwargs = {**kwargs, "memory_config": ttnn.DRAM_MEMORY_CONFIG}
    return _like(_first_tensor(args, kwargs), kwargs)


_register("concat", _concat_spec)

# The golden drops an eps given by position.
_register("logit", _first_like, lambda x, eps=None, **_: _golden("logit")(x, eps=eps))
_register("pad", _first_like)


def _fill_implicit_tile_padding(x, value, **_):
    # The host result goes back through from_torch, which pads tiles with zeros.
    if value != 0:
        raise NotImplementedError(f"host fill_implicit_tile_padding pads with 0, not {value}")
    return x


_register("fill_implicit_tile_padding", _first_like, _fill_implicit_tile_padding)


def _typecast_spec(x, dtype, **kwargs):
    return _like(x, kwargs, dtype=dtype)


_register("typecast", _typecast_spec)

# Copies its first argument into its second, which keeps its dtype and memory config.
_register("copy", _first_like, into=1)


def _zeros_spec(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, memory_config=None, **_):
    return Spec(dtype, layout, memory_config, device)


_register("zeros", _zeros_spec)
_register("zeros_like", lambda x, *args, layout=None, **kwargs: _like(x, kwargs, layout=layout))


def _topk_spec(x, k, dim=-1, **kwargs):
    # As the device op: uint16 indices unless the dim is too long for them or the values are fp32.
    index_dtype = ttnn.uint16 if x.shape[dim] <= 65536 and x.dtype != ttnn.float32 else ttnn.uint32
    return _like(x, kwargs), _like(x, kwargs, dtype=index_dtype)


_register("topk", _topk_spec)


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
_register(
    "sharded_to_interleaved",
    lambda x, memory_config=ttnn.DRAM_MEMORY_CONFIG, output_dtype=None, **kwargs: _like(
        x, {**kwargs, "memory_config": memory_config}, dtype=output_dtype
    ),
)
_register(
    "to_device",
    lambda x, device, memory_config=None, **_: Spec(
        x.dtype, x.layout, memory_config or ttnn.DRAM_MEMORY_CONFIG, device
    ),
)


class _Index:
    def __init__(self, tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        """``tensor[key]`` as ``ttnn.Tensor.__getitem__`` computes it (ttnn/operations/core.py), through
        ``qttnn.slice`` and ``qttnn.squeeze``."""
        shape = tuple(self.tensor.shape)
        key = key if isinstance(key, tuple) else (key,)
        if Ellipsis in key:
            at = key.index(Ellipsis)
            key = key[:at] + (slice(None),) * (len(shape) - len(key) + 1) + key[at + 1 :]
        key = key + (slice(None),) * (len(shape) - len(key))
        if len(key) > len(shape):
            raise IndexError(f"too many indices for a tensor of rank {len(shape)}")
        starts, ends, steps, squeezed = [], [], [], []
        for dim, (item, size) in enumerate(zip(key, shape)):
            if isinstance(item, int):
                at = item + size if item < 0 else item
                if not 0 <= at < size:
                    raise IndexError(f"index {item} is out of bounds for dim {dim} of size {size}")
                starts.append(at), ends.append(at + 1), steps.append(1), squeezed.append(dim)
                continue
            step = 1 if item.step is None else item.step
            if step <= 0:
                raise ValueError("slice step must be positive")
            start = 0 if item.start is None else item.start
            stop = size if item.stop is None else item.stop
            start = max(0, min(start + size if start < 0 else start, size))
            stop = max(0, min(stop + size if stop < 0 else stop, size))
            starts.append(start), ends.append(max(stop, start)), steps.append(step)
        output = qttnn.slice(self.tensor, starts, ends, steps)
        for removed, dim in enumerate(squeezed):
            output = qttnn.squeeze(output, dim - removed)
        return output


def index(tensor):
    """``index(t)[key]`` for ``t[key]``: tensor indexing calls the mainline slice, bypassing qttnn."""
    return _Index(tensor)


def _embedding(indices, weight, **_):
    """(batch, sentence, hidden), batch the indices' first dim and sentence their last, as ttnn.embedding
    reshapes its output; (sentence, hidden) for 1D indices. The golden takes a 2D weight only."""
    picked = _golden("embedding")(indices, weight.reshape(-1, weight.shape[-1]))
    return picked if indices.dim() == 1 else picked.reshape(indices.shape[0], indices.shape[-1], -1)


def _embedding_spec(indices, weight, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=None, **kwargs):
    # The output goes where the indices are, not the weight.
    if kwargs.get("memory_config") is None and _on_device(indices):
        kwargs = {**kwargs, "memory_config": indices.memory_config()}
    return _like(weight, kwargs, dtype=dtype, layout=layout)


_register("embedding", _embedding_spec, _embedding)


class _SliceWrite(_Op):
    """``slice_write``, which writes ``x`` into a slice of the device tensor ``output``."""

    def __call__(self, x, output, begins, ends, steps, **kwargs):
        result, reason, _ = self._device_or_reason(x, output, begins, ends, steps, **kwargs)
        if result is not _HOST:
            return result
        self._record(reason)
        whole = ttnn.to_torch(output)
        whole[tuple(slice(b, e, s) for b, e, s in zip(begins, ends, steps))] = ttnn.to_torch(x).to(whole.dtype)
        return _write_into(output, whole)


qttnn.slice_write = _SliceWrite("slice_write", _device_op("slice_write"))


def _aligned_channels(channels, dtype):
    """``channels`` rounded up to whole L1 alignment units, as convert_to_hwc pads its output rows."""
    elements = ttnn.get_l1_alignment() // (4 if dtype == ttnn.float32 else 2)
    return math.ceil(channels / elements) * elements


def _convert_to_hwc(x, dtype=None, **_):
    # [1, B, C, HW] to [1, 1, B * HW, C], C padded with zeros to the L1 alignment.
    _, batch, channels, pixels = x.shape
    rows = x.permute(0, 1, 3, 2).reshape(1, 1, batch * pixels, channels)
    dtype = dtype or (ttnn.float32 if x.dtype == torch.float32 else ttnn.bfloat16)
    return F.pad(rows, (0, _aligned_channels(channels, dtype) - channels))


def _convert_to_hwc_spec(x, dtype=None, memory_config=None, **_):
    """Height-sharded over the width-sharded input's cores, B times a core's HW columns per core, unless
    the call names a memory config."""
    dtype = dtype or x.dtype
    if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        raise NotImplementedError("host convert_to_hwc takes a width-sharded input, as the device op does")
    if memory_config is not None:
        return Spec(dtype, ttnn.ROW_MAJOR_LAYOUT, memory_config, x.device())
    shard = x.memory_config().shard_spec
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        x.memory_config().buffer_type,
        ttnn.ShardSpec(
            shard.grid, [x.shape[1] * shard.shape[1], _aligned_channels(x.shape[2], dtype)], shard.orientation
        ),
    )
    return Spec(dtype, ttnn.ROW_MAJOR_LAYOUT, memory_config, x.device())


_register("convert_to_hwc", _convert_to_hwc_spec, _convert_to_hwc)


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


def _untilize_and_split_heads(x, num_heads, **_):
    # (B, S, H*D) to head-major (B, H, ceil(S/32), 32*D): one tile row of a head per page.
    batch, seq, width = x.shape
    head_dim = width // num_heads
    padded = math.ceil(seq / 32) * 32
    heads = F.pad(x, (0, 0, 0, padded - seq)).reshape(batch, padded, num_heads, head_dim).permute(0, 2, 1, 3)
    return heads.reshape(batch, num_heads, padded // 32, 32 * head_dim)


_register(
    "untilize_and_split_heads",
    lambda x, num_heads, **kwargs: _like(x, kwargs, layout=ttnn.ROW_MAJOR_LAYOUT),
    _untilize_and_split_heads,
)


def _fused_msda_from_offsets(
    value,
    reference_points,
    sampling_offsets,
    attention_weights,
    spatial_shapes,
    reference_mode="level",
    align_corners=False,
    value_layout="auto",
    **_,
):
    """ttnn.experimental.fused_msda_from_offsets on the host: each level sampled bilinearly with
    torch's grid_sample, zero outside the map, then weighted and summed over levels and points."""
    batch, queries = attention_weights.shape[:2]
    heads = attention_weights.shape[2]
    levels = len(spatial_shapes)
    points = attention_weights[0, 0, 0].numel() // levels
    tokens = sum(h * w for h, w in spatial_shapes)
    if value_layout == "head_major":
        head_dim = value.shape[-1] // 32
        value = value.reshape(batch, heads, -1, head_dim)[:, :, :tokens]
    elif value.dim() == 3:
        value = value.reshape(batch, tokens, heads, -1).permute(0, 2, 1, 3)
    else:
        value = value.permute(0, 2, 1, 3)
    head_dim = value.shape[-1]
    offsets = sampling_offsets.float().reshape(batch, queries, heads, levels, points, 2)
    weights = attention_weights.float().reshape(batch, queries, heads, levels, points)
    # The reference point of each (level, point), broadcast to (B, Q, H, L, P, 2).
    if reference_mode == "level":
        reference = reference_points.float()[:, :, None, :, None, :]
    else:
        reference = reference_points.float()[:, :, torch.arange(points) % reference_points.shape[2]]
        reference = reference[:, :, None, None]
    # One offset unit is one pixel of its level.
    if align_corners:
        scale = torch.tensor([[1 / max(w - 1, 1), 1 / max(h - 1, 1)] for h, w in spatial_shapes])
    else:
        scale = torch.tensor([[1 / w, 1 / h] for h, w in spatial_shapes])
    locations = reference + offsets * scale[:, None, :]
    output = torch.zeros(batch, heads, head_dim, queries)
    start = 0
    for level, (height, width) in enumerate(spatial_shapes):
        level_value = value[:, :, start : start + height * width].float().permute(0, 1, 3, 2)
        # grid_sample's [-1, 1] grid maps a [0, 1] location to the same pixel under either mapping.
        grid = 2 * locations[:, :, :, level] - 1
        sampled = F.grid_sample(
            level_value.reshape(batch * heads, head_dim, height, width),
            grid.permute(0, 2, 1, 3, 4).reshape(batch * heads, queries, points, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=align_corners,
        ).reshape(batch, heads, head_dim, queries, points)
        output += (sampled * weights[:, :, :, level].permute(0, 2, 1, 3)[:, :, None]).sum(-1)
        start += height * width
    return output.permute(0, 3, 1, 2).reshape(batch, queries, heads * head_dim)


_register(
    "fused_msda_from_offsets",
    lambda value, *args, **kwargs: _like(value, kwargs, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
    _fused_msda_from_offsets,
)


def _modulated_deform_conv2d(
    x,
    offset_mask,
    weight,
    bias=None,
    kernel_size=(3, 3),
    stride=(1, 1),
    padding=(0, 0),
    dilation=(1, 1),
    relu=False,
    **_,
):
    """ttnn.experimental.modulated_deform_conv2d on the host, through torchvision's deform_conv2d."""
    batch, _, _, in_channels = x.shape
    kh, kw = kernel_size
    taps = kh * kw
    offset_mask = offset_mask.float().permute(0, 3, 1, 2)
    out_channels = weight.shape[-1]
    torch_weight = weight.float().reshape(kh, kw, in_channels, out_channels).permute(3, 2, 0, 1)
    result = torchvision.ops.deform_conv2d(
        x.float().permute(0, 3, 1, 2),
        offset_mask[:, : 2 * taps],
        torch_weight,
        bias=None if bias is None else bias.float().reshape(-1)[:out_channels],
        stride=tuple(stride),
        padding=tuple(padding),
        dilation=tuple(dilation),
        mask=torch.sigmoid(offset_mask[:, 2 * taps :]),
    )
    if relu:
        result = torch.relu(result)
    _, _, out_h, out_w = result.shape
    return result.permute(0, 2, 3, 1).reshape(1, 1, batch * out_h * out_w, out_channels)


_register(
    "modulated_deform_conv2d",
    lambda x, *args, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs: _like(
        x, {"memory_config": memory_config}, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    ),
    _modulated_deform_conv2d,
)

# Convolution and pooling, on (1, 1, N*H*W, C) rows.


def _image_rows(x, batch, height, width):
    """The rows of (N, H, W, C) images as (1, 1, N*H*W, C); rows past them pad an op's output to whole tiles."""
    return x.reshape(1, 1, -1, x.shape[-1])[:, :, : batch * height * width]


def _windows(size, kernel, stride, before, after, dilation=1, ceil_mode=False):
    """The positions a kernel takes along a dim of ``size``."""
    span = size + before + after - dilation * (kernel - 1) - 1
    count = (math.ceil(span / stride) if ceil_mode else span // stride) + 1
    # A ceil-mode window that would start in the padding after the input is dropped.
    return count - 1 if ceil_mode and (count - 1) * stride >= size + before else count


def _output_size(rows, batch, width, kwargs):
    """(height, width) of a conv's or pool's output images, from their row count and the call's arguments;
    goldens return the rows only."""
    pair = lambda value: (value, value) if isinstance(value, int) else tuple(value)
    padding = pair(kwargs.get("padding", 0))
    left, right = padding[2:] if len(padding) == 4 else (padding[1], padding[1])
    dilation = pair(kwargs.get("dilation") or 1)[1]
    kernel, stride = pair(kwargs["kernel_size"])[1], pair(kwargs.get("stride", 1))[1]
    out_width = _windows(width, kernel, stride, left, right, dilation, kwargs.get("ceil_mode", False))
    return rows // (batch * out_width), out_width


def _max_pool2d_spec(input_tensor, *args, output_layout=None, memory_config=None, dtype=None, **kwargs):
    """A pool the call gives no memory config shards its output in L1: like a sharded input, over its
    cores, else height-sharded over the grid; the next op's placement counts on it. Row-major bfloat16
    unless the call says otherwise."""
    if memory_config is None:
        sharded = _on_device(input_tensor) and input_tensor.is_sharded()
        layout = input_tensor.memory_config().memory_layout if sharded else ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        memory_config = ttnn.MemoryConfig(layout, ttnn.BufferType.L1)
    return _like(
        input_tensor,
        {"memory_config": memory_config},
        dtype=dtype or ttnn.bfloat16,
        layout=output_layout or ttnn.ROW_MAJOR_LAYOUT,
    )


class _Pool2d(_Op):
    """A pool whose host op learns which device path it mirrors. A DRAM input runs the sliced path when it
    does not fit in one L1 slice, and that path keeps the (N, H, W, C) shape; the host cannot size the
    slices, so it takes a DRAM input with a DRAM output asked for as sliced, as the model asks exactly then."""

    def __init__(self, name):
        super().__init__(name, _device_op(name), functools.partial(self._pool, name), _max_pool2d_spec)

    @staticmethod
    def _pool(name, input_tensor, *, batch_size, input_h, input_w, channels, sliced=False, **kwargs):
        rows = _image_rows(input_tensor, batch_size, input_h, input_w)[..., :channels]
        padding = tuple(kwargs["padding"])
        if len(padding) == 4:
            # The golden pads the image itself then, so torch counts the pads as input.
            top, bottom, left, right = padding
            if (top, left) == (bottom, right):
                kwargs["padding"] = (top, left)
            elif kwargs.get("ceil_mode") or not kwargs.get("count_include_pad", True):
                raise NotImplementedError(
                    f"host {name} with padding {padding} and ceil_mode or count_include_pad=False"
                )
        image = {"batch_size": batch_size, "input_h": input_h, "input_w": input_w, "channels": channels}
        pooled = _golden(name)(rows, **image, **kwargs)
        if not sliced:
            return pooled
        return pooled.reshape(batch_size, *_output_size(pooled.shape[2], batch_size, input_w, kwargs), channels)

    def __call__(self, *args, **kwargs):
        x = kwargs["input_tensor"] if "input_tensor" in kwargs else args[0]
        output = kwargs.get("memory_config")
        dram = ttnn.BufferType.DRAM
        sliced = (
            _on_device(x)
            and x.memory_config().buffer_type == dram
            and output is not None
            and output.buffer_type == dram
        )
        host = self.host
        self.host = functools.partial(host, sliced=sliced)
        try:
            return super().__call__(*args, **kwargs)
        finally:
            self.host = host


qttnn.max_pool2d = _Pool2d("max_pool2d")


def _block_cores(tiles, cores):
    """The cores a block-sharded conv spreads ``tiles`` channel tiles over: the most, up to ``cores``,
    that pad the tiles by less than one core's share (conv2d_utils.cpp
    find_closest_largest_divisor_with_num_padding)."""
    padded = math.ceil(tiles / cores) * cores
    while padded - tiles >= padded // cores:
        cores -= 1
        padded = math.ceil(tiles / cores) * cores
    return cores


def _conv_output_memory_config(shape, config, device, input_memory_config, is_mm_conv, slice_config=None):
    """Where a device conv puts its output when the call names no memory config. A DRAM input takes the
    sliced path, which writes DRAM interleaved, unless ``slice_config`` asks for one L1 slice; a 1x1
    matmul conv that picks its own sharding of an interleaved input runs the matmul from it and writes DRAM interleaved too. Otherwise the output is
    sharded in L1 by the config's shard layout. Ops after it, max_pool2d among them, take another path
    for an interleaved input."""
    shard_layout = getattr(config, "shard_layout", None)
    l1_full = slice_config is not None and slice_config.slice_type == ttnn.Conv2dL1FullSliceConfig.slice_type
    if input_memory_config.buffer_type == ttnn.BufferType.DRAM and not is_mm_conv and not l1_full:
        return ttnn.DRAM_MEMORY_CONFIG
    if is_mm_conv and shard_layout is None and not input_memory_config.is_sharded():
        return ttnn.DRAM_MEMORY_CONFIG
    rows, channels = shape[-2], shape[-1]
    if shard_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        grid = device.compute_with_storage_grid_size()
        channel_tiles = math.ceil(channels / ttnn.TILE_SIZE)
        cores_x = _block_cores(channel_tiles, grid.x)
        shard_height = math.ceil(math.ceil(rows / grid.y) / ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        cores_y = math.ceil(rows / shard_height)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores_x - 1, cores_y - 1))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                cores,
                [shard_height, math.ceil(channel_tiles / cores_x) * ttnn.TILE_SIZE],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
    if shard_layout not in (None, ttnn.TensorMemoryLayout.HEIGHT_SHARDED):
        raise NotImplementedError(f"host conv2d does not place a {shard_layout} output")
    return _height_shards(rows, channels, device, ttnn.TILE_SIZE)


class _Conv2d(_Op):
    """``conv2d`` on the host from the conv's torch-layout weights, which it hands back unprepared so
    the next call gets them again. A conv that ran on the device once holds prepared weights, which
    the host cannot read: such a conv runs on the host from its first call or not at all."""

    # The weight dims other than the input channels': (out, in, kh, kw).
    other_weight_dims = (0, 2, 3)

    def _compute(self, x, weight, bias, kwargs):
        """The output rows and (height, width) from the input rows and torch-layout weights."""
        taken = ("input_tensor", "weight_tensor", "bias_tensor", "return_output_dim", "return_weights_and_bias")
        rest = {key: value for key, value in kwargs.items() if key not in taken}
        rows = _golden(self.name)(input_tensor=x, weight_tensor=weight, bias_tensor=bias, **rest)
        return rows, _output_size(rows.shape[2], kwargs["batch_size"], kwargs["input_width"], kwargs)

    def __call__(self, **kwargs):
        result, reason, saved = self._device_or_reason(**kwargs)
        if result is not _HOST:
            return result
        weight, bias = kwargs["weight_tensor"], kwargs.get("bias_tensor")
        assert not _on_device(weight), (
            f"{self.name} at {_call_site()} holds weights the device prepared, which the host cannot read; put it in "
            f"{HOST_OPS_ENV} to run it on the host from its first call. The device op raised: {reason}"
        )
        self._record(reason)
        batch, height, width = kwargs["batch_size"], kwargs["input_height"], kwargs["input_width"]
        in_channels = kwargs["in_channels"]
        x = kwargs["input_tensor"]
        input_memory_config, input_dtype = x.memory_config(), x.dtype
        x = _image_rows(ttnn.to_torch(x) if saved is None else saved, batch, height, width)[..., :in_channels]
        _release_input(kwargs)
        # A host-made input lacks the channel padding a device op adds and the conv counts in in_channels.
        x = F.pad(x.float(), (0, in_channels - x.shape[-1]))
        torch_weight = ttnn.to_torch(weight).float()
        if (kwargs.get("groups") or 1) == 1:
            # Channel padding holds whatever the device left there, inf included, and has zero weights;
            # 0 * inf is nan on the host, so those channels are zeroed.
            x = x.masked_fill(torch_weight.abs().sum(self.other_weight_dims) == 0, 0)
        if bias is not None:
            torch_bias = ttnn.to_torch(bias).float().reshape(-1)[: kwargs["out_channels"]]
        rows, out_size = self._compute(x, torch_weight, None if bias is None else torch_bias, kwargs)
        config = kwargs.get("conv_config")
        kernel = tuple(kwargs["kernel_size"])
        is_mm_conv = (
            kernel == (1, 1)
            and tuple(kwargs.get("stride", (1, 1))) == (1, 1)
            and tuple(kwargs.get("padding", (0, 0))) in ((0, 0), (0, 0, 0, 0))
            and tuple(kwargs.get("dilation") or (1, 1)) == (1, 1)
            and (kwargs.get("groups") or 1) == 1
            and getattr(config, "shard_layout", None) != ttnn.TensorMemoryLayout.WIDTH_SHARDED
        )
        memory_config = kwargs.get("memory_config") or _conv_output_memory_config(
            rows.shape, config, kwargs["device"], input_memory_config, is_mm_conv, kwargs.get("slice_config")
        )
        # A 1x1 conv runs as a matmul, whose output is tiled whatever the config asks.
        layout = ttnn.TILE_LAYOUT if is_mm_conv else getattr(config, "output_layout", None) or ttnn.TILE_LAYOUT
        output = _from_torch(
            rows,
            Spec(
                kwargs.get("dtype") or input_dtype,
                layout,
                memory_config,
                kwargs["device"],
            ),
        )
        returned = [output]
        if kwargs.get("return_output_dim"):
            returned.append(list(out_size))
        if kwargs.get("return_weights_and_bias"):
            returned.append([weight, bias])
        return output if len(returned) == 1 else tuple(returned)


qttnn.conv2d = _Conv2d("conv2d", _device_op("conv2d"))
