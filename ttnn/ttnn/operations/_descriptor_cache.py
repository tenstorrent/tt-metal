# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A ProgramDescriptor cache for the tt-ops-gen aten_* operators (the torch-tt-on-ttnn PoC's refined operators).

Each aten_* operator builds its ProgramDescriptor in Python on every call (per-core runtime args, CBs, kernels) and
generic_op then looks the program up by the descriptor's structural hash. The build is most of an eager call's host
time (aten_binary: 561 of 710 µs). A repeated call with the same signature builds the same descriptor except for the
runtime-arg values that are its tensors' buffer addresses, so the cache keeps the descriptor per signature and only
rewrites those values (ttnn.program_descriptor_set_runtime_args_at); the structural hash is memoized
(custom_program_hash) as aten_conv2d's plan cache does.

- Key: the builder; every argument by value: tensors by shape, padded shape, dtype, layout, tile, memory layout and
  buffer type (sharded tensors and anything else not known to be a value are not cached: the call builds as before);
  which tensor arguments are the same buffer; the device.
- Which values are addresses is learned, never guessed: a tensor's address positions are the runtime-arg values that
  change from its old address to its new one between two builds of the same key. A call whose tensors' positions are
  all known patches them; a call where a tensor with unknown positions moved builds the descriptor again and checks
  it against the cached one: every differing value must be such an address change, and the structure and the
  structural hash must be equal; otherwise the key is not cached any more. So the cache never returns a descriptor
  that a build would not have returned.
- It assumes a builder's result depends only on its arguments and buffer addresses (no environment or device state
  read per call).
- TT_ATEN_DESC_CACHE=0 turns it off (every call builds). stats() counts builds, patched calls and keys turned off.
"""

import collections
import dataclasses
import enum
import functools
import importlib
import os

import ttnn

_PD = ttnn._ttnn.program_descriptor  # the runtime-arg helpers (ttnn-nanobind/program_descriptors.cpp)
ENABLED = os.environ.get("TT_ATEN_DESC_CACHE", "1") != "0"
MAX_KEYS = 1024  # per builder; beyond it the oldest key is dropped (built again if seen again)
STATS = collections.Counter()


class _NotAValue(Exception):
    pass


def _tensor_key(t):
    mc = t.memory_config()
    if mc.is_sharded():
        raise _NotAValue("sharded tensor")
    tile = tuple(t.tile.tile_shape) if t.layout == ttnn.TILE_LAYOUT else None
    return ("T", tuple(t.shape), tuple(t.padded_shape), t.dtype, t.layout, tile, mc.memory_layout, mc.buffer_type)


def _value(x, tensors):
    """x by value (tensors appended to `tensors`); _NotAValue when x is not known to be one."""
    if x is None or isinstance(x, (bool, int, float, str)):
        return (type(x).__name__, x)
    if isinstance(x, ttnn.Tensor):
        tensors.append(x)
        return _tensor_key(x)
    if isinstance(x, (tuple, list)):
        return (type(x).__name__,) + tuple(_value(v, tensors) for v in x)
    if isinstance(x, dict):
        return ("dict",) + tuple((k, _value(v, tensors)) for k, v in sorted(x.items(), key=lambda kv: repr(kv[0])))
    if isinstance(x, ttnn.MemoryConfig):
        if x.is_sharded():
            raise _NotAValue("sharded memory config")
        return ("MC", x.memory_layout, x.buffer_type)
    if isinstance(x, (ttnn.CoreRangeSet, ttnn.CoreRange, ttnn.CoreCoord)):
        return (type(x).__name__, str(x))
    if isinstance(x, enum.Enum):
        return (type(x).__name__, x.value)
    if type(x).__module__.startswith(("ttnn", "tt_lib")) and hasattr(type(x), "__members__"):  # nanobind enums
        return (type(x).__name__, str(x))
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return (type(x).__name__,) + tuple(_value(getattr(x, f.name), tensors) for f in dataclasses.fields(x))
    if hasattr(x, "math_fidelity") and hasattr(x, "fp32_dest_acc_en"):  # compute kernel configs
        return ("CKC",) + tuple(
            _value(getattr(x, a, None), tensors)
            for a in ("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc", "dst_full_sync_en")
        )
    if hasattr(x, "__dict__") and not callable(x):
        return (type(x).__name__,) + tuple((k, _value(v, tensors)) for k, v in sorted(vars(x).items()))
    raise _NotAValue(type(x).__name__)


class _Entry:
    __slots__ = ("desc", "values", "addrs", "sites", "known", "hash", "layout")


def _addrs(tensors):
    return [t.buffer_address() for t in tensors]


def _learn(e, desc, addrs):
    """Check a fresh build against entry e (built at e.addrs) and learn the address positions of the tensors that
    moved. False when the two builds differ in anything but such address values."""
    layout = list(_PD.program_descriptor_runtime_args_layout(desc))
    if layout != e.layout or ttnn.compute_program_descriptor_hash(desc) != e.hash:
        return False
    values = list(_PD.program_descriptor_runtime_args_values(desc))
    moved = {i for i, (a, b) in enumerate(zip(e.addrs, addrs)) if a != b}
    by_change = collections.defaultdict(set)  # (old, new) -> tensors that moved that way
    for i in moved:
        by_change[(e.addrs[i], addrs[i])].add(i)
    found = collections.defaultdict(list)
    for p, (a, b) in enumerate(zip(e.values, values)):
        if a != b:
            ts = by_change.get((a, b))
            if not ts:
                return False
            for i in ts:  # tensors aliasing the same buffer move together: each gets the position
                found[i].append(p)
    for i in moved:
        if i in e.known and e.sites[i] != found.get(i, []):
            return False
        e.sites[i] = found.get(i, [])
        e.known.add(i)
    desc.custom_program_hash = e.hash
    e.desc, e.values, e.addrs = desc, values, addrs
    return True


def cached(build, name=None):
    """build(*args, **kwargs) -> ttnn.ProgramDescriptor, wrapped with the cache."""
    keys = collections.OrderedDict()
    label = name or getattr(build, "__qualname__", "builder")

    @functools.wraps(build)
    def wrapper(*args, **kwargs):
        if not ENABLED:
            return build(*args, **kwargs)
        tensors = []
        try:
            key = (_value(args, tensors), _value(kwargs, tensors))
        except _NotAValue as ex:
            STATS["uncacheable"] += 1
            STATS[f"uncacheable {label}: {ex.args[0] if ex.args else 'sharded'}"] += 1
            return build(*args, **kwargs)
        addrs = _addrs(tensors)
        alias = tuple(addrs.index(a) for a in addrs)
        dev = tensors[0].device().id() if tensors else None
        key = (key, alias, dev)
        e = keys.get(key)
        if e is False:
            STATS["off"] += 1
            return build(*args, **kwargs)
        if e is None:
            desc = build(*args, **kwargs)
            e = _Entry()
            e.desc, e.addrs, e.sites, e.known = desc, addrs, {}, set()
            e.layout = list(_PD.program_descriptor_runtime_args_layout(desc))
            e.values = list(_PD.program_descriptor_runtime_args_values(desc))
            e.hash = ttnn.compute_program_descriptor_hash(desc)
            if len(keys) >= MAX_KEYS:
                keys.popitem(last=False)
            keys[key] = e
            STATS["build"] += 1
            return desc
        moved = [i for i, (a, b) in enumerate(zip(e.addrs, addrs)) if a != b]
        if any(i not in e.known for i in moved):
            desc = build(*args, **kwargs)
            if _learn(e, desc, addrs):
                STATS["learn"] += 1
            else:
                keys[key] = False
                STATS["turned_off"] += 1
            return desc
        if moved:
            pos = sorted((p, addrs[i]) for i in moved for p in e.sites[i])
            _PD.program_descriptor_set_runtime_args_at(e.desc, [p for p, _ in pos], [v for _, v in pos])
            for p, v in pos:
                e.values[p] = v
            e.addrs = addrs
        STATS["patched"] += 1
        return e.desc

    wrapper.cache_keys = keys
    wrapper.uncached = build
    wrapper.label = label
    return wrapper


# The builders each aten_* operator calls (module, global name). aten_conv2d (NCHW), aten_group_norm and aten_layer_norm
# keep their own plan caches; aten_reduce's build costs less than its key (the per-call plan object), so it builds.
BUILDERS = [
    ("aten_batch_norm.aten_batch_norm", "create_program_descriptor"),
    ("aten_binary.aten_binary", "create_program_descriptor"),
    ("aten_cat.aten_cat", "create_program_descriptor"),
    ("aten_compare.aten_compare", "create_program_descriptor"),
    ("aten_cumsum.aten_cumsum", "create_program_descriptor"),
    ("aten_gather.aten_gather", "create_program_descriptor"),
    ("aten_mm.aten_mm", "create_program_descriptor"),
    ("aten_pool.aten_pool", "create_program_descriptor"),
    ("aten_scatter.aten_scatter_program_descriptor", "create_program_descriptor"),
    ("aten_softmax.aten_softmax", "create_program_descriptor"),
    ("aten_sort.aten_sort", "create_program_descriptor"),
    ("aten_strided_copy.aten_strided_copy", "create_program_descriptor"),
    ("aten_strided_copy.aten_strided_copy", "create_transpose_window_descriptor"),
    ("aten_strided_copy.aten_strided_copy", "create_row_shuffle_descriptor"),
    ("aten_strided_copy.aten_strided_copy", "create_row_light_descriptor"),
    ("aten_typecast.aten_typecast", "create_program_descriptor"),
    ("aten_unary.aten_unary", "create_program_descriptor"),
    ("aten_where.aten_where", "create_program_descriptor"),
    ("aten_conv2d.conv2d_nhwc", "create_program_descriptor"),
]
INSTALLED = {}


def install():
    """Wrap every builder in BUILDERS that imports (an operator missing from this tree is skipped). Idempotent.
    Returns {"module.name": wrapper}."""
    for mod_name, attr in BUILDERS:
        full = f"ttnn.operations.{mod_name}"
        if (full, attr) in INSTALLED:
            continue
        try:
            mod = importlib.import_module(full)
        except Exception:  # noqa: BLE001 — an operator this tree does not have
            continue
        fn = getattr(mod, attr, None)
        if fn is None or getattr(fn, "uncached", None) is not None:
            continue
        w = cached(fn, f"{mod_name}.{attr}")
        setattr(mod, attr, w)
        INSTALLED[(full, attr)] = w
    return {f"{m}.{a}": w for (m, a), w in INSTALLED.items()}


def stats():
    out = dict(STATS)
    out["keys"] = sum(len(w.cache_keys) for w in INSTALLED.values())
    out["keys_off"] = sum(1 for w in INSTALLED.values() for e in w.cache_keys.values() if e is False)
    return out


def clear():
    for w in INSTALLED.values():
        w.cache_keys.clear()
    STATS.clear()
