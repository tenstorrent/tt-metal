# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Module regions and op counting for the benchmark, attached to a built model without changing its code.

regions: the model's methods are wrapped per instance so that every call runs inside a named region
(MODULES). The region stack serves two consumers:
- Tracy signposts `QWEN38_BEGIN <module>` / `QWEN38_END <module>` (analyze_profile.py attributes the device
  time of every op to the innermost open region),
- the op counter below.

OpCounter: counts the top-level TT-NN operations the host issues (nested calls inside an op are not counted),
per module, the same hook as the Gemma4 sim_profile.py plugin (FastOperation / Operation.__call__). Host-side
tensor bookkeeping (HOST_ONLY_OPS) is left out. The count is of TT-NN calls, not of device programs: one call can
launch several programs, and the profile's device_programs_per_chip gives that number. It does not depend on the
device, so it is the hardware-free proxy metric: run it on the simulator or on silicon.

L1Peak: the peak L1 that buffers (tensors) hold per bank while installed, sampled after every TT-NN op call (nested
ones too), when the op's output exists and its inputs are not freed yet, with the op where it happened. Circular
buffers are not buffers: tt-metal checks them against the lowest L1 buffer on every program enqueue (trace capture
included) and throws on a clash, so the smallest largest-free-block seen is the room left for them.
"""

import contextlib
import functools
import re
from collections import Counter

import ttnn

# Region names, in report order. "other" is everything outside a region (rope tables, the PLE residual add, ...).
MODULES = ("embedding", "ple_ngram", "hyper_connection", "gdn", "attention", "moe", "lm_head", "other")

# Collective ops: their device time is reported as "ccl" whatever region issued them.
CCL_PATTERN = re.compile(
    r"all_?gather|all_?reduce|reduce_?scatter|all_?to_?all|all_?broadcast|point_?to_?point|send_?recv|"
    r"AllGather|AllReduce|ReduceScatter|AllToAll|AllBroadcast|PointToPoint|SendRecv",
)

# TT-NN calls that move or free tensors without running a device op of the model.
HOST_ONLY_OPS = frozenset(
    {"ttnn.deallocate", "ttnn.from_torch", "ttnn.to_torch", "ttnn.as_tensor", "ttnn.to_device", "ttnn.from_device"}
)

SIGNPOST_BEGIN = "QWEN38_BEGIN"
SIGNPOST_END = "QWEN38_END"

_stack = []
_signposts = False
_layer = None  # index of the decoder layer running, for the op counter


def is_ccl(op_name):
    return bool(CCL_PATTERN.search(op_name))


def signpost(header):
    """A Tracy signpost row in the ops report (OP TYPE "signpost", OP CODE header); no-op outside Tracy."""
    ttnn.tracy_message(f"`TT_SIGNPOST: {header}`")


def current_module():
    return _stack[-1] if _stack else "other"


@contextlib.contextmanager
def region(name):
    _stack.append(name)
    if _signposts:
        signpost(f"{SIGNPOST_BEGIN} {name}")
    try:
        yield
    finally:
        if _signposts:
            signpost(f"{SIGNPOST_END} {name}")
        _stack.pop()


def _wrap(obj, method, name):
    original = getattr(obj, method)
    if getattr(original, "_qwen38_region", None) is not None:
        return

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        with region(name):
            return original(*args, **kwargs)

    wrapped._qwen38_region = name
    setattr(obj, method, wrapped)


def _wrap_layer(layer):
    original = layer.forward
    if getattr(original, "_qwen38_layer", False):
        return

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        global _layer
        _layer = layer.layer_idx
        try:
            return original(*args, **kwargs)
        finally:
            _layer = None

    wrapped._qwen38_layer = True
    layer.forward = wrapped


def layer_kind(args, layer_idx):
    """Op-count class of a decoder layer: "attention", "gdn_ple" or "gdn"."""
    if args.attention_type_list[layer_idx] != "linear_attention":
        return "attention"
    return "gdn_ple" if layer_idx in args.ple_layer_ids else "gdn"


# Entry points of a decoder layer's block (GDN or attention) and of its PLE, in both layouts: one user per mesh row
# (forward_prefill / forward_decode / _ple) and one user per chip (the *_slots methods, and the per-user GDN's
# forward_prefill_rows / forward_decode_row). A method the block does not have is skipped.
BLOCK_METHODS = (
    "forward_prefill",
    "forward_decode",
    "forward_prefill_slots",
    "forward_decode_slots",
    "forward_prefill_rows",
    "forward_prefill_users",
    "forward_decode_row",
)
PLE_METHODS = ("_ple", "_ple_slots")


def instrument_model(model, signposts=False):
    """Wrap the methods of a built Qwen38FlashNextModel in regions; signposts=True also emits Tracy signposts."""
    global _signposts
    _signposts = signposts
    _wrap(model, "_embed", "embedding")
    _wrap(model, "_logits", "lm_head")  # contains the final mixer, which is its own (inner) region
    _wrap(model.mixer, "mix", "hyper_connection")
    for layer in model.layers:
        _wrap_layer(layer)
        for hc in (layer.attn_hc, layer.mlp_hc):
            _wrap(hc, "forward_pre", "hyper_connection")
            _wrap(hc, "forward_post", "hyper_connection")
        block = "gdn" if layer.is_linear else "attention"
        for method in BLOCK_METHODS:
            if hasattr(layer.attention, method):
                _wrap(layer.attention, method, block)
        _wrap(layer.moe, "forward", "moe")
        if layer.ple is not None:
            for method in PLE_METHODS:
                if hasattr(layer, method):
                    _wrap(layer, method, "ple_ngram")


def set_signposts(enabled):
    global _signposts
    _signposts = enabled


class OpCounter:
    """Counts top-level TT-NN op calls per module while installed: `with OpCounter() as c: ...; c.counts`."""

    def __init__(self):
        self.counts = Counter()  # (layer index or None, module, op name) -> calls
        self._depth = 0
        self._originals = []

    def __enter__(self):
        import ttnn.decorators as decorators

        for cls in (decorators.FastOperation, decorators.Operation):
            original = cls.__call__
            self._originals.append((cls, original))
            counter = self

            def wrapped(op, *args, _original=original, **kwargs):
                name = op.python_fully_qualified_name
                if counter._depth == 0 and name not in HOST_ONLY_OPS:
                    counter.counts[(_layer, current_module(), name)] += 1
                counter._depth += 1
                try:
                    return _original(op, *args, **kwargs)
                finally:
                    counter._depth -= 1

            cls.__call__ = wrapped
        return self

    def __exit__(self, *exc):
        for cls, original in self._originals:
            cls.__call__ = original
        self._originals.clear()
        return False

    def reset(self):
        self.counts.clear()

    def summary(self, args=None, full_layers=None):
        """Counts so far: {"total", "ccl", "by_module", "by_op", "by_layer"}. With the model args and the full
        model's layer count, also "full_model": the total extrapolated to all full_layers layers from one
        measured layer of each kind (layer_kind), which lets a bounded stack (e.g. on the simulator) stand in for
        the full model."""
        by_module, by_op, by_layer = Counter(), Counter(), Counter()
        for (layer, module, op), n in self.counts.items():
            by_module[module] += n
            by_op[op] += n
            by_layer[layer] += n
        out = {
            "total": sum(by_op.values()),
            "ccl": sum(n for op, n in by_op.items() if is_ccl(op)),
            "by_module": {m: by_module[m] for m in MODULES if by_module[m]},
            "by_op": dict(by_op.most_common()),
            "by_layer": {str(i): by_layer[i] for i in sorted(i for i in by_layer if i is not None)},
        }
        if args is not None and full_layers:
            per_kind = {}
            for i in sorted(i for i in by_layer if i is not None):
                per_kind.setdefault(layer_kind(args, i), by_layer[i])
            kinds = [layer_kind(args, i) for i in range(full_layers)]
            missing = sorted(set(kinds) - set(per_kind))
            out["per_layer_kind"] = per_kind
            out["full_model"] = {
                "layers": full_layers,
                "total": None if missing else by_layer[None] + sum(per_kind[k] for k in kinds),
                "missing_layer_kinds": missing,
            }
        return out


class L1Peak:
    """Peak L1 buffer use per bank while installed: `with L1Peak(mesh) as p: ...; p.summary()`."""

    def __init__(self, mesh):
        self.mesh = mesh
        self._originals = []
        self.reset()

    def reset(self):
        self.calls = 0
        self.peak_allocated = 0  # bytes per bank
        self.peak_at = None  # (layer, module, op)
        self.min_free = None  # largest free block per bank, bytes
        self.min_free_at = None

    def _sample(self, name):
        v = ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1)
        self.total = v.total_bytes_per_bank
        self.calls += 1
        where = (_layer, current_module(), name)
        if v.total_bytes_allocated_per_bank > self.peak_allocated:
            self.peak_allocated, self.peak_at = v.total_bytes_allocated_per_bank, where
        if self.min_free is None or v.largest_contiguous_bytes_free_per_bank < self.min_free:
            self.min_free, self.min_free_at = v.largest_contiguous_bytes_free_per_bank, where

    def __enter__(self):
        import ttnn.decorators as decorators

        self._sample("start")
        for cls in (decorators.FastOperation, decorators.Operation):
            original = cls.__call__
            self._originals.append((cls, original))
            peak = self

            def wrapped(op, *args, _original=original, **kwargs):
                result = _original(op, *args, **kwargs)
                peak._sample(op.python_fully_qualified_name)
                return result

            cls.__call__ = wrapped
        return self

    def __exit__(self, *exc):
        for cls, original in self._originals:
            cls.__call__ = original
        self._originals.clear()
        return False

    def summary(self):
        return {
            "op_calls": self.calls,
            "l1_bytes_per_bank": self.total,
            "peak_allocated_per_bank_bytes": self.peak_allocated,
            "peak_at": list(self.peak_at),
            "min_largest_free_per_bank_bytes": self.min_free,
            "min_free_at": list(self.min_free_at),
        }

    def line(self):
        kib = 1 << 10
        return (
            f"L1 per bank: peak {self.peak_allocated / kib:.0f} of {self.total / kib:.0f} KiB allocated "
            f"(layer {self.peak_at[0]} {self.peak_at[1]} {self.peak_at[2]}), smallest largest-free block "
            f"{self.min_free / kib:.0f} KiB (layer {self.min_free_at[0]} {self.min_free_at[1]} {self.min_free_at[2]})"
        )
