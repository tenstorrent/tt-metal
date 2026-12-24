# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a non-deterministic forward first went wrong: the matmul-family ops (ttnn.linear / ttnn.matmul, the fused CCL
matmuls and ring_mla) are observed inside a determinism soak, and the first one whose output differs from run 0 is
named, with the cores that wrote the differing tiles where its layout says.

Two modes (ND_LOCALIZE_MODE, default hash):

hash: right after each observed op, every tensor it read or wrote is hashed tile by tile on device
(ttnn.experimental.tile_hash: one uint32 per 32x32 tile over its raw bytes, any dtype, DRAM or L1, interleaved or
sharded). No tensor of the forward is kept or copied and ttnn.deallocate is not wrapped, so the forward frees as in the
plain soak; but each hash is a small DRAM buffer allocated mid-forward and kept to the end of the run, so the forward's
later DRAM allocations land elsewhere than in the plain soak. The hashes add about 2.5% to an MLA forward. After each
run its hashes are compared on device with run 0's (ttnn.ne folded into one 0/1 tile mask per observed tensor) and
freed. Each tensor is seen exactly as the op saw it, persistent and reused buffers included.
What it cannot say: how many elements of a tile differ, or by how much. And it compares bytes, where the soak compares
values: a tile whose padding or sign of zero differs while every value matches counts as differing. So the report
names an op only for the chips the soak itself flagged, and lists hash-only differences on other chips apart; the op
named first can still be one whose difference is in such bytes, which ND_LOCALIZE_MODE=compare settles.

compare: the element-level second pass, for the structure of a difference the hash mode found. During a run the
observed ops are wrapped only to
keep a reference to their inputs and outputs, and ttnn.deallocate of a kept tensor (or of a view of its buffer) is
deferred to the end of the run. After the run, each kept tensor is compared on device with run 0's (ttnn.ne folded with
ttnn.maximum into one 0/1 mask per observed tensor, so the union of every run's mismatches stays on device), then the
deferred frees happen. Masks are read back once, at the end. What this changes: the kept tensors stay allocated to the
end of the run, so later allocations of that run move, and the compare work runs between runs instead of the next run
starting at once.

In compare mode, what is not observed, and why (listed in the report):
  - L1 tensors, by default: keeping an L1 intermediate alive changes the L1 the next ops get (ring_mla's circular
    buffers then clash with it). No reference is held to them, so the forward frees them exactly as it would. For the
    calls listed in ND_LOCALIZE_L1_OPS, an L1 input or output is instead copied to DRAM right after the op, and the copy
    is kept and compared: that adds one copy op per such tensor to the forward.
  - A persistent buffer that several observed calls share: only its state at the end of the run is seen.
Buffers the forward reuses across runs (the test's own input, a borrowed gather buffer, a preallocated output, a
weight) are overwritten by each run, so at the end of run 0 every kept tensor the forward did not free is copied; a
later run that reuses its buffer is compared against that copy, and the copies of buffers no run reuses are freed at
run 1. A buffer is compared by its state at the end of the run: that is what the op saw when the forward writes it at
most once per run (one MLA layer writes each of its gather buffers once); a buffer written again after the op reads it
would be judged by the later write. Where that copy cannot be made, the reused buffer is compared from the run after
the reuse on, against a copy of that run's end state, and the report says which run was not compared.
A fault in an op that is not observed shows as the next observed op's input differing.

ring_mla's KV cache (which it reads) and the KV it gathers from its ring peers (which it writes) outlive the run; in
compare mode they are compared at the end of the run against a copy of run 0's, as an input and an output of
ring_mla. In hash mode they are hashed right after ring_mla like any other tensor."""

import contextlib
import os
from dataclasses import dataclass, field

import torch
from loguru import logger

import ttnn

# (module path under ttnn, attribute, kind). Matmul-family only: their layouts say which core wrote what. Only the ops
# the MLA soak calls: other fused CCL matmuls (all_gather_minimal_matmul_async, matmul_reduce_scatter_prefill_split) are
# not observed yet, so a fault in one shows as the next observed op's input differing.
OBSERVED = (
    ("", "linear", "matmul"),
    ("", "matmul", "matmul"),
    ("experimental", "matmul_reduce_scatter_prefill", "matmul_reduce_scatter"),
    ("experimental", "all_to_all_matmul", "all_to_all_matmul"),
    ("transformer", "ring_mla", "ring_mla"),
)
# The inputs of each kind, as (positional index, keyword), observed as input 0, 1, ... in this order (absent ones are
# skipped). Both matmul operands: either can be the activation (heavily_compressed_attention's matmul(shift, src)).
INPUTS = {
    "matmul": ((0, "input_tensor_a"), (1, "input_tensor_b"), (None, "bias")),
    "matmul_reduce_scatter": ((0, "input_tensor"), (1, "weight")),
    "all_to_all_matmul": ((0, "input_tensor"), (1, "weight")),
    "ring_mla": ((0, "input_tensor_q"),),  # its KV cache is a persistent input (STATE)
}
# Persistent buffers per kind, as (role, positional index, keyword): state_in is read, state_out is written by the op.
STATE = {"ring_mla": (("state_in", 1, "input_tensor_kv"), ("state_out", 2, "persistent_output_buffer_kv"))}
INPUT_ROLES, OUTPUT_ROLES = ("in", "state_in"), ("out", "state_out")
# Kinds whose output on one chip also depends on other chips' inputs (they exchange data over the fabric).
COLLECTIVE_KINDS = {"matmul_reduce_scatter", "all_to_all_matmul", "ring_mla"}
# ND_LOCALIZE_L1_OPS=1,2,5: for these observed calls (indices in run order, as the run 0 inventory prints them), copy
# each L1 input and output to DRAM right after the op and observe the copy. Adds a copy op per such tensor to the run.
L1_OPS_ENV = "ND_LOCALIZE_L1_OPS"
ROLE_NAMES = {"in": "input", "out": "output", "state_in": "persistent input", "state_out": "persistent output"}
# ND_LOCALIZE_MODE=hash (default) or compare; see the module doc.
MODE_ENV = "ND_LOCALIZE_MODE"
MODES = ("hash", "compare")
TILE = 32


def flatten(x):
    """The device tensors in x (a tensor or nested lists / tuples of them), in order; anything else is skipped."""
    if isinstance(x, ttnn.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for item in x for t in flatten(item)]
    return []


def _module(path):
    mod = ttnn
    for part in filter(None, path.split(".")):
        mod = getattr(mod, part)
    return mod


def _arg(args, kwargs, index, name):
    if index is not None and len(args) > index:
        return args[index]
    return kwargs.get(name)


def _addr(t):
    """The tensor's device buffer as (buffer type, address), or None: views and aliases of one buffer share it. The
    buffer type is part of the key because L1 and DRAM addresses are separate spaces."""
    try:
        address = t.buffer_address()
    except Exception:
        return None
    try:
        kind = str(t.memory_config().buffer_type)
    except Exception:
        kind = None
    return (kind, address)


def _why_not_kept(t, include_l1):
    """None if t can be kept and compared, else the reason."""
    try:
        if not ttnn.is_tensor_storage_on_device(t) or not t.is_allocated():
            return "not on device"
        if not include_l1 and t.memory_config().buffer_type != ttnn.BufferType.DRAM:
            return "L1"
    except Exception as e:
        return f"unreadable ({e!r})"
    return None


def _why_not_hashed(t):
    """None if t can be hashed, else the reason."""
    try:
        if not ttnn.is_tensor_storage_on_device(t) or not t.is_allocated():
            return "not on device"
        if t.layout != ttnn.TILE_LAYOUT:
            return "not in TILE layout"
    except Exception as e:
        return f"unreadable ({e!r})"
    return None


@dataclass
class Call:
    """One observed op call of one run. Tensors are held only where kept (None elsewhere), so the forward frees an L1
    tensor exactly as it would without localization."""

    index: int  # order among the observed calls of the run
    name: str
    kind: str
    tensors: dict = field(default_factory=dict)  # (role, j) -> tensor, or None when not kept
    reasons: dict = field(default_factory=dict)  # (role, j) -> None if kept, else why not
    shapes: dict = field(default_factory=dict)  # (role, j) -> shape
    memory_configs: dict = field(default_factory=dict)  # ("out", j) -> memory config of that output
    places: dict = field(default_factory=dict)  # (role, j) -> where the tensor lives, e.g. "DRAM INTERLEAVED"
    copies: set = field(default_factory=set)  # (role, j) whose tensor is our DRAM copy of an L1 tensor (ours to free)
    hashes: dict = field(default_factory=dict)  # hash mode: (role, j) -> its per-tile hashes, taken right after the op
    program_config: object = None
    cluster_axis: object = None  # collectives: the mesh axis they exchange data along (None: the whole mesh)

    def signature(self):
        return (self.name, tuple(sorted(self.shapes.items())))

    def out_shape(self):
        return list(self.shapes.get(("out", 0), ()))


@dataclass
class Slot:
    """One observed tensor position across runs: (call index, role, j)."""

    reason: str = None  # why it is not compared (None: compared)
    stopped: str = None  # why a later run could not be compared: the mask still holds the runs before it
    gap: str = None  # a run that was not compared (a buffer reused across runs: run 0's state was already gone)
    mask: object = None  # device 0/1 union of mismatches against run 0
    delta: object = None  # device per-chip max |run 0 - run| marker
    end_state: object = None  # for a buffer reused across runs: a copy of its end-of-run state, the reference
    via_copy: bool = False  # the eltwise ops refuse its layout: compare through an interleaved DRAM copy
    ref_hash: object = None  # hash mode: run 0's per-tile hashes


class _Held:
    """Tensors kept for one run (or for the soak, run 0's) and the frees the forward asked for meanwhile; a free of a
    view of a kept buffer counts as a free of that buffer."""

    def __init__(self):
        self.by_id, self.by_addr, self.pending = {}, {}, {}

    def add(self, t):
        self.by_id[id(t)] = t
        if (a := _addr(t)) is not None:
            self.by_addr[a] = t

    def key(self, t):
        if id(t) in self.by_id:
            return _addr(t) or id(t)
        a = _addr(t)
        return a if a is not None and a in self.by_addr else None

    def defer(self, key, t):
        self.pending.setdefault(key, t)

    def free(self, skip=()):
        """The deferred frees, once per buffer; keys in skip are handed back instead."""
        kept = {}
        for key, t in self.pending.items():
            if key in skip:
                kept[key] = t
            else:
                ttnn.deallocate(t)
        self.pending = {}
        return kept


class Localizer:
    """Observe the matmul-family ops of `step` over the runs of a determinism soak; see the module doc."""

    def __init__(self, mesh_device, include_l1=None, mode=None):
        """mode: "hash" or "compare", default from ND_LOCALIZE_MODE (hash). include_l1 (compare mode): True for every
        observed call, or a set of call indices whose L1 tensors are copied to DRAM and observed; default from
        ND_LOCALIZE_L1_OPS."""
        self.mode = mode or os.environ.get(MODE_ENV) or "hash"
        if self.mode not in MODES:
            raise ValueError(f"{MODE_ENV} must be one of {MODES}, not {self.mode!r}")
        if include_l1 is None:
            include_l1 = {int(i) for i in os.environ.get(L1_OPS_ENV, "").split(",") if i.strip()}
        self.mesh_device, self.include_l1 = mesh_device, include_l1
        self.runs = 0
        self.ref = None  # run 0's calls (their tensors are the references)
        self.ref_state = {}  # slot key -> copy of run 0's persistent buffer
        # slot key -> copy of a run 0 tensor the forward did not free, which a later run may overwrite (its input,
        # a preallocated output, a weight); kept only for the slots whose buffer a later run does reuse
        self.ref_outlived = {}
        self.slots = {}
        self.disabled = None  # why localization stopped
        self._run_held, self._ref_held = _Held(), _Held()

    # ---- one run ----
    @contextlib.contextmanager
    def run(self):
        calls, originals = [], []
        if self.disabled is None:
            originals = self._patch(calls)
        raised = False
        try:
            yield
        except BaseException:
            raised = True
            raise
        finally:
            for mod, attr, original in originals:
                setattr(mod, attr, original)
            try:  # diagnostics: never replace the forward's own exception or the soak's verdict
                if originals:
                    self._after_run(calls, raised)
            except Exception as e:
                self.disabled = self.disabled or f"run {self.runs}: {e!r}"
                logger.warning(f"ND localize stopped: {self.disabled}")
            self.runs += 1

    def _patch(self, calls):
        originals = []
        for path, attr, kind in OBSERVED:
            try:
                mod = _module(path)
                original = getattr(mod, attr)
            except AttributeError:
                continue
            originals.append((mod, attr, original))
            setattr(mod, attr, self._wrap(original, f"ttnn.{path + '.' if path else ''}{attr}", kind, calls))
        if self.mode == "hash":  # nothing is kept: the forward frees as it would
            return originals
        dealloc = ttnn.deallocate
        originals.append((ttnn, "deallocate", dealloc))

        def deallocate(t, *args, **kwargs):
            for held in (self._ref_held, self._run_held):  # run 0's first: a later run may hand back its tensors
                if (key := held.key(t)) is not None:
                    held.defer(key, t)
                    return None
            return dealloc(t, *args, **kwargs)

        ttnn.deallocate = deallocate
        return originals

    def _wrap(self, op, name, kind, calls):
        def observed(*args, **kwargs):
            output = op(*args, **kwargs)
            try:
                self._record(calls, name, kind, args, kwargs, output)
            except Exception as e:  # diagnostics: never break the forward
                logger.warning(f"ND localize: recording {name} failed: {e!r}")
            return output

        return observed

    def _record(self, calls, name, kind, args, kwargs, output):
        outputs = flatten(output)
        if kind == "ring_mla":
            outputs = outputs[:1]  # (attention output, LSE); only the first is the op's result
        found = {("in", None): [t for i, k in INPUTS[kind] for t in flatten(_arg(args, kwargs, i, k))[:1]]}
        found[("out", None)] = outputs
        for role, i, k in STATE.get(kind, ()):
            found[(role, None)] = flatten(_arg(args, kwargs, i, k))[:1]
        call = Call(
            index=len(calls),
            name=name,
            kind=kind,
            program_config=kwargs.get("program_config"),
            cluster_axis=kwargs.get("cluster_axis") if kind in COLLECTIVE_KINDS else None,
        )
        if self.mode == "hash":
            self._record_hashes(call, found)
            calls.append(call)
            return
        copy_l1 = self.include_l1 is True or call.index in (self.include_l1 or ())
        for (role, _), tensors in found.items():
            for j, t in enumerate(tensors):
                why = _why_not_kept(t, include_l1=False)
                call.shapes[(role, j)], call.places[(role, j)] = tuple(t.shape), _place(t)
                if role == "out":
                    call.memory_configs[(role, j)] = t.memory_config() if why in (None, "L1") else None
                if why == "L1" and copy_l1 and role in ("in", "out"):
                    try:  # queued right after the op: the copy is what the op read or wrote
                        t, why = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG), None
                        call.copies.add((role, j))
                        call.places[(role, j)] += " (DRAM copy)"
                    except Exception as e:
                        why = f"L1, cannot copy ({_first_line(e)})"
                call.reasons[(role, j)] = why
                call.tensors[(role, j)] = t if why is None else None
                if why is None and role in ("in", "out") and (role, j) not in call.copies:
                    self._run_held.add(t)  # the forward's tensor: defer its free (copies and persistent are not)
        calls.append(call)

    def _record_hashes(self, call, found):
        """Queue a tile hash of each tensor the op read or wrote, right behind the op: what it saw, whatever comes
        later. No reference to the tensor itself is kept."""
        for (role, _), tensors in found.items():
            for j, t in enumerate(tensors):
                call.shapes[(role, j)], call.places[(role, j)] = tuple(t.shape), _place(t)
                why = _why_not_hashed(t)
                if role == "out":
                    call.memory_configs[(role, j)] = t.memory_config() if why is None else None
                if why is None:
                    try:
                        call.hashes[(role, j)] = ttnn.experimental.tile_hash(t)
                    except Exception as e:  # this tensor only: the rest is still observed
                        why = f"cannot hash ({_first_line(e)})"
                call.reasons[(role, j)] = why
                call.tensors[(role, j)] = None

    # ---- after a run ----
    def _after_run(self, calls, raised=False):
        held, self._run_held = self._run_held, _Held()
        try:
            if raised:
                self.disabled = f"run {self.runs} raised before it finished"
                logger.warning(f"ND localize stopped: {self.disabled}")
            elif self.ref is None:
                if self.mode == "hash":
                    self._take_hash_references(calls)
                else:
                    self._take_references(calls, held)
            elif [c.signature() for c in calls] != [c.signature() for c in self.ref]:
                self.disabled = f"run {self.runs} called different ops or shapes than run 0"
                logger.warning(f"ND localize stopped: {self.disabled}")
            elif self.mode == "hash":
                self._compare_hashes(calls)
            else:
                self._compare(calls)
        except Exception as e:  # diagnostics: never replace the soak's verdict
            self.disabled = f"run {self.runs}: {e!r}"
            logger.warning(f"ND localize stopped: {self.disabled}")
        finally:
            if calls is not self.ref:  # this run's hashes and DRAM copies (run 0's are references, freed at close)
                _free_copies(calls)
                _free_hashes(calls)
            # a tensor that is also a run 0 reference stays deferred until close. free() first: in run 0, held is
            # self._ref_held and free() replaces its pending dict
            kept = held.free(skip=set(self._ref_held.by_addr) | set(self._ref_held.by_id))
            self._ref_held.pending.update(kept)

    def _take_references(self, calls, held):
        self.ref, self._ref_held = calls, held
        state_users = {}
        for call in calls:
            for (role, j), t in call.tensors.items():
                if t is not None and role.startswith("state"):
                    state_users.setdefault(_addr(t) or id(t), []).append(call.index)
        for call in calls:
            for (role, j), why in call.reasons.items():
                t = call.tensors[(role, j)]
                if why is None and role.startswith("state"):
                    users = state_users[_addr(t) or id(t)]
                    if len(users) > 1:
                        why = f"shared by calls {users}: only its end-of-run state is seen"
                    else:
                        try:
                            self.ref_state[(call.index, role, j)] = _copy(t)
                        except Exception as e:  # this buffer only: the rest is still observed
                            why = f"cannot copy ({_first_line(e)})"
                elif why is None and (role, j) not in call.copies and held.key(t) not in held.pending:
                    try:  # outlives run 0, so a later run may overwrite it: keep run 0's state
                        self.ref_outlived[(call.index, role, j)] = _copy(t)
                    except Exception:  # then the end-of-run copy below stands in, from the run after the reuse
                        pass
                self.slots[(call.index, role, j)] = Slot(reason=why)
        self._log_inventory(calls)

    def _take_hash_references(self, calls):
        self.ref = calls
        for call in calls:
            for (role, j), why in call.reasons.items():
                self.slots[(call.index, role, j)] = Slot(reason=why, ref_hash=call.hashes.get((role, j)))
        self._log_inventory(calls)

    def _log_inventory(self, calls):
        observed = sum(s.reason is None for s in self.slots.values())
        logger.info(
            f"ND localize ({self.mode} mode): {len(calls)} matmul-family calls per run, "
            f"{observed}/{len(self.slots)} tensors observed"
        )
        for call in calls:
            parts = []
            for role, j in call.reasons:
                why = self.slots[(call.index, role, j)].reason
                shape = list(call.shapes[(role, j)])
                parts.append(f"{ROLE_NAMES[role]} {j} {shape} {call.places[(role, j)]}: {why or 'observed'}")
            logger.info(f"ND localize: op {call.index} {call.name}: " + "; ".join(parts))

    def _compare(self, calls):
        for call in calls:
            for (role, j), t in call.tensors.items():
                slot = self.slots[(call.index, role, j)]
                if slot.reason is not None or slot.stopped is not None:
                    continue
                if t is None:  # kept in run 0, not in this run
                    slot.stopped = f"run {self.runs}: {call.reasons[(role, j)]}"
                    continue
                if role.startswith("state"):
                    ref = self.ref_state[(call.index, role, j)]
                elif slot.end_state is not None:
                    ref = slot.end_state
                else:
                    ref = self.ref[call.index].tensors[(role, j)]
                    reused = t is ref or (_addr(t) is not None and _addr(t) == _addr(ref))
                    if (key := (call.index, role, j)) in self.ref_outlived:
                        if reused:  # compared against run 0's state, kept before this run overwrote it
                            ref = self.ref_outlived[key]
                        else:  # not reused: run 0's own tensor is the reference, the copy is not needed
                            ttnn.deallocate(self.ref_outlived.pop(key))
                    elif reused:
                        # run 0's state is gone (it could not be copied): this run's end state is the reference from
                        # here on, and this run itself is not compared
                        slot.gap = f"run {self.runs}: buffer reused across runs, compared from run {self.runs + 1} on"
                        try:
                            slot.end_state = _copy(t)
                        except Exception as e:
                            slot.stopped = f"run {self.runs}: buffer reused across runs, cannot copy ({_first_line(e)})"
                        continue
                try:
                    slot.mask, slot.delta = _fold_both(slot, ref, t)
                except Exception as e:
                    slot.stopped = f"run {self.runs}: compare failed ({_first_line(e)})"

    def _compare_hashes(self, calls):
        for call in calls:
            for key, why in call.reasons.items():
                slot = self.slots[(call.index, *key)]
                if slot.reason is not None or slot.stopped is not None:
                    continue
                h = call.hashes.get(key)
                if h is None:  # hashed in run 0, not in this run
                    slot.stopped = f"run {self.runs}: {why}"
                    continue
                try:
                    ne = ttnn.ne(slot.ref_hash, h, dtype=ttnn.bfloat16)
                    if slot.mask is None:
                        slot.mask = ne
                    else:
                        try:
                            mask = ttnn.maximum(slot.mask, ne)
                        finally:
                            ttnn.deallocate(ne)
                        ttnn.deallocate(slot.mask)
                        slot.mask = mask
                except Exception as e:
                    slot.stopped = f"run {self.runs}: compare failed ({_first_line(e)})"

    # ---- the end ----
    def report(self, chips=None):
        """Lines naming, per chip whose observed tensors differed from run 0, the first op that went wrong. chips: the
        chips the soak itself found differing (None: every chip); differences on other chips get one line apart, as
        they are in bytes the soak's value compare does not see (see the module doc)."""
        lines = [] if self.disabled is None else [f"ND localize stopped early: {self.disabled}"]
        if self.ref is None or self.runs < 2:
            return lines
        masks = {key: slot.mask for key, slot in self.slots.items() if slot.reason is None and slot.mask is not None}
        observed = f"{len(masks)}/{len(self.slots)} observed"
        markers = {}
        try:
            for key, mask in masks.items():
                markers[key] = ttnn.max(mask)
            if not _any_set(markers.values()):  # one readback when nothing differed
                if chips:  # the soak found these chips differing: say the localizer saw nothing, not stay silent
                    lines.append(f"ND localize: no observed tensor differed ({observed})")
                return lines
            flags = {key: [bool(v) for v in _per_chip(m)] for key, m in markers.items()}
        finally:
            for m in markers.values():
                ttnn.deallocate(m)
        deltas = {k: _per_chip(self.slots[k].delta) for k in masks if self.slots[k].delta is not None}
        differing = sorted({c for v in flags.values() for c, bad in enumerate(v) if bad})
        named = [c for c in differing if chips is None or c in chips]
        if chips and (quiet := sorted(set(chips) - set(differing))):
            lines.append(f"ND localize: no observed tensor differed on chips {quiet} ({observed})")
        ids = _device_ids(self.mesh_device)
        for chip in named:
            lines.append(self._chip_report(chip, ids.get(chip), flags, deltas))
        if unflagged := [c for c in differing if c not in named]:
            lines.append(
                f"ND localize: observed tensors differ on chips {unflagged}, whose outputs the soak found identical: "
                f"differences in bytes its value compare does not see (padding, sign of zero, NaN payload)"
            )
        chips = named
        reasons = sorted({s.reason for s in self.slots.values() if s.reason is not None})
        if chips and reasons:
            n = sum(s.reason is not None for s in self.slots.values())
            lines.append(f"ND localize: {n}/{len(self.slots)} tensors not observed ({'; '.join(reasons)})")
        stopped = sorted({s.stopped for s in self.slots.values() if s.stopped is not None})
        if chips and stopped:
            n = sum(s.stopped is not None for s in self.slots.values())
            lines.append(f"ND localize: {n}/{len(self.slots)} tensors observed only until ({'; '.join(stopped)})")
        gaps = sorted({s.gap for s in self.slots.values() if s.gap is not None})
        if chips and gaps:
            n = sum(s.gap is not None for s in self.slots.values())
            lines.append(f"ND localize: {n}/{len(self.slots)} tensors not compared in one run ({'; '.join(gaps)})")
        return lines

    def _bad(self, flags, chip, call, roles):
        return [(role, j) for (c, role, j), v in flags.items() if c == call and role in roles and v[chip]]

    def _peers_with_bad_inputs(self, flags, chip, call):
        """The chips that exchange data with `chip` in observed call `call` (along its cluster_axis: the same mesh
        column for axis 0, the same row for axis 1; every chip when the axis or the mesh shape is unknown) and whose
        inputs to it differ."""
        chips = len(next(iter(flags.values()), []))
        group = range(chips)
        axis = self.ref[call].cluster_axis
        try:
            rows, cols = tuple(self.mesh_device.shape)
        except Exception:
            rows = cols = None
        if axis in (0, 1) and rows is not None and rows * cols == chips:
            row, col = divmod(chip, cols)
            group = [r * cols + col for r in range(rows)] if axis == 0 else [row * cols + c for c in range(cols)]
        return [c for c in group if c != chip and self._bad(flags, c, call, INPUT_ROLES)]

    def _unseen(self, call, roles, flags, chip):
        """Tensors of `call` with no say on `chip`: never compared, or not compared in some run and not found differing."""
        unseen = []
        for role, j in call.reasons:
            slot = self.slots[(call.index, role, j)]
            differed = flags.get((call.index, role, j), [False] * (chip + 1))[chip]
            if role in roles and (slot.reason or ((slot.stopped or slot.gap) and not differed)):
                unseen.append((role, j))
        return unseen

    def _chip_report(self, chip, device_id, flags, deltas):
        """The first observed op whose output differs on `chip`, and what its inputs say about where the fault is:
        inputs observed and matching -> that op; an input differing -> an op that is not observed, after the last op
        whose outputs all matched; an input not observed -> that op or one before it."""
        where = f"chip {chip}" + (f" (device id {device_id})" if device_id is not None else "")
        last_good, input_only = None, None
        for call in self.ref:
            out_bad = self._bad(flags, chip, call.index, OUTPUT_ROLES)
            in_bad = self._bad(flags, chip, call.index, INPUT_ROLES)
            if not out_bad:
                if in_bad and input_only is None:  # a differing input that did not reach the output: keep looking
                    input_only = f"{_describe(call)} read a differing {_roles(in_bad)}, but its outputs matched"
                if not self._unseen(call, OUTPUT_ROLES, flags, chip):
                    last_good = call
                continue
            known = [deltas[(call.index, role, j)][chip] for role, j in out_bad if (call.index, role, j) in deltas]
            delta = f", max |delta| {max(known):.3e}" if known else ""
            after = f"after {_describe(last_good)}" if last_good else "before the first observed op"
            if in_bad:
                return (
                    f"ND localize {where}: first observed difference at {_describe(call)} ({_roles(out_bad)}), whose "
                    f"{_roles(in_bad)} already {'differs' if len(in_bad) == 1 else 'differ'}: an op that is not observed went "
                    f"wrong {after}{delta}"
                )
            # one count per differing output (a tile mask in hash mode); cores are attributed for the first
            unit = "tiles" if self.mode == "hash" else "elements"
            out_masks = {key: _chip_tensor(self.slots[(call.index, *key)].mask, chip) for key in sorted(out_bad)}
            counts = ", ".join(
                f"{_roles([key])}: {int(m.count_nonzero())}/{m.numel()} {unit} differ" for key, m in out_masks.items()
            ) + ("" if self.mode == "hash" else delta)
            (role, j), mask = next(iter(out_masks.items()))
            if self.mode == "hash" and call.kind == "matmul" and role == "out":  # attribute cores through elements
                mask = _tile_mask_to_elements(mask, call.shapes[(role, j)])
            cores = attribute_cores(call, role, j, mask)
            if call.kind in COLLECTIVE_KINDS and (peers := self._peers_with_bad_inputs(flags, chip, call.index)):
                return (
                    f"ND localize {where}: first observed difference at {_describe(call)}, {counts}; its inputs match "
                    f"on this chip but differ on chips {peers}, and this op combines data across chips, so the fault "
                    f"is most likely upstream on those chips rather than in this op here"
                )
            if unseen := self._unseen(call, INPUT_ROLES, flags, chip):
                return (
                    f"ND localize {where}: first observed difference at {_describe(call)}, {counts}; its "
                    f"{_roles(unseen)} not observed, so the fault is in this op or an earlier one {after}. "
                    f"If this op: {cores}"
                )
            return f"ND localize {where}: first difference at {_describe(call)} with matching inputs, {counts}; {cores}"
        return f"ND localize {where}: " + (input_only or "only tensors that are not op outputs differ")

    def close(self):
        """Free what localization kept: run 0's deferred frees and DRAM copies, the persistent copies and the masks."""
        self._ref_held.free()
        _free_copies(self.ref or [])
        self._ref_held = _Held()
        for t in [*self.ref_state.values(), *self.ref_outlived.values()]:
            ttnn.deallocate(t)
        self.ref_state, self.ref_outlived = {}, {}
        for slot in self.slots.values():
            for t in (slot.mask, slot.delta, slot.end_state, slot.ref_hash):
                if t is not None:
                    ttnn.deallocate(t)
            slot.mask = slot.delta = slot.end_state = slot.ref_hash = None


def _free_copies(calls):
    for call in calls:
        for key in call.copies:
            if call.tensors.get(key) is not None:
                ttnn.deallocate(call.tensors[key])
                call.tensors[key] = None


def _free_hashes(calls):
    for call in calls:
        for t in call.hashes.values():
            ttnn.deallocate(t)
        call.hashes = {}


def _tile_mask_to_elements(mask, shape):
    """A [..., Ht, Wt] tile mask as an element mask of the tensor's logical shape with one element (a tile's first) per
    differing tile, so core attribution counts tiles."""
    elements = torch.zeros(shape, dtype=mask.dtype)
    elements[..., ::TILE, ::TILE] = mask.reshape(*shape[:-2], mask.shape[-2], mask.shape[-1])
    return elements


def _place(t):
    """Where a tensor lives, e.g. "DRAM INTERLEAVED" or "L1 HEIGHT_SHARDED"."""
    try:
        mc = t.memory_config()
        layout = str(mc.memory_layout).split(".")[-1].split("::")[-1]
        return f"{str(mc.buffer_type).split('.')[-1].split('::')[-1]} {layout}"
    except Exception:
        return "unknown"


def _copy(t):
    """A device copy of t to compare later runs against. ttnn.clone refuses some layouts (an ND-sharded buffer such as
    the KV cache: "Buffer is sharded, but no shard parameters specified"), so fall back to an interleaved DRAM copy."""
    try:
        return ttnn.clone(t)
    except Exception:
        return _dram_copy(t)


def _dram_copy(t):
    """t as a new interleaved DRAM tensor. ttnn.to_memory_config hands back t itself when t is already interleaved
    DRAM; keeping or freeing that would alias or free the caller's buffer, so it is refused."""
    out = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
    if out is t or (_addr(out) is not None and _addr(out) == _addr(t)):
        raise RuntimeError("already interleaved DRAM: to_memory_config makes no copy")
    return out


def _first_line(e):
    """The message of a TT_FATAL without its backtrace."""
    text = str(e)
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith(("info:", "backtrace:", " ---"))]
    if len(lines) > 1:
        return lines[-1][:200]
    first = next((l for l in text.splitlines() if l.strip()), "")
    return first[:200] or type(e).__name__


def _fold_both(slot, ref, t):
    """This run's t folded into the slot's mask and delta, as (mask, delta). The old mask and delta are freed only once
    both new ones exist, so a failed fold leaves the slot as it was. A layout the eltwise ops refuse (the ND-sharded KV
    cache: "Physical shard shape ... must be tile sized") is compared through a temporary interleaved DRAM copy, made
    after the run and freed at once; the slot remembers that, so later runs go straight to the copy."""
    if not slot.via_copy:
        try:
            return _fold_into(slot, ref, t)
        except Exception:
            slot.via_copy = True
    tmp = _dram_copy(t)
    try:
        return _fold_into(slot, ref, tmp)
    finally:
        ttnn.deallocate(tmp)


def _fold_into(slot, ref, out):
    made = []
    try:
        ne = ttnn.ne(ref, out, dtype=ttnn.bfloat16)
        made.append(ne)
        diff = ttnn.subtract(ref, out, dtype=ttnn.bfloat16)
        made.append(diff)
        mag = ttnn.abs(diff)
        made.append(mag)
        marker = ttnn.max(mag)
        made.append(marker)
        mask = ne if slot.mask is None else ttnn.maximum(slot.mask, ne)
        made.append(mask)
        delta = marker if slot.delta is None else ttnn.maximum(slot.delta, marker)
    except Exception:
        for t in {id(t): t for t in made}.values():
            ttnn.deallocate(t)
        raise
    # both exist: drop the intermediates and the old accumulators
    for t in (diff, mag):
        ttnn.deallocate(t)
    if slot.mask is not None:
        ttnn.deallocate(slot.mask)
        ttnn.deallocate(ne)
    if slot.delta is not None:
        ttnn.deallocate(slot.delta)
        ttnn.deallocate(marker)
    return mask, delta


def _any_set(markers):
    """Whether any of these per-chip scalar markers is set on any chip, with one readback."""
    markers = list(markers)
    if not markers:
        return False
    folded = markers[0]
    for m in markers[1:]:
        merged = ttnn.maximum(folded, m)
        if folded is not markers[0]:
            ttnn.deallocate(folded)
        folded = merged
    try:
        return any(_per_chip(folded))
    finally:
        if folded is not markers[0]:
            ttnn.deallocate(folded)


def _per_chip(marker):
    return [float(ttnn.to_torch(s).float().max()) for s in ttnn.get_device_tensors(ttnn.from_device(marker))]


def _chip_tensor(t, chip):
    """One chip's shard on host: only that chip's bytes are read back."""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[chip])  # to_torch reads a device tensor back itself


def _device_ids(mesh_device):
    try:
        return dict(enumerate(mesh_device.get_device_ids()))
    except Exception:
        return {}


def _describe(call):
    return f"op {call.index} {call.name} {call.out_shape()}"


def _roles(bad):
    return ", ".join(f"{ROLE_NAMES[role]} {j}" for role, j in sorted(bad))


def attribute_cores(call, role, j, mask):
    """The cores that wrote the differing elements of an output, from the op's layout, as report text."""
    from tt_py_test_utils_common import nd_core_map
    from tt_py_test_utils_common.op_test_base import OpTestBase

    if call.kind != "matmul" or role != "out":
        return f"no core map for {call.kind} {ROLE_NAMES[role]} yet"
    mc = call.memory_configs.get(("out", j))
    try:
        if call.program_config is not None:
            layout = OpTestBase._matmul_layout(call.program_config)
        elif mc is not None and mc.is_sharded():
            layout = OpTestBase._shard_layout(tuple(mask.shape), mc)
        else:
            return "no core map: interleaved output and no program config (the op picked its own)"
    except Exception as e:
        return f"no core map: {e}"
    cores, _, unowned = OpTestBase._map_cores(torch.zeros_like(mask), mask, layout)
    if not cores:
        return f"no core owns the differing elements ({layout['signature']})"
    ranked = sorted(cores.items(), key=lambda c: -c[1])
    text = " ".join(f"({x},{y})x{n}" for (x, y), n in ranked[:8]) + (" ..." if len(ranked) > 8 else "")
    pattern = nd_core_map.classify(set(cores), layout.get("grid"))
    extra = f"; {unowned} in tiles no core writes" if unowned else ""
    return f"cores {text} [{pattern}]{extra}; layout {layout['signature']}"
