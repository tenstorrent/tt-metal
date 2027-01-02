#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Static checker for compute-kernel API ordering (init / uninit / reconfig).

The compute API is a thin layer over the stateful LLK API.  An operation works
only after a matching init configured its Tensix engine; the init's compile-time
arguments must still match at execute time; a different init on the same engine
replaces the seated operation; format reconfiguration invalidates inits that
snapshotted the changed fields; and a curated set of operations must be
uninitialized before the kernel returns.

The rules live in compute_api_order_rules.yaml (LLK level) and
compute_api_order_sfpu.yaml (SFPU init/execute pairs).  This checker reads a
kernel's real compiled translation unit, so preprocessor and `if constexpr`
variants are the ones the device build sees, follows calls through helper
headers, and applies the rules per thread (UNPACK / MATH / PACK).

Examples
--------
Check a kernel source directly (synthesizes the JIT compile flags)::

    python3 tt_metal/tt-llk/infra/check_compute_api_order.py \
        --kernel tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary.cpp \
        --arch wormhole_b0 --thread MATH

Check a captured JIT build log (the same log the kernel clang-tidy flow uses)::

    TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1 TT_LOGGER_LEVEL=info <workload> 2>&1 | tee build.log
    python3 tt_metal/tt-llk/infra/check_compute_api_order.py --log build.log

Check an existing compile_commands.json::

    python3 tt_metal/tt-llk/infra/check_compute_api_order.py --compile-db compile_commands.json

The checker is advisory: it exits 0 unless --fail-on-findings is passed.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import fnmatch
import json
import os
import re
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Iterable, Optional

try:
    import yaml
except ImportError:  # pragma: no cover - environment problem, not a finding
    sys.stderr.write("error: PyYAML is required (python3 -m pip install pyyaml)\n")
    raise SystemExit(2)

try:
    import clang.cindex as ci
except ImportError:  # pragma: no cover
    sys.stderr.write(
        "error: the clang python bindings are required. Install them with "
        "`python3 -m pip install clang` (version >= 17).\n"
    )
    raise SystemExit(2)


# Python bindings lag libclang in places (e.g. older PyPI clang wheels omit
# newer OpenMP cursor kinds and the Pack template-argument kind).  Missing
# names in an otherwise working libclang should be skipped, not abort the walk.
_UNKNOWN_CURSOR_KIND = object()


def _kind(cursor):
    try:
        return cursor.kind
    except ValueError:
        return _UNKNOWN_CURSOR_KIND


def _template_arg_kind(ref, i):
    try:
        return ref.get_template_argument_kind(i)
    except ValueError:
        return None

_MISSING = object()

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
RULES_PATH = HERE / "compute_api_order_rules.yaml"
SFPU_RULES_PATH = HERE / "compute_api_order_sfpu.yaml"
PRELUDE_PATH = HERE / "compute_api_order_prelude.h"

THREADS = {
    "UNPACK": {"define": "TRISC_UNPACK", "trisc": 0, "processor_index": 1},
    "MATH": {"define": "TRISC_MATH", "trisc": 1, "processor_index": 2},
    "PACK": {"define": "TRISC_PACK", "trisc": 2, "processor_index": 3},
}

ARCHES = {
    "wormhole_b0": {
        "define": "ARCH_WORMHOLE",
        "prefix": "wormhole",
        "dram_banks": 12,
        "l1_banks": 64,
        "mcpu": "tt-wh",
        "mcpu_tensix": "tt-wh-tensix",
    },
    "blackhole": {
        "define": "ARCH_BLACKHOLE",
        "prefix": "blackhole",
        "dram_banks": 8,
        "l1_banks": 140,
        "mcpu": "tt-bh",
        "mcpu_tensix": "tt-bh-tensix",
    },
}

# Calls that never touch compute/LLK state.  Everything else that cannot be
# resolved inside the device headers is reported as an analysis hole instead of
# guessed at.
TRANSPARENT_PREFIXES = (
    "cb_",
    "noc_",
    "get_arg_",
    "get_common_arg_",
    "get_compile_time_arg_",
    "get_named_compile_time_arg_",
    "tile_regs_",
    "dprint",
    "DPRINT",
    "waypoint",
    "WAYPOINT",
    "DeviceZone",
    "DeviceTimestamped",
    "SCOPED_TRACE",
    "llk_assert",
    "LLK_ASSERT",
    "ASSERT",
    "experimental::",
)
TRANSPARENT_EXACT = {
    "get_arg_val",
    "get_arg_addr",
    "get_common_arg_val",
    "get_compile_time_arg_val",
    "get_named_compile_time_arg_val",
    "tile_regs_acquire",
    "tile_regs_commit",
    "tile_regs_wait",
    "tile_regs_release",
    "tile_regs_release",
    "tile_regs_dummy",
    "cb_wait_front",
    "cb_pop_front",
    "cb_reserve_back",
    "cb_push_back",
}

# Paths whose definitions are in the analysis surface.  The checker follows
# calls into these and stops at a rule-table function.
SURFACE_MARKERS = (
    "/tt_metal/hw/inc/api/compute/",
    "/tt_metal/hw/ckernels/",
    "/tt_metal/tt-llk/",
    "/ttnn/cpp/ttnn/kernel_lib/",
)

# These names are LLK API entry points, not implementation helpers.  We stop at
# them whether or not a rule-table entry exists, so an unmodelled LLK call is an
# explicit hole instead of silently walking into the hardware layer.
LLK_API_PREFIX = "llk_"
ASSERT_MARKER = "compute_api_order_llk_assert"


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MatchSpec:
    template: tuple[tuple[int, int], ...] = ()
    args: tuple[tuple[int, int], ...] = ()


@dataclasses.dataclass(frozen=True)
class Transition:
    init_fn: str
    execute_fns: tuple[str, ...]
    uninit_fns: tuple[str, ...]
    match: MatchSpec
    architectures: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class FormatOperands:
    """Which execute arguments feed hardware SrcA / SrcB.

    Most unpack operations feed arg0 -> SrcA and arg1 -> SrcB.  Matmul feeds
    arg0 -> SrcB and arg1 -> SrcA, so a format reconfiguration in natural
    order leaves the unpacker's format state on the wrong source (#39199).
    """

    srca: Optional[int] = None
    srcb: Optional[int] = None


@dataclasses.dataclass
class OperationRule:
    id: str
    thread: str
    exu: str
    transitions: tuple[Transition, ...]
    requires_uninit: bool = False
    invalidated_by: tuple[str, ...] = ()
    sanitizer_operation: Optional[str] = None
    citation: str = ""
    additive: bool = False  # SFPU state accumulates instead of seating one op
    descend: bool = False  # compute-level rule: also follow the body
    format_operands: Optional[FormatOperands] = None


@dataclasses.dataclass(frozen=True)
class ExtraEvent:
    function: str
    kind: str
    op_id: str
    match: MatchSpec
    architectures: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class SequenceRule:
    """A postcondition between a trigger init and another operation's init.

    The checker validates the condition after the trigger's body has been
    followed, so it sees the initializations the compute/LLK helper performs
    on the caller's behalf.  ``require_args`` maps a trigger argument index to
    a required-init argument index; both are compared as canonical values.
    """

    id: str
    trigger: str
    thread: str
    require_op: str
    require_args: tuple[tuple[int, int], ...] = ()
    message: str = ""
    citation: str = ""
    architectures: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class AssertRule:
    id: str
    macro: str
    severity: str = "error"
    message: str = ""
    citation: str = ""
    architectures: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class BalanceRule:
    """A stateful window/credit balance rule for DST or circular buffers."""

    id: str
    kind: str  # dst_window | cb_credit
    thread: str
    open_fns: tuple[str, ...] = ()
    close_fns: tuple[str, ...] = ()
    credit_fns: tuple[str, ...] = ()
    consume_fns: tuple[str, ...] = ()
    message: str = ""
    citation: str = ""
    architectures: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class SfpuWriter:
    function: str
    resources: tuple[str, ...]
    architectures: tuple[str, ...] = ()
    except_functions: tuple[str, ...] = ()
    unless_template: tuple[tuple[int, int], ...] = ()
    scope: str = ""


@dataclasses.dataclass(frozen=True)
class SfpuRequirement:
    function: str
    resources: tuple[str, ...]
    owner_mode: str = "op-init"  # op-init | allowed | forbidden
    owners: tuple[str, ...] = ()
    allow_unowned: bool = False
    architectures: tuple[str, ...] = ()
    message: str = ""
    citation: str = ""


@dataclasses.dataclass
class SfpuStateRules:
    resources: dict[str, str] = dataclasses.field(default_factory=dict)
    writers: tuple[SfpuWriter, ...] = ()
    requirements: tuple[SfpuRequirement, ...] = ()
    functions: frozenset = frozenset()

    def writers_for(self, function: str, template: tuple, arch: str) -> list[SfpuWriter]:
        out = []
        for w in self.writers:
            if w.architectures and arch not in w.architectures:
                continue
            if w.scope == "sfpu" and function not in self.functions:
                continue
            if not fnmatch.fnmatchcase(function, w.function):
                continue
            if any(fnmatch.fnmatchcase(function, pat) for pat in w.except_functions):
                continue
            skip = False
            for idx, value in w.unless_template:
                if idx < len(template) and template[idx][0] == "int" and template[idx][1] == value:
                    skip = True
                    break
            if skip:
                continue
            out.append(w)
        return out

    def requirements_for(self, function: str, arch: str) -> list[SfpuRequirement]:
        return [
            r
            for r in self.requirements
            if fnmatch.fnmatchcase(function, r.function)
            and (not r.architectures or arch in r.architectures)
        ]


@dataclasses.dataclass
class RuleTable:
    operations: dict[str, OperationRule]
    init_by_function: dict[str, list[tuple[OperationRule, Transition]]]
    execute_by_function: dict[str, list[tuple[OperationRule, Transition]]]
    uninit_by_function: dict[str, list[tuple[OperationRule, Transition]]]
    extra_events: dict[str, list[ExtraEvent]]
    invalidators: dict[str, set[str]]  # function -> exu names
    deprecated_init_apis: set[str]
    sfpu_groups: dict[str, OperationRule]
    sequence_rules: dict[str, list[SequenceRule]] = dataclasses.field(default_factory=dict)
    assertion_rules: tuple[AssertRule, ...] = ()
    balance_rules: tuple[BalanceRule, ...] = ()
    sfpu_state_rules: SfpuStateRules = dataclasses.field(default_factory=SfpuStateRules)

    @classmethod
    def load(cls, arch: Optional[str]) -> "RuleTable":
        raw = yaml.safe_load(RULES_PATH.read_text())
        sfpu_raw = yaml.safe_load(SFPU_RULES_PATH.read_text()) if SFPU_RULES_PATH.exists() else {}

        ops: dict[str, OperationRule] = {}
        init_by: dict[str, list] = collections.defaultdict(list)
        execute_by: dict[str, list] = collections.defaultdict(list)
        uninit_by: dict[str, list] = collections.defaultdict(list)
        extra_events: dict[str, list[ExtraEvent]] = collections.defaultdict(list)
        invalidators: dict[str, set[str]] = collections.defaultdict(set)

        for entry in raw.get("operations", []):
            architectures = set(entry.get("architectures", []))
            if arch and architectures and arch not in architectures:
                continue
            transitions = []
            for tr in entry.get("transitions", []):
                tr_arches = tuple(tr.get("architectures", ()))
                if arch and tr_arches and arch not in tr_arches:
                    continue
                match_raw = tr.get("match") or {}
                match = MatchSpec(
                    template=tuple(tuple(x) for x in match_raw.get("template", ())),
                    args=tuple(tuple(x) for x in match_raw.get("args", ())),
                )
                transitions.append(
                    Transition(
                        init_fn=tr["init"],
                        execute_fns=tuple(tr.get("execute", ())),
                        uninit_fns=tuple(tr.get("uninit", ())),
                        match=match,
                        architectures=tr_arches,
                    )
                )
            if not transitions:
                continue
            invalidated_by = []
            for item in entry.get("invalidated_by", ()) or ():
                if isinstance(item, str):
                    invalidated_by.append(item)
                elif isinstance(item, dict):
                    fn = item.get("function")
                    arches = tuple(item.get("architectures", ()))
                    if fn and (not arch or not arches or arch in arches):
                        invalidated_by.append(fn)
            format_raw = entry.get("format_operands")
            format_operands = None
            if isinstance(format_raw, dict):
                format_operands = FormatOperands(
                    srca=format_raw.get("srca"),
                    srcb=format_raw.get("srcb"),
                )
            op = OperationRule(
                id=entry["id"],
                thread=entry["thread"],
                exu=entry["exu"],
                transitions=tuple(transitions),
                requires_uninit=bool(entry.get("requires_uninit", False)),
                invalidated_by=tuple(invalidated_by),
                sanitizer_operation=entry.get("sanitizer_operation"),
                citation=entry.get("citation", ""),
                descend=bool(entry.get("descend", False)),
                additive=bool(entry.get("additive", False)),
                format_operands=format_operands,
            )
            ops[op.id] = op
            for tr in op.transitions:
                init_by[tr.init_fn].append((op, tr))
                for fn in tr.execute_fns:
                    execute_by[fn].append((op, tr))
                for fn in tr.uninit_fns:
                    uninit_by[fn].append((op, tr))

        for ev in raw.get("extra_events", []):
            ev_arches = tuple(ev.get("architectures", ()))
            if arch and ev_arches and arch not in ev_arches:
                continue
            match_raw = ev.get("match") or {}
            extra_events[ev["function"]].append(
                ExtraEvent(
                    function=ev["function"],
                    kind=ev["kind"],
                    op_id=ev["op"],
                    match=MatchSpec(
                        template=tuple(tuple(x) for x in match_raw.get("template", ())),
                        args=tuple(tuple(x) for x in match_raw.get("args", ())),
                    ),
                    architectures=ev_arches,
                )
            )

        for inv in raw.get("invalidators", []):
            for fn in inv.get("functions", ()):
                invalidators[fn].add(inv["exu"])

        sequence_rules: dict[str, list[SequenceRule]] = collections.defaultdict(list)
        for entry in raw.get("sequence_rules", []):
            arches = tuple(entry.get("architectures", ()))
            if arch and arches and arch not in arches:
                continue
            rule = SequenceRule(
                id=entry["id"],
                trigger=entry["trigger"],
                thread=entry["thread"],
                require_op=entry["require_init"],
                require_args=tuple(tuple(x) for x in entry.get("require_args", ())),
                message=entry.get("message", ""),
                citation=entry.get("citation", ""),
                architectures=arches,
            )
            sequence_rules[rule.trigger].append(rule)

        sfpu_groups: dict[str, OperationRule] = {}
        sfpu_entries = list(sfpu_raw.get("sfpu_groups", ())) + list(raw.get("sfpu_extra_groups", ()))
        for idx, entry in enumerate(sfpu_entries):
            op = OperationRule(
                id=entry["id"],
                thread="MATH",
                exu="Sfpu",
                transitions=tuple(
                    Transition(
                        init_fn=init,
                        execute_fns=tuple(entry.get("execute", ())),
                        uninit_fns=tuple(entry.get("uninit", ())),
                        match=MatchSpec(),
                    )
                    for init in entry.get("init", ())
                ),
                requires_uninit=False,
                citation=entry.get("citation", ""),
                additive=True,
            )
            # One rule per execute function so execute lookup is unambiguous even
            # when two groups share an init (they do not today, but keep it safe).
            for tr in op.transitions:
                init_by[tr.init_fn].append((op, tr))
                for fn in tr.execute_fns:
                    execute_by[fn].append((op, tr))
                for fn in tr.uninit_fns:
                    uninit_by[fn].append((op, tr))
            sfpu_groups[op.id] = op

        # Low-level SFPU macro functors that directly implement a compute-API
        # operation without a wrapper call in the AST (the wrapper names are
        # already covered by the generated SFpu groups above).
        for alias, op_id in (("calculate_binop_with_scalar", "sfpu.binop_with_scalar_tile"),):
            op = sfpu_groups.get(op_id)
            if op is not None and alias not in execute_by:
                for tr in op.transitions:
                    execute_by[alias].append((op, tr))

        assertion_rules = []
        for entry in raw.get("assertion_rules", ()) or ():
            arches = tuple(entry.get("architectures", ()))
            if arch and arches and arch not in arches:
                continue
            assertion_rules.append(
                AssertRule(
                    id=entry["id"],
                    macro=entry.get("macro", "LLK_ASSERT"),
                    severity=entry.get("severity", "error"),
                    message=entry.get("message", ""),
                    citation=entry.get("citation", ""),
                    architectures=arches,
                )
            )

        balance_rules = []
        for entry in raw.get("balance_rules", ()) or ():
            arches = tuple(entry.get("architectures", ()))
            if arch and arches and arch not in arches:
                continue
            balance_rules.append(
                BalanceRule(
                    id=entry["id"],
                    kind=entry["kind"],
                    thread=entry["thread"],
                    open_fns=tuple(entry.get("open", ())),
                    close_fns=tuple(entry.get("close", ())),
                    credit_fns=tuple(entry.get("credit", ())),
                    consume_fns=tuple(entry.get("consume", ())),
                    message=entry.get("message", ""),
                    citation=entry.get("citation", ""),
                    architectures=arches,
                )
            )

        sfpu_state_raw = raw.get("sfpu_state_rules") or {}
        writers = []
        for entry in sfpu_state_raw.get("writers", ()) or ():
            writers.append(
                SfpuWriter(
                    function=entry["function"],
                    resources=tuple(entry.get("resources", ())),
                    architectures=tuple(entry.get("architectures", ())),
                    except_functions=tuple(entry.get("except_functions", ())),
                    unless_template=tuple(tuple(x) for x in entry.get("unless_template", ())),
                    scope=entry.get("scope", ""),
                )
            )
        requirements = []
        for entry in sfpu_state_raw.get("requirements", ()) or ():
            requirements.append(
                SfpuRequirement(
                    function=entry["function"],
                    resources=tuple(entry.get("resources", ())),
                    owner_mode=entry.get("owner", "op-init"),
                    owners=tuple(entry.get("owners", ())),
                    allow_unowned=bool(entry.get("allow_unowned", False)),
                    architectures=tuple(entry.get("architectures", ())),
                    message=entry.get("message", ""),
                    citation=entry.get("citation", ""),
                )
            )
        scope_functions = set(sfpu_state_raw.get("functions", ()) or ())
        for op in sfpu_groups.values():
            for tr in op.transitions:
                scope_functions.add(tr.init_fn)
                scope_functions.update(tr.execute_fns)
        for entry in raw.get("sfpu_extra_groups", ()) or ():
            scope_functions.update(entry.get("init", ()) or ())
            scope_functions.update(entry.get("execute", ()) or ())
        sfpu_state_rules = SfpuStateRules(
            resources=dict(sfpu_state_raw.get("resources", {}) or {}),
            writers=tuple(writers),
            requirements=tuple(requirements),
            functions=frozenset(scope_functions),
        )

        return cls(
            operations=ops,
            init_by_function=dict(init_by),
            execute_by_function=dict(execute_by),
            uninit_by_function=dict(uninit_by),
            extra_events=dict(extra_events),
            invalidators=dict(invalidators),
            deprecated_init_apis=set(raw.get("deprecated_init_apis", ()) or ()),
            sfpu_groups=sfpu_groups,
            sequence_rules=dict(sequence_rules),
            assertion_rules=tuple(assertion_rules),
            balance_rules=tuple(balance_rules),
            sfpu_state_rules=sfpu_state_rules,
        )


# ---------------------------------------------------------------------------
# Finding
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Finding:
    rule: str
    severity: str
    file: str
    line: int
    column: int
    thread: str
    arch: str
    message: str
    op: str = ""
    earlier: Optional[str] = None
    citation: str = ""
    detail: dict = dataclasses.field(default_factory=dict)

    def as_json(self) -> dict:
        d = dataclasses.asdict(self)
        for key in ("earlier", "citation"):
            if not d[key]:
                d.pop(key)
        if not d["detail"]:
            d.pop("detail")
        return d

    def __str__(self) -> str:
        loc = f"{self.file}:{self.line}:{self.column}"
        extra = f" [{self.thread}/{self.arch}]" if self.thread or self.arch else ""
        msg = self.message
        if self.earlier:
            msg += f" (earlier call: {self.earlier})"
        return f"{loc}: {self.severity}: {msg} [{self.rule}]{extra}"


# ---------------------------------------------------------------------------
# Lightweight constant evaluation / canonicalisation over libclang cursors
# ---------------------------------------------------------------------------

_INT_RE = re.compile(r"^(0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+)([uUlL]*)$")

_BINARY_OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a // b if b else None,
    "%": lambda a, b: a % b if b else None,
    "<<": lambda a, b: a << b if 0 <= b < 64 else None,
    ">>": lambda a, b: a >> b if 0 <= b < 64 else None,
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "^": lambda a, b: a ^ b,
    "&&": lambda a, b: int(bool(a) and bool(b)),
    "||": lambda a, b: int(bool(a) or bool(b)),
    "==": lambda a, b: int(a == b),
    "!=": lambda a, b: int(a != b),
    "<": lambda a, b: int(a < b),
    "<=": lambda a, b: int(a <= b),
    ">": lambda a, b: int(a > b),
    ">=": lambda a, b: int(a >= b),
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _is_primary(text: str) -> bool:
    """True for a canonical expression that needs no outer parentheses."""
    if text.startswith("#"):
        return True
    if re.fullmatch(r"[A-Za-z_]\w*", text):
        return True
    if re.fullmatch(r"[A-Za-z_]\w*\(.*\)", text):
        return True
    if re.fullmatch(r"[0-9]+", text):
        return True
    return False


def _decl_is_const(decl) -> bool:
    """True for a const/constexpr variable declaration.

    Macro-expanded AST nodes can include the whole macro invocation's tokens,
    so inspect the declaration type and only the prefix tokens before the
    variable name; scanning the entire token list would misclassify a mutable
    macro local as const and recursively expand its canonical text.
    """
    try:
        if decl.type.is_const_qualified():
            return True
    except Exception:
        pass
    name = decl.spelling
    prefix = []
    try:
        for token in decl.get_tokens():
            spelling = token.spelling
            if spelling == name or spelling == "=":
                break
            prefix.append(spelling)
    except Exception:
        return False
    text = "".join(prefix)
    return "constexpr" in text or re.search(r"\bconst\b", text) is not None


def _decl_is_global_bool_guard(decl) -> bool:
    """True for a namespace-scope inline/static bool with a literal initializer.

    Phase-wrapper startup guards use `inline bool g_started = false;` so the
    first call performs full startup and later calls only reconfigure.  Folding
    the initial value is enough to select the first-call startup path; the
    declaration is intentionally not treated as const elsewhere in the TU.
    """
    if _kind(decl) != ci.CursorKind.VAR_DECL:
        return False
    try:
        if decl.type.spelling != "bool":
            return False
    except Exception:
        return False
    parent = getattr(decl, "semantic_parent", None)
    parent_kind = _kind(parent) if parent is not None else None
    if parent_kind not in (ci.CursorKind.NAMESPACE, ci.CursorKind.TRANSLATION_UNIT):
        return False
    tokens = [t.spelling for t in decl.get_tokens()]
    if "inline" not in tokens and "static" not in tokens:
        return False
    return "true" in tokens or "false" in tokens


def _strip_outer_parens(text: str) -> str:
    """Strip balanced parentheses that wrap the whole canonical expression."""
    while len(text) >= 2 and text[0] == "(" and text[-1] == ")":
        depth = 0
        for i, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(text) - 1:
                    return text
        text = text[1:-1]
    return text


class ExprEval:
    """A small integer constant evaluator for kernel argument expressions."""

    def __init__(self):
        self._const_cache: dict[str, Optional[int]] = {}
        self._active: set[str] = set()
        # Bindings for the constexpr function currently being folded.  This is
        # deliberately separate from Canonicalizer's text bindings: these are
        # integer values, not canonical source text.
        self._fn_frames: list[dict[str, Optional[int]]] = []
        self._fn_active: set = set()
        self.lookup = None  # set to Canonicalizer.lookup

    def eval(self, cursor: "ci.Cursor") -> Optional[int]:
        kind = _kind(cursor)
        try:
            if kind == ci.CursorKind.INTEGER_LITERAL:
                spelling = (cursor.spelling or "").strip()
                if not spelling:
                    # libclang can leave the spelling empty for a literal
                    # produced by macro expansion and include unrelated
                    # subsequent tokens in get_tokens(); the first token is the
                    # literal spelling.
                    tokens = list(cursor.get_tokens())
                    spelling = tokens[0].spelling if tokens else ""
                m = _INT_RE.match(spelling)
                if not m:
                    return None
                return int(m.group(1), 0)
            if kind == ci.CursorKind.CHARACTER_LITERAL:
                tokens = "".join(t.spelling for t in cursor.get_tokens())
                try:
                    return ord(tokens.strip("'"))
                except Exception:
                    return None
            if kind == ci.CursorKind.CXX_BOOL_LITERAL_EXPR:
                tokens = "".join(t.spelling for t in cursor.get_tokens())
                return 1 if tokens == "true" else 0
            if kind == ci.CursorKind.DECL_REF_EXPR:
                ref_name = cursor.spelling or "".join(t.spelling for t in cursor.get_tokens())
                for frame in reversed(self._fn_frames):
                    if ref_name in frame:
                        return frame[ref_name]
                decl = cursor.referenced
                if self.lookup is not None:
                    bound = self.lookup(ref_name)
                    if bound and bound.startswith("#"):
                        try:
                            return int(bound[1:])
                        except ValueError:
                            return None
                return self._eval_decl(decl)
            if kind == ci.CursorKind.ARRAY_SUBSCRIPT_EXPR:
                return self._eval_subscript(cursor)
            if kind == ci.CursorKind.CALL_EXPR:
                return self._eval_call(cursor)
            if kind in (
                ci.CursorKind.PAREN_EXPR,
                ci.CursorKind.CXX_STATIC_CAST_EXPR,
                ci.CursorKind.CXX_REINTERPRET_CAST_EXPR,
                ci.CursorKind.CXX_CONST_CAST_EXPR,
                ci.CursorKind.CXX_DYNAMIC_CAST_EXPR,
                ci.CursorKind.CXX_FUNCTIONAL_CAST_EXPR,
                ci.CursorKind.CSTYLE_CAST_EXPR,
                ci.CursorKind.UNEXPOSED_EXPR,
            ):
                for child in cursor.get_children():
                    value = self.eval(child)
                    if value is not None:
                        return value
                return None
            if kind == ci.CursorKind.UNARY_OPERATOR:
                tokens = [t.spelling for t in cursor.get_tokens()]
                children = list(cursor.get_children())
                if not children:
                    return None
                value = self.eval(children[0])
                if value is None:
                    return None
                if "-" in tokens:
                    return -value
                if "~" in tokens:
                    return ~value
                if "!" in tokens:
                    return int(not value)
                if "+" in tokens:
                    return value
                return None
            if kind == ci.CursorKind.BINARY_OPERATOR:
                children = list(cursor.get_children())
                if len(children) < 2:
                    return None
                left = self.eval(children[0])
                right = self.eval(children[1])
                if left is None or right is None:
                    return None
                op = self._operator_token(cursor, children)
                fn = _BINARY_OPS.get(op)
                if fn is None:
                    return None
                return fn(left, right)
            if kind == ci.CursorKind.CONDITIONAL_OPERATOR:
                children = list(cursor.get_children())
                if len(children) != 3:
                    return None
                cond = self.eval(children[0])
                if cond is None:
                    return None
                return self.eval(children[1] if cond else children[2])
        except Exception:
            return None
        return None

    def _operator_token(self, cursor, children) -> str:
        spelling = (cursor.spelling or "").strip()
        if spelling in _BINARY_OPS:
            return spelling
        try:
            tokens = [t.spelling for t in cursor.get_tokens()]
            if len(children) >= 2:
                ltoks = [t.spelling for t in children[0].get_tokens()]
                rtoks = [t.spelling for t in children[1].get_tokens()]
                if (
                    ltoks
                    and rtoks
                    and len(tokens) >= len(ltoks) + len(rtoks)
                    and tokens[: len(ltoks)] == ltoks
                    and tokens[-len(rtoks) :] == rtoks
                ):
                    op = "".join(tokens[len(ltoks) : len(tokens) - len(rtoks)])
                    if op in _BINARY_OPS:
                        return op
        except Exception:
            pass
        try:
            lhs_end = children[0].extent.end.offset
            rhs_start = children[1].extent.start.offset
            text = ""
            for tok in cursor.get_tokens():
                off = tok.extent.start.offset
                if lhs_end <= off <= rhs_start:
                    text += tok.spelling
            for op in ("<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+", "-", "*", "/", "%", "&", "|", "^", "<", ">"):
                if op in text:
                    return op
        except Exception:
            pass
        return ""

    def _eval_decl(self, decl) -> Optional[int]:
        if decl is None:
            return None
        if _kind(decl) == ci.CursorKind.ENUM_CONSTANT_DECL:
            try:
                return int(decl.enum_value)
            except Exception:
                return None
        if _kind(decl) != ci.CursorKind.VAR_DECL:
            return None
        key = decl.get_usr() or f"{decl.location.file}:{decl.location.line}:{decl.spelling}"
        local = self._is_function_local(decl)
        if not local and key in self._const_cache:
            return self._const_cache[key]
        if key in self._active:
            return None
        self._active.add(key)
        value = None
        try:
            if _decl_is_const(decl) or _decl_is_global_bool_guard(decl):
                for child in decl.get_children():
                    if _kind(child) in (
                        ci.CursorKind.TYPE_REF,
                        ci.CursorKind.TEMPLATE_REF,
                        ci.CursorKind.NAMESPACE_REF,
                    ):
                        continue
                    value = self.eval(child)
                    if value is not None:
                        break
        finally:
            self._active.discard(key)
        # A local constexpr can depend on template parameters, so its value is
        # per-instantiation and must not be cached by declaration identity.
        if not local:
            self._const_cache[key] = value
        return value

    @staticmethod
    def _is_function_local(decl) -> bool:
        function_kinds = {
            getattr(ci.CursorKind, name)
            for name in (
                "FUNCTION_DECL",
                "FUNCTION_TEMPLATE",
                "CXX_METHOD",
                "CONSTRUCTOR",
                "DESTRUCTOR",
                "LAMBDA_EXPR",
            )
            if hasattr(ci.CursorKind, name)
        }
        parent = getattr(decl, "semantic_parent", None)
        while parent is not None:
            if _kind(parent) in function_kinds:
                return True
            parent = getattr(parent, "semantic_parent", None)
        return False

    def _eval_subscript(self, cursor) -> Optional[int]:
        children = list(cursor.get_children())
        if len(children) < 2:
            return None
        index = self.eval(children[1])
        if index is None:
            return None
        base = children[0]
        while base is not None and _kind(base) in (
            ci.CursorKind.PAREN_EXPR,
            ci.CursorKind.UNEXPOSED_EXPR,
        ):
            base = next(iter(base.get_children()), None)
        decl = base.referenced if base is not None and _kind(base) == ci.CursorKind.DECL_REF_EXPR else None
        if decl is None or _kind(decl) != ci.CursorKind.VAR_DECL:
            return None
        initializer = next(
            (c for c in decl.get_children() if _kind(c) == ci.CursorKind.INIT_LIST_EXPR),
            None,
        )
        if initializer is None:
            return None
        elements = list(initializer.get_children())
        if 0 <= index < len(elements):
            return self.eval(elements[index])
        return None

    def _eval_call(self, cursor) -> Optional[int]:
        """Fold a call to a constexpr function with compile-time-known arguments.

        The checker analyses template definitions, where libclang cannot fold an
        expression itself (the type is dependent).  A small statement
        interpreter over the function body is enough for the helper predicates
        used by the compute kernel library (``if constexpr`` plus ``return``).
        """
        ref = cursor.referenced
        callee_expr = next(
            (c for c in cursor.get_children() if _kind(c) == ci.CursorKind.DECL_REF_EXPR),
            None,
        )
        if ref is None and callee_expr is not None:
            ref = callee_expr.referenced
        if ref is None or _kind(ref) not in (
            ci.CursorKind.FUNCTION_DECL,
            ci.CursorKind.FUNCTION_TEMPLATE,
            ci.CursorKind.CXX_METHOD,
        ):
            return None
        head = []
        for token in ref.get_tokens():
            if token.spelling == "{":
                break
            head.append(token.spelling)
        if "constexpr" not in head:
            return None
        body = next((c for c in ref.get_children() if _kind(c) == ci.CursorKind.COMPOUND_STMT), None)
        if body is None:
            return None
        tparams = [
            c.spelling
            for c in ref.get_children()
            if _kind(c)
            in (
                ci.CursorKind.TEMPLATE_TYPE_PARAMETER,
                ci.CursorKind.TEMPLATE_NON_TYPE_PARAMETER,
                getattr(ci.CursorKind, "TEMPLATE_TEMPLATE_PARAMETER", ci.CursorKind.UNEXPOSED_DECL),
            )
        ]
        targs = []
        if callee_expr is not None:
            targs = [
                c
                for c in callee_expr.get_children()
                if _kind(c) != getattr(ci.CursorKind, "OVERLOADED_DECL_REF", ci.CursorKind.UNEXPOSED_DECL)
            ]
        bindings: dict[str, Optional[int]] = {}
        for name, arg in zip(tparams, targs):
            value = self.eval(arg)
            if value is None:
                return None
            bindings[name] = value
        params = [c for c in ref.get_children() if _kind(c) == ci.CursorKind.PARM_DECL]
        for param, arg in zip(params, cursor.get_arguments()):
            value = self.eval(arg)
            if value is None:
                return None
            bindings[param.spelling] = value
        key = (ref.get_usr(), tuple(bindings.get(name) for name in tparams))
        if key in self._fn_active:
            return None
        self._fn_active.add(key)
        self._fn_frames.append(bindings)
        try:
            value, returned = self._eval_constexpr_stmt(body)
            return value if returned else None
        finally:
            self._fn_frames.pop()
            self._fn_active.discard(key)

    def _eval_constexpr_stmt(self, cursor) -> tuple[Optional[int], bool]:
        kind = _kind(cursor)
        if kind == ci.CursorKind.COMPOUND_STMT:
            for child in cursor.get_children():
                value, returned = self._eval_constexpr_stmt(child)
                if returned:
                    return value, True
            return None, False
        if kind == ci.CursorKind.DECL_STMT:
            for child in cursor.get_children():
                if _kind(child) != ci.CursorKind.VAR_DECL:
                    continue
                if not _decl_is_const(child):
                    continue
                initializer = next(
                    (
                        c
                        for c in child.get_children()
                        if _kind(c)
                        not in (
                            ci.CursorKind.TYPE_REF,
                            ci.CursorKind.TEMPLATE_REF,
                            ci.CursorKind.NAMESPACE_REF,
                        )
                    ),
                    None,
                )
                if initializer is not None and self._fn_frames:
                    self._fn_frames[-1][child.spelling] = self.eval(initializer)
            return None, False
        if kind == ci.CursorKind.IF_STMT:
            children = list(cursor.get_children())
            if not children:
                return None, False
            condition = self.eval(children[0])
            if condition is None:
                return None, False
            branch = children[1] if condition else (children[2] if len(children) > 2 else None)
            if branch is None:
                return None, False
            return self._eval_constexpr_stmt(branch)
        if kind == ci.CursorKind.RETURN_STMT:
            expression = next(iter(cursor.get_children()), None)
            return (self.eval(expression) if expression is not None else None), True
        return None, False


class Canonicalizer:
    """Canonical expression text plus a stack of parameter/local bindings."""

    def __init__(self, evaluator: ExprEval):
        self.eval = evaluator
        self.frames: list[dict[str, Optional[str]]] = []
        # Parallel bindings preserving operand identity across compile-time
        # argument folding.  Synthetic discovery compile-time args all fold to
        # 1, so distinct CB operands such as get_compile_time_arg_val(6) and
        # (7) would otherwise both become "#1" in format checks.
        self.format_frames: list[dict[str, Optional[str]]] = []
        self._text_cache: dict[tuple, str] = {}

    def push(
        self,
        bindings: Optional[dict[str, Optional[str]]] = None,
        format_bindings: Optional[dict[str, Optional[str]]] = None,
    ):
        self.frames.append(bindings or {})
        self.format_frames.append(format_bindings or {})

    def pop(self):
        self.frames.pop()
        self.format_frames.pop()

    def bind(self, name: str, value: Optional[str]):
        if self.frames:
            self.frames[-1][name] = value

    def bind_format(self, name: str, value: Optional[str]):
        if self.format_frames:
            self.format_frames[-1][name] = value

    def lookup(self, name: str) -> Optional[str]:
        for frame in reversed(self.frames):
            if name in frame:
                return frame[name]
        return None

    def lookup_format(self, name: str) -> Optional[str]:
        for frame in reversed(self.format_frames):
            if name in frame:
                return frame[name]
        return None

    def format_identity(self, cursor: "ci.Cursor") -> Optional[str]:
        """Stable identity of an operand expression, preserving compile-time arg index."""
        try:
            kind = _kind(cursor)
            while kind in (
                ci.CursorKind.PAREN_EXPR,
                ci.CursorKind.UNEXPOSED_EXPR,
                ci.CursorKind.CXX_STATIC_CAST_EXPR,
                ci.CursorKind.CXX_FUNCTIONAL_CAST_EXPR,
                ci.CursorKind.CSTYLE_CAST_EXPR,
            ):
                children = list(cursor.get_children())
                if len(children) != 1:
                    break
                cursor = children[0]
                kind = _kind(cursor)
            if kind == ci.CursorKind.DECL_REF_EXPR:
                name = cursor.spelling or ""
                bound = self.lookup_format(name)
                if bound is not None:
                    return bound
                decl = cursor.referenced
                if decl is not None:
                    decl_kind = _kind(decl)
                    if decl_kind == ci.CursorKind.ENUM_CONSTANT_DECL:
                        value = self.eval.eval(decl)
                        if value is not None:
                            return f"#{value}"
                    elif decl_kind == ci.CursorKind.VAR_DECL and _decl_is_const(decl):
                        initializer = next(
                            (
                                c
                                for c in decl.get_children()
                                if _kind(c)
                                not in (
                                    ci.CursorKind.TYPE_REF,
                                    ci.CursorKind.TEMPLATE_REF,
                                    ci.CursorKind.NAMESPACE_REF,
                                )
                            ),
                            None,
                        )
                        if initializer is not None:
                            ident = self.format_identity(initializer)
                            if ident is not None:
                                return ident
                value = self.eval.eval(cursor)
                if value is not None:
                    return f"#{value}"
                return self.text(cursor) or None
            if kind == ci.CursorKind.CALL_EXPR:
                ref = cursor.referenced
                fname = ref.spelling if ref is not None else ""
                if fname in ("get_compile_time_arg_val", "get_named_compile_time_arg_val"):
                    identities = []
                    for arg in cursor.get_arguments():
                        ident = self.format_identity(arg)
                        if ident is None:
                            canon, _ = self.canonical(arg)
                            ident = canon
                        identities.append(ident)
                    return f"{fname}({','.join(identities)})"
                value = self.eval.eval(cursor)
                if value is not None:
                    return f"#{value}"
                canon, _ = self.canonical(cursor)
                return canon
            if kind == ci.CursorKind.CONDITIONAL_OPERATOR:
                children = list(cursor.get_children())
                if len(children) == 3:
                    condition = self.eval.eval(children[0])
                    if condition is not None:
                        return self.format_identity(children[1] if condition else children[2])
            value = self.eval.eval(cursor)
            if value is not None:
                return f"#{value}"
            canon, _ = self.canonical(cursor)
            return canon
        except Exception:
            try:
                canon, _ = self.canonical(cursor)
                return canon
            except Exception:
                return None

    def text(self, cursor: "ci.Cursor") -> str:
        # Parameter/local substitutions depend on the active frames, so the
        # same header AST node can render differently at different call sites.
        frame_key = tuple(
            tuple(sorted((name, "" if value is None else value) for name, value in frame.items()))
            for frame in self.frames
        )
        raw = " ".join(t.spelling for t in cursor.get_tokens())
        if not raw.strip():
            # Function-like macro expansions can yield cursors whose libclang
            # token stream is empty (e.g. get_compile_time_arg_val(0) expands
            # to get_ct_arg<0>()).  Fall back to the original source slice so
            # distinct operands do not all collapse to an empty string.
            loc_file = cursor.location.file
            extent = cursor.extent
            if loc_file is not None and extent.start.offset < extent.end.offset:
                try:
                    data = Path(loc_file.name).read_bytes()
                    raw = data[extent.start.offset : extent.end.offset].decode("utf-8", "replace")
                except OSError:
                    raw = cursor.spelling or ""
            else:
                raw = cursor.spelling or ""
        raw = _norm(raw)
        # Macro-expanded argument cursors can share an extent; include the raw
        # spelling so two distinct operands never alias in the cache.
        key = (
            cursor.location.file.name if cursor.location.file else "",
            cursor.extent.start.offset,
            cursor.extent.end.offset,
            raw,
            frame_key,
        )
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        if len(self._text_cache) > 50000:
            self._text_cache.clear()
        # Substitute bound parameter/local names token-wise.  The substitution
        # values are themselves canonical text, so a helper called from two
        # sites compares equal exactly when the caller expressions are equal.
        tokens = re.findall(r"[A-Za-z_]\w*|[0-9]+|[^A-Za-z_0-9]+", raw)
        out = []
        for tok in tokens:
            if re.fullmatch(r"[A-Za-z_]\w*", tok):
                repl = self.lookup(tok)
                if repl is not None:
                    out.append(repl if _is_primary(repl) else f"({repl})")
                    continue
            out.append(tok)
        text = _norm("".join(out))
        self._text_cache[key] = text
        return text

    def canonical(self, cursor: "ci.Cursor") -> tuple[str, Optional[int]]:
        value = self.eval.eval(cursor)
        if value is not None:
            return f"#{value}", value
        # Fold a conditional whose condition is known even when the selected
        # operand is a symbolic CB/operand id rather than an integer.  This is
        # the common SrcOrder::Reverse / template-parameter case in the
        # compute API wrappers.
        node = cursor
        while _kind(node) in (
            ci.CursorKind.PAREN_EXPR,
            ci.CursorKind.UNEXPOSED_EXPR,
            ci.CursorKind.CXX_STATIC_CAST_EXPR,
            ci.CursorKind.CXX_FUNCTIONAL_CAST_EXPR,
            ci.CursorKind.CSTYLE_CAST_EXPR,
        ):
            children = list(node.get_children())
            if len(children) != 1:
                break
            node = children[0]
        if _kind(node) == ci.CursorKind.CONDITIONAL_OPERATOR:
            children = list(node.get_children())
            if len(children) == 3:
                condition = self.eval.eval(children[0])
                if condition is not None:
                    return self.canonical(children[1] if condition else children[2])
        return self.text(cursor), None


# ---------------------------------------------------------------------------
# Analyzer state
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class InitRecord:
    op_id: str
    init_fn: str
    file: str
    line: int
    column: int
    thread: str
    template: tuple
    args: tuple[str, ...]
    arg_values: tuple[Optional[int], ...] = ()
    unknown: bool = False
    invalidated_by: Optional[tuple[str, int]] = None
    generation: int = 0

    @property
    def site(self) -> str:
        return f"{self.file}:{self.line}"

    def clone(self) -> "InitRecord":
        return dataclasses.replace(self)


@dataclasses.dataclass
class FormatRecord:
    """Last unpack format reconfiguration (which operands sit on SrcA/SrcB)."""

    function: str
    file: str
    line: int
    column: int
    srca: Optional[str] = None
    srcb: Optional[str] = None

    @property
    def site(self) -> str:
        return f"{self.file}:{self.line}"

    def clone(self) -> "FormatRecord":
        return dataclasses.replace(self)


@dataclasses.dataclass
class WindowOpen:
    """An open DST acquire/wait window recorded at a kernel call site."""

    function: str
    file: str
    line: int
    column: int
    unknown: bool = False

    @property
    def site(self) -> str:
        return f"{self.file}:{self.line}"

    def clone(self) -> "WindowOpen":
        return dataclasses.replace(self)


@dataclasses.dataclass
class ResourceOwner:
    """The call that most recently wrote a shared SFPU register/address-mode state."""

    function: str
    file: str
    line: int
    column: int
    unknown: bool = False

    @property
    def site(self) -> str:
        return f"{self.file}:{self.line}"

    def clone(self) -> "ResourceOwner":
        return dataclasses.replace(self)


@dataclasses.dataclass
class State:
    seated: dict[str, Optional[InitRecord]] = dataclasses.field(default_factory=dict)
    armed: dict[str, InitRecord] = dataclasses.field(default_factory=dict)
    sfpu: dict[str, list[InitRecord]] = dataclasses.field(default_factory=dict)
    format: Optional[FormatRecord] = None
    unknown: bool = False
    dst_windows: dict[str, Optional[WindowOpen]] = dataclasses.field(default_factory=dict)
    cb_balances: dict[tuple[str, Optional[int]], Optional[int]] = dataclasses.field(default_factory=dict)
    cb_unknown_all: set[str] = dataclasses.field(default_factory=set)
    resources: dict[str, ResourceOwner] = dataclasses.field(default_factory=dict)

    def clone(self) -> "State":
        return State(
            seated={k: (v.clone() if v else None) for k, v in self.seated.items()},
            armed={k: v.clone() for k, v in self.armed.items()},
            sfpu={k: [r.clone() for r in v] for k, v in self.sfpu.items()},
            format=self.format.clone() if self.format is not None else None,
            unknown=self.unknown,
            dst_windows={k: (v.clone() if v else None) for k, v in self.dst_windows.items()},
            cb_balances=dict(self.cb_balances),
            cb_unknown_all=set(self.cb_unknown_all),
            resources={k: v.clone() for k, v in self.resources.items()},
        )


@dataclasses.dataclass
class LoopInfo:
    variables: set[str]
    call_depth: int
    key: tuple = ()
    conditional_depth: int = 0
    warned: set = dataclasses.field(default_factory=set)
    dst_touched: set = dataclasses.field(default_factory=set)
    dst_conditional: set = dataclasses.field(default_factory=set)
    cb_rules_touched: set = dataclasses.field(default_factory=set)
    dst_events: list = dataclasses.field(default_factory=list)
    raw_pack_wait: bool = False
    parse_error: bool = False


@dataclasses.dataclass
class Flow:
    NORMAL = "normal"
    BREAK = "break"
    CONTINUE = "continue"
    RETURN = "return"


class Scope:
    """A function invocation in the inlined call stack."""

    def __init__(self, cursor, name: str):
        self.cursor = cursor
        self.name = name
        self.locals: dict[str, Optional[str]] = {}


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------


class Analyzer:
    def __init__(self, args: list[str], thread: str, arch: str, table: RuleTable, source: str):
        self.thread = thread
        self.arch = arch
        self.table = table
        self.source = source
        self.evaluator = ExprEval()
        self.canon = Canonicalizer(self.evaluator)
        self.evaluator.lookup = self.canon.lookup
        self.findings: list[Finding] = []
        self._finding_keys: set = set()
        self._function_cache: dict[tuple, object] = {}
        self._call_stack: list[tuple[str, tuple]] = []
        self._template_params_cache: dict[str, list[str]] = {}
        self._loop_stack: list[LoopInfo] = []
        # Operation ids initialized on some path inside a loop (including via a
        # conditional init guard).  Kept across analyze_paths() runs so a path
        # that skips a loop-carried init does not re-report missing-init when
        # another path through the same loop initializes it.
        self._loop_cond_inits: dict[tuple, list] = collections.defaultdict(list)
        self._exit_states: list[State] = []
        self._entry_name = ""
        self._diagnostic_count = 0
        self.unknown_fallback_calls = 0
        self.unknown_fallback_reasons: collections.Counter = collections.Counter()
        self._forced_conditions: dict[str, bool] = {}
        self._discovered_conditions: set[str] = set()
        self._condition_files: dict[str, str] = {}
        self._site_stack: list[tuple[str, int, int]] = []
        self._init_generation = 0
        self.inactive_lines: set[int] = set()
        self._in_loop_repeat = False
        self._if_guards: list[Optional[str]] = []
        self._loop_dep_vars: set[str] = set()
        self._assigned_vars: set[str] = set()
        self.visited_source_lines: set[int] = set()
        try:
            self._source_resolved = str(Path(source).resolve())
        except Exception:
            self._source_resolved = source

        index = ci.Index.create()
        self.tu = index.parse(
            source,
            args=args,
            options=ci.TranslationUnit.PARSE_NONE,
        )
        self.parse_errors = [d for d in self.tu.diagnostics if d.severity >= ci.Diagnostic.Error]
        self._source_parse_error_lines: set[int] = set()
        for diag in self.parse_errors:
            try:
                loc = diag.location
                if loc.file and str(Path(loc.file.name).resolve()) == self._source_resolved:
                    self._source_parse_error_lines.add(loc.line)
            except Exception:
                pass
        self._entry_cache = None
        self._entry_resolved = False

    # -- diagnostics -----------------------------------------------------

    def _add(self, finding: Finding):
        key = (finding.rule, finding.file, finding.line, finding.thread, finding.op, finding.message)
        if key in self._finding_keys:
            return
        self._finding_keys.add(key)
        self.findings.append(finding)

    def _mark_unknown(self, state: State, reason: str):
        state.unknown = True
        self.unknown_fallback_calls += 1
        self.unknown_fallback_reasons[reason] += 1

    def _loc(self, cursor) -> tuple[str, int, int]:
        loc = cursor.location
        file = loc.file.name if loc.file else self.source
        try:
            file = str(Path(file).resolve())
        except Exception:
            pass
        return file, loc.line, loc.column

    # -- entry points ----------------------------------------------------

    def find_entry(self):
        if self._entry_resolved:
            return self._entry_cache
        candidates = []
        tt_kernel_names = self._tt_kernel_names()

        def visit(cursor):
            if _kind(cursor) == ci.CursorKind.FUNCTION_DECL and cursor.is_definition():
                name = cursor.spelling
                if name == "kernel_main":
                    candidates.append((0, cursor))
                elif name in tt_kernel_names:
                    candidates.append((1, cursor))
            for child in cursor.get_children():
                visit(child)

        visit(self.tu.cursor)
        self._entry_resolved = True
        if not candidates:
            self._entry_cache = None
            return None
        candidates.sort(key=lambda x: x[0])
        self._entry_cache = candidates[0][1]
        return self._entry_cache

    def _tt_kernel_names(self) -> set[str]:
        try:
            text = Path(self.source).read_text(errors="replace")
        except Exception:
            return set()
        names = set()
        for m in re.finditer(r"\bTT_KERNEL\b", text):
            tail = text[m.end() : m.end() + 500]
            m2 = re.search(r"\b([A-Za-z_]\w*)\s*\(", tail)
            if m2:
                names.add(m2.group(1))
        return names

    def analyze_paths(self, max_paths: int = 24) -> None:
        """Enumerate correlated runtime conditions (bounded) and union findings.

        A single merge at an `if` loses the correlation between two `if (x == 0)`
        statements: the first initializes an engine on one path, the second runs the
        operation on the same path.  Rather than a full path-sensitive CFG, rerun the
        walk with each discovered condition forced both ways.  The condition text is
        the key, so repeated `if (step == 0)` sites stay consistent.  The number of
        runs is capped; paths beyond the cap are reported as a coverage note.
        """
        max_paths = max(1, max_paths)
        assignments = [{}]
        seen = set()
        runs = 0
        while assignments and runs < max_paths:
            # Prefer paths that only constrain kernel-source conditions, and
            # among those prefer fewer forced conditions (single flips before
            # pairs).  Header-only configuration branches are still explored
            # after kernel condition combinations when the path budget allows.
            assignments.sort(
                key=lambda forced: (
                    sum(
                        1
                        for c in forced
                        if self._condition_files.get(c, "") != self._source_resolved
                    ),
                    len(forced),
                    tuple(sorted(forced.items())),
                )
            )
            forced = assignments.pop(0)
            key = tuple(sorted(forced.items()))
            if key in seen:
                continue
            seen.add(key)
            self._forced_conditions = forced
            self._discovered_conditions = set()
            self._exit_states = []
            self.analyze_one()
            runs += 1
            new_conditions = [c for c in self._discovered_conditions if c not in forced]
            # Prefer conditions written in the kernel source: library-header
            # conditions are usually independent configuration branches, while
            # the kernel's own conditions correlate init/operation pairs.
            new_conditions.sort(key=lambda c: (self._condition_files.get(c, "") != self._source_resolved, c))
            for cond in new_conditions:
                new_forced = dict(forced)
                new_forced[cond] = False
                assignments.append(new_forced)
        self._forced_conditions = {}

    def analyze_one(self) -> None:
        entry = self.find_entry()
        if entry is None:
            return
        self._assigned_vars = set()
        self._entry_name = entry.spelling
        state = State()
        state = self._run_function(entry, state, top_level=True)
        for exit_state in self._exit_states or [state]:
            if exit_state.unknown:
                continue
            self._check_balance_exit(exit_state)
            for op_id, record in exit_state.armed.items():
                op = self.table.operations.get(op_id)
                if op is None or not op.requires_uninit:
                    continue
                file, line, col = self._loc(entry)
                self._add(
                    Finding(
                        rule="missing-uninit",
                        severity="error",
                        file=record.file,
                        line=record.line,
                        column=record.column,
                        thread=self.thread,
                        arch=self.arch,
                        op=op_id,
                        message=(
                            f"{op_id} init is never paired with a required uninit "
                            f"({', '.join(self._uninit_names(op)) or 'no uninit API'})"
                        ),
                        earlier=f"{record.site} ({record.init_fn})",
                        citation=op.citation,
                    )
                )

    def _uninit_names(self, op: OperationRule) -> list[str]:
        return sorted({fn for tr in op.transitions for fn in tr.uninit_fns})

    # -- call graph / interpretation ------------------------------------

    def _surface_file(self, path: str) -> bool:
        p = path.replace(os.sep, "/")
        if any(marker in p for marker in SURFACE_MARKERS):
            return True
        try:
            return Path(path).resolve().parent == Path(self.source).resolve().parent
        except Exception:
            return False

    def _is_rule_function(self, name: str) -> bool:
        return (
            name in self.table.init_by_function
            or name in self.table.execute_by_function
            or name in self.table.uninit_by_function
            or name in self.table.extra_events
            or name in self.table.invalidators
        )

    def _resolve_body(self, ref):
        if ref is None:
            return None
        if ref.is_definition():
            return ref
        try:
            d = ref.get_definition()
        except Exception:
            d = None
        return d if d is not None and d.is_definition() else None

    def _call_key(self, ref) -> tuple:
        vals = []
        try:
            n = ref.get_num_template_arguments()
        except Exception:
            n = -1
        if n and n > 0:
            for i in range(n):
                kind = _template_arg_kind(ref, i)
                if kind == ci.TemplateArgumentKind.INTEGRAL:
                    vals.append(("int", ref.get_template_argument_unsigned_value(i)))
                elif kind == ci.TemplateArgumentKind.TYPE:
                    vals.append(("type", ref.get_template_argument_type(i).spelling))
                else:
                    vals.append(("other", str(kind)))
        return (ref.get_usr() or ref.spelling, tuple(vals))

    def _template_param_names(self, body) -> list[str]:
        usr = body.get_usr() or f"{body.location.file}:{body.location.line}"
        if usr in self._template_params_cache:
            return self._template_params_cache[usr]
        names: list[str] = []
        try:
            path = Path(body.location.file.name)
            text = path.read_text(errors="replace")
            start = max(0, body.location.offset - 3000)
            head = text[start : body.location.offset]
            idx = head.rfind("template")
            if idx >= 0:
                lt = head.find("<", idx)
                if lt >= 0:
                    depth = 0
                    end = None
                    for j in range(lt, len(head)):
                        c = head[j]
                        if c == "<":
                            depth += 1
                        elif c == ">":
                            depth -= 1
                            if depth == 0:
                                end = j
                                break
                    if end is not None:
                        raw = head[lt + 1 : end]
                        depth = 0
                        piece = ""
                        for c in raw + ",":
                            if c in "<([":
                                depth += 1
                            elif c in ">)]":
                                depth -= 1
                            if c == "," and depth == 0:
                                m = re.findall(r"[A-Za-z_]\w*", piece.split("=")[0])
                                if m:
                                    names.append(m[-1])
                                piece = ""
                            else:
                                piece += c
        except Exception:
            names = []
        self._template_params_cache[usr] = names
        return names

    def _run_function(
        self,
        body,
        state: State,
        top_level: bool = False,
        bindings: Optional[dict] = None,
        format_bindings: Optional[dict] = None,
    ) -> State:
        key = self._call_key(body)
        if key in self._call_stack:
            self._mark_unknown(state, "recursive-call")
            return state
        self._call_stack.append(key)
        self.canon.push(dict(bindings or {}), dict(format_bindings or {}))
        try:
            compound = next(
                (c for c in body.get_children() if _kind(c) == ci.CursorKind.COMPOUND_STMT), None
            )
            if compound is not None:
                exit_state, flow = self._walk_stmt(compound, state)
                if flow == Flow.RETURN:
                    state = exit_state
                else:
                    state = exit_state
            return state
        finally:
            self.canon.pop()
            self._call_stack.pop()

    def _walk_expr(self, cursor, state: State) -> State:
        kind = _kind(cursor)
        if kind == ci.CursorKind.BINARY_OPERATOR:
            op_spelling = cursor.spelling or ""
            if op_spelling in (
                "=",
                "+=",
                "-=",
                "*=",
                "/=",
                "%=",
                "&=",
                "|=",
                "^=",
                "<<=",
                ">>=",
            ):
                children = list(cursor.get_children())
                if children and _kind(children[0]) == ci.CursorKind.DECL_REF_EXPR:
                    if children[0].spelling:
                        self._assigned_vars.add(children[0].spelling)
        if kind == ci.CursorKind.UNEXPOSED_EXPR:
            unresolved = self._unresolved_call_name(cursor)
            if unresolved and self._is_balance_event_name(unresolved):
                self._apply_balance_event(unresolved, cursor, state)
                return state
            if unresolved and not any(unresolved.startswith(p) for p in TRANSPARENT_PREFIXES):
                # An unresolved template/overload call in the kernel itself can
                # perform CB waits or pops inside a helper (e.g.
                # compute_kernel_lib::reduce).  Header-only unresolved helper
                # calls (format/geometry accessors, SFINAE helpers) do not own
                # CB credits, so scope this conservatism to kernel source.
                loc_file = cursor.location.file.name if cursor.location.file else ""
                if loc_file and self._is_kernel_file(loc_file):
                    for rule in self._balance_rules_for_thread():
                        if rule.kind == "cb_credit":
                            state.cb_unknown_all.add(rule.id)
                            state.cb_balances[(rule.id, None)] = None
        if kind in (ci.CursorKind.CALL_EXPR, ci.CursorKind.CALL_EXPR):
            ref = cursor.referenced
            if ref is not None and ref.spelling == ASSERT_MARKER:
                return self._handle_assert_call(cursor, state)
            args = list(cursor.get_arguments())
            arg_set = {id(a) for a in args}
            for child in cursor.get_children():
                if id(child) in arg_set:
                    continue
                if _kind(child) in (
                    ci.CursorKind.DECL_REF_EXPR,
                    ci.CursorKind.MEMBER_REF_EXPR,
                    ci.CursorKind.UNEXPOSED_EXPR,
                ):
                    # Callee expression: no ordering side effects worth modelling.
                    if _kind(child) != ci.CursorKind.UNEXPOSED_EXPR:
                        continue
                state = self._walk_expr(child, state)
            for a in args:
                state = self._walk_expr(a, state)
            return self._handle_call(cursor, state)
        # Do not descend into lambda bodies as part of expression evaluation;
        # a lambda is a separate function and is handled when called.
        if kind == ci.CursorKind.LAMBDA_EXPR:
            return state
        for child in cursor.get_children():
            if _kind(child) in (
                ci.CursorKind.COMPOUND_STMT,
                ci.CursorKind.IF_STMT,
                ci.CursorKind.FOR_STMT,
                ci.CursorKind.WHILE_STMT,
                ci.CursorKind.DO_STMT,
                ci.CursorKind.SWITCH_STMT,
            ):
                state = self._walk_stmt(child, state)[0]
            elif _kind(child) in (ci.CursorKind.CALL_EXPR, ci.CursorKind.CALL_EXPR):
                state = self._walk_expr(child, state)
            else:
                state = self._walk_expr(child, state)
        return state

    def _constant_condition(self, cursor) -> Optional[int]:
        value = self.evaluator.eval(cursor)
        if value is not None:
            return value
        # Clang wraps an `if constexpr` condition in a ConstantExpr whose
        # libclang spelling is the underlying expression; the evaluated value is
        # the single bool child.
        for child in cursor.get_children():
            if _kind(child) == ci.CursorKind.CXX_BOOL_LITERAL_EXPR:
                return self.evaluator.eval(child)
        return None

    def _record_raw_pack_wait(self, file: str, line: int, col: int, name: str = "raw_packer_wait"):
        if self.thread != "PACK" or not self._loop_stack:
            return
        for rule in self._balance_rules_for_thread():
            if rule.kind == "dst_window":
                info = self._loop_stack[-1]
                info.dst_events.append((rule.id, "raw_wait", name, file, line, col))
                if info.conditional_depth > 0:
                    info.dst_conditional.add(rule.id)

    def _expr_references_names(self, cursor, names: set[str]) -> bool:
        if cursor is None or not names:
            return False
        for node in self._descendant_cursors(cursor):
            if _kind(node) == ci.CursorKind.DECL_REF_EXPR and node.spelling in names:
                return True
        return False

    def _expr_references_loop_dep(self, cursor) -> bool:
        return self._expr_references_names(cursor, self._loop_dep_vars)

    def _loop_can_repeat(self, cond_child, loop_vars: set[str]) -> bool:
        if cond_child is None:
            return False
        frame = self.canon.frames[-1] if self.canon.frames else None
        saved = {}
        if frame is not None:
            for name in loop_vars:
                saved[name] = frame.get(name, _MISSING)
                frame[name] = "#1"
        try:
            value = self._constant_condition(cond_child)
        finally:
            if frame is not None:
                for name, prev in saved.items():
                    if prev is _MISSING:
                        frame.pop(name, None)
                    else:
                        frame[name] = prev
        return value is None or value != 0

    def _record_inactive_branch(self, cursor):
        try:
            start = cursor.extent.start
            end = cursor.extent.end
            src = str(Path(self.source).resolve())
        except Exception:
            return
        if not start.file or not end.file:
            return
        try:
            start_file = str(Path(start.file.name).resolve())
            end_file = str(Path(end.file.name).resolve())
        except Exception:
            return
        if start_file != src or end_file != src:
            return
        for line in range(start.line, end.line + 1):
            if line > 0:
                self.inactive_lines.add(line)

    def _condition_uses_loop_local(self, cond, info: LoopInfo) -> bool:
        if cond is None:
            return False
        try:
            loop_file, start_off, end_off = info.key
        except Exception:
            return False
        try:
            loop_file = str(Path(loop_file).resolve())
        except Exception:
            pass
        for node in self._descendant_cursors(cond):
            if _kind(node) != ci.CursorKind.DECL_REF_EXPR:
                continue
            decl = node.referenced
            if decl is None:
                continue
            loc = decl.location
            if not loc.file:
                continue
            try:
                df = str(Path(loc.file.name).resolve())
            except Exception:
                continue
            if df != loop_file:
                continue
            try:
                off = decl.extent.start.offset
            except Exception:
                off = loc.offset
            if start_off <= off <= end_off:
                return True
        return False

    @staticmethod
    def _init_record_key(record: InitRecord):
        return (
            record.op_id,
            record.init_fn,
            record.template,
            record.args,
            record.arg_values,
            record.unknown,
            record.invalidated_by,
        )

    def _init_state_changed(self, before: State, after: State) -> bool:
        if set(before.seated) != set(after.seated):
            return True
        for exu in set(before.seated) | set(after.seated):
            ra = before.seated.get(exu)
            rb = after.seated.get(exu)
            if (ra is None) != (rb is None):
                return True
            if ra is not None and rb is not None and self._init_record_key(ra) != self._init_record_key(rb):
                return True
        if set(before.sfpu) != set(after.sfpu):
            return True
        for op_id in set(before.sfpu) | set(after.sfpu):
            la = before.sfpu.get(op_id, [])
            lb = after.sfpu.get(op_id, [])
            if len(la) != len(lb):
                return True
            if any(self._init_record_key(a) != self._init_record_key(b) for a, b in zip(la, lb)):
                return True
        return False

    def _walk_stmt(self, cursor, state: State) -> tuple[State, str]:
        kind = _kind(cursor)

        if kind == ci.CursorKind.COMPOUND_STMT:
            for child in cursor.get_children():
                state, flow = self._walk_stmt(child, state)
                if flow != Flow.NORMAL:
                    return state, flow
            return state, Flow.NORMAL

        if kind == ci.CursorKind.DECL_STMT:
            for child in cursor.get_children():
                if _kind(child) == ci.CursorKind.VAR_DECL:
                    init = next(
                        (
                            c
                            for c in child.get_children()
                            if _kind(c)
                            not in (
                                ci.CursorKind.TYPE_REF,
                                ci.CursorKind.TEMPLATE_REF,
                                ci.CursorKind.NAMESPACE_REF,
                            )
                        ),
                        None,
                    )
                    if init is not None:
                        state = self._walk_expr(init, state)
                        canon, value = self.canon.canonical(init)
                        is_const = _decl_is_const(child)
                        self.canon.bind(child.spelling, canon if is_const else None)
                        self.canon.bind_format(
                            child.spelling,
                            self.canon.format_identity(init) if is_const else None,
                        )
                        if self._loop_dep_vars and self._expr_references_loop_dep(init):
                            self._loop_dep_vars.add(child.spelling)
                    else:
                        self.canon.bind(child.spelling, None)
                        self.canon.bind_format(child.spelling, None)
                else:
                    state = self._walk_expr(child, state)
            return state, Flow.NORMAL

        if kind == ci.CursorKind.IF_STMT:
            children = list(cursor.get_children())
            if not children:
                return state, Flow.NORMAL
            cond = children[0]
            state = self._walk_expr(cond, state)
            cond_value = self._constant_condition(cond)
            const_cond_value = cond_value
            cond_key = None
            if cond_value is None:
                cond_key = self.canon.text(cond)
                if self._expr_references_loop_dep(cond) or self._expr_references_names(
                    cond, self._assigned_vars
                ):
                    # A condition derived from a loop induction variable or
                    # from a variable assigned earlier on this path cannot be
                    # forced independently without modeling the assignment.
                    cond_value = 1
                elif cond_key in self._forced_conditions:
                    cond_value = 1 if self._forced_conditions[cond_key] else 0
                else:
                    self._discovered_conditions.add(cond_key)
                    loc = cond.location
                    cond_file = loc.file.name if loc.file else ""
                    try:
                        if cond_file:
                            cond_file = str(Path(cond_file).resolve())
                    except Exception:
                        pass
                    self._condition_files.setdefault(cond_key, cond_file)
                    # Explore one path per run; analyze_paths() reruns with the
                    # condition forced false to cover the other branch.
                    cond_value = 1
            for info in self._loop_stack:
                info.conditional_depth += 1
            try:
                if cond_value is not None:
                    branch = children[1] if cond_value else (children[2] if len(children) > 2 else None)
                    if const_cond_value is not None:
                        skipped = (
                            children[2]
                            if cond_value and len(children) > 2
                            else (children[1] if not cond_value else None)
                        )
                        if skipped is not None:
                            self._record_inactive_branch(skipped)
                    if branch is None:
                        return state, Flow.NORMAL
                    if cond_key is not None:
                        self._if_guards.append((cond_key, cond))
                        try:
                            return self._walk_stmt(branch, state)
                        finally:
                            self._if_guards.pop()
                    return self._walk_stmt(branch, state)
                then_state = state.clone()
                else_state = state.clone()
                flow_then = Flow.NORMAL
                flow_else = Flow.NORMAL
                if len(children) > 1:
                    then_state, flow_then = self._walk_stmt(children[1], then_state)
                if len(children) > 2:
                    else_state, flow_else = self._walk_stmt(children[2], else_state)
                merged = self._merge(then_state, else_state)
                if flow_then != Flow.NORMAL and flow_then == flow_else:
                    return merged, flow_then
                return merged, Flow.NORMAL
            finally:
                for info in self._loop_stack:
                    info.conditional_depth -= 1

        if kind == ci.CursorKind.DO_STMT:
            # `do { ... } while (0)` is the idiomatic statement-macro wrapper;
            # its body runs exactly once and is not a repeating loop.  Flatten
            # it so DST events stay in the enclosing loop and no synthetic
            # iteration scope is validated.
            children = list(cursor.get_children())
            if len(children) >= 2 and self._constant_condition(children[1]) == 0:
                body = children[0]
                state, flow = self._walk_stmt(body, state)
                if flow == Flow.RETURN:
                    return state, flow
                state = self._walk_expr(children[1], state)
                return state, Flow.NORMAL

        if kind in (ci.CursorKind.FOR_STMT, ci.CursorKind.WHILE_STMT, ci.CursorKind.DO_STMT, ci.CursorKind.CXX_FOR_RANGE_STMT):
            return self._walk_loop(cursor, state)

        if kind == ci.CursorKind.SWITCH_STMT:
            children = list(cursor.get_children())
            if not children:
                return state, Flow.NORMAL
            state = self._walk_expr(children[0], state)
            body = children[1] if len(children) > 1 else None
            if body is None:
                return state, Flow.NORMAL
            cases = [c for c in body.get_children() if _kind(c) in (ci.CursorKind.CASE_STMT, ci.CursorKind.DEFAULT_STMT)]
            if not cases:
                return self._walk_stmt(body, state)
            merged = None
            for case in cases:
                case_state = state.clone()
                card = list(case.get_children())
                if card:
                    case_state = self._walk_expr(card[0], case_state)
                for child in card[1:]:
                    case_state, _ = self._walk_stmt(child, case_state)
                merged = case_state if merged is None else self._merge(merged, case_state)
            return (merged or state), Flow.NORMAL

        if kind == ci.CursorKind.RETURN_STMT:
            for child in cursor.get_children():
                state = self._walk_expr(child, state)
            if len(self._call_stack) == 1:
                self._exit_states.append(state.clone())
            return state, Flow.RETURN

        if kind == ci.CursorKind.BREAK_STMT:
            return state, Flow.BREAK
        if kind == ci.CursorKind.CONTINUE_STMT:
            return state, Flow.CONTINUE

        if kind in (
            ci.CursorKind.CASE_STMT,
            ci.CursorKind.DEFAULT_STMT,
            ci.CursorKind.LABEL_STMT,
            ci.CursorKind.CXX_TRY_STMT,
            ci.CursorKind.CXX_CATCH_STMT,
            ci.CursorKind.NULL_STMT,
        ):
            for child in cursor.get_children():
                kind_c = _kind(child)
                if kind_c in (
                    ci.CursorKind.COMPOUND_STMT,
                    ci.CursorKind.IF_STMT,
                    ci.CursorKind.FOR_STMT,
                    ci.CursorKind.WHILE_STMT,
                    ci.CursorKind.DO_STMT,
                    ci.CursorKind.SWITCH_STMT,
                    ci.CursorKind.RETURN_STMT,
                    ci.CursorKind.DECL_STMT,
                ):
                    state, flow = self._walk_stmt(child, state)
                    if flow != Flow.NORMAL:
                        return state, flow
                else:
                    state = self._walk_expr(child, state)
            return state, Flow.NORMAL

        # Expression statement and anything else with children.
        if kind in (ci.CursorKind.GOTO_STMT,):
            return state, Flow.NORMAL
        return self._walk_expr(cursor, state), Flow.NORMAL

    def _walk_loop(self, cursor, state: State) -> tuple[State, str]:
        children = list(cursor.get_children())
        kind = _kind(cursor)
        loop_vars: set[str] = set()
        init_child = None
        cond_child = None
        inc_child = None
        body = None

        if kind == ci.CursorKind.FOR_STMT:
            rest = list(children)
            if rest and _kind(rest[0]) == ci.CursorKind.DECL_STMT:
                init_child = rest.pop(0)
                for d in init_child.get_children():
                    if _kind(d) == ci.CursorKind.VAR_DECL:
                        loop_vars.add(d.spelling)
            if rest and _kind(rest[0]) not in (ci.CursorKind.COMPOUND_STMT,):
                cond_child = rest.pop(0)
            if len(rest) > 1:
                inc_child = rest.pop(0)
            body = rest[-1] if rest else None
        elif kind == ci.CursorKind.WHILE_STMT:
            if children:
                cond_child = children[0]
            body = children[1] if len(children) > 1 else None
        elif kind == ci.CursorKind.DO_STMT:
            body = children[0] if children else None
            cond_child = children[1] if len(children) > 1 else None
        elif kind == ci.CursorKind.CXX_FOR_RANGE_STMT:
            if children:
                loop_vars.add(children[0].spelling)
            body = children[-1] if children else None

        entry = state.clone()
        if init_child is not None:
            state, _ = self._walk_stmt(init_child, state)
            # The induction variable's first-iteration value is known even
            # though the variable is mutable; bind it so `if (x == 0)` resolves.
            for decl in init_child.get_children():
                if _kind(decl) != ci.CursorKind.VAR_DECL:
                    continue
                initializer = next(
                    (
                        c
                        for c in decl.get_children()
                        if _kind(c)
                        not in (
                            ci.CursorKind.TYPE_REF,
                            ci.CursorKind.TEMPLATE_REF,
                            ci.CursorKind.NAMESPACE_REF,
                        )
                    ),
                    None,
                )
                if initializer is not None:
                    canon, _ = self.canon.canonical(initializer)
                    self.canon.bind(decl.spelling, canon)
                    self.canon.bind_format(decl.spelling, self.canon.format_identity(initializer) or canon)
        cond_value = None
        if cond_child is not None:
            state = self._walk_expr(cond_child, state)
            cond_value = self._constant_condition(cond_child)

        loc = cursor.location
        loop_key = (
            loc.file.name if loc.file else self.source,
            cursor.extent.start.offset,
            cursor.extent.end.offset,
        )
        info = LoopInfo(variables=loop_vars, call_depth=len(self._call_stack), key=loop_key)
        has_direct_raw_wait = False
        try:
            start_line = cursor.extent.start.line
            end_line = cursor.extent.end.line
        except Exception:
            start_line = end_line = 0
        if start_line:
            info.parse_error = any(
                start_line <= ln <= end_line for ln in self._source_parse_error_lines
            )
        if body is not None:
            try:
                body_tokens = {t.spelling for t in body.get_tokens()}
            except Exception:
                body_tokens = set()
            has_direct_raw_wait = (
                self.thread == "PACK"
                and "TTI_SEMWAIT" in body_tokens
                and "MATH_PACK" in body_tokens
            )
            for rule in self._balance_rules_for_thread():
                if rule.kind == "dst_window":
                    if body_tokens & set(rule.open_fns) or body_tokens & set(rule.close_fns):
                        info.dst_touched.add(rule.id)
                elif rule.kind == "cb_credit":
                    if body_tokens & set(rule.credit_fns) or body_tokens & set(rule.consume_fns):
                        info.cb_rules_touched.add(rule.id)
        body_entry = state.clone()
        dep_snapshot = set(self._loop_dep_vars)
        self._loop_dep_vars.update(loop_vars)
        clean_dst: set[str] = set()
        self._loop_stack.append(info)
        try:
            if has_direct_raw_wait:
                loc0 = cursor.location
                self._record_raw_pack_wait(
                    loc0.file.name if loc0.file else self.source,
                    loc0.line,
                    loc0.column,
                )
            if body is not None:
                body_state, _ = self._walk_stmt(body, state.clone())
                if inc_child is not None:
                    body_state = self._walk_expr(inc_child, body_state)
                if (
                    not self._in_loop_repeat
                    and self._loop_can_repeat(cond_child, loop_vars)
                    and self._init_state_changed(body_entry, body_state)
                ):
                    # Re-walk once from the end-of-iteration state to catch
                    # operations whose restore/init is needed on the next
                    # iteration (e.g. across a loop-carried state change).
                    frame = self.canon.frames[-1] if self.canon.frames else None
                    saved_bindings = {}
                    if frame is not None:
                        for name in loop_vars:
                            saved_bindings[name] = frame.get(name, _MISSING)
                            frame[name] = None
                    self._in_loop_repeat = True
                    try:
                        self._walk_stmt(body, body_state.clone())
                    finally:
                        self._in_loop_repeat = False
                        if frame is not None:
                            for name, prev in saved_bindings.items():
                                if prev is _MISSING:
                                    frame.pop(name, None)
                                else:
                                    frame[name] = prev
                if not self._in_loop_repeat and not state.unknown:
                    clean_dst = self._validate_loop_dst(info, body_entry)
        finally:
            self._loop_stack.pop()
            self._loop_dep_vars = dep_snapshot

        if cond_child is not None:
            state = self._walk_expr(cond_child, state)

        body_state = body_state if body is not None else state
        if kind == ci.CursorKind.DO_STMT:
            merged = body_state
        elif cond_value is not None and cond_value != 0:
            # A compile-time-true loop condition cannot take the zero-iteration
            # path; keeping the entry state would drop an init that is required
            # before a later operation (e.g. pack init before a fixed-trip loop).
            merged = body_state
        else:
            merged = self._merge(entry, body_state)
        # Loop-carried credits/windows are deliberately conservative: a wait or
        # acquire in one iteration can cover a pop/commit in the next, and a
        # skipped branch on the first iteration can later execute.  Mark any
        # balance state touched in the loop unknown after the loop instead of
        # reporting a false imbalance from a single-iteration path.
        for rule_id in info.dst_touched:
            if (
                rule_id in clean_dst
                and rule_id not in info.dst_conditional
                and body_entry.dst_windows.get(rule_id) is None
                and merged.dst_windows.get(rule_id) is None
            ):
                # Unconditional intra-iteration pairing starting and ending
                # closed leaves the loop closed; following loops can then be
                # validated instead of inheriting an unknown window.
                continue
            merged.dst_windows[rule_id] = WindowOpen("", "", 0, 0, unknown=True)
        for rule_id in info.cb_rules_touched:
            merged.cb_unknown_all.add(rule_id)
            merged.cb_balances[(rule_id, None)] = None
        return merged, Flow.NORMAL

    def _validate_loop_dst(self, info: LoopInfo, body_entry: State) -> set[str]:
        clean: set[str] = set()
        if not info.dst_events or info.parse_error:
            return clean
        rules_by_id = {}
        for rule in self._balance_rules_for_thread():
            if rule.kind == "dst_window":
                rules_by_id[rule.id] = rule
        by_rule = collections.defaultdict(list)
        for event in info.dst_events:
            by_rule[event[0]].append(event)
        for rule_id, events in by_rule.items():
            rule = rules_by_id.get(rule_id)
            if rule is None:
                continue
            entry_window = body_entry.dst_windows.get(rule_id)
            if entry_window is not None:
                # Outer-acquired or cross-iteration window: keep conservative.
                continue
            window = None
            virtual_credit = False
            had_error = False
            for _rid, kind, name, file, line, col in events:
                if kind == "raw_wait":
                    if window is None:
                        virtual_credit = True
                    continue
                if kind == "open":
                    if window is None:
                        window = WindowOpen(name, file, line, col)
                    elif not window.unknown:
                        had_error = True
                        close_names = ", ".join(rule.close_fns) or "a matching close"
                        self._add(
                            Finding(
                                rule=rule.id,
                                severity="error",
                                file=file,
                                line=line,
                                column=col,
                                thread=self.thread,
                                arch=self.arch,
                                op=name,
                                message=(
                                    f"'{name}' opens a DST window while '{window.function}' at "
                                    f"line {window.line} is still open in this loop iteration "
                                    f"(missing {close_names})"
                                ),
                                earlier=f"{window.site} ({window.function})",
                                citation=rule.citation,
                                detail={
                                    "balance": "dst_window",
                                    "event": "nested-open-in-loop",
                                    "close_functions": list(rule.close_fns),
                                },
                            )
                        )
                        window = WindowOpen(name, file, line, col, unknown=True)
                else:
                    if window is None:
                        if rule.thread == "PACK" and virtual_credit:
                            virtual_credit = False
                            continue
                        had_error = True
                        open_names = ", ".join(rule.open_fns) or "a matching open"
                        self._add(
                            Finding(
                                rule=rule.id,
                                severity="error",
                                file=file,
                                line=line,
                                column=col,
                                thread=self.thread,
                                arch=self.arch,
                                op=name,
                                message=(
                                    f"'{name}' closes a DST window with no preceding {open_names} "
                                    f"in this loop iteration"
                                ),
                                citation=rule.citation,
                                detail={
                                    "balance": "dst_window",
                                    "event": "unmatched-close-in-loop",
                                    "open_functions": list(rule.open_fns),
                                },
                            )
                        )
                    else:
                        window = None
            if window is not None and not window.unknown:
                had_error = True
                close_names = ", ".join(rule.close_fns) or "a matching close"
                self._add(
                    Finding(
                        rule=rule.id,
                        severity="error",
                        file=window.file,
                        line=window.line,
                        column=window.column,
                        thread=self.thread,
                        arch=self.arch,
                        op=window.function,
                        message=(
                            f"'{window.function}' leaves a DST window open at the end of a loop "
                            f"iteration (missing {close_names})"
                        ),
                        earlier=f"{window.site} ({window.function})",
                        citation=rule.citation,
                        detail={
                            "balance": "dst_window",
                            "event": "unclosed-in-loop",
                            "close_functions": list(rule.close_fns),
                        },
                    )
                )
            if not had_error and window is None:
                clean.add(rule_id)
        return clean

    def _merge(self, a: State, b: State) -> State:
        out = State()
        out.unknown = a.unknown or b.unknown
        if a.format is not None and b.format is not None:
            if (a.format.srca, a.format.srcb) == (b.format.srca, b.format.srcb):
                out.format = a.format.clone()
        elif a.format is None and b.format is None:
            out.format = None
        else:
            # One path has reconfigured formats and the other has not: the
            # state is unknown, never guess a mismatch.
            out.format = None
        for exu in ("Unpack", "Fpu", "Pack"):
            ra = a.seated.get(exu)
            rb = b.seated.get(exu)
            if ra is None or rb is None:
                out.seated[exu] = None
            elif ra.op_id != rb.op_id:
                out.seated[exu] = None
            else:
                rec = ra.clone()
                if ra.template != rb.template or ra.args != rb.args:
                    rec.unknown = True
                out.seated[exu] = rec
        out.armed = dict(a.armed)
        for op_id, rec in b.armed.items():
            if op_id in out.armed:
                merged = out.armed[op_id]
                if merged.template != rec.template or merged.args != rec.args:
                    merged = merged.clone()
                    merged.unknown = True
                    out.armed[op_id] = merged
            else:
                out.armed[op_id] = rec.clone()
        sfpu_ids = set(a.sfpu) & set(b.sfpu)
        for op_id in sfpu_ids:
            same = []
            for ra in a.sfpu[op_id]:
                for rb in b.sfpu[op_id]:
                    if ra.template == rb.template and ra.args == rb.args:
                        same.append(ra.clone())
                        break
            if same:
                out.sfpu[op_id] = same
        for rule_id in set(a.dst_windows) | set(b.dst_windows):
            wa = a.dst_windows.get(rule_id)
            wb = b.dst_windows.get(rule_id)
            if wa is None and wb is None:
                out.dst_windows[rule_id] = None
            elif (
                wa is not None
                and wb is not None
                and not wa.unknown
                and not wb.unknown
                and (wa.function, wa.file, wa.line, wa.column) == (wb.function, wb.file, wb.line, wb.column)
            ):
                out.dst_windows[rule_id] = wa.clone()
            else:
                base = wa or wb
                out.dst_windows[rule_id] = WindowOpen(
                    base.function if base else "", base.file if base else "", base.line if base else 0,
                    base.column if base else 0, unknown=True,
                )
        out.cb_unknown_all = set(a.cb_unknown_all) | set(b.cb_unknown_all)
        for key in set(a.cb_balances) | set(b.cb_balances):
            va = a.cb_balances.get(key, 0)
            vb = b.cb_balances.get(key, 0)
            if va == vb:
                out.cb_balances[key] = va
            else:
                out.cb_balances[key] = None
        for resource in set(a.resources) | set(b.resources):
            ra = a.resources.get(resource)
            rb = b.resources.get(resource)
            if (
                ra is not None
                and rb is not None
                and not ra.unknown
                and not rb.unknown
                and (ra.function, ra.file, ra.line, ra.column) == (rb.function, rb.file, rb.line, rb.column)
            ):
                out.resources[resource] = ra.clone()
            else:
                out.resources[resource] = ResourceOwner("", "", 0, 0, unknown=True)
        return out

    # -- rule application ------------------------------------------------

    def _template_args(self, ref) -> tuple:
        args = []
        try:
            n = ref.get_num_template_arguments()
        except Exception:
            n = -1
        for i in range(max(0, n)):
            kind = _template_arg_kind(ref, i)
            if kind == ci.TemplateArgumentKind.INTEGRAL:
                value = ref.get_template_argument_unsigned_value(i)
                if value is None:
                    value = ref.get_template_argument_value(i)
                args.append(("int", value))
            elif kind == ci.TemplateArgumentKind.TYPE:
                args.append(("type", ref.get_template_argument_type(i).spelling))
            else:
                args.append(("other", None))
        return tuple(args)

    def _canon_args(self, call, params) -> tuple[tuple[str, ...], tuple[Optional[int], ...]]:
        args = list(call.get_arguments())
        texts = []
        values = []
        for i, a in enumerate(args):
            canon, value = self.canon.canonical(a)
            if params is not None and i < len(params):
                texts.append(canon)
            else:
                texts.append(canon)
            values.append(value)
        return tuple(texts), tuple(values)

    def _is_kernel_file(self, file: str) -> bool:
        try:
            p = Path(file).resolve()
            src = Path(self.source).resolve()
        except Exception:
            return False
        return (
            p == src
            or p.parent == src.parent
            or "/kernels/" in p.as_posix()
            or "_kernels/" in p.as_posix()
        )

    def _handle_call(self, call, state: State) -> State:
        loc = call.location
        loc_file = loc.file.name if loc.file else ""
        try:
            if loc_file and str(Path(loc_file).resolve()) == self._source_resolved:
                self.visited_source_lines.add(loc.line)
        except Exception:
            pass
        pushed = False
        if len(self._call_stack) == 1 and loc_file and self._is_kernel_file(loc_file):
            self._site_stack.append((self._loc(call)[0], loc.line, loc.column, call))
            pushed = True
        try:
            ref = call.referenced
            name = ref.spelling if ref is not None else ""
            if (
                self.thread == "PACK"
                and name in ("llk_packer_wait_for_math_done", "_llk_packer_wait_for_math_done_")
            ):
                sf, sl, sc = self._record_site(call)
                self._record_raw_pack_wait(sf, sl, sc, name=name)
            if name and ref is not None and name != ASSERT_MARKER:
                self._apply_balance_event(name, call, state)
            new_state = self._handle_call_inner(call, state)
            if name and ref is not None and name != ASSERT_MARKER:
                self._check_sfpu_requirements(name, call, new_state)
                self._apply_sfpu_writes(name, call, new_state)
            return new_state
        finally:
            if pushed:
                self._site_stack.pop()

    def _handle_call_inner(self, call, state: State) -> State:
        ref = call.referenced
        if ref is None:
            # An unresolved *call* (e.g. a Blackhole-only helper compiled out on
            # Wormhole, or a macro/generated-argument declaration) may initialize
            # engine state; do not treat it as a no-op and guess downstream
            # findings.  Libclang also wraps some error expressions (e.g. a
            # condition beginning with '!') in CALL_EXPR with no reference; those
            # are not calls and must not poison the path state.
            tokens = [t.spelling for t in call.get_tokens()]
            if tokens and re.fullmatch(r"[A-Za-z_]\w*", tokens[0]) and "(" in tokens:
                self._mark_unknown(state, "unresolved-call")
            return state
        name = ref.spelling
        if not name:
            return state

        self._track_format_state(name, call, ref, state)

        if name == "_llk_math_eltwise_unary_sfpu_params_":
            args = list(call.get_arguments())
            if args:
                for node in self._descendant_cursors(args[0]):
                    if _kind(node) != ci.CursorKind.DECL_REF_EXPR:
                        continue
                    functor = node.spelling or ""
                    if self._entries_for(functor, self.table.execute_by_function):
                        self._apply_execute(functor, call, node.referenced or ref, state)
                        break

        # Deprecated functions are reported even when we stop at the rule table.
        # Init-style deprecations keep the historical ``deprecated-init`` rule;
        # every other deprecated call (e.g. acquire_dst/release_dst in
        # api/compute/reg_api.h) is a ``deprecated-api`` finding.  Both come
        # from the C++ declaration, so a new [[deprecated]] annotation is
        # covered without editing the rule table.
        if name in self.table.deprecated_init_apis or self._is_deprecated(ref):
            is_init = "_init" in name or name in self.table.init_by_function
            file, line, col = self._record_site(call)
            self._add(
                Finding(
                    rule="deprecated-init" if is_init else "deprecated-api",
                    severity="error",
                    file=file,
                    line=line,
                    column=col,
                    thread=self.thread,
                    arch=self.arch,
                    op=name,
                    message=(
                        f"deprecated init API '{name}' is used"
                        if is_init
                        else f"deprecated API '{name}' is used"
                    ),
                    citation="[[deprecated]] declaration or .github/deprecations.json",
                )
            )

        handled = False
        should_descend = False
        for op, _tr in self.table.init_by_function.get(name, ()):
            if op.descend:
                should_descend = True
        for op, _tr in self.table.execute_by_function.get(name, ()):
            if op.descend:
                should_descend = True
        for op, _tr in self.table.uninit_by_function.get(name, ()):
            if op.descend:
                should_descend = True
        if name in self.table.init_by_function:
            self._apply_init(name, call, ref, state)
            handled = True
        if name in self.table.execute_by_function:
            self._apply_execute(name, call, ref, state)
            handled = True
        if name in self.table.uninit_by_function:
            self._apply_uninit(name, call, ref, state)
            handled = True
        for ev in self.table.extra_events.get(name, ()):
            if ev.kind == "init":
                self._apply_extra_init(ev, call, ref, state)
            handled = True

        if name in self.table.invalidators:
            for exu in self.table.invalidators[name]:
                self._invalidate(exu, name, self._record_site(call), state)
            handled = True
            should_descend = True

        if handled and not should_descend:
            return state

        # Not a rule function.  Decide whether to follow it.
        if name in TRANSPARENT_EXACT or any(name.startswith(p) for p in TRANSPARENT_PREFIXES):
            return state

        body = self._resolve_body(ref)
        loc_file = ref.location.file.name if ref.location.file else ""
        in_surface = bool(loc_file) and self._surface_file(loc_file)
        is_llk_api = name.startswith(LLK_API_PREFIX) and in_surface

        if body is not None and in_surface:
            body_tokens = "".join(t.spelling for t in body.get_tokens())
            raw_pack_wait = (
                self.thread == "PACK"
                and "TTI_SEMWAIT" in body_tokens
                and "MATH_PACK" in body_tokens
            )
            if self.thread == "PACK" and not raw_pack_wait:
                try:
                    bfile = body.location.file.name if body.location.file else ""
                    if bfile:
                        blines = Path(bfile).read_text(errors="replace").splitlines()
                        s0 = max(1, body.extent.start.line)
                        e0 = min(len(blines), body.extent.end.line)
                        btext = "\n".join(blines[s0 - 1 : e0])
                        raw_pack_wait = "TTI_SEMWAIT" in btext and "MATH_PACK" in btext
                except Exception:
                    raw_pack_wait = False
            if raw_pack_wait:
                sf, sl, sc = self._record_site(call)
                self._record_raw_pack_wait(sf, sl, sc)
            if "/experimental/" in loc_file.replace("\\", "/") and "SAN_HOOK" in body_tokens and "unsupported" in body_tokens:
                # Experimental LLK APIs marked unsupported by the sanitizer can
                # reconfigure engine state outside the rule model (e.g.
                # llk_unpack_A_sdpa_init); treat the path state as unknown.
                self._mark_unknown(state, "experimental-unsupported")
                return state
            params = [c for c in body.get_children() if _kind(c) == ci.CursorKind.PARM_DECL]
            args = list(call.get_arguments())
            # libclang includes the implicit functor/lambda object as the first
            # argument of a C++ operator() call; it is not a function parameter.
            if ref.spelling == "operator()" and len(args) == len(params) + 1:
                args = args[1:]
            bindings: dict[str, Optional[str]] = {}

            # Non-type template parameters are compile-time values; binding them
            # makes `if constexpr (N == 1)` resolve to one branch instead of both.
            tparam_names = self._template_param_names(body)
            try:
                nta = ref.get_num_template_arguments()
            except Exception:
                nta = -1
            for i, tp_name in enumerate(tparam_names):
                if i >= nta or nta < 0:
                    break
                kind = _template_arg_kind(ref, i)
                if kind == ci.TemplateArgumentKind.INTEGRAL:
                    bindings[tp_name] = "#" + str(ref.get_template_argument_unsigned_value(i))
                elif kind == ci.TemplateArgumentKind.TYPE:
                    bindings[tp_name] = ref.get_template_argument_type(i).spelling
            format_bindings: dict[str, Optional[str]] = {}
            for i, p in enumerate(params):
                if i < len(args):
                    canon, _ = self.canon.canonical(args[i])
                    bindings[p.spelling] = canon
                    ident = self.canon.format_identity(args[i])
                    format_bindings[p.spelling] = ident if ident is not None else canon
                else:
                    bindings[p.spelling] = None
                    format_bindings[p.spelling] = None
            generation = self._init_generation
            state = self._run_function(body, state, bindings=bindings, format_bindings=format_bindings)
            rules = self.table.sequence_rules.get(name)
            if rules:
                self._check_sequence_rules(rules, call, state, generation)
            return state

        # Implementation-level LLK names (_llk_*) are below the rule table's
        # abstraction: they do not change the API-level seated operation.
        if name.startswith("_llk_") or name.startswith("ckernel::"):
            return state
        if in_surface and body is None and name.startswith(LLK_API_PREFIX):
            self._mark_unknown(state, "unresolved-llk-api")
            return state
        if in_surface and body is None:
            return state
        # Host/stdlib/unknown helper: assumed not to mutate Tensix state.
        return state

    def _is_deprecated(self, ref) -> bool:
        deprecated_kind = getattr(ci.CursorKind, "DEPRECATED_ATTR", None)
        try:
            for child in ref.get_children():
                if deprecated_kind is not None and _kind(child) == deprecated_kind:
                    return True
                if _kind(child) == ci.CursorKind.UNEXPOSED_ATTR:
                    tokens = [t.spelling for t in child.get_tokens()]
                    if child.spelling == "deprecated" or (tokens and tokens[0] == "deprecated"):
                        return True
        except Exception:
            pass
        return False

    def _event_match(
        self,
        record: InitRecord,
        transition: Transition,
        exec_template: tuple,
        exec_args: tuple[str, ...],
        exec_values: tuple[Optional[int], ...],
    ) -> tuple[bool, str]:
        """Return (matches, detail).

        An unknown field never proves a mismatch, but an unknown in one field
        must not mask a definite mismatch in another compared field (for
        example an ELWMUL init with the unknown MATH_FIDELITY sentinel followed
        by an ELWADD execute).
        """
        if record.unknown:
            return True, "unknown"
        details = []
        saw_unknown = False
        for init_idx, exec_idx in transition.match.template:
            if init_idx >= len(record.template) or exec_idx >= len(exec_template):
                saw_unknown = True
                continue
            # The sanitizer stores get_effective_math_fidelity(): ELWADD/ELWSUB
            # ignore the configured fidelity and always run as LoFi.
            if (
                transition.init_fn.startswith("llk_math_eltwise_binary_init")
                and (init_idx, exec_idx) == (2, 3)
                and record.template
                and record.template[0][0] == "int"
                and record.template[0][1] != 0
            ):
                continue
            a = record.template[init_idx]
            b = exec_template[exec_idx]
            if a[0] == "int" and b[0] == "int":
                if a[1] == 255 or b[1] == 255:
                    saw_unknown = True
                elif a[1] != b[1]:
                    details.append(f"template[{init_idx}]={a[1]} != template[{exec_idx}]={b[1]}")
            elif a[0] == "type" and b[0] == "type":
                if a[1] != b[1]:
                    details.append(f"template[{init_idx}]={a[1]} != template[{exec_idx}]={b[1]}")
            else:
                saw_unknown = True
        for init_idx, exec_idx in transition.match.args:
            if init_idx >= len(record.args) or exec_idx >= len(exec_args):
                saw_unknown = True
                continue
            va = record.arg_values[init_idx] if init_idx < len(record.arg_values) else None
            vb = exec_values[exec_idx] if exec_idx < len(exec_values) else None
            if va is not None and vb is not None:
                if va != vb:
                    details.append(f"arg[{init_idx}]={va} != arg[{exec_idx}]={vb}")
            elif record.args[init_idx] == exec_args[exec_idx]:
                continue
            else:
                saw_unknown = True
        if details:
            return False, "; ".join(details)
        if saw_unknown:
            return True, "unknown"
        return True, "match"

    def _record_site(self, call) -> tuple[str, int, int]:
        # Attribute a diagnostic to the outermost call the kernel made, not to the
        # inlined LLK/compute-API header that happens to contain the hook.
        if self._site_stack:
            return self._site_stack[-1][:3]
        return self._loc(call)

    def _entries_for(self, name: str, table: dict):
        return [e for e in table.get(name, ()) if e[0].thread == self.thread]

    def _apply_init(self, name: str, call, ref, state: State):
        entries = self._entries_for(name, self.table.init_by_function)
        if not entries:
            return
        op, transition = entries[0]
        template = self._template_args(ref)
        args, values = self._canon_args(call, None)
        file, line, col = self._record_site(call)
        self._init_generation += 1
        base_record = InitRecord(
            op_id=op.id,
            init_fn=name,
            file=file,
            line=line,
            column=col,
            thread=self.thread,
            template=template,
            args=args,
            arg_values=values,
            generation=self._init_generation,
        )
        records = [base_record]
        seen_ops = {op.id}
        for other_op, _other_transition in entries[1:]:
            if not other_op.additive or other_op.id in seen_ops or other_op.thread != self.thread:
                continue
            seen_ops.add(other_op.id)
            records.append(dataclasses.replace(base_record, op_id=other_op.id))
        # Pair each record with its operation for additive seat and loop guards.
        op_by_id = {op.id: op}
        for other_op, _other_transition in entries[1:]:
            op_by_id.setdefault(other_op.id, other_op)
        for record in records:
            entry_op = op_by_id[record.op_id]
            if entry_op.additive:
                state.sfpu.setdefault(entry_op.id, []).append(record)
            else:
                state.seated[entry_op.exu] = record
            if entry_op.requires_uninit:
                state.armed[entry_op.id] = record
        guard = None
        guard_cond = None
        for guard_key, guard_cursor in reversed(self._if_guards):
            if guard_key:
                guard = guard_key
                guard_cond = guard_cursor
                break
        if self._loop_stack:
            info = self._loop_stack[-1]
            if info.conditional_depth > 0:
                variant = self._condition_uses_loop_local(guard_cond, info)
                for record in records:
                    entry = (record.op_id, guard, file, line, variant, record)
                    existing = self._loop_cond_inits[info.key]
                    if not any(
                        e[0] == entry[0]
                        and e[1] == entry[1]
                        and e[2] == entry[2]
                        and e[3] == entry[3]
                        and e[4] == entry[4]
                        and e[5].template == entry[5].template
                        and e[5].args == entry[5].args
                        for e in existing
                    ):
                        existing.append(entry)
        self._maybe_loop_invariant_init(call, op, base_record)

    def _apply_extra_init(self, ev: ExtraEvent, call, ref, state: State):
        op = self.table.operations.get(ev.op_id)
        if op is None or op.thread != self.thread:
            return
        template = self._template_args(ref)
        args, values = self._canon_args(call, None)
        file, line, col = self._record_site(call)
        self._init_generation += 1
        record = InitRecord(
            op_id=op.id,
            init_fn=ev.function,
            file=file,
            line=line,
            column=col,
            thread=self.thread,
            template=template,
            args=args,
            arg_values=values,
            generation=self._init_generation,
        )
        state.seated[op.exu] = record
        if op.requires_uninit:
            state.armed[op.id] = record

    def _conditional_init_matches(
        self,
        op: OperationRule,
        transition: Transition,
        template: tuple,
        args: tuple[str, ...],
        values: tuple[Optional[int], ...],
        file: str,
        line: int,
        current_record: Optional[InitRecord] = None,
    ) -> bool:
        for info in self._loop_stack:
            for entry in self._loop_cond_inits.get(info.key, ()):
                if len(entry) != 6:
                    continue
                cached_op, _guard, guard_file, guard_line, _variant, record = entry
                if cached_op != op.id:
                    continue
                if guard_file == file and guard_line > line:
                    continue
                if (
                    current_record is not None
                    and current_record.file == record.file
                    and (current_record.line, current_record.column)
                    > (record.line, record.column)
                ):
                    # A later init on this path clobbered the conditional
                    # engine state; the earlier branch init no longer covers
                    # the execute.
                    continue
                ok, _detail = self._event_match(record, transition, template, args, values)
                if ok:
                    return True
        return False

    def _apply_execute(self, name: str, call, ref, state: State):
        entries = self._entries_for(name, self.table.execute_by_function)
        if not entries:
            return
        op, transition = entries[0]
        template = self._template_args(ref)
        args, values = self._canon_args(call, None)
        format_args = self._format_args(call, args)
        file, line, col = self._record_site(call)

        if op.format_operands is not None:
            self._check_format_operands(name, op, format_args, file, line, col, state)

        if op.additive:
            records = state.sfpu.get(op.id, [])
            invalid = next((r for r in records if r.invalidated_by is not None), None)
            if invalid is not None and not state.unknown:
                inv_fn, inv_line = invalid.invalidated_by
                self._add(
                    Finding(
                        rule="wrong-init",
                        severity="error",
                        file=file,
                        line=line,
                        column=col,
                        thread=self.thread,
                        arch=self.arch,
                        op=op.id,
                        message=(
                            f"'{name}' uses an init invalidated by '{inv_fn}' at line {inv_line}; "
                            f"re-run '{transition.init_fn}' after the reconfiguration"
                        ),
                        earlier=f"{invalid.site} ({invalid.init_fn})",
                        citation=op.citation,
                        detail={"invalidated_by": inv_fn, "invalidator_line": inv_line},
                    )
                )
                return
            if not records:
                if not state.unknown:
                    self._add(
                        Finding(
                            rule="missing-init",
                            severity="error",
                            file=file,
                            line=line,
                            column=col,
                            thread=self.thread,
                            arch=self.arch,
                            op=op.id,
                            message=f"'{name}' has no preceding '{transition.init_fn}' on this path",
                            citation=op.citation,
                        )
                    )
                return
            # Any record matching the execute's arguments is sufficient.
            best = records[-1]
            for rec in reversed(records):
                ok, detail = self._event_match(rec, transition, template, args, values)
                if ok:
                    return
                best = rec
            if not state.unknown:
                ok_unknown = any(
                    self._event_match(rec, transition, template, args, values)[1] == "unknown"
                    for rec in records
                )
                if ok_unknown:
                    return
                if self._conditional_init_matches(
                    op, transition, template, args, values, file, line, current_record=best
                ):
                    return
                self._add(
                    Finding(
                        rule="init-arg-mismatch",
                        severity="error",
                        file=file,
                        line=line,
                        column=col,
                        thread=self.thread,
                        arch=self.arch,
                        op=op.id,
                        message=f"'{name}' does not match the arguments of its init '{best.init_fn}'",
                        earlier=f"{best.site} ({best.init_fn})",
                        citation=op.citation,
                        detail={"comparison": detail},
                    )
                )
            return

        record = state.seated.get(op.exu)
        if state.unknown:
            return
        if record is None:
            suppressed = False
            for info in self._loop_stack:
                for entry in self._loop_cond_inits.get(info.key, ()):
                    if len(entry) != 6:
                        continue
                    cached_op, guard, guard_file, guard_line, variant, _record = entry
                    if cached_op != op.id:
                        continue
                    if guard_file == file and guard_line > line:
                        # A conditional init later in the same loop body can
                        # cover a later iteration, not an execute that precedes
                        # it on this iteration.
                        continue
                    if variant or guard is None or self._forced_conditions.get(guard, True):
                        suppressed = True
                        break
                if suppressed:
                    break
            if suppressed:
                return
            # Distinguish "never initialized" from "initialized for a different
            # operation" by asking whether any init for this exu has been seen.
            other = self._last_unseated(op.exu, state)
            if other is not None:
                self._add(
                    Finding(
                        rule="wrong-init",
                        severity="error",
                        file=file,
                        line=line,
                        column=col,
                        thread=self.thread,
                        arch=self.arch,
                        op=op.id,
                        message=(
                            f"'{name}' is for {op.id}, but the {op.exu} engine was last "
                            f"initialized for {other.op_id}"
                        ),
                        earlier=f"{other.site} ({other.init_fn})",
                        citation=op.citation,
                    )
                )
            else:
                self._add(
                    Finding(
                        rule="missing-init",
                        severity="error",
                        file=file,
                        line=line,
                        column=col,
                        thread=self.thread,
                        arch=self.arch,
                        op=op.id,
                        message=f"'{name}' has no preceding '{transition.init_fn}' on this path",
                        citation=op.citation,
                    )
                )
            return
        if record.op_id != op.id:
            if self._conditional_init_matches(
                op, transition, template, args, values, file, line, current_record=record
            ):
                return
            self._add(
                Finding(
                    rule="wrong-init",
                    severity="error",
                    file=file,
                    line=line,
                    column=col,
                    thread=self.thread,
                    arch=self.arch,
                    op=op.id,
                    message=(
                        f"'{name}' is for {op.id}, but the {op.exu} engine was last "
                        f"initialized for {record.op_id}"
                    ),
                    earlier=f"{record.site} ({record.init_fn})",
                    citation=op.citation,
                )
            )
            return
        if record.invalidated_by is not None:
            inv_fn, inv_line = record.invalidated_by
            self._add(
                Finding(
                    rule="wrong-init",
                    severity="error",
                    file=file,
                    line=line,
                    column=col,
                    thread=self.thread,
                    arch=self.arch,
                    op=op.id,
                    message=(
                        f"'{name}' uses an init invalidated by '{inv_fn}' at line {inv_line}; "
                        f"re-run '{transition.init_fn}' after the reconfiguration"
                    ),
                    earlier=f"{record.site} ({record.init_fn})",
                    citation=op.citation,
                    detail={"invalidated_by": inv_fn, "invalidator_line": inv_line},
                )
            )
            return
        ok, detail = self._event_match(record, transition, template, args, values)
        if not ok:
            if self._conditional_init_matches(
                op, transition, template, args, values, file, line, current_record=record
            ):
                return
            self._add(
                Finding(
                    rule="init-arg-mismatch",
                    severity="error",
                    file=file,
                    line=line,
                    column=col,
                    thread=self.thread,
                    arch=self.arch,
                    op=op.id,
                    message=f"'{name}' does not match the arguments of its init '{record.init_fn}'",
                    earlier=f"{record.site} ({record.init_fn})",
                    citation=op.citation,
                    detail={"comparison": detail},
                )
            )

    def _last_unseated(self, exu: str, state: State) -> Optional[InitRecord]:
        # State only keeps the seated record.  When it is None because a
        # different init replaced it, the merge/init path already forgot it; the
        # more useful message is produced by the initialised-other-op case below.
        return None

    def _apply_uninit(self, name: str, call, ref, state: State):
        entries = self._entries_for(name, self.table.uninit_by_function)
        if not entries:
            return
        op, transition = entries[0]
        if op.additive:
            state.sfpu.pop(op.id, None)
        else:
            record = state.seated.get(op.exu)
            if record is not None and record.op_id == op.id:
                state.seated[op.exu] = None
        state.armed.pop(op.id, None)

    # -- DST/CB window balance -------------------------------------------

    def _balance_rules_for_thread(self) -> list[BalanceRule]:
        return [
            r
            for r in self.table.balance_rules
            if r.thread == self.thread and (not r.architectures or self.arch in r.architectures)
        ]

    def _is_balance_event_name(self, name: str) -> bool:
        if name in ("wait_front", "pop_front", "reserve_back", "push_back"):
            return bool(self._balance_rules_for_thread())
        for rule in self._balance_rules_for_thread():
            if name in rule.open_fns or name in rule.close_fns:
                return True
            if name in rule.credit_fns or name in rule.consume_fns:
                return True
        return False

    def _unresolved_call_name(self, cursor) -> str:
        tokens = [t.spelling for t in cursor.get_tokens()]
        if not tokens:
            return ""
        if re.fullmatch(r"[A-Za-z_]\w*", tokens[0]) and "(" in tokens:
            return tokens[0]
        for node in self._descendant_cursors(cursor):
            if _kind(node) == ci.CursorKind.OVERLOADED_DECL_REF and node.spelling:
                return node.spelling
        return ""

    def _call_arg_int(self, call, index: int) -> Optional[int]:
        args = list(call.get_arguments())
        if index >= len(args):
            return None
        return self.evaluator.eval(args[index])

    def _apply_balance_event(self, name: str, call, state: State):
        rules = self._balance_rules_for_thread()
        if name in ("wait_front", "pop_front", "reserve_back", "push_back"):
            # DataflowBuffer / CircularBuffer method calls carry CB ids in
            # C++ objects rather than as folded call arguments.  They can wait
            # or pop any CB; treat CB credits as unknown rather than guessing.
            for rule in rules:
                if rule.kind == "cb_credit":
                    state.cb_unknown_all.add(rule.id)
                    state.cb_balances[(rule.id, None)] = None
            return
        for rule in rules:
            if rule.kind == "dst_window":
                if name in rule.open_fns:
                    self._dst_open(rule, name, call, state)
                elif name in rule.close_fns:
                    self._dst_close(rule, name, call, state)
            elif rule.kind == "cb_credit":
                if name in rule.credit_fns:
                    self._cb_event(rule, name, call, state, credit=True)
                elif name in rule.consume_fns:
                    self._cb_event(rule, name, call, state, credit=False)

    def _dst_open(self, rule: BalanceRule, name: str, call, state: State):
        file, line, col = self._record_site(call)
        if self._loop_stack and not self._in_loop_repeat:
            info = self._loop_stack[-1]
            info.dst_events.append((rule.id, "open", name, file, line, col))
            if info.conditional_depth > 0:
                info.dst_conditional.add(rule.id)
        current = state.dst_windows.get(rule.id)
        if current is None:
            for info in self._loop_stack:
                info.dst_touched.add(rule.id)
            state.dst_windows[rule.id] = WindowOpen(name, file, line, col)
            return
        if current.unknown:
            for info in self._loop_stack:
                info.dst_touched.add(rule.id)
            state.dst_windows[rule.id] = WindowOpen(name, file, line, col, unknown=True)
            return
        for info in self._loop_stack:
            info.dst_touched.add(rule.id)
        if not state.unknown and not self._loop_stack:
            close_names = ", ".join(rule.close_fns) or "a matching close"
            self._add(
                Finding(
                    rule=rule.id,
                    severity="error",
                    file=file,
                    line=line,
                    column=col,
                    thread=self.thread,
                    arch=self.arch,
                    op=name,
                    message=(
                        f"'{name}' opens a DST window while '{current.function}' at line "
                        f"{current.line} is still open (missing {close_names})"
                    ),
                    earlier=f"{current.site} ({current.function})",
                    citation=rule.citation,
                    detail={"balance": "dst_window", "event": "nested-open", "close_functions": list(rule.close_fns)},
                )
            )
        state.dst_windows[rule.id] = WindowOpen(name, file, line, col, unknown=True)

    def _dst_close(self, rule: BalanceRule, name: str, call, state: State):
        file, line, col = self._record_site(call)
        if self._loop_stack and not self._in_loop_repeat:
            info = self._loop_stack[-1]
            info.dst_events.append((rule.id, "close", name, file, line, col))
            if info.conditional_depth > 0:
                info.dst_conditional.add(rule.id)
        current = state.dst_windows.get(rule.id)
        if current is None:
            for info in self._loop_stack:
                info.dst_touched.add(rule.id)
            if not state.unknown and not self._loop_stack and not self._in_loop_repeat:
                open_names = ", ".join(rule.open_fns) or "a matching open"
                self._add(
                    Finding(
                        rule=rule.id,
                        severity="error",
                        file=file,
                        line=line,
                        column=col,
                        thread=self.thread,
                        arch=self.arch,
                        op=name,
                        message=f"'{name}' closes a DST window with no preceding {open_names} on this path",
                        citation=rule.citation,
                        detail={"balance": "dst_window", "event": "unmatched-close", "open_functions": list(rule.open_fns)},
                    )
                )
            return
        for info in self._loop_stack:
            info.dst_touched.add(rule.id)
        # Closing an unknown window is conservative: both paths are closed now.
        state.dst_windows[rule.id] = None

    def _check_balance_exit(self, state: State):
        if state.unknown:
            return
        for rule in self._balance_rules_for_thread():
            if rule.kind != "dst_window":
                continue
            current = state.dst_windows.get(rule.id)
            if current is None or current.unknown:
                continue
            close_names = ", ".join(rule.close_fns) or "a matching close"
            self._add(
                Finding(
                    rule=rule.id,
                    severity="error",
                    file=current.file,
                    line=current.line,
                    column=current.column,
                    thread=self.thread,
                    arch=self.arch,
                    op=current.function,
                    message=(
                        f"'{current.function}' leaves a DST window open at kernel return "
                        f"(missing {close_names})"
                    ),
                    earlier=f"{current.site} ({current.function})",
                    citation=rule.citation,
                    detail={"balance": "dst_window", "event": "unclosed-at-exit", "close_functions": list(rule.close_fns)},
                )
            )

    def _cb_event(self, rule: BalanceRule, name: str, call, state: State, credit: bool):
        for info in self._loop_stack:
            info.cb_rules_touched.add(rule.id)
        cbid = self._call_arg_int(call, 0)
        ntiles = self._call_arg_int(call, 1)
        if cbid is None:
            state.cb_unknown_all.add(rule.id)
            state.cb_balances[(rule.id, None)] = None
            return
        if ntiles is None or ntiles < 0:
            state.cb_balances[(rule.id, cbid)] = None
            return
        unknown_all = rule.id in state.cb_unknown_all or (
            (rule.id, None) in state.cb_balances and state.cb_balances[(rule.id, None)] is None
        )
        if unknown_all:
            state.cb_balances[(rule.id, cbid)] = None
            return
        key = (rule.id, cbid)
        current = state.cb_balances.get(key, 0)
        if current is None:
            return
        if credit:
            state.cb_balances[key] = current + ntiles
            return
        if ntiles > current:
            if not state.unknown and not self._loop_stack:
                file, line, col = self._record_site(call)
                credit_names = ", ".join(rule.credit_fns) or "a matching credit"
                self._add(
                    Finding(
                        rule=rule.id,
                        severity="error",
                        file=file,
                        line=line,
                        column=col,
                        thread=self.thread,
                        arch=self.arch,
                        op=name,
                        message=(
                            f"'{name}' consumes {ntiles} tile(s) from CB {cbid}, but only {current} "
                            f"tile(s) are available from {credit_names} on this path"
                        ),
                        citation=rule.citation,
                        detail={
                            "balance": "cb_credit",
                            "cbid": cbid,
                            "requested": ntiles,
                            "available": current,
                            "consume_function": name,
                            "credit_functions": list(rule.credit_fns),
                        },
                    )
                )
            state.cb_balances[key] = 0
        else:
            state.cb_balances[key] = current - ntiles

    # -- SFPU shared-register / address-mode state -----------------------

    def _apply_sfpu_writes(self, name: str, call, state: State):
        if self.thread != "MATH":
            return
        ref = call.referenced
        if ref is None:
            return
        template = self._template_args(ref)
        writers = self.table.sfpu_state_rules.writers_for(name, template, self.arch)
        if not writers:
            return
        file, line, col = self._record_site(call)
        for writer in writers:
            for resource in writer.resources:
                if resource in self.table.sfpu_state_rules.resources:
                    state.resources[resource] = ResourceOwner(name, file, line, col)

    def _check_sfpu_requirements(self, name: str, call, state: State):
        if self.thread != "MATH" or state.unknown:
            return
        requirements = self.table.sfpu_state_rules.requirements_for(name, self.arch)
        if not requirements:
            return
        file, line, col = self._record_site(call)
        op_entries = self._entries_for(name, self.table.execute_by_function)
        init_names: set[str] = set()
        for _op, tr in op_entries:
            init_names.add(tr.init_fn)
        for req in requirements:
            bad_resource = None
            owner = None
            for resource in req.resources:
                if resource not in self.table.sfpu_state_rules.resources:
                    continue
                candidate = state.resources.get(resource)
                if candidate is None:
                    # Missing init is the existing missing-init rule's job for
                    # generated SFPU ops; this rule reports a clobbered owner.
                    if req.owner_mode in ("op-init", "forbidden") or req.allow_unowned:
                        continue
                    bad_resource = resource
                    owner = None
                    break
                if candidate.unknown:
                    continue
                if req.owner_mode == "op-init":
                    allowed = init_names
                    if candidate.function in allowed:
                        continue
                elif req.owner_mode == "allowed":
                    if candidate.function in req.owners:
                        continue
                elif req.owner_mode == "forbidden":
                    if candidate.function not in req.owners:
                        continue
                else:
                    continue
                bad_resource = resource
                owner = candidate
                break
            if bad_resource is None:
                continue
            resource_desc = self.table.sfpu_state_rules.resources.get(bad_resource, bad_resource)
            if owner is not None:
                init_hint = ", ".join(sorted(init_names)) if init_names else ", ".join(req.owners)
                message = req.message or (
                    f"'{name}' relies on shared SFPU state {bad_resource} ({resource_desc}) "
                    f"overwritten by '{owner.function}' at line {owner.line}; "
                    f"re-run {init_hint or 'the matching init'} after it"
                )
                earlier = f"{owner.site} ({owner.function})"
            else:
                message = req.message or (
                    f"'{name}' relies on shared SFPU state {bad_resource} ({resource_desc}) "
                    f"that has not been initialized on this path"
                )
                earlier = None
            self._add(
                Finding(
                    rule="sfpu-clobber",
                    severity="error",
                    file=file,
                    line=line,
                    column=col,
                    thread=self.thread,
                    arch=self.arch,
                    op=name,
                    message=message,
                    earlier=earlier,
                    citation=req.citation,
                    detail={
                        "resource": bad_resource,
                        "owner": owner.function if owner is not None else None,
                        "owner_site": owner.site if owner is not None else None,
                    },
                )
            )

    # -- constant-folded LLK_ASSERT --------------------------------------

    def _descendant_cursors(self, cursor):
        yield cursor
        for child in cursor.get_children():
            yield from self._descendant_cursors(child)

    def _condition_text(self, cursor) -> str:
        tokens = [t.spelling for t in cursor.get_tokens()]
        text = _norm("".join(tokens)) if tokens else ""
        if text and "condition" not in text:
            return text
        for child in cursor.get_children():
            text = self._condition_text(child)
            if text:
                return text
        return ""

    def _handle_assert_call(self, call, state: State) -> State:
        rules = [r for r in self.table.assertion_rules if r.macro == "LLK_ASSERT"]
        if not rules:
            return state
        rule = rules[0]
        args = list(call.get_arguments())
        if not args:
            return state
        condition = args[0]
        value = self.evaluator.eval(condition)
        if value is None or value != 0:
            return state
        assert_msg = ""
        if len(args) > 1:
            for node in self._descendant_cursors(args[1]):
                if _kind(node) != ci.CursorKind.STRING_LITERAL:
                    continue
                tokens = [t.spelling for t in node.get_tokens()]
                assert_msg = "".join(tokens) if tokens else (node.spelling or "")
                break
            if not assert_msg:
                tokens = [t.spelling for t in args[1].get_tokens()]
                assert_msg = "".join(tokens) if tokens else (args[1].spelling or "")
            if len(assert_msg) >= 2 and assert_msg[0] == '"' and assert_msg[-1] == '"':
                assert_msg = assert_msg[1:-1]
        cond_text = self._condition_text(condition) or self.canon.text(condition)
        file, line, col = self._record_site(call)
        assert_file, assert_line, _assert_col = self._loc(call)
        message = f"{rule.macro}({cond_text}) constant-folds to false"
        if assert_msg:
            message += f": {assert_msg}"
        if rule.message:
            message = f"{rule.message}: {message}"
        self._add(
            Finding(
                rule=rule.id,
                severity=rule.severity,
                file=file,
                line=line,
                column=col,
                thread=self.thread,
                arch=self.arch,
                op=rule.macro,
                message=message,
                citation=rule.citation,
                detail={
                    "condition": cond_text,
                    "assert_message": assert_msg,
                    "assert_site": f"{assert_file}:{assert_line}",
                },
            )
        )
        return state

    def _format_args(self, call, canonical_args: tuple[str, ...]) -> tuple[str, ...]:
        identities = []
        raw_args = list(call.get_arguments())
        for i, arg in enumerate(raw_args):
            ident = self.canon.format_identity(arg)
            if ident is None and i < len(canonical_args):
                ident = canonical_args[i]
            if ident is not None:
                identities.append(ident)
        if len(identities) < len(canonical_args):
            identities.extend(canonical_args[len(identities) :])
        return tuple(identities)

    def _track_format_state(self, name: str, call, ref, state: State):
        """Remember which CB operands the last unpack format reconfig configured."""
        if self.thread != "UNPACK":
            return
        if name not in (
            "llk_unpack_reconfig_data_format",
            "llk_unpack_reconfig_data_format_srca",
            "llk_unpack_reconfig_data_format_srcb",
        ):
            return
        canonical_args, _values = self._canon_args(call, None)
        args = self._format_args(call, canonical_args)
        srca = state.format.srca if state.format is not None else None
        srcb = state.format.srcb if state.format is not None else None
        if name == "llk_unpack_reconfig_data_format":
            if len(args) >= 4:
                srca, srcb = args[1], args[3]
            elif len(args) >= 2:
                srca, srcb = args[0], args[1]
        elif name.endswith("_srca"):
            if len(args) >= 2:
                srca = args[1]
            elif len(args) == 1:
                srca = args[0]
        elif name.endswith("_srcb"):
            if len(args) >= 2:
                srcb = args[1]
            elif len(args) == 1:
                srcb = args[0]
        if not srca and not srcb:
            return
        file, line, col = self._record_site(call)
        state.format = FormatRecord(
            function=name,
            file=file,
            line=line,
            column=col,
            srca=srca,
            srcb=srcb,
        )

    def _check_format_operands(
        self,
        name: str,
        op: OperationRule,
        args: tuple[str, ...],
        file: str,
        line: int,
        col: int,
        state: State,
    ):
        """Check the last unpack format reconfig against the operation's operand order."""
        fmt = state.format
        spec = op.format_operands
        if fmt is None or spec is None:
            return
        expected_a = args[spec.srca] if spec.srca is not None and spec.srca < len(args) else None
        expected_b = args[spec.srcb] if spec.srcb is not None and spec.srcb < len(args) else None
        if expected_a is None and expected_b is None:
            return
        if fmt.srca is None or fmt.srcb is None or expected_a is None or expected_b is None:
            return
        cfg_a = _strip_outer_parens(fmt.srca)
        cfg_b = _strip_outer_parens(fmt.srcb)
        exp_a = _strip_outer_parens(expected_a)
        exp_b = _strip_outer_parens(expected_b)
        # The compile-time descriptors do not expose the per-CB data formats,
        # so a same-format CB alias switch (only one side different) is not
        # provably wrong.  Report the well-defined swapped-order bug tracked by
        # #39199/#39945, where the configured SrcA/SrcB pair is the reverse of
        # the operation's expected operand pair.
        if not (cfg_a != exp_a and cfg_b != exp_b and cfg_a == exp_b and cfg_b == exp_a):
            return
        bad = [
            f"SrcA configured for '{fmt.srca}' but '{name}' uses '{expected_a}'",
            f"SrcB configured for '{fmt.srcb}' but '{name}' uses '{expected_b}'",
        ]
        self._add(
            Finding(
                rule="operand-format-mismatch",
                severity="error",
                file=file,
                line=line,
                column=col,
                thread=self.thread,
                arch=self.arch,
                op=op.id,
                message=(
                    f"'{name}' operand formats do not match the last reconfiguration "
                    f"'{fmt.function}' at line {fmt.line}: " + "; ".join(bad)
                ),
                earlier=f"{fmt.site} ({fmt.function})",
                citation=(
                    "docs/source/tt-metalium/tools/llk_asserts.rst (operand order, #39945); "
                    "issue #39199"
                ),
                detail={
                    "configured_srca": fmt.srca,
                    "configured_srcb": fmt.srcb,
                    "expected_srca": expected_a,
                    "expected_srcb": expected_b,
                },
            )
        )

    def _invalidate(self, exu: str, fn: str, loc: tuple[str, int, int], state: State):
        candidates = []
        record = state.seated.get(exu)
        if record is not None:
            candidates.append(record)
        for records in state.sfpu.values():
            candidates.extend(records)
        for record in candidates:
            op = self.table.operations.get(record.op_id) or self.table.sfpu_groups.get(record.op_id)
            if op is None:
                continue
            if fn in op.invalidated_by:
                record.invalidated_by = (fn, loc[1])

    def _check_sequence_rules(self, rules, call, state: State, generation: int):
        """Postconditions expressed by a trigger init's effect on another engine.

        Example (#52175): ``tilize_init(icb, block, ocb)`` must re-point the
        packer at ``ocb``.  A tilize init that leaves a previous operation's
        packer geometry in place silently packs the wrong tile shape.
        """
        args, values = self._canon_args(call, None)
        for rule in rules:
            if rule.thread != self.thread:
                continue
            required = self.table.operations.get(rule.require_op)
            if required is None or required.thread != self.thread:
                continue
            records = (
                state.sfpu.get(required.id, ())
                if required.additive
                else [state.seated.get(required.exu)]
            )
            record = next(
                (r for r in reversed(records) if r is not None and r.op_id == required.id),
                None,
            )
            bad = None
            if record is None or record.generation <= generation:
                # Presence alone is not enough: the packer may already have been
                # seated before the trigger and simply survive the body.
                bad = f"no fresh '{rule.require_op}' init followed it"
            else:
                for trigger_idx, required_idx in rule.require_args:
                    if trigger_idx >= len(args) or required_idx >= len(record.args):
                        continue
                    if _strip_outer_parens(args[trigger_idx]) != _strip_outer_parens(record.args[required_idx]):
                        bad = (
                            f"the required init uses '{record.args[required_idx]}', "
                            f"not the operation's '{args[trigger_idx]}' operand"
                        )
                        break
            if bad is None:
                continue
            file, line, col = self._record_site(call)
            self._add(
                Finding(
                    rule="wrong-init",
                    severity="error",
                    file=file,
                    line=line,
                    column=col,
                    thread=self.thread,
                    arch=self.arch,
                    op=rule.id,
                    message=rule.message or f"'{rule.trigger}' is not self-contained: {bad}",
                    earlier=record.site if record is not None else None,
                    citation=rule.citation,
                    detail={"sequence": rule.id, "reason": bad},
                )
            )

    # -- loop-invariant init --------------------------------------------

    def _maybe_loop_invariant_init(self, call, op: OperationRule, record: InitRecord):
        if not self._loop_stack:
            return
        info = self._loop_stack[-1]
        if info.conditional_depth > 0:
            return
        outer = self._site_stack[-1][3] if self._site_stack else call
        tokens = {t.spelling for t in outer.get_tokens()}
        if tokens & info.variables:
            return
        key = (record.file, record.line, record.column, op.id)
        if key in info.warned:
            return
        info.warned.add(key)
        self._add(
            Finding(
                rule="loop-invariant-init",
                severity="warning",
                file=record.file,
                line=record.line,
                column=record.column,
                thread=self.thread,
                arch=self.arch,
                op=op.id,
                message=(
                    f"'{record.init_fn}' is loop-invariant but is re-run on every "
                    f"iteration; hoist it if the operation does not change the "
                    f"configuration between iterations"
                ),
                citation=op.citation,
            )
        )


# ---------------------------------------------------------------------------
# Compile-command handling
# ---------------------------------------------------------------------------


def _find_sfpi(explicit: Optional[str]) -> Optional[Path]:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    for env in ("TT_METAL_SFPI_ROOT", "SFPI_ROOT", "TT_METAL_SFPI_PATH"):
        if os.environ.get(env):
            candidates.append(Path(os.environ[env]))
    candidates += [
        REPO_ROOT / "runtime" / "sfpi",
        Path("/opt/tenstorrent/sfpi"),
        Path("/opt/sfpi"),
    ]
    for c in candidates:
        if (c / "include" / "sfpi.h").is_file():
            return c
    # Search a couple of common install roots for a pinned release.
    for base in (Path("/home"), Path("/opt"), Path("/usr/local")):
        if not base.is_dir():
            continue
        try:
            for p in base.glob("*/sfpi*/sfpi/include/sfpi.h"):
                return p.parent.parent
        except Exception:
            continue
    return None


def _sfpi_include_flags(sfpi: Path, arch: str = "wormhole_b0") -> list[str]:
    compiler = sfpi / "compiler"
    versions = []
    gcc_dir = compiler / "lib" / "gcc" / "riscv-tt-elf"
    if gcc_dir.is_dir():
        versions = sorted(
            (d.name for d in gcc_dir.iterdir() if d.is_dir()),
            key=lambda v: tuple(int(x) for x in re.findall(r"\d+", v)) or (0,),
        )
    ver = versions[-1] if versions else ""
    cxx = compiler / "riscv-tt-elf" / "include" / "c++" / ver if ver else None
    multilib = {"wormhole_b0": "wh-ilp32", "blackhole": "bh-ilp32"}.get(arch, "wh-ilp32")
    gcc_inc = gcc_dir / ver / "include" if ver else None
    gcc_inc_fixed = gcc_dir / ver / "include-fixed" if ver else None
    flags = ["-nostdinc++", "-nostdinc"]
    # C++ wrapper headers use #include_next to reach the C library.  The
    # C++ dirs must therefore precede the C/newlib dir in the search list, as
    # GCC's own search order does; otherwise <cstdlib>/<cstdint> stop at the
    # wrapper and report 'stdlib.h' file not found.
    for path in (
        cxx,
        cxx / "riscv-tt-elf" / multilib if cxx else None,
        cxx / "riscv-tt-elf" if cxx else None,
        cxx / "backward" if cxx else None,
        gcc_inc,
        gcc_inc_fixed,
        compiler / "riscv-tt-elf" / "include",
        sfpi / "include",
    ):
        if path is not None and path.is_dir():
            flags += ["-isystem", str(path)]
    return flags


def _arch_include_flags(arch: str) -> list[str]:
    info = ARCHES[arch]
    prefix = info["prefix"]
    root = str(REPO_ROOT)
    dirs = [
        root,
        root + "/ttnn",
        root + "/ttnn/cpp",
        root + "/tt_metal/hw/inc",
        root + "/tt_metal/hostdevcommon/api",
        root + "/tt_metal/hw/inc/debug",
        root + "/tt_metal/api/",
        root + "/tt_metal/api/tt-metalium/",
        root + "/tt_metal/hw/firmware/src",
        root + "/tt_metal/hw/firmware/src/tt-1xx",
        root + "/tt_metal/hw/inc/" + prefix,
        root + "/tt_metal/hw/inc/" + prefix + "/noc",
        root + "/tt_metal/hw/inc/" + prefix + "/" + arch + "_defines",
        root + "/tt_metal/hw/ckernels/" + arch + "/metal/common",
        root + "/tt_metal/tt-llk/common",
        root + "/tt_metal/tt-llk/tools/include",
        root + "/tt_metal/tt-llk/tt_llk_" + arch + "/common/inc",
        root + "/tt_metal/tt-llk/tt_llk_" + arch + "/llk_lib",
        root + "/tt_metal/tt-llk/tt_llk_" + arch + "/llk_lib/hal",
        root + "/tt_metal/hw/ckernels/" + arch + "/metal/llk_api",
        root + "/tt_metal/hw/ckernels/" + arch + "/metal/llk_api/llk_sfpu",
        root + "/tt_metal/hw/ckernels/" + arch + "/metal/llk_io",
        root + "/tt_metal/tt-llk/tt_llk_" + arch + "/common/inc/sfpu",
        root + "/tt_metal/hw/inc/internal/tt-1xx",
        root + "/tt_metal/hw/inc/internal/tt-1xx/" + prefix,
        root + "/tt_metal/hw/inc/internal/tt-1xx/" + prefix + "/" + arch + "_defines",
        root + "/tt_metal/hw/inc/internal/tt-1xx/" + prefix + "/noc",
    ]
    flags = []
    for d in dirs:
        if Path(d).is_dir():
            flags += ["-I", d]
    return flags


def synth_args(source: str, arch: str, thread: str, sfpi: Path, extra_defines: Iterable[str] = ()) -> list[str]:
    info = ARCHES[arch]
    th = THREADS[thread]
    args = [
        "-x",
        "c++",
        "--target=riscv32-unknown-elf",
        "-std=c++17",
        "-w",
        "-ferror-limit=0",
        "-Wno-unknown-attributes",
        "-Wno-missing-template-arg-list-after-template-kw",
        "-U__INT32_TYPE__",
        "-D__INT32_TYPE__=long int",
        "-U__UINT32_TYPE__",
        "-D__UINT32_TYPE__=long unsigned int",
        "-U__INT_LEAST32_TYPE__",
        "-D__INT_LEAST32_TYPE__=long int",
        "-U__UINT_LEAST32_TYPE__",
        "-D__UINT_LEAST32_TYPE__=long unsigned int",
    ]
    args += _sfpi_include_flags(sfpi, arch)
    args += _arch_include_flags(arch)
    args += [
        "-D" + info["define"],
        "-DNUM_DRAM_BANKS=" + str(info["dram_banks"]),
        "-DNUM_L1_BANKS=" + str(info["l1_banks"]),
        "-DPCIE_NOC_X=0",
        "-DPCIE_NOC_Y=3",
        "-D" + th["define"] + "=1",
        "-DUCK_CHLKC_" + thread,
        "-DCOMPILE_FOR_TRISC=" + str(th["trisc"]),
        "-DPROCESSOR_INDEX=" + str(th["processor_index"]),
        "-DPROGRAMMABLE_CORE_TYPE=1",
        "-DNAMESPACE=chlkc_" + thread.lower(),
        "-DTENSIX_FIRMWARE",
        "-DLOCAL_MEM_EN=0",
        "-DROUTING_FW_ENABLED",
        "-DKERNEL_BUILD",
        "-DNOC_INDEX=0",
        "-DNOC_MODE=0",
        "-DDATA_FORMATS_DEFINED=1",
        "-DCOMPUTE_API_ORDER_SYNTHETIC_CT_ARGS=1",
        "-DKERNEL_COMPILE_TIME_ARGS=" + ",".join(["1"] * 64),
        "-include",
        str(PRELUDE_PATH),
    ]
    for d in extra_defines:
        args.append(d if d.startswith("-D") else "-D" + d)
    return args


# Precompiled preamble cache.  A worker builds one PCH per (arch, thread) on
# first use and reuses it for every parsed unit; libclang's own parser writes
# the PCH so it always matches the loaded libclang version and needs no
# subprocess invocation.  The temp directory is resolved before use and file
# names are fixed literals keyed by the validated arch/thread constants.
_CX_TRANSLATION_UNIT_FOR_SERIALIZATION = 0x10
_PCH_FILENAMES = {
    ("wormhole_b0", "UNPACK"): "compute_api_order_wormhole_b0_UNPACK.pch",
    ("wormhole_b0", "MATH"): "compute_api_order_wormhole_b0_MATH.pch",
    ("wormhole_b0", "PACK"): "compute_api_order_wormhole_b0_PACK.pch",
    ("blackhole", "UNPACK"): "compute_api_order_blackhole_UNPACK.pch",
    ("blackhole", "MATH"): "compute_api_order_blackhole_MATH.pch",
    ("blackhole", "PACK"): "compute_api_order_blackhole_PACK.pch",
}
_PCH_TEMPDIR: Optional[tempfile.TemporaryDirectory] = None
_PCH_CACHE: dict[tuple[str, str], str] = {}


def _resolved_pch_tempdir() -> Path:
    global _PCH_TEMPDIR
    if _PCH_TEMPDIR is None:
        _PCH_TEMPDIR = tempfile.TemporaryDirectory(prefix="compute_api_order_pch_")
    return Path(_PCH_TEMPDIR.name).resolve()


def _pch_source_args(arch: str, thread: str, sfpi: Path) -> list[str]:
    args = synth_args(str(PRELUDE_PATH), arch, thread, sfpi)
    filtered: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "-include" and i + 1 < len(args):
            try:
                same = Path(args[i + 1]).resolve() == PRELUDE_PATH.resolve()
            except Exception:
                same = False
            if same:
                i += 2
                continue
        filtered.append(args[i])
        i += 1
    for i in range(len(filtered) - 1):
        if filtered[i] == "-x" and filtered[i + 1] == "c++":
            filtered[i + 1] = "c++-header"
            break
    return filtered


def _build_pch(arch: str, thread: str, sfpi: Path, pch_path: Path):
    index = ci.Index.create()
    prelude = str(PRELUDE_PATH.resolve())
    args = _pch_source_args(arch, thread, sfpi)
    options = (
        ci.TranslationUnit.PARSE_INCOMPLETE
        | _CX_TRANSLATION_UNIT_FOR_SERIALIZATION
    )
    tu = index.parse(prelude, args=args, options=options)
    if tu is None:
        raise RuntimeError(f"failed to build PCH for {arch}/{thread}")
    tu.save(str(pch_path.resolve()))


def get_pch_path(arch: str, thread: str, sfpi: Path) -> str:
    if (arch, thread) not in _PCH_FILENAMES:
        raise ValueError(f"unsupported PCH target: {arch}/{thread}")
    key = (arch, thread)
    cached = _PCH_CACHE.get(key)
    if cached is not None and Path(cached).is_file():
        return cached
    pch_path = _resolved_pch_tempdir() / _PCH_FILENAMES[key]
    _build_pch(arch, thread, sfpi, pch_path)
    resolved = str(pch_path.resolve())
    _PCH_CACHE[key] = resolved
    return resolved


def args_with_pch(
    args: list[str],
    arch: str,
    thread: str,
    sfpi: Path,
) -> list[str]:
    """Replace the prelude -include with the worker's matching PCH."""
    pch = get_pch_path(arch, thread, sfpi)
    out: list[str] = []
    replaced = False
    i = 0
    while i < len(args):
        if args[i] == "-include" and i + 1 < len(args):
            try:
                same = Path(args[i + 1]).resolve() == PRELUDE_PATH.resolve()
            except Exception:
                same = False
            if same:
                out.extend(["-include-pch", pch])
                replaced = True
                i += 2
                continue
        out.append(args[i])
        i += 1
    if not replaced:
        return args
    return out


def synth_args_with_pch(
    source: str,
    arch: str,
    thread: str,
    sfpi: Path,
    extra_defines: Iterable[str] = (),
) -> list[str]:
    args = synth_args(source, arch, thread, sfpi, extra_defines)
    return args_with_pch(args, arch, thread, sfpi)


def detect_from_args(args: list[str], source: str = "") -> tuple[Optional[str], Optional[str]]:
    arch = None
    thread = None
    joined = " ".join(args)
    if "ARCH_WORMHOLE" in joined or "-mcpu=tt-wh" in joined or "/wormhole_b0/" in joined:
        arch = "wormhole_b0"
    if "ARCH_BLACKHOLE" in joined or "-mcpu=tt-bh" in joined or "/blackhole/" in joined:
        arch = "blackhole"
    if "TRISC_UNPACK" in joined or "UCK_CHLKC_UNPACK" in joined or "COMPILE_FOR_TRISC=0" in joined:
        thread = "UNPACK"
    if "TRISC_MATH" in joined or "UCK_CHLKC_MATH" in joined or "COMPILE_FOR_TRISC=1" in joined:
        thread = "MATH"
    if "TRISC_PACK" in joined or "UCK_CHLKC_PACK" in joined or "COMPILE_FOR_TRISC=2" in joined:
        thread = "PACK"
    if arch is None:
        m = re.search(r"/(wormhole_b0|blackhole)/", source)
        if m:
            arch = m.group(1)
    return arch, thread


def translate_captured_argv(argv: list[str]) -> Optional[list[str]]:
    """Translate a captured SFPI g++ command to the clang analysis command."""
    try:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import build_kernel_clang_tidy_commands as bkc  # type: ignore
    except Exception:
        return None
    translated = bkc.transform(argv, "clang++")
    if translated is None:
        return None
    out = translated[1:]  # drop the clang++ program name
    # libclang does not need these, and a PCH/nodefault built by another
    # compiler can make it fail before it reaches the kernel source.
    cleaned = []
    i = 0
    while i < len(out):
        a = out[i]
        if a in ("-c", "-fsyntax-only"):
            i += 1
            continue
        if a in ("-o", "-MF", "-MT", "-MQ"):
            i += 2
            continue
        if a in ("-MMD", "-MP", "-MD"):
            i += 1
            continue
        if a == "-include" and i + 1 < len(out):
            inc = out[i + 1]
            if "pch" in os.path.basename(inc).lower() or inc.endswith(".pch"):
                # SFPI-GCC PCHs are not readable by clang; let clang parse the
                # headers textually instead.
                i += 2
                continue
        cleaned.append(a)
        i += 1
    return cleaned


def entries_from_log(path: Path) -> list[dict]:
    try:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import build_kernel_clang_tidy_commands as bkc  # type: ignore
    except Exception:
        eprint("error: cannot import scripts/build_kernel_clang_tidy_commands.py")
        return []
    entries = []
    seen = set()
    for entry in bkc.entries_from_log(str(path)):
        src = entry["file"]
        argv = bkc.entry_argv(entry)
        translated = translate_captured_argv(argv)
        if translated is None:
            continue
        joined = " ".join(translated)
        # Keep the compute-thread kernel translation units.  Firmware and
        # dataflow-only TUs cannot contain compute API calls.
        if "FW_BUILD" in joined or "UCK_CHLKC_" not in joined:
            continue
        key = (entry.get("directory", ""), src, tuple(translated))
        if key in seen:
            continue
        seen.add(key)
        entries.append({"directory": entry.get("directory", str(REPO_ROOT)), "file": src, "arguments": translated})
    return entries


def entries_from_compile_db(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    entries = []
    for entry in data:
        argv = list(entry.get("arguments") or [])
        if not argv and entry.get("command"):
            import shlex

            argv = shlex.split(entry["command"])
        if not argv:
            continue
        # A captured SFPI command needs translation; a clang command is ready.
        if any("riscv-tt-elf-g++" in os.path.basename(a) for a in argv[:2]):
            argv = translate_captured_argv(argv)
            if argv is None:
                continue
        entries.append(
            {
                "directory": entry.get("directory", str(REPO_ROOT)),
                "file": entry.get("file", ""),
                "arguments": argv,
            }
        )
    return entries


def _entry_source(entry: dict) -> str:
    src = entry.get("file", "")
    if not src:
        args = entry.get("arguments", [])
        for a in reversed(args):
            if a.endswith((".cpp", ".cc", ".cxx")):
                src = a
                break
    if not os.path.isabs(src):
        src = os.path.join(entry.get("directory", str(REPO_ROOT)), src)
    return os.path.abspath(src)


def _absolutize_args(args: list[str], cwd: str) -> list[str]:
    out = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-I" and i + 1 < len(args):
            inc = args[i + 1]
            out += ["-I", inc if os.path.isabs(inc) else os.path.abspath(os.path.join(cwd, inc))]
            i += 2
            continue
        if a.startswith("-I") and len(a) > 2:
            inc = a[2:]
            out.append("-I" + (inc if os.path.isabs(inc) else os.path.abspath(os.path.join(cwd, inc))))
            i += 1
            continue
        if a == "-include" and i + 1 < len(args):
            inc = args[i + 1]
            out += ["-include", inc if os.path.isabs(inc) else os.path.abspath(os.path.join(cwd, inc))]
            i += 2
            continue
        out.append(a)
        i += 1
    return out


def analyze_entry(entry: dict, table: RuleTable, cfg, max_paths: int = 24) -> tuple[Optional[Analyzer], Optional[str]]:
    src = _entry_source(entry)
    if not os.path.isfile(src):
        return None, f"source not found: {src}"
    args = list(entry.get("arguments") or [])
    if args and not args[0].startswith("-"):
        args = args[1:]
    args = _absolutize_args(args, entry.get("directory", str(REPO_ROOT)))
    # libclang takes the main file as an argument; a second copy in `arguments`
    # (captured commands end with the source) is parsed as another input.
    src_abs = os.path.abspath(src)
    args = [a for a in args if os.path.abspath(a) != src_abs]
    # Prefer the analysis SFPI headers over the ones baked into the captured
    # command: SFPI 7.94 has an analysis-only header regression (vNarrow is
    # instantiated before vUInt is complete), while the device build itself is
    # unaffected.  The first -isystem wins.
    analysis_sfpi = _find_sfpi(cfg.sfpi)
    arch, thread = detect_from_args(args, src)
    arch = cfg.arch or arch
    thread = cfg.thread or thread
    if arch is None or thread is None:
        return None, "cannot determine arch/thread from compile flags"
    if arch not in ARCHES:
        return None, f"unsupported arch: {arch}"
    if analysis_sfpi is not None:
        args = _sfpi_include_flags(analysis_sfpi, arch) + args
    # Clang diagnostics are not the product here; keep parsing past SFPI's
    # analysis-only header quirks and suppress GCC-only warning spellings.
    # The parse-only prelude supplies the generated descriptor/constants for
    # captured TUs as well as synthesized ones.  Check whether the caller's
    # arguments already carry it before adding the compat include (otherwise
    # the -include check below always sees our own compat flag).
    has_prelude = any(
        a == "-include"
        and i + 1 < len(args)
        and os.path.abspath(args[i + 1]) == os.path.abspath(str(PRELUDE_PATH))
        for i, a in enumerate(args)
    )
    args = ["-w", "-ferror-limit=0", "-include", str(HERE / "compute_api_order_sfpi_compat.h")] + args
    # Make the flags self-consistent with the selected thread/arch.
    clean = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-DARCH_WORMHOLE", "-DARCH_BLACKHOLE") or a.startswith("-DTRISC_") or a.startswith("-DUCK_CHLKC_"):
            i += 1
            continue
        if a.startswith("-DCOMPILE_FOR_TRISC="):
            i += 1
            continue
        clean.append(a)
        i += 1
    args = clean + [
        "-D" + ARCHES[arch]["define"],
        "-D" + THREADS[thread]["define"] + "=1",
        "-DUCK_CHLKC_" + thread,
        "-DCOMPILE_FOR_TRISC=" + str(THREADS[thread]["trisc"]),
        "-DPROCESSOR_INDEX=" + str(THREADS[thread]["processor_index"]),
        "-DPROGRAMMABLE_CORE_TYPE=1",
        "-DNAMESPACE=chlkc_" + thread.lower(),
    ]
    if not has_prelude:
        args += ["-include", str(PRELUDE_PATH)]
    try:
        analyzer = Analyzer(args, thread, arch, table, src)
        analyzer.analyze_paths(max_paths=max_paths)
    except Exception as exc:  # noqa: BLE001 - report a hole, keep the corpus going
        return None, f"{type(exc).__name__}: {exc}"
    return analyzer, None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _configure_libclang(explicit: Optional[str]):
    # libclang cannot be re-pointed after it is loaded (e.g. calling main() twice
    # in the same process); the first configuration wins.
    if ci.Config.loaded:
        return
    if explicit:
        ci.Config.set_library_file(explicit)
        return
    if os.environ.get("LIBCLANG_PATH"):
        ci.Config.set_library_path(os.environ["LIBCLANG_PATH"])
        return
    candidates = [
        "/usr/lib/llvm-21/lib/libclang.so",
        "/usr/lib/llvm-20/lib/libclang.so",
        "/usr/lib/llvm-19/lib/libclang.so",
        "/usr/lib/llvm-18/lib/libclang.so",
        "/usr/lib/libclang.so",
    ]
    for c in candidates:
        if Path(c).is_file():
            ci.Config.set_library_file(c)
            return


def _format_finding(f: Finding) -> list[str]:
    lines = [f"{f.file}:{f.line}:{f.column}: {f.severity}: {f.message} [{f.rule}]"]
    if f.earlier:
        lines.append(f"  earlier call: {f.earlier}")
    if f.citation:
        lines.append(f"  source: {f.citation}")
    return lines


def _sarif_level(f: Finding) -> str:
    if f.rule == "loop-invariant-init":
        return "note"
    return "error" if f.severity == "error" else "note"


def _sarif_uri(path: str) -> str:
    try:
        return Path(path).resolve().as_uri()
    except Exception:
        return path.replace(os.sep, "/")


def _format_sarif(findings: list[Finding], holes: list[dict], reports: list[dict]) -> str:
    rules: dict[str, dict] = {}
    results = []
    for f in sorted(findings, key=lambda f: (f.file, f.line, f.column, f.rule)):
        level = _sarif_level(f)
        if f.rule not in rules:
            rules[f.rule] = {
                "id": f.rule,
                "name": f.rule,
                "shortDescription": {"text": f"compute API ordering rule {f.rule}"},
                "defaultConfiguration": {"level": level},
            }
        message = f.message
        if f.earlier:
            message += f" (earlier call: {f.earlier})"
        result = {
            "ruleId": f.rule,
            "level": level,
            "message": {"text": message},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": _sarif_uri(f.file)},
                        "region": {
                            "startLine": max(1, int(f.line or 1)),
                            "startColumn": max(1, int(f.column or 1)),
                        },
                    }
                }
            ],
            "properties": {
                "thread": f.thread,
                "arch": f.arch,
                "severity": f.severity,
                "op": f.op,
            },
        }
        if f.earlier:
            result["properties"]["earlier"] = f.earlier
        if f.citation:
            result["properties"]["citation"] = f.citation
        if f.detail:
            result["properties"]["detail"] = f.detail
        results.append(result)
    invocation = {
        "executionSuccessful": not holes,
        "toolExecutionNotifications": [
            {
                "level": "error",
                "message": {"text": f"{h.get('file', '')}: {h.get('error', 'analysis hole')}"},
                "properties": {
                    "file": h.get("file"),
                    "arch": h.get("arch"),
                    "thread": h.get("thread"),
                },
            }
            for h in holes
        ],
    }
    unknown_calls = sum(int(r.get("unknown_calls", 0) or 0) for r in reports)
    payload = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "compute-api-order-checker",
                        "informationUri": "https://github.com/tenstorrent/tt-metal",
                        "rules": list(rules.values()),
                    }
                },
                "invocations": [invocation],
                "results": results,
                "properties": {
                    "unknown_calls": unknown_calls,
                    "units": len(reports),
                    "holes": len(holes),
                },
            }
        ],
    }
    return json.dumps(payload, indent=2)


def main(argv: Optional[list[str]] = None) -> int:
    global RULES_PATH
    parser = argparse.ArgumentParser(
        description="Static checker for compute-kernel init/uninit/reconfig ordering.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            Exit status is 0 for findings (advisory) unless --fail-on-findings is used.
            A run that cannot analyse an input exits 2.
            """
        ),
    )
    src = parser.add_mutually_exclusive_group(required=False)
    src.add_argument("--kernel", help="kernel source file (synthesizes JIT-like flags)")
    src.add_argument("--compile-db", help="compile_commands.json")
    src.add_argument("--log", help="tt-metal JIT log captured with TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1")
    parser.add_argument("--arch", choices=sorted(ARCHES), help="override architecture")
    parser.add_argument("--thread", choices=sorted(THREADS), help="override Tensix thread")
    parser.add_argument("--define", action="append", default=[], help="extra -D for --kernel")
    parser.add_argument("--include", action="append", default=[], help="extra -I for --kernel")
    parser.add_argument("--sfpi", help="SFPI install root (contains include/sfpi.h)")
    parser.add_argument("--libclang", help="path to libclang.so")
    parser.add_argument("--rules", default=str(RULES_PATH), help=argparse.SUPPRESS)
    parser.add_argument("--format", choices=("text", "json", "sarif"), default="text")
    parser.add_argument("--output", help="write the report to this file")
    parser.add_argument("--fail-on-findings", action="store_true", help="exit 1 when anything is found")
    parser.add_argument("--quiet", action="store_true", help="only print the summary")
    parser.add_argument("--list-rules", action="store_true", help="print the rule table and exit")
    parser.add_argument("--reproduce", action="store_true", help="print the compile command used")
    args = parser.parse_args(argv)

    _configure_libclang(args.libclang)

    RULES_PATH = Path(args.rules)
    table = RuleTable.load(args.arch)
    if args.list_rules:
        for op in list(table.operations.values()) + list(table.sfpu_groups.values()):
            print(f"{op.id:32s} {op.thread:6s} {op.exu:7s} {op.citation}")
        return 0

    if not (args.kernel or args.compile_db or args.log):
        parser.error("one of --kernel, --compile-db or --log is required")

    if args.kernel:
        sfpi = _find_sfpi(args.sfpi)
        if sfpi is None:
            eprint(
                "error: SFPI headers not found. Pass --sfpi <root> or set TT_METAL_SFPI_ROOT "
                "(the tt-metal build installs them under runtime/sfpi)."
            )
            return 2
        if args.thread is None:
            eprint("error: --thread is required with --kernel (UNPACK, MATH or PACK)")
            return 2
        arch = args.arch or "wormhole_b0"
        extra = list(args.define)
        for inc in args.include:
            extra.append("-I" + inc)
        cmd_args = synth_args(args.kernel, arch, args.thread, sfpi, extra)
        if args.reproduce:
            print("clang++ " + " ".join(cmd_args + [args.kernel]))
        entry = {"directory": str(REPO_ROOT), "file": args.kernel, "arguments": cmd_args}
        entries = [entry]
    elif args.compile_db:
        entries = entries_from_compile_db(Path(args.compile_db))
    else:
        entries = entries_from_log(Path(args.log))

    if not entries:
        eprint("error: no kernel translation units found in the input")
        return 2

    all_findings: list[Finding] = []
    reports = []
    holes = []
    for entry in entries:
        analyzer, error = analyze_entry(entry, table, args)
        if analyzer is None:
            holes.append({"file": _entry_source(entry), "error": error})
            continue
        reports.append(
            {
                "file": _entry_source(entry),
                "thread": analyzer.thread,
                "arch": analyzer.arch,
                "entry": analyzer._entry_name,
                "parse_errors": len(analyzer.parse_errors),
                "findings": len(analyzer.findings),
                "unknown_calls": analyzer.unknown_fallback_calls,
                "unknown_call_reasons": dict(analyzer.unknown_fallback_reasons),
            }
        )
        all_findings.extend(analyzer.findings)

    all_findings.sort(key=lambda f: (f.file, f.line, f.column, f.rule))
    if args.format == "json":
        unknown_reasons: collections.Counter = collections.Counter()
        for r in reports:
            unknown_reasons.update(r.get("unknown_call_reasons", {}))
        payload = {
            "version": 1,
            "findings": [f.as_json() for f in all_findings],
            "units": reports,
            "holes": holes,
            "summary": _summary(all_findings),
            "unknown_calls": sum(int(r.get("unknown_calls", 0) or 0) for r in reports),
            "unknown_call_reasons": dict(unknown_reasons),
        }
        text = json.dumps(payload, indent=2)
    elif args.format == "sarif":
        text = _format_sarif(all_findings, holes, reports)
    else:
        lines = []
        for f in all_findings:
            if args.quiet:
                break
            lines.extend(_format_finding(f))
        if lines:
            lines.append("")
        counts = _summary(all_findings)
        lines.append(
            f"{counts['total']} finding(s): "
            + ", ".join(f"{k}={v}" for k, v in sorted(counts["by_rule"].items()))
            if counts["by_rule"]
            else "0 findings"
        )
        if holes:
            lines.append(f"{len(holes)} translation unit(s) could not be analysed:")
            for h in holes[:10]:
                lines.append(f"  {h['file']}: {h['error']}")
            if len(holes) > 10:
                lines.append(f"  ... and {len(holes) - 10} more")
        text = "\n".join(lines)

    if args.output:
        Path(args.output).write_text(text + "\n")
    else:
        print(text)

    if args.fail_on_findings and all_findings:
        return 1
    return 0


def _summary(findings: list[Finding]) -> dict:
    by_rule = collections.Counter(f.rule for f in findings)
    by_sev = collections.Counter(f.severity for f in findings)
    return {"total": len(findings), "by_rule": dict(by_rule), "by_severity": dict(by_sev)}


if __name__ == "__main__":
    raise SystemExit(main())
