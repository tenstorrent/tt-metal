#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject reverse imports between ttnn, models, and tests.

ttnn must not import models or tests. models must not import tests.
Notebook code cells are checked with the Python modules.

With filenames, only those files are checked. This is what pre-commit passes.
A changed target of any suffix is scanned through every link that points at it.
With no filenames, or when this script or the shared loader is among them, every
tracked file under ttnn/ and models/ is scanned.
"""

import ast
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from python_imports import SCRIPT as _PYTHON_IMPORTS
from python_imports import package_root, parse_failure, parse_python, read_python_bytes, static_import

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = Path(__file__).resolve()
_FORBIDDEN = {
    "ttnn": frozenset({"models", "tests"}),
    "models": frozenset({"tests"}),
}
_SCAN_SUFFIXES = (".py", ".ipynb")
# No recorded exceptions. Every file has an allowance of zero.
PINS = {}
_HEADER = "ttnn/ must not import models or tests, and models/ must not import tests:"
_MODULE = "module"
_LOADER = "loader"
_DUNDER = "dunder"
_BUILTINS = "builtins"
_BOTH = "both"
_PYTHON_CELL_MAGICS = frozenset({"%%capture", "%%prun", "%%time", "%%timeit"})
_TIMEIT_WITH_ARG = frozenset("npr")
_TIMEIT_FLAGS = frozenset("cqot")
# %prun takes -D, -l, -r, -s, -T, and -q. The Python statement follows those options.
_PRUN_WITH_ARG = frozenset("DlsT")
_PRUN_FLAGS = frozenset("rq")
_SUBPROCESS_PYTHON_CELLS = frozenset({"%%python", "%%python3"})
# %%script runs the cell under the named program. These options precede that program.
_SCRIPT_FLAGS = frozenset({"--bg"})
_SCRIPT_OPTIONS_WITH_ARG = frozenset({"--out", "--err", "--proc"})
_SCRIPT_PYTHON = frozenset({"python", "python3"})
_TIMEIT_MARKER = "_tt_layering_timeit"
_TIMEIT_MARKER_ARG = "_tt_layering_marker"
_MAGIC_TOKEN = re.compile(r"^%{1,2}[A-Za-z_]")
_SHELL_ASSIGN = re.compile(r"^(\s*)((?:[A-Za-z_]\w*)(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)\s*!!?(?!=).*$")
_MAGIC_ASSIGN = re.compile(
    r"^(\s*)((?:[A-Za-z_]\w*)(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)\s*(%{1,2}[A-Za-z_]\w*)(?:[ \t]+(.*))?$"
)
_VALUE_MAGICS = frozenset({"%time", "%%time"})
_SCAN_MAGICS = frozenset({"%time", "%%time", "%timeit", "%%timeit", "%prun", "%%prun"})
_STRING_PREFIXES = frozenset({"", "r", "u", "b", "f", "fr", "rf", "br", "rb"})
_LOOP_PASS_LIMIT = 128
# Further finally states share one conservative join instead of doubling at each nested level.
_FINALLY_STATE_LIMIT = 8
_HELP_LINE = re.compile(
    r"^(?P<indent>[ \t]*)(?:\?\??(?!\d)[\w*]+(?:\.(?!\d)[\w*]+)*|(?!\d)[\w*]+(?:\.(?!\d)[\w*]+)*\?\??)[ \t]*$"
)
_UNKNOWN = object()
_MISSING = object()
_ABSENT = object()


def _import_statement(alias):
    statement = f"import {alias.name}"
    if alias.asname:
        statement += f" as {alias.asname}"
    return statement


def _from_statement(node):
    parts = []
    for alias in node.names:
        part = alias.name
        if alias.asname:
            part += f" as {alias.asname}"
        parts.append(part)
    return f"from {node.module} import {', '.join(parts)}"


def _irrefutable_pattern(pattern):
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or _irrefutable_pattern(pattern.pattern)
    if isinstance(pattern, ast.MatchOr):
        return any(_irrefutable_pattern(part) for part in pattern.patterns)
    return False


def _target_names(node):
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        names = []
        for element in node.elts:
            names.extend(_target_names(element))
        return names
    if isinstance(node, ast.Starred):
        return _target_names(node.value)
    return []


def _format_lineno(lineno):
    if isinstance(lineno, tuple):
        cell, line = lineno
        return f"cell {cell}:{line}"
    return str(lineno)


class _Scope:
    def __init__(self, kind, parent):
        self.kind = kind
        self.parent = parent
        self.kinds = {}
        # Assignments of this name, in order. A later rebind must not erase an earlier loader.
        self.seen = {}
        # During deferred analysis, the bindings a call may still observe. None uses kinds.
        self.possible = None
        self.globals = set()
        self.nonlocals = set()
        self.deferred = []


def _kind_tags(kind):
    if kind is None or kind is _ABSENT or kind == "":
        return frozenset()
    if isinstance(kind, frozenset):
        return kind
    if kind == _BOTH:
        return frozenset({_MODULE, _LOADER})
    if kind in (_MODULE, _LOADER, _DUNDER, _BUILTINS):
        return frozenset({kind})
    return frozenset()


def _canonical_kind(tags):
    tags = frozenset(tag for tag in tags if tag in (_MODULE, _LOADER, _DUNDER, _BUILTINS))
    if tags == frozenset({_MODULE}):
        return _MODULE
    if tags == frozenset({_LOADER}):
        return _LOADER
    if tags == frozenset({_DUNDER}):
        return _DUNDER
    if tags == frozenset({_BUILTINS}):
        return _BUILTINS
    if tags == frozenset({_MODULE, _LOADER}):
        return _BOTH
    if not tags:
        return ""
    return tags


def _is_module(kind):
    return _MODULE in _kind_tags(kind)


def _is_loader(kind):
    return _LOADER in _kind_tags(kind)


def _is_dunder(kind):
    return _DUNDER in _kind_tags(kind)


def _is_builtins(kind):
    return _BUILTINS in _kind_tags(kind)


def _frame_value(frames, scope, name):
    for frame in reversed(frames):
        names = frame.get(scope)
        if names is not None and name in names:
            return names[name]
    return _MISSING


def _read_binding(scope, name, frames, kinds_of):
    # A class body is not an enclosing scope for a function or comprehension.
    while scope is not None:
        if scope.parent is not None and name in scope.globals:
            while scope.parent is not None:
                scope = scope.parent
            continue
        if name in scope.nonlocals and scope.parent is not None:
            scope = scope.parent
            continue
        found = _frame_value(frames, scope, name)
        if found is not _MISSING:
            return found
        kinds = kinds_of(scope)
        if name in kinds:
            return kinds[name]
        parent = scope.parent
        if scope.kind in ("function", "comp"):
            while parent is not None and parent.kind == "class":
                parent = parent.parent
        scope = parent
    # An unbound importlib name is the stdlib module, as in a qualified call with no import.
    if name == "__import__":
        return _DUNDER
    if name == "importlib":
        return _MODULE
    return _ABSENT


def _live_kinds(scope):
    if scope.possible is not None:
        return scope.possible
    return scope.kinds


def _lookup(scope, name, frames):
    kind = _read_binding(scope, name, frames, _live_kinds)
    if kind is _ABSENT or kind == "":
        return None
    return kind


def _kinds_from(scopes):
    kinds_map = {item: kinds for item, kinds in scopes}

    def kinds_of(scope):
        return kinds_map.get(scope, {})

    return kinds_of


def _possible_kind(at_def, added):
    kinds = list(added)
    if at_def is not _ABSENT:
        kinds.append(at_def)
    if not kinds:
        return None
    return _merge_kinds(kinds)


def _merge_kinds(kinds):
    # A join keeps every loader kind. A later call can use any of them.
    tags = set()
    saw_binding = False
    for kind in kinds:
        if kind is _ABSENT:
            continue
        saw_binding = True
        tags.update(_kind_tags(kind))
    if not saw_binding:
        return _ABSENT
    return _canonical_kind(tags)


def _qualified_loader(scope, node, frames):
    # importlib.import_module and builtins.__import__ are the same two loaders as the bare names.
    if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
        return None
    owner = _lookup(scope, node.value.id, frames)
    if node.attr == "import_module" and _is_module(owner):
        return _LOADER, f"{node.value.id}.import_module"
    if node.attr == "__import__" and _is_builtins(owner):
        return _DUNDER, f"{node.value.id}.__import__"
    return None


def _expr_kind(scope, node, frames):
    if isinstance(node, ast.Name):
        return _lookup(scope, node.id, frames) or ""
    qualified = _qualified_loader(scope, node, frames)
    if qualified is not None:
        return qualified[0]
    return ""


def _kind_token(kind):
    if isinstance(kind, frozenset):
        return tuple(sorted(kind))
    return kind


def _binding_key(mapping):
    return tuple((name, _kind_token(kind)) for name, kind in sorted(mapping.items()))


def _state_key(state):
    scopes, frames = state
    scope_key = tuple((id(scope), _binding_key(kinds)) for scope, kinds in scopes)
    frame_key = tuple(
        tuple(sorted((id(scope), _binding_key(names)) for scope, names in frame.items())) for frame in frames
    )
    return scope_key, frame_key


def _call_argument(node, index, keyword):
    # name= is the module when the positional argument is absent.
    positional = None
    positional_unknown = False
    for slot, arg in enumerate(node.args):
        if isinstance(arg, ast.Starred):
            positional_unknown = True
            break
        if slot == index:
            positional = arg
            break
    if positional is not None:
        return positional
    found = None
    keyword_unknown = False
    for item in node.keywords:
        if item.arg is None:
            keyword_unknown = True
        elif item.arg == keyword:
            found = item.value
    if found is not None:
        return found
    if positional_unknown or keyword_unknown:
        return _UNKNOWN
    return None


def _literal(node, kind):
    if node is None or node is _UNKNOWN:
        return node
    if kind == "str" and isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if kind == "int" and isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return _UNKNOWN


def _resolve_relative(name, package, level):
    if not isinstance(level, int) or level < 0 or not package:
        return None
    bits = package.rsplit(".", level - 1)
    if len(bits) < level:
        return None
    base = bits[0]
    return f"{base}.{name}" if name else base


def _relative_level(name):
    level = 0
    for character in name:
        if character != ".":
            break
        level += 1
    return level, name[level:]


def _loader_module_name(node):
    raw_name = _literal(_call_argument(node, 0, "name"), "str")
    if not isinstance(raw_name, str):
        return None
    level, remainder = _relative_level(raw_name)
    if level == 0:
        return raw_name
    package = _literal(_call_argument(node, 1, "package"), "str")
    if not isinstance(package, str):
        return None
    return _resolve_relative(remainder, package, level)


def _dunder_module_name(node, file_package):
    raw_name = _literal(_call_argument(node, 0, "name"), "str")
    if not isinstance(raw_name, str):
        return None
    level = _literal(_call_argument(node, 4, "level"), "int")
    if level is None:
        level = 0
    if not isinstance(level, int) or level < 0:
        return None
    if level == 0:
        return raw_name
    return _resolve_relative(raw_name, file_package, level)


def _resolved_dynamic_modules(scope, node, file_package, frames):
    func = node.func
    if isinstance(func, ast.Name):
        tags = _kind_tags(_lookup(scope, func.id, frames))
    else:
        qualified = _qualified_loader(scope, func, frames)
        if qualified is None:
            return []
        tags = _kind_tags(qualified[0])
    found = []
    if _LOADER in tags:
        resolved = _loader_module_name(node)
        if isinstance(resolved, str):
            found.append(resolved)
    if _DUNDER in tags:
        resolved = _dunder_module_name(node, file_package)
        if isinstance(resolved, str) and resolved not in found:
            found.append(resolved)
    return found


def _dynamic_label(scope, func, frames):
    if isinstance(func, ast.Name):
        kind = _lookup(scope, func.id, frames)
        if _is_loader(kind) or _is_dunder(kind):
            return func.id
        return None
    qualified = _qualified_loader(scope, func, frames)
    if qualified is not None:
        return qualified[1]
    return None


class _ImportCollector(ast.NodeVisitor):
    def __init__(self, forbidden, package=None):
        self.forbidden = frozenset(forbidden)
        self.package = package
        self.scope = _Scope("module", None)
        self.found = []
        self._known_hits = set()
        self.cell = None
        # Writes from a deferred body that target an enclosing scope stay in these frames.
        self._frames = []
        self._writes = None
        self._anchor = None
        # Break snapshots for the loop being visited. None means this statement is outside a loop.
        self._break_states = None
        # States before each handler statement. None means this statement is outside a handler.
        self._handler_checkpoints = None
        # Continue snapshots for the loop being visited. None means this statement is outside a loop.
        self._continue_states = None
        # Statements that may raise into the try currently being visited.
        self._exception_points = None
        self._record_seen = True
        # While set, finally is checked again with uncaught bindings and does not record a second history.
        self._widen_deferred = False
        # A later pass of a loop. Hits already recorded on an earlier pass are not reported again.
        self._replay = False
        # Cleanup result for one try and one incoming binding state.
        self._finally_cache = {}
        # Precise incoming states for one finally, then one joined state past the bound.
        self._finally_buckets = {}
        self._finally_joined = {}
        # The finally node whose joined state is being walked. Inner nodes keep their own bound.
        self._finally_joining = None
        # A break or continue has left this straight-line path.
        self._terminated = False
        # Kinds a default captured at the def, keyed by the function or lambda node.
        self._default_kinds = {}

    def _add(self, lineno, package, statement):
        if self.cell is None:
            item = (lineno, package, statement)
        else:
            item = ((self.cell, lineno), package, statement)
        if item in self._known_hits and (self._widen_deferred or self._replay):
            return
        self._known_hits.add(item)
        self.found.append(item)

    def _binding_scope(self, name):
        scope = self.scope
        if name in scope.globals and scope.parent is not None:
            while scope.parent is not None:
                scope = scope.parent
        elif name in scope.nonlocals and scope.parent is not None:
            scope = scope.parent
        return scope

    def _escapes(self, target):
        scope = self._anchor
        while scope is not None:
            if scope is target:
                return True
            scope = scope.parent
        return False

    def _bind(self, name, kind):
        if not name:
            return
        target = self._binding_scope(name)
        stored = kind or ""
        # A deferred body must not hide a loader from a sibling that never calls it.
        if self._writes is not None and self._escapes(target):
            self._writes.setdefault(target, {})[name] = stored
            return
        target.kinds[name] = stored
        if self._record_seen:
            target.seen.setdefault(name, []).append(stored)

    def _snapshot_state(self):
        scopes = []
        scope = self.scope
        while scope is not None:
            scopes.append((scope, dict(scope.kinds)))
            scope = scope.parent
        frames = [{item: dict(names) for item, names in frame.items()} for frame in self._frames]
        return scopes, frames

    def _restore_state(self, state):
        scopes, frames = state
        for scope, kinds in scopes:
            scope.kinds.clear()
            scope.kinds.update(kinds)
        for current, saved in zip(self._frames, frames):
            current.clear()
            for item, names in saved.items():
                current[item] = dict(names)

    def _same_state(self, left, right):
        left_scopes, left_frames = left
        right_scopes, right_frames = right
        if len(left_scopes) != len(right_scopes) or len(left_frames) != len(right_frames):
            return False
        for (_, left_kinds), (_, right_kinds) in zip(left_scopes, right_scopes):
            if left_kinds != right_kinds:
                return False
        return left_frames == right_frames

    def _merge_branches(self, scope, incoming, body, orelse):
        names = set()
        for scopes, frames in (incoming, body, orelse):
            for _item, kinds in scopes:
                names.update(kinds)
            for frame in frames:
                for kinds in frame.values():
                    names.update(kinds)
        self._restore_state(incoming)
        for name in names:
            best = _merge_kinds(
                [
                    _read_binding(scope, name, body[1], _kinds_from(body[0])),
                    _read_binding(scope, name, orelse[1], _kinds_from(orelse[0])),
                ]
            )
            current = _read_binding(scope, name, incoming[1], _kinds_from(incoming[0]))
            if best is _ABSENT or best == current:
                continue
            self._bind(name, best)

    def _push(self, kind):
        self.scope = _Scope(kind, self.scope)

    def _pop(self):
        self.scope = self.scope.parent

    def _visit_signature(self, node):
        self._default_kinds[node] = self._capture_default_kinds(node.args)
        args = node.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None and arg.annotation is not None:
                self.visit(arg.annotation)
        returns = getattr(node, "returns", None)
        if returns is not None:
            self.visit(returns)

    def _capture_default_kinds(self, args):
        # Defaults run at the def, so a parameter can still be that loader.
        kinds = {}
        positional = [*args.posonlyargs, *args.args]
        first_default = len(positional) - len(args.defaults)
        for arg, default in zip(positional[first_default:], args.defaults):
            kinds[arg.arg] = self._visit_value_kind(default)
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            if default is not None:
                kinds[arg.arg] = self._visit_value_kind(default)
        return kinds

    def _bind_arguments(self, node):
        # A default can capture a loader. A parameter with no default stays unknown.
        kinds = self._default_kinds.get(node, {})
        args = node.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None:
                self._bind(arg.arg, kinds.get(arg.arg, ""))

    def _overlay_snapshot(self):
        merged = {}
        for frame in self._frames:
            for scope, names in frame.items():
                merged.setdefault(scope, {}).update(names)
        return {scope: dict(names) for scope, names in merged.items()}

    def _defer(self, node):
        # The body runs later, so it sees bindings written below the definition.
        defined_in = self.scope
        owner = self.scope
        while owner is not None and owner.kind in ("class", "comp"):
            owner = owner.parent
        if owner is None:
            owner = defined_in
        if self._widen_deferred and self._union_deferred_bindings(owner, node):
            return
        owner.deferred.append((defined_in, node, self.cell, self._overlay_snapshot(), self._binding_snapshot()))

    def _union_deferred_bindings(self, owner, node):
        # The continuing pass already queued this body. Fold in bindings from an uncaught raise.
        for _defined_in, deferred, _cell, _snapshot, binding_snapshot in owner.deferred:
            if deferred is not node:
                continue
            kinds_at_def, _seen_at_def = binding_snapshot
            for scope, kinds in kinds_at_def:
                for name, kind in self._visible_kind_map(scope).items():
                    kinds[name] = _merge_kinds([kinds.get(name, _ABSENT), kind])
            return True
        return False

    def _visible_kind_map(self, scope):
        if scope.possible is None:
            return dict(scope.kinds)
        visible = dict(scope.kinds)
        visible.update(scope.possible)
        return visible

    def _binding_snapshot(self):
        # Kinds already visible, plus how many assignments each name has had.
        kinds = []
        seen = []
        scope = self.scope
        while scope is not None:
            kinds.append((scope, self._visible_kind_map(scope)))
            seen.append((scope, {name: len(events) for name, events in scope.seen.items()}))
            scope = scope.parent
        return kinds, seen

    def _install_possible(self, binding_snapshot):
        kinds_at_def, seen_at_def = binding_snapshot
        kinds_map = dict(kinds_at_def)
        seen_map = dict(seen_at_def)
        saved = []
        for scope, _kinds in kinds_at_def:
            saved.append((scope, scope.possible))
            visible_now = self._visible_kind_map(scope)
            possible = dict(visible_now)
            names = set(visible_now) | set(scope.seen) | set(kinds_map.get(scope, {}))
            for name in names:
                at_def = kinds_map.get(scope, {}).get(name, _ABSENT)
                # Assignments after the definition count even when this kind was seen before.
                cursor = seen_map.get(scope, {}).get(name, 0)
                added = scope.seen.get(name, [])[cursor:]
                kind = _possible_kind(at_def, added)
                if kind is not None:
                    possible[name] = kind
            scope.possible = possible
        return saved

    def _restore_possible(self, saved):
        for scope, possible in saved:
            scope.possible = possible

    def _analyze_deferred(self, defined_in, node, cell, snapshot, binding_snapshot):
        saved_scope = self.scope
        saved_cell = self.cell
        saved_frames = self._frames
        saved_writes = self._writes
        saved_anchor = self._anchor
        saved_terminated = self._terminated
        saved_possible = self._install_possible(binding_snapshot)
        own = {}
        self.scope = defined_in
        self.cell = cell
        self._frames = [snapshot, own]
        self._writes = own
        self._anchor = defined_in
        self._terminated = False
        try:
            if isinstance(node, ast.GeneratorExp):
                self._visit_deferred_generator(node)
            else:
                self._push("function")
                self._bind_arguments(node)
                if isinstance(node, ast.Lambda):
                    self.visit(node.body)
                else:
                    for statement in node.body:
                        self.visit(statement)
                self._flush(self.scope)
        finally:
            if self.scope is not defined_in:
                self._pop()
            self._restore_possible(saved_possible)
            self.scope = saved_scope
            self.cell = saved_cell
            self._frames = saved_frames
            self._writes = saved_writes
            self._anchor = saved_anchor
            self._terminated = saved_terminated

    def _flush(self, scope):
        # A generator body can defer a nested callable onto this scope during the flush.
        while scope.deferred:
            pending = scope.deferred
            scope.deferred = []
            for defined_in, node, cell, snapshot, bindings in pending:
                self._analyze_deferred(defined_in, node, cell, snapshot, bindings)

    def _finish(self):
        self._flush(self.scope)

    def visit(self, node):
        if isinstance(node, ast.stmt) and self._terminated:
            return
        if isinstance(node, ast.stmt) and self._exception_points is not None:
            self._exception_points.append(self._snapshot_state())
        super().visit(node)

    def visit_FunctionDef(self, node):
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._visit_signature(node)
        self._bind(node.name, "")
        self._defer(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self._visit_signature(node)
        self._defer(node)

    def visit_ClassDef(self, node):
        for decorator in node.decorator_list:
            self.visit(decorator)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword)
        self._push("class")
        for statement in node.body:
            self.visit(statement)
        self._pop()
        # The name is bound after the body, so the body still sees the previous binding.
        self._bind(node.name, "")

    def visit_Import(self, node):
        for alias in static_import(node).names:
            package = package_root(alias.name)
            if package in self.forbidden:
                self._add(node.lineno, package, _import_statement(alias))
            if alias.asname:
                kind = ""
                if alias.name == "importlib":
                    kind = _MODULE
                elif alias.name == "builtins":
                    kind = _BUILTINS
                self._bind(alias.asname, kind)
            else:
                bound = alias.name.split(".", 1)[0]
                kind = ""
                if bound == "importlib":
                    kind = _MODULE
                elif bound == "builtins":
                    kind = _BUILTINS
                self._bind(bound, kind)

    def visit_ImportFrom(self, node):
        # level 0 only: a relative import names a sibling, not the top-level package.
        found = static_import(node)
        if found.level == 0 and found.module:
            package = package_root(found.module)
            if package in self.forbidden:
                self._add(node.lineno, package, _from_statement(found))
        for alias in found.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            kind = ""
            if found.level == 0 and found.module == "importlib" and alias.name == "import_module":
                kind = _LOADER
            elif found.level == 0 and found.module == "builtins" and alias.name == "__import__":
                kind = _DUNDER
            self._bind(bound, kind)

    def _merge_saved(self, scope, states):
        states = [state for state in states if state is not None]
        if not states:
            return self._snapshot_state()
        self._collapse(scope, states)
        return self._snapshot_state()

    def _condition_states(self, node):
        # True and false outcomes can bind different names when a later operand is skipped.
        if isinstance(node, ast.BoolOp):
            return self._boolop_states(node)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            true_state, false_state = self._condition_states(node.operand)
            return false_state, true_state
        self.visit(node)
        state = self._snapshot_state()
        return state, state

    def _boolop_states(self, node):
        scope = self.scope
        if isinstance(node.op, ast.And):
            false_states = []
            for value in node.values:
                true_state, false_state = self._condition_states(value)
                false_states.append(false_state)
                self._restore_state(true_state)
            return self._snapshot_state(), self._merge_saved(scope, false_states)
        true_states = []
        for value in node.values:
            true_state, false_state = self._condition_states(value)
            true_states.append(true_state)
            self._restore_state(false_state)
        false_state = self._snapshot_state()
        return self._merge_saved(scope, true_states), false_state

    def _bind_match_pattern(self, pattern, kind):
        if isinstance(pattern, ast.MatchAs):
            if pattern.name:
                self._bind(pattern.name, kind or "")
            if pattern.pattern is not None:
                self._bind_match_pattern(pattern.pattern, kind)
            return
        if isinstance(pattern, ast.MatchOr):
            saved = self._snapshot_state()
            exits = []
            for part in pattern.patterns:
                self._restore_state(saved)
                self._bind_match_pattern(part, kind)
                exits.append(self._snapshot_state())
            if exits:
                self._collapse(self.scope, exits)
            return
        if isinstance(pattern, (ast.MatchSequence, ast.MatchClass)):
            parts = pattern.patterns
            if isinstance(pattern, ast.MatchClass):
                parts = [*pattern.patterns, *pattern.kwd_patterns]
            for part in parts:
                self._bind_match_pattern(part, "")
            return
        if isinstance(pattern, ast.MatchMapping):
            for part in pattern.patterns:
                self._bind_match_pattern(part, "")
            if pattern.rest:
                self._bind(pattern.rest, "")
            return
        if isinstance(pattern, ast.MatchStar) and pattern.name:
            self._bind(pattern.name, "")

    def _visit_value_kind(self, node):
        if isinstance(node, ast.IfExp):
            return self._ifexp_kind(node)
        if isinstance(node, ast.NamedExpr):
            return self._named_expr_kind(node)
        self.visit(node)
        return _expr_kind(self.scope, node, self._frames) or ""

    def _ifexp_kind(self, node):
        # Resolve each arm before the join so the value keeps a loader from either arm.
        scope = self.scope
        true_state, false_state = self._condition_states(node.test)
        self._restore_state(true_state)
        body_kind = self._visit_value_kind(node.body)
        body = self._snapshot_state()
        self._restore_state(false_state)
        else_kind = self._visit_value_kind(node.orelse)
        orelse = self._snapshot_state()
        self._merge_branches(scope, true_state, body, orelse)
        merged = _merge_kinds([body_kind, else_kind])
        if merged is _ABSENT:
            return ""
        return merged

    def _named_expr_kind(self, node):
        kind = self._visit_value_kind(node.value)
        scope = self.scope
        while scope.kind == "comp" and scope.parent is not None:
            scope = scope.parent
        saved = self.scope
        self.scope = scope
        for name in _target_names(node.target):
            self._bind(name, kind)
        self.scope = saved
        return kind or ""

    def visit_If(self, node):
        scope = self.scope
        true_state, false_state = self._condition_states(node.test)
        self._restore_state(true_state)
        self._terminated = False
        for statement in node.body:
            self.visit(statement)
        body = self._snapshot_state()
        body_terminated = self._terminated
        self._restore_state(false_state)
        self._terminated = False
        for statement in node.orelse:
            self.visit(statement)
        orelse = self._snapshot_state()
        orelse_terminated = self._terminated
        # A branch that breaks or continues is not a fallthrough binding.
        live = []
        if not body_terminated:
            live.append(body)
        if not orelse_terminated:
            live.append(orelse)
        if not live:
            self._terminated = True
            return
        self._terminated = False
        if len(live) == 1:
            self._restore_state(live[0])
            return
        self._merge_branches(scope, true_state, body, orelse)

    def visit_IfExp(self, node):
        self._ifexp_kind(node)

    def visit_Assert(self, node):
        # The message runs only when the test fails, and that failure can enter a handler.
        true_state, false_state = self._condition_states(node.test)
        if node.msg is not None:
            self._restore_state(false_state)
            self.visit(node.msg)
            if self._exception_points is not None:
                self._exception_points.append(self._snapshot_state())
        self._restore_state(true_state)

    def visit_BoolOp(self, node):
        true_state, false_state = self._boolop_states(node)
        self._merge_saved(self.scope, [true_state, false_state])

    def visit_Match(self, node):
        self.visit(node.subject)
        subject_kind = _expr_kind(self.scope, node.subject, self._frames) or ""
        scope = self.scope
        pending = self._snapshot_state()
        exits = []
        for case in node.cases:
            self._restore_state(pending)
            self._terminated = False
            # The pattern may fail, so the next arm also keeps this state.
            no_match = self._snapshot_state()
            # A capture replaces the name before the guard and the arm run.
            self._bind_match_pattern(case.pattern, subject_kind)
            if case.guard is not None:
                true_state, false_state = self._condition_states(case.guard)
                self._restore_state(true_state)
                self._terminated = False
                for statement in case.body:
                    self.visit(statement)
                if not self._terminated:
                    exits.append(self._snapshot_state())
                # A failed guard still binds, and a refutable pattern may not have matched.
                if _irrefutable_pattern(case.pattern):
                    pending = false_state
                else:
                    pending = self._merge_saved(scope, [no_match, false_state])
                continue
            for statement in case.body:
                self.visit(statement)
            if not self._terminated:
                exits.append(self._snapshot_state())
            # A later case is unreachable once one case always matches.
            if _irrefutable_pattern(case.pattern):
                pending = None
                break
            pending = no_match
        self._terminated = False
        if pending is None and not exits:
            self._terminated = True
            return
        if pending is not None:
            exits.append(pending)
        if exits:
            self._collapse(scope, exits)

    def visit_Assign(self, node):
        kind = self._visit_value_kind(node.value)
        names = []
        simple = True
        for target in node.targets:
            target_names = _target_names(target)
            if not (isinstance(target, ast.Name) and len(target_names) == 1):
                simple = False
                self.visit(target)
            names.extend(target_names)
        for name in names:
            self._bind(name, kind if simple else "")

    def visit_AnnAssign(self, node):
        if node.annotation is not None:
            self.visit(node.annotation)
        kind = ""
        if node.value is not None:
            kind = self._visit_value_kind(node.value)
        if isinstance(node.target, ast.Name):
            if node.value is not None or self.scope.kind == "function":
                self._bind(node.target.id, kind)
        else:
            self.visit(node.target)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        self.visit(node.target)
        for name in _target_names(node.target):
            self._bind(name, "")

    def _collect_loop_exits(self, statements):
        saved_breaks = self._break_states
        saved_continues = self._continue_states
        saved_terminated = self._terminated
        self._break_states = []
        self._continue_states = []
        self._terminated = False
        try:
            for statement in statements:
                self.visit(statement)
                if self._terminated:
                    break
            # A path that breaks does not carry its bindings into else or the next statement.
            fallthrough = None if self._terminated else self._snapshot_state()
            return list(self._break_states), list(self._continue_states), fallthrough
        finally:
            self._break_states = saved_breaks
            self._continue_states = saved_continues
            self._terminated = saved_terminated

    def visit_Break(self, node):
        if self._break_states is not None:
            self._break_states.append(self._snapshot_state())
        self._terminated = True

    def visit_Continue(self, node):
        if self._continue_states is not None:
            self._continue_states.append(self._snapshot_state())
        self._terminated = True

    def _finish_loop(self, scope, incoming, breaks, continues, orelse):
        ran = self._snapshot_state()
        # Zero iterations leave the incoming bindings unchanged, so a later call can still use the loader.
        self._merge_branches(scope, incoming, ran, incoming)
        continues = [state for state in continues if state is not None]
        if continues:
            # A continue can skip a later reset and still reach the loop exit.
            self._collapse(scope, [self._snapshot_state(), *continues])
        # Normal completion reaches else. A break skips else and reaches the next statement.
        else_terminated = False
        if orelse:
            self._terminated = False
            for statement in orelse:
                self.visit(statement)
            else_terminated = self._terminated
        if not breaks:
            return
        # A break keeps the bindings from that point and skips the else clause.
        reaching = list(breaks)
        if not else_terminated:
            reaching.append(self._snapshot_state())
        self._collapse(scope, reaching)
        # The break reaches the next statement even when else continues an outer loop.
        self._terminated = False

    def _stabilize_loop(self, scope, entry, step):
        saved_widen = self._widen_deferred
        saved_replay = self._replay
        breaks = []
        continues = []
        fallthrough = None
        try:
            for _pass in range(_LOOP_PASS_LIMIT):
                self._restore_state(entry)
                breaks, continues, fallthrough = step()
                parts = [entry, *[state for state in continues if state is not None]]
                if fallthrough is not None:
                    parts.append(fallthrough)
                new_entry = self._merge_saved(scope, parts)
                if self._same_state(new_entry, entry):
                    break
                entry = new_entry
                # The next pass may see a loader bound on a previous iteration.
                self._widen_deferred = True
                self._replay = True
        finally:
            self._widen_deferred = saved_widen
            self._replay = saved_replay
        # A body that always breaks has no fallthrough. Else keeps the state from before the loop.
        self._restore_state(fallthrough if fallthrough is not None else entry)
        return breaks, continues

    def visit_For(self, node):
        self.visit(node.iter)
        scope = self.scope
        incoming = self._snapshot_state()
        targets = _target_names(node.target)

        def step():
            for name in targets:
                self._bind(name, "")
            self.visit(node.target)
            return self._collect_loop_exits(node.body)

        breaks, continues = self._stabilize_loop(scope, incoming, step)
        self._finish_loop(scope, incoming, breaks, continues, node.orelse)

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        scope = self.scope
        incoming = self._snapshot_state()
        # A break in the body exits this loop. A break in else exits the enclosing loop.
        exits = {"false": incoming}

        def step():
            true_state, false_state = self._condition_states(node.test)
            if exits["false"] is incoming:
                exits["false"] = false_state
            exits["last_false"] = false_state
            self._restore_state(true_state)
            return self._collect_loop_exits(node.body)

        breaks, continues = self._stabilize_loop(scope, incoming, step)
        self._finish_loop(
            scope,
            exits["false"],
            breaks,
            [*continues, exits.get("last_false")],
            node.orelse,
        )

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                for name in _target_names(item.optional_vars):
                    self._bind(name, "")
                self.visit(item.optional_vars)
        for statement in node.body:
            self.visit(statement)

    visit_AsyncWith = visit_With

    def _collapse(self, scope, states):
        self._restore_state(states[0])
        for other in states[1:]:
            base = self._snapshot_state()
            self._merge_branches(scope, base, base, other)

    def _cleanup_key(self, node, state):
        scopes, _frames = state
        possible = tuple(None if scope.possible is None else _binding_key(scope.possible) for scope, _kinds in scopes)
        return (
            id(node),
            _state_key(state),
            possible,
            self._break_states is None,
            self._continue_states is None,
        )

    def _remember_finally(self, key, breaks, break_base, continues, continue_base):
        # Each incoming state keeps the exit recorded for that state.
        self._finally_cache[key] = (
            self._snapshot_state(),
            list(breaks[break_base:]) if breaks is not None else None,
            list(continues[continue_base:]) if continues is not None else None,
        )

    def _reuse_finally(self, cached):
        outgoing, breaks, continues = cached
        self._restore_state(outgoing)
        if self._break_states is not None and breaks:
            self._break_states.extend(breaks)
        if self._continue_states is not None and continues:
            self._continue_states.extend(continues)

    def _join_states(self, states):
        # Union loader kinds so one cleanup covers every joined incoming state.
        saved_record = self._record_seen
        saved_writes = self._writes
        self._record_seen = False
        self._writes = None
        try:
            self._restore_state(states[0])
            joined = self._snapshot_state()
            scope = self.scope
            for other in states[1:]:
                self._merge_branches(scope, joined, joined, other)
                joined = self._snapshot_state()
            return joined
        finally:
            self._record_seen = saved_record
            self._writes = saved_writes

    def _visit_joined_finally(self, node, incoming, incoming_key):
        previous = self._finally_joined.get(id(node))
        if previous is None:
            parts = [*self._finally_buckets[id(node)], incoming]
        else:
            parts = [previous, incoming]
        joined = self._join_states(parts)
        self._finally_joined[id(node)] = joined
        joined_key = self._cleanup_key(node, joined)
        cached = self._finally_cache.get(joined_key)
        if cached is not None:
            self._finally_cache[incoming_key] = cached
            self._reuse_finally(cached)
            return
        saved_joining = self._finally_joining
        self._finally_joining = node
        try:
            self._restore_state(joined)
            self._visit_finalbody(node)
        finally:
            self._finally_joining = saved_joining
        cached = self._finally_cache.get(joined_key)
        if cached is not None:
            self._finally_cache[incoming_key] = cached

    def _visit_finalbody(self, node):
        # Same bindings reuse this cleanup instead of walking every nested path again.
        if not node.finalbody:
            return
        incoming = self._snapshot_state()
        key = self._cleanup_key(node, incoming)
        cached = self._finally_cache.get(key)
        if cached is not None:
            self._reuse_finally(cached)
            return
        if self._finally_joining is not node:
            bucket = self._finally_buckets.setdefault(id(node), [])
            if len(bucket) >= _FINALLY_STATE_LIMIT:
                self._visit_joined_finally(node, incoming, key)
                return
            bucket.append(incoming)
        breaks = self._break_states
        continues = self._continue_states
        break_base = len(breaks) if breaks is not None else None
        continue_base = len(continues) if continues is not None else None
        # Break and continue still run finally. A jump inside finally replaces that exit.
        saved_terminated = self._terminated
        self._terminated = False
        try:
            for statement in node.finalbody:
                self.visit(statement)
            self._remember_finally(key, breaks, break_base, continues, continue_base)
        finally:
            if not self._terminated:
                self._terminated = saved_terminated

    def _replay_finally_on_states(self, node, states, start, end):
        # A break or continue runs each enclosing finally before the loop merges that state.
        if states is None or start is None or end is None or not node.finalbody:
            return
        pending = states[start:end]
        if not pending:
            return
        saved_state = self._snapshot_state()
        saved_breaks = self._break_states
        saved_continues = self._continue_states
        saved_record = self._record_seen
        saved_widen = self._widen_deferred
        saved_replay = self._replay
        updated = []
        self._record_seen = False
        self._widen_deferred = True
        self._replay = True
        try:
            for state in pending:
                self._restore_state(state)
                self._break_states = None
                self._continue_states = None
                self._visit_finalbody(node)
                updated.append(self._snapshot_state())
        finally:
            self._record_seen = saved_record
            self._widen_deferred = saved_widen
            self._replay = saved_replay
            self._break_states = saved_breaks
            self._continue_states = saved_continues
            self._restore_state(saved_state)
        if len(updated) == len(pending):
            states[start:end] = updated

    def _replay_finally_on_jumps(self, node, break_start, break_end, continue_start, continue_end):
        self._replay_finally_on_states(node, self._break_states, break_start, break_end)
        self._replay_finally_on_states(node, self._continue_states, continue_start, continue_end)

    def visit_Try(self, node):
        scope = self.scope
        break_start = len(self._break_states) if self._break_states is not None else None
        continue_start = len(self._continue_states) if self._continue_states is not None else None
        saved_points = self._exception_points
        checkpoints = []
        else_checkpoints = []
        self._exception_points = checkpoints
        self._terminated = False
        try:
            for statement in node.body:
                self.visit(statement)
            body_terminated = self._terminated
            self._exception_points = else_checkpoints
            self._terminated = False
            if not body_terminated:
                for statement in node.orelse:
                    self.visit(statement)
            orelse_terminated = self._terminated
            # A break leaves this path without skipping a handler that can still run.
            success = None if body_terminated or orelse_terminated else self._snapshot_state()
            # Handlers and finally are not statements of this body, and not of an enclosing body.
            self._exception_points = None
            handler_states = []
            handler_checkpoints = []
            if node.handlers and checkpoints:
                # A handler can see a binding made before a raise in a nested statement.
                self._collapse(scope, checkpoints)
                entry = self._snapshot_state()
                saved_checkpoints = self._handler_checkpoints
                self._handler_checkpoints = handler_checkpoints
                try:
                    for handler in node.handlers:
                        self._restore_state(entry)
                        self._terminated = False
                        self.visit(handler)
                        if not self._terminated:
                            handler_states.append(self._snapshot_state())
                finally:
                    self._handler_checkpoints = saved_checkpoints
            fallthrough = [state for state in (success, *handler_states) if state is not None]
            if not fallthrough:
                self._terminated = True
            else:
                self._terminated = False
                self._collapse(scope, fallthrough)
            break_end = len(self._break_states) if self._break_states is not None else None
            continue_end = len(self._continue_states) if self._continue_states is not None else None
            # An uncaught raise still runs finally, then can enter an enclosing handler.
            exceptional = [*checkpoints, *else_checkpoints, *handler_checkpoints]
            if not node.finalbody:
                self._forward_uncaught(saved_points, exceptional)
                return
            if not exceptional:
                self._visit_finalbody(node)
                self._replay_finally_on_jumps(node, break_start, break_end, continue_start, continue_end)
                return
            continuing = self._snapshot_state()
            self._visit_finalbody(node)
            after_continuing = self._snapshot_state()
            saved_record = self._record_seen
            saved_widen = self._widen_deferred
            saved_replay = self._replay
            self._record_seen = False
            self._widen_deferred = True
            self._replay = True
            try:
                self._restore_state(continuing)
                self._collapse(scope, exceptional)
                exceptional_state = self._snapshot_state()
                self._merge_branches(scope, continuing, continuing, exceptional_state)
                # Skip the second visit when uncaught bindings match the ones already checked.
                if not self._same_state(self._snapshot_state(), continuing):
                    self._visit_finalbody(node)
            finally:
                self._record_seen = saved_record
                self._widen_deferred = saved_widen
                self._replay = saved_replay
                self._restore_state(after_continuing)
            self._forward_try_exit(saved_points, node, exceptional_state, continuing, after_continuing)
            self._replay_finally_on_jumps(node, break_start, break_end, continue_start, continue_end)
        finally:
            self._exception_points = saved_points

    visit_TryStar = visit_Try

    def visit_ExceptHandler(self, node):
        if node.type is not None:
            self.visit(node.type)
        self._bind(node.name, "")
        for statement in node.body:
            if self._terminated:
                break
            # A later statement can raise and still enter finally with this binding.
            if self._handler_checkpoints is not None:
                self._handler_checkpoints.append(self._snapshot_state())
            self.visit(statement)

    def _forward_uncaught(self, saved_points, states):
        # These exits can enter an enclosing handler. They are not the path after the try.
        if saved_points is None:
            return
        for state in states:
            if state is not None:
                saved_points.append(state)

    def _finally_on_state(self, node, state):
        saved_state = self._snapshot_state()
        saved_breaks = self._break_states
        saved_continues = self._continue_states
        saved_record = self._record_seen
        saved_widen = self._widen_deferred
        saved_replay = self._replay
        saved_points = self._exception_points
        saved_handlers = self._handler_checkpoints
        self._record_seen = False
        self._widen_deferred = True
        self._replay = True
        self._exception_points = None
        self._handler_checkpoints = None
        try:
            self._restore_state(state)
            self._break_states = None
            self._continue_states = None
            self._visit_finalbody(node)
            return self._snapshot_state()
        finally:
            self._record_seen = saved_record
            self._widen_deferred = saved_widen
            self._replay = saved_replay
            self._exception_points = saved_points
            self._handler_checkpoints = saved_handlers
            self._break_states = saved_breaks
            self._continue_states = saved_continues
            self._restore_state(saved_state)

    def _forward_try_exit(self, saved_points, node, exceptional_state, continuing, after_continuing):
        if saved_points is None:
            return
        # Same incoming bindings mean the finally result already in hand is the uncaught exit.
        if self._same_state(exceptional_state, continuing):
            saved_points.append(after_continuing)
            return
        saved_points.append(self._finally_on_state(node, exceptional_state))

    def visit_NamedExpr(self, node):
        self._named_expr_kind(node)

    def visit_Global(self, node):
        self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(node.names)

    def _comprehension(self, node):
        if node.generators:
            self.visit(node.generators[0].iter)
        # No items skips the element, so that assignment is not the only binding.
        scope = self.scope
        skipped = self._snapshot_state()
        self._push("comp")
        for index, generator in enumerate(node.generators):
            for name in _target_names(generator.target):
                self._bind(name, "")
            if index:
                self.visit(generator.iter)
            for condition in generator.ifs:
                true_state, _false_state = self._condition_states(condition)
                self._restore_state(true_state)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self._pop()
        self._merge_branches(scope, skipped, self._snapshot_state(), skipped)

    visit_ListComp = _comprehension
    visit_SetComp = _comprehension
    visit_DictComp = _comprehension

    def visit_GeneratorExp(self, node):
        # The leftmost iterable runs now. The rest runs when the generator is consumed.
        if node.generators:
            self.visit(node.generators[0].iter)
        self._defer(node)

    def _visit_deferred_generator(self, node):
        self._push("comp")
        for index, generator in enumerate(node.generators):
            for name in _target_names(generator.target):
                self._bind(name, "")
            if index:
                self.visit(generator.iter)
            for condition in generator.ifs:
                true_state, _false_state = self._condition_states(condition)
                self._restore_state(true_state)
        self.visit(node.elt)
        self._flush(self.scope)

    def _visit_in_child(self, statements):
        # Timed code runs in a function: it can read kernel bindings, but its assignments stay local.
        parent = self.scope
        self._push("function")
        try:
            for statement in statements:
                self.visit(statement)
            self._flush(self.scope)
        finally:
            self.scope = parent

    def _visit_timeit_marker(self, node):
        source = node.args[0].value
        try:
            tree = parse_python(source)
        except SyntaxError as exc:
            exc.lineno = node.lineno
            raise
        if node.lineno > 1:
            ast.increment_lineno(tree, node.lineno - 1)
        self._visit_in_child(tree.body)

    def visit_Call(self, node):
        if _is_timeit_marker(node):
            self._visit_timeit_marker(node)
            return
        label = _dynamic_label(self.scope, node.func, self._frames)
        if label is not None:
            for module_name in _resolved_dynamic_modules(self.scope, node, self.package, self._frames):
                package = package_root(module_name)
                if package in self.forbidden:
                    self._add(node.lineno, package, f"{label}({module_name!r})")
        self.generic_visit(node)


def hits_in_tree(tree, forbidden, package=None):
    collector = _ImportCollector(forbidden, package)
    collector.visit(tree)
    collector._finish()
    return collector.found


def group_hits(rel, hits):
    grouped = defaultdict(list)
    for lineno, package, statement in hits:
        grouped[(rel, package)].append((lineno, statement))
    return grouped


def messages_over_pin(grouped, pins):
    messages = []
    for rel, package in sorted(grouped):
        hits = grouped[(rel, package)]
        allowance = pins.get((rel, package), 0)
        if len(hits) <= allowance:
            continue
        messages.append(f"{rel}: {len(hits)} imports of {package}, allowance {allowance}")
        for lineno, statement in sorted(hits):
            messages.append(f"{rel}:{_format_lineno(lineno)}: {statement}")
    return messages


def _tree_name(rel):
    return rel.split("/", 1)[0]


def _rel(path):
    # absolute() so a symlink stays under the ttnn/ or models/ directory that contains it.
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path.absolute().relative_to(_REPO_ROOT).as_posix()


def _tracked_scan_paths():
    # The index includes newly staged files and omits ignored and untracked ones.
    try:
        output = subprocess.check_output(
            ["git", "ls-files", "-z", "--", *sorted(_FORBIDDEN)],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    paths = []
    for raw in output.split(b"\0"):
        if not raw or not raw.endswith(tuple(suffix.encode() for suffix in _SCAN_SUFFIXES)):
            continue
        rel = raw.decode("utf-8", "surrogateescape")
        if _tree_name(rel) not in _FORBIDDEN:
            continue
        paths.append(_REPO_ROOT / rel)
    paths.sort(key=_rel)
    return paths


def _as_repo_path(arg):
    path = Path(arg)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path


def _resolve_or_none(path):
    # resolve() raises RuntimeError for a symlink cycle before Python 3.13.
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return None


def _requests_full_audit(argv):
    triggers = {_SCRIPT, _PYTHON_IMPORTS}
    for arg in argv:
        if _resolve_or_none(_as_repo_path(arg)) in triggers:
            return True
    return False


def _tracked_symlinks():
    # Mode 120000 is a symlink. Listing those avoids stating every tracked file.
    try:
        output = subprocess.check_output(
            ["git", "ls-files", "-z", "--stage", "--", *sorted(_FORBIDDEN)],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    links = []
    for raw in output.split(b"\0"):
        if not raw.startswith(b"120000 "):
            continue
        tab = raw.find(b"\t")
        if tab == -1:
            continue
        rel = raw[tab + 1 :].decode("utf-8", "surrogateescape")
        if _tree_name(rel) not in _FORBIDDEN or not rel.endswith(_SCAN_SUFFIXES):
            continue
        links.append(_REPO_ROOT / rel)
    return links


def _symlinks_for_targets(targets):
    wanted = set()
    for path in targets:
        resolved = _resolve_or_none(path)
        if resolved is not None:
            wanted.add(resolved)
    if not wanted:
        return []
    links = _tracked_symlinks()
    if links is None:
        return None
    matches = []
    for path in links:
        resolved = _resolve_or_none(path)
        if resolved is not None and resolved in wanted:
            matches.append(path)
    return matches


def _selected_paths(argv):
    selected = []
    seen = set()
    targets = []
    for arg in argv:
        path = _as_repo_path(arg)
        # Match link targets of every suffix, then scan only .py and .ipynb paths directly.
        if path.is_dir() or not (path.is_file() or path.is_symlink()):
            continue
        targets.append(path)
        if path.suffix not in _SCAN_SUFFIXES:
            continue
        try:
            rel = _rel(path)
        except ValueError:
            continue
        if _tree_name(rel) not in _FORBIDDEN:
            continue
        if rel not in seen:
            seen.add(rel)
            selected.append(path)
    if not targets:
        return selected
    # A changed file is also scanned through each tracked link that points at it.
    links = _symlinks_for_targets(targets)
    if links is None:
        return None
    for link in links:
        rel = _rel(link)
        if rel not in seen:
            seen.add(rel)
            selected.append(link)
    return selected


def _iter_paths(argv):
    # No arguments, or this script among them, audits every tracked file in scope.
    if not argv or _requests_full_audit(argv):
        return _tracked_scan_paths()
    return _selected_paths(argv)


def _magic_token(line):
    stripped = line.lstrip()
    if not stripped:
        return ""
    return stripped.split(None, 1)[0]


def _is_magic_token(token):
    return _MAGIC_TOKEN.match(token) is not None


def _blank_line(line):
    return "\n" if line.endswith("\n") else ""


def _is_shell_statement(stripped):
    return stripped.startswith("!") and not stripped.startswith("!=")


def _shell_assignment(line):
    newline = "\n" if line.endswith("\n") else ""
    body = line[:-1] if newline else line
    match = _SHELL_ASSIGN.match(body)
    if not match:
        return None
    return f"{match.group(1)}{match.group(2)} = None{newline}"


def _split_magic_line(line):
    ending = "\n" if line.endswith("\n") else ""
    body = line[:-1] if ending else line
    stripped = body.lstrip()
    indent = body[: len(body) - len(stripped)]
    pieces = stripped.split(None, 1)
    token = pieces[0] if pieces else ""
    rest = pieces[1] if len(pieces) > 1 else ""
    return indent, token, rest, ending


def _end_of_token(text, index):
    if index >= len(text):
        return index
    if text[index] in "\"'":
        quote = text[index]
        index += 1
        while index < len(text) and text[index] != quote:
            if text[index] == "\\" and index + 1 < len(text):
                index += 2
                continue
            index += 1
        return min(index + 1, len(text))
    while index < len(text) and not text[index].isspace():
        index += 1
    return index


def _strip_short_options(rest, with_arg, flags):
    # Drop this magic's short options. None means the option list belongs to another magic.
    index = 0
    length = len(rest)
    while True:
        while index < length and rest[index].isspace():
            index += 1
        if index >= length or rest[index] != "-":
            break
        cursor = index + 1
        if cursor >= length or rest[cursor] in "- ":
            return None
        takes_argument = False
        while cursor < length and not rest[cursor].isspace():
            flag = rest[cursor]
            if flag not in with_arg and flag not in flags:
                return None
            cursor += 1
            if flag in with_arg:
                takes_argument = True
                break
        if not takes_argument:
            index = cursor
            continue
        if cursor < length and not rest[cursor].isspace():
            index = _end_of_token(rest, cursor)
            continue
        index = cursor
        while index < length and rest[index].isspace():
            index += 1
        if index >= length:
            return None
        index = _end_of_token(rest, index)
    return rest[index:].strip()


def _strip_timeit_options(rest):
    # %timeit takes IPython's short options (-n, -r, -t, -c, -p, -q, -o). The rest is Python.
    return _strip_short_options(rest, _TIMEIT_WITH_ARG, _TIMEIT_FLAGS)


def _strip_prun_options(rest):
    return _strip_short_options(rest, _PRUN_WITH_ARG, _PRUN_FLAGS)


def _line_magic_statement(token, rest):
    if token == "%prun":
        return _strip_prun_options(rest)
    if token == "%time":
        return rest.strip()
    if rest.startswith("import ") or rest.startswith("from "):
        return rest
    return None


def _timeit_marker_call(statement):
    return f"{_TIMEIT_MARKER}({statement.strip()!r}, {_TIMEIT_MARKER_ARG}=True)"


def _is_timeit_marker(node):
    # The keyword is emitted by notebook normalization. A handwritten call is not a payload.
    if (
        not isinstance(node.func, ast.Name)
        or node.func.id != _TIMEIT_MARKER
        or len(node.args) != 1
        or len(node.keywords) != 1
    ):
        return False
    argument = node.args[0]
    keyword = node.keywords[0]
    return (
        keyword.arg == _TIMEIT_MARKER_ARG
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        and isinstance(argument, ast.Constant)
        and isinstance(argument.value, str)
    )


def _timeit_marker_line(indent, statement, ending):
    if statement is None or not statement.strip():
        return f"{indent}pass{ending}"
    return f"{indent}{_timeit_marker_call(statement)}{ending}"


def _help_pass_line(line):
    # IPython's ? / ?? help is not Python. Keep the line so the rest of the cell still parses.
    newline = "\n" if line.endswith("\n") else ""
    body = line[:-1] if newline else line
    match = _HELP_LINE.match(body)
    if match is None:
        return None
    return f"{match.group('indent')}pass{newline}"


def _timeit_cell_source(source):
    # %%timeit runs the whole cell in a function, so none of its assignments belong to the notebook.
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        token = _magic_token(line)
        if not token:
            continue
        indent, magic, rest, ending = _split_magic_line(line)
        if magic != "%%timeit":
            return None
        lines[index] = _python_or_pass(indent, _strip_timeit_options(rest), ending)
        return "".join(lines)
    return None


def _python_or_pass(indent, statement, ending):
    if statement is None or not statement.strip():
        return f"{indent}pass{ending}"
    return f"{indent}{statement.strip()}{ending}"


def _is_expression(source):
    try:
        ast.parse(source, mode="eval")
    except SyntaxError:
        return False
    return True


def _magic_payload(token, rest):
    if token in ("%timeit", "%%timeit"):
        return _strip_timeit_options(rest)
    if token in ("%prun", "%%prun"):
        return _strip_prun_options(rest)
    return rest.strip()


def _magic_assignment(line):
    # directory = %pwd is an assignment, not a line magic. %time returns the payload's value.
    newline = "\n" if line.endswith("\n") else ""
    body = line[:-1] if newline else line
    match = _MAGIC_ASSIGN.match(body)
    if not match:
        return None
    indent, targets, token, rest = match.group(1), match.group(2), match.group(3), match.group(4) or ""
    if token not in _SCAN_MAGICS:
        return f"{indent}{targets} = None{newline}"
    payload = _magic_payload(token, rest)
    if payload is None or not payload.strip():
        return f"{indent}{targets} = None{newline}"
    payload = payload.strip()
    if token in _VALUE_MAGICS and _is_expression(payload):
        return f"{indent}{targets} = {payload}{newline}"
    if token in _VALUE_MAGICS:
        return f"{indent}{payload}; {targets} = None{newline}"
    return f"{indent}{targets} = {_timeit_marker_call(payload)}{newline}"


class _LineState:
    # Notebook commands are rewritten only where a Python statement can start.

    def __init__(self):
        self.quote = None
        self.triple = False
        self.depth = 0
        self.continued = False

    def at_statement_start(self):
        return self.quote is None and self.depth == 0 and not self.continued

    def feed(self, line):
        body = line[:-1] if line.endswith("\n") else line
        self.continued = False
        index = 0
        length = len(body)
        while index < length:
            if self.quote is not None:
                index = self._feed_string(body, index)
                continue
            char = body[index]
            if char == "#":
                break
            if char == "\\":
                if index + 1 >= length:
                    self.continued = True
                    break
                index += 2
                continue
            if char in "([{":
                self.depth += 1
                index += 1
                continue
            if char in ")]}":
                if self.depth:
                    self.depth -= 1
                index += 1
                continue
            started = self._string_at(body, index)
            if started is not None:
                quote_at, quote, triple = started
                self.quote = quote
                self.triple = triple
                index = quote_at + (3 if triple else 1)
                continue
            index += 1

    def _feed_string(self, body, index):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            return index + 2
        if self.triple and body.startswith(self.quote * 3, index):
            self.quote = None
            self.triple = False
            return index + 3
        if not self.triple and char == self.quote:
            self.quote = None
            return index + 1
        return index + 1

    def _string_at(self, body, index):
        if index > 0 and (body[index - 1].isalnum() or body[index - 1] == "_"):
            return None
        cursor = index
        while cursor < len(body) and body[cursor] in "rRuUbBfF":
            cursor += 1
            if cursor - index > 2:
                return None
        prefix = body[index:cursor].lower()
        if prefix not in _STRING_PREFIXES:
            return None
        if cursor >= len(body) or body[cursor] not in "\"'":
            return None
        quote = body[cursor]
        return cursor, quote, body.startswith(quote * 3, cursor)


def _rewrite_statement(line):
    assignment = _shell_assignment(line)
    if assignment is not None:
        return assignment
    magic_assignment = _magic_assignment(line)
    if magic_assignment is not None:
        return magic_assignment
    stripped = line.lstrip()
    token = _magic_token(line)
    if _is_shell_statement(stripped):
        indent = line[: len(line) - len(stripped)]
        return f"{indent}pass{_blank_line(line)}"
    if _is_magic_token(token) and token.startswith("%%"):
        return _blank_line(line)
    if _is_magic_token(token):
        indent, magic, rest, ending = _split_magic_line(line)
        if magic == "%timeit":
            return _timeit_marker_line(indent, _strip_timeit_options(rest), ending)
        return _python_or_pass(indent, _line_magic_statement(magic, rest), ending)
    return _help_pass_line(line)


def _normalize_cell(source):
    # A non-Python cell magic or shell escape is not code. A dropped line magic becomes pass so the block stays valid.
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        token = _magic_token(line)
        if not token:
            continue
        if _is_magic_token(token) and token.startswith("%%") and token not in _PYTHON_CELL_MAGICS:
            return ""
        if token in _PYTHON_CELL_MAGICS:
            indent, magic, rest, ending = _split_magic_line(line)
            if magic == "%%timeit":
                lines[index] = _python_or_pass(indent, _strip_timeit_options(rest), ending)
            elif magic == "%%prun":
                lines[index] = _python_or_pass(indent, _strip_prun_options(rest), ending)
            else:
                lines[index] = _blank_line(line)
        break
    state = _LineState()
    normalized = []
    for line in lines:
        if state.at_statement_start():
            rewritten = _rewrite_statement(line)
            if rewritten is not None:
                normalized.append(rewritten)
                state.feed(rewritten)
                continue
        normalized.append(line)
        state.feed(line)
    return "".join(normalized)


def _cell_text(cell):
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(part for part in source if isinstance(part, str))
    if isinstance(source, str):
        return source
    return ""


def _notebook_cells(text):
    try:
        notebook = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid notebook ({exc.msg})") from exc
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list):
        raise ValueError("invalid notebook (no cells)")
    parsed = []
    for index, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = _cell_text(cell)
        if not source.strip():
            continue
        parsed.append((index, source))
    return parsed


def _parse_notebook_source(source, filename):
    # Parse the cell as written. Normalize magics and shell escapes only when that fails.
    try:
        return parse_python(source, filename)
    except SyntaxError:
        normalized = _normalize_cell(source)
    if not normalized.strip():
        return None
    return parse_python(normalized, filename)


def _script_program(rest):
    tokens = rest.split()
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in _SCRIPT_FLAGS:
            index += 1
            continue
        option = token.split("=", 1)[0]
        if option in _SCRIPT_OPTIONS_WITH_ARG:
            index += 1 if "=" in token else 2
            continue
        if token.startswith("-"):
            return None
        return token
    return None


def _subprocess_python_source(source):
    # %%python, %%python3, and %%script python/python3 run the cell body in a new interpreter.
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        token = _magic_token(line)
        if not token:
            continue
        _indent, magic, rest, _ending = _split_magic_line(line)
        script_python = magic == "%%script" and _script_program(rest) in _SCRIPT_PYTHON
        if magic not in _SUBPROCESS_PYTHON_CELLS and not script_python:
            return None
        lines[index] = _blank_line(line)
        return "".join(lines)
    return None


def _hits_in_fresh_collector(source, filename, forbidden, cell):
    tree = parse_python(source, filename)
    collector = _ImportCollector(forbidden)
    collector.cell = cell
    collector.visit(tree)
    collector._finish()
    return collector.found


def _notebook_hits(rel, text, forbidden):
    # Cells share a kernel, so a binding in an earlier code cell is visible later.
    try:
        cells = _notebook_cells(text)
    except ValueError as exc:
        return [], [f"{rel}: {exc}"]
    collector = _ImportCollector(forbidden)
    errors = []
    found = []
    for index, source in cells:
        separate = _subprocess_python_source(source)
        if separate is not None:
            if not separate.strip():
                continue
            try:
                found.extend(_hits_in_fresh_collector(separate, f"{rel} cell {index}", forbidden, index))
            except SyntaxError as exc:
                errors.append(parse_failure(f"{rel}:cell {index}", exc))
            continue
        timeit_source = _timeit_cell_source(source)
        if timeit_source is not None:
            try:
                tree = _parse_notebook_source(timeit_source, f"{rel} cell {index}")
                if tree is not None:
                    collector.cell = index
                    collector._visit_in_child(tree.body)
            except SyntaxError as exc:
                errors.append(parse_failure(f"{rel}:cell {index}", exc))
            continue
        try:
            tree = _parse_notebook_source(source, f"{rel} cell {index}")
            if tree is None:
                continue
            collector.cell = index
            collector.visit(tree)
        except SyntaxError as exc:
            errors.append(parse_failure(f"{rel}:cell {index}", exc))
            continue
    collector._finish()
    found.extend(collector.found)
    return found, errors


def _package_of(rel):
    # __package__ for models/sub/foo.py is models.sub, and an __init__.py keeps its directory.
    if not rel.endswith(".py") or "/" not in rel:
        return None
    return rel.rsplit("/", 1)[0].replace("/", ".")


def _hits_for_source(rel, suffix, text, forbidden):
    if suffix == ".ipynb":
        return _notebook_hits(rel, text, forbidden)
    try:
        tree = parse_python(text, rel)
    except SyntaxError as exc:
        return [], [parse_failure(rel, exc)]
    return hits_in_tree(tree, forbidden, _package_of(rel)), []


def _regular_file_in_checkout(path):
    # Follow a link only when it names a regular file inside this checkout.
    resolved = _resolve_or_none(path)
    if resolved is None:
        return False
    try:
        resolved.relative_to(_REPO_ROOT)
    except ValueError:
        return False
    return resolved.is_file()


def scan(argv):
    grouped = defaultdict(list)
    paths = _iter_paths(argv)
    if paths is None:
        return grouped, ["failed to list tracked files under ttnn/ and models/"]
    errors = []
    for path in paths:
        rel = _rel(path)
        if not _regular_file_in_checkout(path):
            continue
        forbidden = _FORBIDDEN[_tree_name(rel)]
        try:
            raw = read_python_bytes(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{rel}: failed to read ({exc})")
            continue
        if path.suffix == ".ipynb":
            try:
                source = raw.decode("utf-8")
            except UnicodeError as exc:
                errors.append(f"{rel}: failed to read ({exc})")
                continue
        else:
            # parse_python reads the encoding cookie and a UTF-8 BOM from the raw bytes.
            source = raw
        hits, parse_errors = _hits_for_source(rel, path.suffix, source, forbidden)
        errors.extend(parse_errors)
        for key, grouped_hits in group_hits(rel, hits).items():
            grouped[key].extend(grouped_hits)
    return grouped, errors


def main(argv):
    grouped, errors = scan(argv)
    violations = errors + messages_over_pin(grouped, PINS)
    if violations:
        print(_HEADER)
        for violation in violations:
            print(violation)
        return 1
    print("No cross-layer imports under ttnn/ or models/.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
