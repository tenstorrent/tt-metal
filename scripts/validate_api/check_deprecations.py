#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pydantic==2.14.4",
#     "pydantic-settings==2.15.0",
#     "tree-sitter==0.26.1",
#     "tree-sitter-cpp==0.23.4",
#     "tree-sitter-python==0.25.0",
# ]
# ///
"""Check staged or committed changes against the Metalium and TTNN deprecation policies.

The components exchange Pydantic models: snapshot collection, extraction, API filtering, comparison,
history annotation, policy evaluation, and reporting. Only evidence-backed violations block; see
scripts/validate_api/README.md for configuration, coverage, and limitations.
"""

from __future__ import annotations

import bisect
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from pathlib import Path
from typing import Protocol

import tree_sitter_cpp
import tree_sitter_python
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError
from tree_sitter import Language as TreeSitterLanguage
from tree_sitter import Node, Parser, Query, QueryCursor


class _StrEnum(str, Enum):
    """String enumeration that formats as its value."""

    def __str__(self) -> str:
        """Return the string value of this member."""
        return self.value


class ParameterKind(_StrEnum):
    """Parameter passing kind for Python and C++ callables."""

    POSITIONAL_ONLY = "positional_only"
    POSITIONAL_OR_KEYWORD = "positional_or_keyword"
    VAR_POSITIONAL = "var_positional"
    KEYWORD_ONLY = "keyword_only"
    VAR_KEYWORD = "var_keyword"
    CPP = "cpp"


class SignalKind(_StrEnum):
    """Kind of recognized deprecation marker."""

    CPP_ATTRIBUTE = "cpp_attribute"
    PYTHON_HELPER = "python_helper"
    CPP_HELPER = "cpp_helper"
    WARNINGS_WARN = "warnings_warn"
    PYERR_WARNEX = "pyerr_warnex"
    LOG_MESSAGE = "log_message"
    DOCSTRING_NOTE = "docstring_note"
    DOCSTRING_TEXT = "docstring_text"


class DeclKind(_StrEnum):
    """Kind of extracted language declaration."""

    FUNCTION = "function"
    METHOD = "method"
    CONSTRUCTOR = "constructor"
    DESTRUCTOR = "destructor"
    OPERATOR = "operator"
    CLASS = "class"
    STRUCT = "struct"
    UNION = "union"
    ENUM = "enum"
    ENUMERATOR = "enumerator"
    FIELD = "field"
    VARIABLE = "variable"
    ALIAS = "alias"
    CONCEPT = "concept"
    EXPLICIT_INSTANTIATION = "explicit_instantiation"


class SourceLanguage(_StrEnum):
    """Source language of a declaration record."""

    CPP = "cpp"
    PYTHON = "python"
    BINDING = "binding"


class Access(_StrEnum):
    """C++ member access specifier."""

    PUBLIC = "public"
    PROTECTED = "protected"
    PRIVATE = "private"


class TemplateKind(_StrEnum):
    """C++ template classification of a declaration."""

    PRIMARY = "primary"
    SPECIALIZATION = "specialization"
    EXPLICIT_INSTANTIATION = "explicit_instantiation"


class ParseIssueKind(_StrEnum):
    """Kind of tree-sitter syntax issue."""

    ERROR = "error"
    MISSING = "missing"
    UNSUPPORTED = "unsupported"


class FileLanguage(_StrEnum):
    """Detected language category of a parsed file."""

    CPP = "cpp"
    PYTHON = "python"
    OTHER = "other"


class SnapshotOrigin(_StrEnum):
    """Source type of a comparison snapshot."""

    INDEX = "index"
    COMMIT = "commit"
    WORKTREE = "worktree"
    EMPTY = "empty"


class Surface(_StrEnum):
    """Public API surface monitored by the checker."""

    METALIUM = "metalium"
    TTNN_PYTHON = "ttnn_python"
    TTNN_CPP = "ttnn_cpp"


class Tier(_StrEnum):
    """Stability tier assigned to a public API symbol."""

    STABLE = "stable"
    LEGACY = "legacy"
    EXPERIMENTAL = "experimental"
    INTERNAL = "internal"
    PUBLIC = "public"


class Confidence(_StrEnum):
    """Resolution confidence for a public API symbol."""

    EXPORT = "export"
    MODULE = "module"
    BINDING = "binding"
    DECLARED = "declared"


class ChangeStatus(_StrEnum):
    """Change classification of a public symbol across endpoints."""

    REMOVED = "removed"
    CHANGED = "changed"
    ADDED = "added"


class HistoryEventKind(_StrEnum):
    """Kind of recorded symbol history transition."""

    INTRODUCED = "introduced"
    DEPRECATED = "deprecated"
    WARNING_STARTED = "warning_started"
    REMOVED = "removed"


class HistoryStatus(_StrEnum):
    """Outcome of a deprecation history search."""

    FOUND = "found"
    NOT_ON_MAINLINE = "not_on_mainline"
    UNAVAILABLE = "unavailable"


class EvidenceKind(_StrEnum):
    """Kind of external date evidence requested."""

    PR_MERGE = "pr_merge"
    FIRST_RELEASE = "first_release"
    RELEASE_UPLOAD = "release_upload"


class EvidenceStatus(_StrEnum):
    """Verification status returned by an evidence provider."""

    VERIFIED = "verified"
    UNAVAILABLE = "unavailable"
    AMBIGUOUS = "ambiguous"


class MainlineStatus(_StrEnum):
    """Resolution state of the mainline reference."""

    TARGET = "target"
    RESOLVED = "resolved"
    UNAVAILABLE = "unavailable"


class Outcome(_StrEnum):
    """Severity outcome of a diagnostic finding."""

    BLOCKING = "blocking"
    UNVERIFIED = "unverified"


class OutputFormat(_StrEnum):
    """Standard output format for checker reports."""

    TEXT = "text"
    JSON = "json"


class EvidenceVersion(IntEnum):
    """Supported schema version for offline evidence files."""

    V1 = 1


class Rule(_StrEnum):
    """Diagnostic rule identifiers enforced by the checker."""

    METAL_REMOVAL_WITHOUT_DEPRECATION = "metal.removal-without-deprecation"
    METAL_BREAKING_SIGNATURE_CHANGE = "metal.breaking-signature-change"
    METAL_SIGNATURE_CHANGE = "metal.signature-change"
    METAL_SPECIALIZATION_CHANGE = "metal.specialization-change"
    METAL_TIER_CHANGE = "metal.tier-change"
    METAL_REMOVAL_WINDOW = "metal.removal-window"
    METAL_DEPRECATION_MESSAGE = "metal.deprecation-message"
    TTNN_REMOVAL_WITHOUT_DEPRECATION = "ttnn.removal-without-deprecation"
    TTNN_ARGUMENT_REMOVED = "ttnn.argument-removed"
    TTNN_SIGNATURE_CHANGE = "ttnn.signature-change"
    TTNN_REMOVAL_UNRESOLVED_EXPORT = "ttnn.removal-unresolved-export"
    TTNN_REMOVAL_LEGACY_DEPRECATION = "ttnn.removal-legacy-deprecation"
    TTNN_REMOVAL_WINDOW = "ttnn.removal-window"
    TTNN_HAND_WRITTEN_WARNING = "ttnn.hand-written-warning"
    TTNN_PYERR_WARNING = "ttnn.pyerr-warning"
    TTNN_LOG_DEPRECATION = "ttnn.log-deprecation"
    TTNN_HELPER_ARGUMENTS = "ttnn.helper-arguments"
    TTNN_HELPER_ORDER = "ttnn.helper-order"
    TTNN_HELPER_EXCEPTION = "ttnn.helper-exception"
    TTNN_HELPER_OUTSIDE_BINDING = "ttnn.helper-outside-binding"
    TTNN_DEPRECATION_WARNING_SUPPRESSION = "ttnn.deprecation-warning-suppression"
    TTNN_DOCSTRING_NOTE = "ttnn.docstring-note"
    TTNN_DOCSTRING_VERSION = "ttnn.docstring-version"
    TTNN_MANIFEST_ENTRY = "ttnn.manifest-entry"
    TTNN_MANIFEST_FIELDS = "ttnn.manifest-fields"
    TTNN_MANIFEST_NOT_REMOVED = "ttnn.manifest-not-removed"
    TTNN_PYTEST_INI_FUTURE_WARNING = "ttnn.pytest-ini-future-warning"
    CHECK_PARSE_INCOMPLETE = "check.parse-incomplete"


class _BindingOwner(_StrEnum):
    """Sentinel owner kind for module-level nanobind registrations."""

    MODULE = "module"


CHECKER_VERSION = "1.1.0"

METALIUM_ROOT = "tt_metal/api/"
TTNN_PYTHON_ROOT = "ttnn/ttnn/"
TTNN_CPP_ROOTS = ("ttnn/api/", "ttnn/cpp/", "ttnn/core/")
MANIFEST_PATH = ".github/deprecations.json"
PYTEST_INI = "pytest.ini"
PYTHON_HELPER_PATH = "ttnn/ttnn/_deprecation.py"
CPP_SUFFIXES = (".h", ".hpp", ".hh", ".hxx", ".inl", ".cpp", ".cc", ".cxx")
HEADER_SUFFIXES = (".h", ".hpp", ".hh", ".hxx", ".inl")
FOUR_WEEKS = dt.timedelta(weeks=4)
# Bounds the blame walk that looks for the start of an uninterrupted deprecation.
MAX_HISTORY_STEPS = 25
# Supporting files added to resolve moves and exports; larger expansions are reported as unverified.
MAX_SUPPORT_FILES = 300
MANIFEST_FIELDS = {"id", "description", "files", "introduced_by_pr", "deprecated_in", "grace", "owners"}
PYTHON_WARNING_SIGNALS = frozenset(
    {SignalKind.PYTHON_HELPER, SignalKind.CPP_HELPER, SignalKind.WARNINGS_WARN, SignalKind.PYERR_WARNEX}
)
# Documentation-only deprecations: users never received a warning from them.
DOCUMENTATION_SIGNALS = frozenset({SignalKind.DOCSTRING_NOTE, SignalKind.DOCSTRING_TEXT, SignalKind.LOG_MESSAGE})
STABLE_METALIUM_TIERS = frozenset({Tier.STABLE, Tier.LEGACY})
UNSTABLE_TIERS = frozenset({Tier.INTERNAL, Tier.EXPERIMENTAL})
CHECKED_REMOVAL_TIERS = frozenset({Tier.STABLE, Tier.LEGACY, Tier.PUBLIC})
CALLABLE_KINDS = frozenset({DeclKind.FUNCTION, DeclKind.METHOD, DeclKind.CONSTRUCTOR, DeclKind.OPERATOR})
TYPE_SCOPE_KINDS = frozenset({DeclKind.CLASS, DeclKind.STRUCT, DeclKind.UNION, DeclKind.ENUM})
DEPRECATION_CATEGORIES = frozenset({"FutureWarning", "DeprecationWarning", "PendingDeprecationWarning"})
EMPTY_TREE_SHA1 = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
# Specifier of a synthesized declaration for a re-export whose target was not parsed or not found.
UNRESOLVED_EXPORT = "unresolved-export"
# Per-name file limit when searching for a declaration that moved to another file.
MAX_MOVE_CANDIDATES = 40

CPP_LANGUAGE = TreeSitterLanguage(tree_sitter_cpp.language())
PYTHON_LANGUAGE = TreeSitterLanguage(tree_sitter_python.language())

# Human-readable statement of each rule, keyed by the diagnostic `rule` field.
RULES: dict[Rule, str] = {
    Rule.METAL_REMOVAL_WITHOUT_DEPRECATION: "A stable or legacy Metalium symbol is removed without a prior deprecation.",
    Rule.METAL_BREAKING_SIGNATURE_CHANGE: "No remaining overload of a stable Metalium function accepts the old call arity.",
    Rule.METAL_SIGNATURE_CHANGE: "A stable Metalium overload changed; source and ABI compatibility are unverified.",
    Rule.METAL_SPECIALIZATION_CHANGE: "A specialization or constrained-template identity changed; semantics are unverified.",
    Rule.METAL_TIER_CHANGE: "A stable Metalium symbol moved to a less stable tier.",
    Rule.METAL_REMOVAL_WINDOW: "A deprecated Metalium symbol is removed before its removal window opens.",
    Rule.METAL_DEPRECATION_MESSAGE: "A new [[deprecated]] message lacks a removal notice or migration instruction.",
    Rule.TTNN_REMOVAL_WITHOUT_DEPRECATION: "A public TTNN Python name is removed without a prior deprecation.",
    Rule.TTNN_ARGUMENT_REMOVED: "A keyword-capable argument of a public TTNN Python function is removed without deprecation.",
    Rule.TTNN_SIGNATURE_CHANGE: "A public TTNN Python signature changed in a way the policy may not allow.",
    Rule.TTNN_REMOVAL_UNRESOLVED_EXPORT: "A TTNN Python name is removed whose public export cannot be resolved statically.",
    Rule.TTNN_REMOVAL_LEGACY_DEPRECATION: "A TTNN interface deprecated only by a docstring or log message is removed.",
    Rule.TTNN_REMOVAL_WINDOW: "A deprecated TTNN interface is removed before its removal window opens.",
    Rule.TTNN_HAND_WRITTEN_WARNING: "A new deprecation uses warnings.warn instead of the shared helper.",
    Rule.TTNN_PYERR_WARNING: "A new deprecation uses PyErr_WarnEx instead of the shared helper.",
    Rule.TTNN_LOG_DEPRECATION: "A new deprecation is signalled only by a log message.",
    Rule.TTNN_HELPER_ARGUMENTS: "A new warn_deprecated call breaks the helper's argument contract.",
    Rule.TTNN_HELPER_ORDER: "A new warn_deprecated call may run after work for the deprecated path.",
    Rule.TTNN_HELPER_EXCEPTION: "A new warn_deprecated call is inside a try block that may swallow its exception.",
    Rule.TTNN_HELPER_OUTSIDE_BINDING: "The C++ warn_deprecated wrapper is called outside binding code.",
    Rule.TTNN_DEPRECATION_WARNING_SUPPRESSION: "Binding code adds a -Wdeprecated-declarations suppression.",
    Rule.TTNN_DOCSTRING_NOTE: "A new deprecation lacks a Sphinx `.. deprecated::` note.",
    Rule.TTNN_DOCSTRING_VERSION: "A new `.. deprecated::` note names a version older than the latest -dev tag.",
    Rule.TTNN_MANIFEST_ENTRY: "A new TTNN deprecation has no .github/deprecations.json entry.",
    Rule.TTNN_MANIFEST_FIELDS: "A new or changed manifest entry breaks the manifest contract.",
    Rule.TTNN_MANIFEST_NOT_REMOVED: "A removed deprecated interface still has its manifest entry.",
    Rule.TTNN_PYTEST_INI_FUTURE_WARNING: "pytest.ini turns FutureWarning into an error.",
    Rule.CHECK_PARSE_INCOMPLETE: "A changed API file has syntax tree-sitter cannot parse; removals in it are unverified.",
}


# --------------------------------------------------------------------------------------------------
# Exchanged models
# --------------------------------------------------------------------------------------------------


class Model(BaseModel):
    """Base for exchanged records; unknown fields are rejected so producers and consumers agree."""

    model_config = ConfigDict(extra="forbid")


class QName(BaseModel):
    """Symbol identity: a name, its enclosing scope, and specialization or constraint arguments.

    ``params`` holds explicit/partial specialization arguments and the types of constrained template
    parameters, never callable parameter types: ``template <typename T> struct Y`` is plain ``Y``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    scope: QName | None = None
    params: tuple[QName, ...] = ()

    @classmethod
    def from_parts(cls, parts: Iterable[str], scope: QName | None = None) -> QName | None:
        """Build a qualified name from ordered name parts under ``scope``.

        Return ``scope`` when ``parts`` is empty.
        """
        for part in parts:
            scope = cls(name=part, scope=scope)
        return scope

    def chain(self) -> list[QName]:
        """Return this name and each parent scope from outermost to innermost."""
        names = []
        current: QName | None = self
        while current is not None:
            names.append(current)
            current = current.scope
        return names[::-1]

    def render(self, separator: str = "::") -> str:
        """Format this qualified name and its template parameters as text."""
        prefix = self.scope.render(separator) + separator if self.scope is not None else ""
        params = "[" + ", ".join(param.render(separator) for param in self.params) + "]" if self.params else ""
        return prefix + self.name + params

    def without_params(self) -> QName:
        """Return a copy of this name without template or constraint parameters."""
        return QName(name=self.name, scope=self.scope)

    def within(self, ancestor: QName) -> bool:
        """Return True if ``ancestor`` encloses this qualified name."""
        current = self.scope
        while current is not None:
            if current == ancestor:
                return True
            current = current.scope
        return False

    def rebase(self, old: QName, new: QName) -> QName:
        """Replace the scope or name ``old`` with ``new`` and return the updated name."""
        if self == old:
            return new
        if self.scope is None:
            return self
        return QName(name=self.name, scope=self.scope.rebase(old, new), params=self.params)

    def __str__(self) -> str:
        """Return the default C++-style text form of this qualified name."""
        return self.render()


class SourceRef(Model):
    """A range in one blob. Lines are 1-based and inclusive; bytes are 0-based and end-exclusive."""

    path: str
    revision: str | None = Field(None, description="Commit SHA, or None for staged index content.")
    blob: str | None = None
    start_byte: int
    end_byte: int
    start_line: int
    end_line: int

    def lines(self) -> range:
        """Return the inclusive range of 1-based line numbers for this reference."""
        return range(self.start_line, self.end_line + 1)

    def __str__(self) -> str:
        """Return the path and start line in ``path:line`` format."""
        return f"{self.path}:{self.start_line}"


class Parameter(Model):
    """One callable parameter; ``kind`` is CPP for C++, whose parameter names are not part of calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = None
    type: str | None = None
    kind: ParameterKind = ParameterKind.POSITIONAL_OR_KEYWORD
    default: str | None = None


class Signature(Model):
    """Callable metadata compared across endpoints in addition to the QName."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parameters: tuple[Parameter, ...] = ()
    return_type: str | None = None
    qualifiers: tuple[str, ...] = Field((), description="C++ cv/ref qualifiers of a member function.")
    variadic: bool = Field(False, description="Accepts any number of trailing arguments (C varargs or a pack).")

    def key(self, language: SourceLanguage) -> str:
        """Return a stable overload key for ``language``.

        Use parameter types and qualifiers for C++, and names, kinds, and defaults for Python.
        """
        if language == SourceLanguage.CPP:
            types = ",".join(param.type or "?" for param in self.parameters)
            return f"({types}{',...' if self.variadic else ''}){' '.join(self.qualifiers)}"
        return "(" + ",".join(f"{p.kind}:{p.name}{'=' if p.default is not None else ''}" for p in self.parameters) + ")"

    def arity(self) -> tuple[int, int | None]:
        """Return the minimum and maximum positional argument counts.

        Return None as the maximum count when the callable accepts unlimited arguments.
        """
        positional = [
            p
            for p in self.parameters
            if p.kind in (ParameterKind.CPP, ParameterKind.POSITIONAL_ONLY, ParameterKind.POSITIONAL_OR_KEYWORD)
        ]
        required = sum(1 for p in positional if p.default is None)
        unbounded = self.variadic or any(p.kind == ParameterKind.VAR_POSITIONAL for p in self.parameters)
        return required, None if unbounded else len(positional)

    def keyword_names(self) -> set[str]:
        """Return the names of parameters that callers can pass by keyword."""
        return {
            p.name
            for p in self.parameters
            if p.name and p.kind in (ParameterKind.POSITIONAL_OR_KEYWORD, ParameterKind.KEYWORD_ONLY)
        }

    def render(self) -> str:
        """Format this signature as readable parameter and qualifier text."""
        parts = []
        for param in self.parameters:
            match param.kind:
                case ParameterKind.CPP:
                    text = param.type or ""
                case ParameterKind.VAR_POSITIONAL:
                    text = "*" + (param.name or "?")
                case ParameterKind.VAR_KEYWORD:
                    text = "**" + (param.name or "?")
                case _:
                    text = param.name or "?"
            if param.default is not None:
                text += "=…"
            parts.append(text)
        if self.variadic:
            parts.append("...")
        return "(" + ", ".join(parts) + ")" + (" " + " ".join(self.qualifiers) if self.qualifiers else "")


class DeprecationSignal(Model):
    """A recognized deprecation marker with its literal arguments.

    ``literal`` is false when an argument is computed, so message rules cannot be evaluated statically.
    ``leading`` is false when earlier statements in the enclosing body may do work first.
    """

    kind: SignalKind
    ref: SourceRef
    message: str | None = None
    what: str | None = None
    instead: str | None = None
    earliest_removal_date: str | None = None
    argument: str | None = Field(None, description="Deprecated argument, from `what` or a guarding condition.")
    category: str | None = Field(None, description="Warning category passed to warnings.warn.")
    version: str | None = Field(None, description="Version argument of a Sphinx deprecated note.")
    keywords: tuple[str, ...] = Field((), description="Keyword arguments passed to the call, e.g. stacklevel.")
    literal: bool = True
    leading: bool = True
    in_try: bool = False

    def identity(self) -> tuple[str, str | None]:
        """Return the equivalence key that groups matching deprecation signals across changes."""
        family: str = "python_warning" if self.kind in PYTHON_WARNING_SIGNALS else self.kind
        return family, self.argument

    def content(self) -> tuple[str | None, ...]:
        """Return the message fields used to detect edits to a deprecation signal."""
        return self.message, self.what, self.instead, self.earliest_removal_date


class Declaration(Model):
    """One declaration record. Overloads share a QName and differ in ``signature``."""

    qname: QName
    language: SourceLanguage = Field(
        description="'binding' marks a nanobind registration; its QName is the Python name."
    )
    kind: DeclKind
    path: str
    name_ref: SourceRef
    head_ref: SourceRef | None = Field(None, description="Whole declaration or definition head.")
    signature: Signature | None = None
    access: Access | None = None
    specifiers: tuple[str, ...] = Field((), description="Storage/function specifiers and non-deprecation attributes.")
    decorators: tuple[str, ...] = ()
    constraints: tuple[str, ...] = Field((), description="requires-clause text.")
    conditions: tuple[str, ...] = Field((), description="Enclosing preprocessor or Python conditional alternatives.")
    template: TemplateKind | None = None
    deleted: bool = False
    out_of_line: bool = Field(False, description="Qualified definition of a member or function declared elsewhere.")
    docstring: str | None = None
    docstring_ref: SourceRef | None = None
    deprecations: list[DeprecationSignal] = Field(default_factory=list)
    alias_target: str | None = None
    public_names: tuple[str, ...] = Field((), description="Fully qualified names registered by decorators or bindings.")

    def is_deprecated(self, argument: str | None = None) -> bool:
        """Return True if this declaration has a deprecation signal for ``argument``."""
        return any(signal.argument == argument for signal in self.deprecations)

    def signature_key(self) -> str:
        """Return the overload comparison key for this declaration, or an empty string."""
        if self.signature is None:
            return ""
        return self.signature.key(SourceLanguage.CPP if self.language == SourceLanguage.CPP else SourceLanguage.PYTHON)

    def display(self) -> str:
        """Format this declaration name and signature for diagnostics."""
        separator = "::" if self.language == SourceLanguage.CPP else "."
        return self.qname.render(separator) + (self.signature.render() if self.signature else "")


class ParseIssue(Model):
    """Syntax tree-sitter could not parse. "missing" nodes are recovered tokens and do not hide declarations."""

    kind: ParseIssueKind
    ref: SourceRef
    detail: str


class Export(Model):
    """A statically recognizable re-export in a package ``__init__``; ``name`` None is a wildcard."""

    public: QName
    module: str
    name: str | None
    ref: SourceRef


class Suppression(Model):
    """A pragma that silences -Wdeprecated-declarations."""

    ref: SourceRef
    text: str


class FileInventory(Model):
    """Every declaration in one blob, before API filtering, plus file-level signals."""

    path: str
    blob: str | None
    revision: str | None
    language: FileLanguage
    declarations: list[Declaration] = Field(default_factory=list)
    issues: list[ParseIssue] = Field(default_factory=list)
    signals: list[DeprecationSignal] = Field(default_factory=list, description="Every signal, attached or not.")
    exports: list[Export] = Field(default_factory=list)
    all_names: list[str] | None = Field(None, description="Literal __all__, when present.")
    suppressions: list[Suppression] = Field(default_factory=list)

    def has_errors(self) -> bool:
        """Return True if this inventory records any non-missing syntax issue."""
        return any(issue.kind != ParseIssueKind.MISSING for issue in self.issues)


class SnapshotInfo(Model):
    """Identity of one comparison endpoint."""

    origin: SnapshotOrigin
    label: str
    revision: str | None = None
    committer_time: dt.datetime | None = None


class ChangedPath(Model):
    """One entry of the endpoint diff. ``old_path`` is set for renames and copies."""

    status: str
    path: str
    old_path: str | None = None


class ApiSymbol(Model):
    """A declaration that survived filtering, under the public identity used for comparison.

    ``confidence`` is EXPORT for statically registered public names, MODULE for public names
    only reachable through a module path, BINDING for nanobind registrations whose module is not
    resolved, and DECLARED for C++ declarations.
    """

    key: QName
    surface: Surface
    tier: Tier
    confidence: Confidence
    declaration: Declaration
    deprecated_scope: QName | None = Field(None, description="Nearest deprecated enclosing class or enum.")


class Exclusion(Model):
    """A declaration the API filter removed, with the reason."""

    symbol: str
    path: str
    reason: str


class ApiSurface(Model):
    """Filtered public symbols of one endpoint and the retained exclusions."""

    symbols: list[ApiSymbol] = Field(default_factory=list)
    exclusions: list[Exclusion] = Field(default_factory=list)

    def grouped(self) -> dict[tuple[Surface, QName], list[ApiSymbol]]:
        """Group public symbols by their API surface and qualified key."""
        groups: dict[tuple[Surface, QName], list[ApiSymbol]] = defaultdict(list)
        for symbol in self.symbols:
            groups[(symbol.surface, symbol.key)].append(symbol)
        return groups


class SymbolChange(Model):
    """A public identity whose declarations differ between the endpoints."""

    surface: Surface
    key: QName
    status: ChangeStatus
    before: list[ApiSymbol] = Field(default_factory=list)
    after: list[ApiSymbol] = Field(default_factory=list)

    def display(self) -> str:
        """Format this changed symbol key with the separator for its surface."""
        return self.key.render("." if self.surface == Surface.TTNN_PYTHON else "::")


class CommitInfo(Model):
    """Commit metadata. Timestamps are commit observations, not PR merge or release times."""

    sha: str
    author_time: dt.datetime
    committer_time: dt.datetime
    parents: tuple[str, ...] = ()
    subject: str = ""
    pr: int | None = Field(None, description="PR number parsed from a '(#N)' subject suffix.")


class HistoryEvent(Model):
    """One verified transition of a symbol or its deprecation."""

    kind: HistoryEventKind
    commit: CommitInfo | None = Field(None, description="None for a proposed (staged) event.")
    mainline_commit: CommitInfo | None = Field(None, description="First-parent mainline commit that integrated it.")
    proposed: bool = False
    provenance: str
    note: str | None = None


class DeprecationHistory(Model):
    """Start of the uninterrupted deprecation period that a removal relies on."""

    status: HistoryStatus
    start: HistoryEvent | None = None
    events: list[HistoryEvent] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class EvidenceRequest(Model):
    """A question for evidence providers. Evidence dated after ``not_after`` is excluded."""

    kind: EvidenceKind
    not_after: dt.datetime
    commit: str | None = None
    pr: int | None = None
    release: str | None = None
    tip: str | None = Field(None, description="Revision whose ancestry bounds applicable tags.")


class EvidenceResult(Model):
    """A provider's answer. Only VERIFIED results may establish a deadline."""

    request: EvidenceRequest
    status: EvidenceStatus
    source: str
    timestamp: dt.datetime | None = None
    value: str | None = None
    note: str = ""


class EvidenceProvider(Protocol):
    """Injectable source of authoritative dates; returns None when it has no opinion."""

    name: str

    def lookup(self, request: EvidenceRequest) -> EvidenceResult | None:
        """Return date evidence for ``request``, or None if this provider has no data."""
        ...


class PrMergeEvidence(Model):
    """Authoritative merge time of a PR, optionally tied to its mainline commit."""

    pr: int
    merged_at: dt.datetime
    merge_commit: str | None = None


class ReleaseUploadEvidence(Model):
    """Authoritative PyPI upload time of a final release, optionally tied to its tagged commit."""

    release: str
    uploaded_at: dt.datetime
    commit: str | None = None


class EvidenceFile(Model):
    """Versioned offline evidence input (``--evidence-path``)."""

    version: EvidenceVersion
    pr_merges: list[PrMergeEvidence] = Field(default_factory=list)
    pypi_uploads: list[ReleaseUploadEvidence] = Field(default_factory=list)


class RemovalSubject(Model):
    """A deprecated interface (symbol, overload, or argument) that the change removes."""

    surface: Surface
    key: QName
    symbol: ApiSymbol
    signal: DeprecationSignal
    signal_owner: Declaration
    argument: str | None = None
    manifest_entry: dict | None = None


class RemovalAnnotation(Model):
    """History and evidence gathered for one removal subject."""

    subject: RemovalSubject
    history: DeprecationHistory
    evidence: list[EvidenceResult] = Field(default_factory=list)


class MainlineInfo(Model):
    """The mainline ancestry that history and tag lookups are limited to."""

    ref: str
    sha: str | None = None
    status: MainlineStatus
    note: str = ""


class Diagnostic(Model):
    """A finding. BLOCKING is backed by evidence; UNVERIFIED needs a human or LLM decision."""

    id: str = Field(description="Deterministic: rule plus a hash of the symbol, signature, and location.")
    rule: Rule | str
    outcome: Outcome
    surface: Surface | None = None
    symbol: str | None = None
    qname: QName | None = None
    signature: str | None = None
    before: SourceRef | None = None
    after: SourceRef | None = None
    timeline: list[HistoryEvent] = Field(default_factory=list)
    evidence: list[EvidenceResult] = Field(default_factory=list)
    explanation: str
    limitations: list[str] = Field(default_factory=list)


class ExecutionFailure(Model):
    """The requested check could not be performed; distinct from a policy finding."""

    stage: str
    message: str
    path: str | None = None


class ComparisonInfo(Model):
    """What was compared and the clock used for age-sensitive checks."""

    source: SnapshotInfo
    target: SnapshotInfo
    mainline: MainlineInfo
    clock: dt.datetime
    clock_source: str


class Report(Model):
    """Complete checker output; text and JSON renderings come from this model."""

    checker_version: str = CHECKER_VERSION
    comparison: ComparisonInfo | None = None
    changed_paths: list[ChangedPath] = Field(default_factory=list)
    skipped: str | None = Field(None, description="Why the check ended early without findings.")
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    failures: list[ExecutionFailure] = Field(default_factory=list)
    stats: dict[str, int] = Field(default_factory=dict)
    duration_seconds: float = 0.0
    exit_code: int = Field(0, description="0 clean or unverified only, 1 blocking findings, 2 execution failure.")

    def finalize(self) -> Report:
        """Sort diagnostics by severity and set the process exit code."""
        order = {Outcome.BLOCKING: 0, Outcome.UNVERIFIED: 1}
        self.diagnostics.sort(key=lambda d: (order[d.outcome], d.rule, d.symbol or "", d.id))
        self.exit_code = (
            2 if self.failures else 1 if any(d.outcome == Outcome.BLOCKING for d in self.diagnostics) else 0
        )
        return self


# --------------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------------

_REVISION = re.compile(r"[A-Za-z0-9_./^~+-]{1,256}")


def _check_revision(value: str | None) -> str | None:
    """Validate a git revision string and reject unsafe values."""
    if value is None:
        return None
    if not _REVISION.fullmatch(value) or value[0] in "-.":
        raise ValueError(f"not a safe git revision: {value!r}")
    return value


class CheckerSettings(BaseSettings):
    """Checker configuration.

    Precedence, highest first: CLI flags, constructor arguments, ``CHECK_DEPRECATIONS_*`` environment
    variables, pre-commit's PRE_COMMIT_FROM_REF/TO_REF (only when neither commit is set), defaults.
    """

    model_config = SettingsConfigDict(
        env_prefix="CHECK_DEPRECATIONS_",
        cli_kebab_case=True,
        cli_implicit_flags=True,
        cli_prog_name="check_deprecations.py",
        extra="forbid",
    )

    repo: Path = Field(Path("."), description="Any path inside the repository work tree.")
    source_commit: str | None = Field(None, description="Base commit; alone, it is compared with HEAD.")
    target_commit: str | None = Field(None, description="Proposed commit; alone, it is compared with its first parent.")
    mainline_ref: str = Field("origin/main", description="Mainline ref for deprecation history; never fetched.")
    output_format: OutputFormat = Field(OutputFormat.TEXT, description="Standard output format.")
    report_path: Path | None = Field(None, description="Also write the JSON report to this file.")
    evidence_path: Path | None = Field(None, description="Versioned JSON with PR-merge and PyPI-upload evidence.")
    clock: dt.datetime | None = Field(
        None,
        description="Evaluation time for age checks. Defaults to the target commit's committer time, or now for "
        "staged changes. A value without a timezone is UTC.",
    )
    history: bool = Field(True, description="Annotate removed deprecated interfaces from git history.")
    always_run: bool = Field(False, description="Check even when no changed path can affect the verdict.")

    @field_validator("source_commit", "target_commit", "mainline_ref")
    @classmethod
    def _revision(cls, value: str | None) -> str | None:
        """Validate revision settings before git commands use them."""
        return _check_revision(value)

    @field_validator("clock")
    @classmethod
    def _aware(cls, value: dt.datetime | None) -> dt.datetime | None:
        """Attach UTC to a naive clock datetime and return it."""
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=dt.timezone.utc)
        return value


# --------------------------------------------------------------------------------------------------
# Git access
# --------------------------------------------------------------------------------------------------


class CheckError(RuntimeError):
    """The requested check cannot be performed; reported as an execution failure."""

    def __init__(self, stage: str, message: str, path: str | None = None):
        """Store the failing stage, error message, and optional file path."""
        super().__init__(message)
        self.stage = stage
        self.path = path


class GitError(CheckError):
    """A git command failed."""

    def __init__(self, message: str):
        """Create a check error for the git stage with ``message``."""
        super().__init__("git", message)


@dataclass
class BlameLine:
    """One line of ``git blame --porcelain``; ``previous`` is the parent commit and path, if any."""

    commit: str
    final_line: int
    filename: str
    previous: tuple[str, str] | None


def _timestamp(seconds: str) -> dt.datetime:
    """Convert Unix epoch seconds as text into a UTC datetime."""
    return dt.datetime.fromtimestamp(int(seconds), tz=dt.timezone.utc)


class Git:
    """Offline git access at the repository top level.

    Commands disable hooks, LFS smudging, external diff/textconv, prompts, and network transports, so an
    unavailable object fails instead of being fetched. Worktree commands drop the hook's index variables.
    """

    _CONFIG = (
        "-c",
        f"core.hooksPath={os.devnull}",
        "-c",
        "core.quotePath=false",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "submodule.recurse=false",
        "-c",
        "filter.lfs.smudge=",
        "-c",
        "filter.lfs.process=",
        "-c",
        "filter.lfs.required=false",
        "-c",
        "diff.renames=true",
    )

    def __init__(self, root: Path):
        """Prepare offline git environments and empty lookup caches for ``root``."""
        self.root = root
        env = dict(os.environ)
        env.update(
            GIT_TERMINAL_PROMPT="0",
            GIT_LFS_SKIP_SMUDGE="1",
            GIT_NO_LAZY_FETCH="1",
            GIT_ALLOW_PROTOCOL="file",
            GIT_OPTIONAL_LOCKS="0",
            GIT_LITERAL_PATHSPECS="1",
            LC_ALL="C",
        )
        self.env = env
        self.isolated_env = {
            key: value
            for key, value in env.items()
            if key not in ("GIT_INDEX_FILE", "GIT_DIR", "GIT_WORK_TREE", "GIT_PREFIX", "GIT_COMMON_DIR")
        }
        self._commits: dict[str, CommitInfo] = {}
        self._resolved: dict[str, str | None] = {}
        self._ancestors: dict[tuple[str, str], bool] = {}
        self._first_parent: dict[str, set[str]] = {}
        self._blame: dict[tuple[str, str, int, int], list[BlameLine] | None] = {}
        self._trees: dict[tuple[str, str], dict[str, str]] = {}

    @classmethod
    def discover(cls, path: Path) -> Git:
        """Find the top-level git work tree that contains ``path``."""
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False
        )
        if result.returncode != 0:
            raise GitError(f"{path} is not inside a git work tree: {result.stderr.strip()}")
        return cls(Path(result.stdout.strip()))

    def _run(
        self, args: Sequence[str], *, cwd: Path | None = None, input: bytes | None = None, isolated: bool = False
    ) -> subprocess.CompletedProcess:
        """Run one git command with offline config and return the process result."""
        return subprocess.run(
            ["git", *self._CONFIG, *args],
            cwd=cwd or self.root,
            input=input,
            capture_output=True,
            env=self.isolated_env if isolated else self.env,
            check=False,
        )

    def run(self, *args: str, cwd: Path | None = None, input: bytes | None = None, isolated: bool = False) -> bytes:
        """Run one git command and return stdout, or raise GitError on failure."""
        result = self._run(args, cwd=cwd, input=input, isolated=isolated)
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
            raise GitError(f"git {' '.join(args[:3])} failed: {detail[-1] if detail else result.returncode}")
        return result.stdout

    def resolve(self, revision: str) -> str | None:
        """Return the full commit SHA for ``revision``, or None if absent locally."""
        if revision not in self._resolved:
            result = self._run(["rev-parse", "--verify", "--quiet", "--end-of-options", f"{revision}^{{commit}}"])
            self._resolved[revision] = result.stdout.decode().strip() if result.returncode == 0 else None
        return self._resolved[revision]

    def commit(self, sha: str) -> CommitInfo:
        """Read and cache commit metadata for ``sha``."""
        if sha not in self._commits:
            out = self.run("log", "-1", "--no-show-signature", "--format=%H%x00%at%x00%ct%x00%P%x00%s", sha, "--")
            full, author, committer, parents, subject = out.decode("utf-8", "replace").rstrip("\n").split("\0", 4)
            pr = re.search(r"\(#(\d+)\)\s*$", subject)
            self._commits[sha] = CommitInfo(
                sha=full,
                author_time=_timestamp(author),
                committer_time=_timestamp(committer),
                parents=tuple(parents.split()),
                subject=subject,
                pr=int(pr.group(1)) if pr else None,
            )
        return self._commits[sha]

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        """Return True if ``ancestor`` is in the history of ``descendant``."""
        key = (ancestor, descendant)
        if key not in self._ancestors:
            result = self._run(["merge-base", "--is-ancestor", ancestor, descendant])
            if result.returncode not in (0, 1):
                raise GitError(f"cannot relate {ancestor[:12]} and {descendant[:12]}")
            self._ancestors[key] = result.returncode == 0
        return self._ancestors[key]

    def integration_commit(self, commit: str, tip: str) -> str | None:
        """Return the first-parent commit on ``tip`` that integrated ``commit``, or None."""
        if tip not in self._first_parent:
            self._first_parent[tip] = set(self.run("rev-list", "--first-parent", tip).decode().split())
        if commit in self._first_parent[tip]:
            return commit
        if not self.is_ancestor(commit, tip):
            return None
        out = self.run("rev-list", "--first-parent", "--ancestry-path", "--reverse", f"{commit}..{tip}").decode()
        return out.split()[0] if out.split() else None

    def empty_tree(self) -> str:
        """Return the object SHA of an empty git tree."""
        return self.run("hash-object", "-t", "tree", "--stdin", input=b"").decode().strip() or EMPTY_TREE_SHA1

    def tree_entries(self, revision: str, paths: Iterable[str]) -> dict[str, str]:
        """Return blob SHAs for existing ``paths`` in ``revision``."""
        wanted = [path for path in paths if (revision, path) not in self._trees]
        if wanted:
            found: dict[str, str] = {}
            for chunk in _chunks(sorted(set(wanted)), 500):
                out = self.run("ls-tree", "-r", "-z", "--full-tree", revision, "--", *chunk)
                for record in out.split(b"\0"):
                    if not record:
                        continue
                    meta, _, path = record.partition(b"\t")
                    parts = meta.split()
                    if len(parts) == 3 and parts[1] == b"blob":
                        found[path.decode("utf-8", "replace")] = parts[2].decode()
            for path in wanted:
                self._trees[(revision, path)] = {path: found[path]} if path in found else {}
        result: dict[str, str] = {}
        for path in paths:
            result.update(self._trees.get((revision, path), {}))
        return result

    def index_entries(self, paths: Iterable[str] | None = None) -> tuple[dict[str, str], set[str]]:
        """Return stage-0 index blob SHAs and paths with unresolved merge stages."""
        args = ["ls-files", "-s", "-z"]
        if paths is not None:
            paths = sorted(set(paths))
            if not paths:
                return {}, set()
            args += ["--", *paths]
        entries: dict[str, str] = {}
        unresolved: set[str] = set()
        for record in self.run(*args).split(b"\0"):
            if not record:
                continue
            meta, _, path = record.partition(b"\t")
            mode, sha, stage = meta.split()
            name = path.decode("utf-8", "replace")
            if stage != b"0":
                unresolved.add(name)
            elif mode != b"160000":
                entries[name] = sha.decode()
        return entries, unresolved

    def cat_blobs(self, shas: Iterable[str]) -> dict[str, bytes]:
        """Read blob contents for ``shas`` and omit missing objects."""
        shas = sorted(set(shas))
        if not shas:
            return {}
        out = self.run("cat-file", "--batch", input=("\n".join(shas) + "\n").encode())
        result: dict[str, bytes] = {}
        position = 0
        while position < len(out):
            newline = out.index(b"\n", position)
            header = out[position:newline].split()
            position = newline + 1
            if len(header) == 2 and header[1] == b"missing":
                continue
            size = int(header[2])
            result[header[0].decode()] = out[position : position + size]
            position += size + 1
        return result

    def blob_at(self, revision: str, path: str) -> tuple[str, bytes] | None:
        """Return the blob SHA and bytes for ``path`` at ``revision``, or None."""
        entries = self.tree_entries(revision, [path])
        if path not in entries:
            return None
        content = self.cat_blobs([entries[path]]).get(entries[path])
        return None if content is None else (entries[path], content)

    def diff_name_status(self, base: str, target: str | None) -> list[ChangedPath]:
        """List changed paths from ``base`` to ``target``, or to the index if ``target`` is None."""
        args = ["diff", "--name-status", "-z", "-M", "--no-ext-diff", "--no-textconv", "--ignore-submodules"]
        args += ["--cached", base] if target is None else [base, target]
        parts = self.run(*args, "--").decode("utf-8", "replace").split("\0")
        changes: list[ChangedPath] = []
        index = 0
        while index < len(parts) and parts[index]:
            status = parts[index]
            match status[0]:
                case "R" | "C":
                    changes.append(ChangedPath(status=status[0], old_path=parts[index + 1], path=parts[index + 2]))
                    index += 3
                case _:
                    changes.append(ChangedPath(status=status[0], path=parts[index + 1]))
                    index += 2
        return changes

    def added_lines(self, base: str, target: str | None) -> dict[str, set[int]]:
        """Collect 1-based line numbers added in each target file between ``base`` and ``target``."""
        args = ["diff", "-U0", "--no-color", "--no-ext-diff", "--no-textconv", "-M", "--ignore-submodules"]
        args += ["--src-prefix=a/", "--dst-prefix=b/"]
        args += ["--cached", base] if target is None else [base, target]
        added: dict[str, set[int]] = defaultdict(set)
        current: str | None = None
        for line in self.run(*args, "--").decode("utf-8", "replace").splitlines():
            if line.startswith("+++ "):
                name = line[4:]
                current = name[2:] if name.startswith("b/") else None
            elif line.startswith("@@") and current is not None:
                match = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
                if match:
                    start, count = int(match.group(1)), int(match.group(2) or 1)
                    added[current].update(range(start, start + count))
        return dict(added)

    def grep(
        self, revision: str | None, patterns: Sequence[str], pathspecs: Sequence[str], *, word: bool = True
    ) -> list[str]:
        """List sorted paths that match any fixed string in ``patterns``."""
        if not patterns:
            return []
        args = ["grep", "-l", "-I", "-F", "--no-color"] + (["-w"] if word else [])
        for pattern in patterns:
            args += ["-e", pattern]
        args += ["--cached"] if revision is None else [revision]
        result = self._run([*args, "--", *pathspecs])
        if result.returncode == 1:
            return []
        if result.returncode != 0:
            raise GitError(f"git grep failed: {result.stderr.decode('utf-8', 'replace').strip()}")
        prefix = f"{revision}:" if revision else ""
        return sorted(line.removeprefix(prefix) for line in result.stdout.decode("utf-8", "replace").splitlines())

    def grep_output(
        self, revision: str | None, flags: Sequence[str], patterns: Sequence[str], pathspecs: Sequence[str]
    ) -> list[tuple[str, str]]:
        """Run fixed-string git grep with ``flags`` and return ``(path, rest)`` pairs."""
        if not patterns:
            return []
        args = ["grep", "-I", "-F", "--no-color", *flags]
        for pattern in patterns:
            args += ["-e", pattern]
        args += ["--cached"] if revision is None else [revision]
        result = self._run([*args, "--", *pathspecs])
        if result.returncode == 1:
            return []
        if result.returncode != 0:
            raise GitError(f"git grep failed: {result.stderr.decode('utf-8', 'replace').strip()}")
        prefix = f"{revision}:" if revision else ""
        lines = []
        for line in result.stdout.decode("utf-8", "replace").splitlines():
            path, _, rest = line.removeprefix(prefix).partition(":")
            lines.append((path, rest))
        return lines

    def blame(self, revision: str, path: str, start: int, end: int) -> list[BlameLine] | None:
        """Run porcelain git blame for lines ``start`` through ``end``, or return None on error."""
        key = (revision, path, start, end)
        if key not in self._blame:
            result = self._run(["blame", "--porcelain", "-w", "-M", "-L", f"{start},{end}", revision, "--", path])
            if result.returncode != 0:
                self._blame[key] = None
            else:
                self._blame[key] = self._parse_blame(result.stdout.decode("utf-8", "replace"))
        return self._blame[key]

    def _parse_blame(self, text: str) -> list[BlameLine]:
        """Parse porcelain git blame output into structured BlameLine records."""
        lines: list[BlameLine] = []
        headers: dict[str, dict[str, str]] = {}
        current: str | None = None
        final = 0
        for line in text.splitlines():
            if line.startswith("\t"):
                if current is not None:
                    info = headers[current]
                    previous = info.get("previous")
                    prev = tuple(previous.split(" ", 1)) if previous else None
                    lines.append(BlameLine(current, final, info.get("filename", ""), prev))  # type: ignore[arg-type]
                continue
            parts = line.split(" ")
            if re.fullmatch(r"[0-9a-f]{40,64}", parts[0]) and len(parts) >= 3:
                current = parts[0]
                final = int(parts[2])
                headers.setdefault(current, {})
            elif current is not None and parts[0] in ("previous", "filename"):
                headers[current][parts[0]] = line.split(" ", 1)[1]
        return lines

    def tags(self, *, pattern: str, merged: str, contains: str | None = None) -> list[str]:
        """List local tags that match ``pattern`` and reach ``merged``, newest first."""
        args = ["tag", "--list", pattern, "--merged", merged, "--sort=-creatordate"]
        if contains:
            args += ["--contains", contains]
        return self.run(*args).decode().split()


def _chunks(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    """Yield consecutive slices of ``items`` with at most ``size`` elements."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


# --------------------------------------------------------------------------------------------------
# Snapshots
# --------------------------------------------------------------------------------------------------


class Snapshot:
    """Read access to one endpoint. ``info`` is the exchanged model; content stays in the adapter."""

    def __init__(self, git: Git, info: SnapshotInfo):
        """Attach this snapshot adapter to ``git`` and its metadata ``info``."""
        self.git = git
        self.info = info

    @property
    def revision(self) -> str | None:
        """Return the commit SHA for this snapshot, or None for index or empty snapshots."""
        return self.info.revision

    def load(self, paths: Iterable[str]) -> dict[str, tuple[str, bytes]]:
        """Read blob SHAs and file bytes for each existing path in ``paths``."""
        raise NotImplementedError

    def grep(self, patterns: Sequence[str], pathspecs: Sequence[str], *, word: bool = True) -> list[str]:
        """List paths in this snapshot that contain any fixed string in ``patterns``."""
        return self.git.grep(self.revision, patterns, pathspecs, word=word)

    def grep_matches(self, patterns: Sequence[str], pathspecs: Sequence[str]) -> list[tuple[str, str]]:
        """Return ``(path, pattern)`` pairs for each whole-word match in this snapshot."""
        return self.git.grep_output(self.revision, ["-o", "-w"], patterns, pathspecs)


class EmptySnapshot(Snapshot):
    """The side of an initial commit or an unborn branch: no files."""

    def __init__(self, git: Git, label: str):
        """Create an empty snapshot with ``label``."""
        super().__init__(git, SnapshotInfo(origin=SnapshotOrigin.EMPTY, label=label))

    def load(self, paths: Iterable[str]) -> dict[str, tuple[str, bytes]]:
        """Return an empty mapping because this snapshot contains no files."""
        return {}

    def grep(self, patterns: Sequence[str], pathspecs: Sequence[str], *, word: bool = True) -> list[str]:
        """Return an empty list because this snapshot contains no files."""
        return []

    def grep_matches(self, patterns: Sequence[str], pathspecs: Sequence[str]) -> list[tuple[str, str]]:
        """Return an empty list because this snapshot contains no files."""
        return []


class TreeSnapshot(Snapshot):
    """A commit read from the object database; used for HEAD in staged mode."""

    def __init__(self, git: Git, sha: str, label: str):
        """Create a snapshot that reads blobs for commit ``sha`` from the object store."""
        commit = git.commit(sha)
        super().__init__(
            git,
            SnapshotInfo(origin=SnapshotOrigin.COMMIT, label=label, revision=sha, committer_time=commit.committer_time),
        )

    def load(self, paths: Iterable[str]) -> dict[str, tuple[str, bytes]]:
        """Read blob SHAs and bytes for ``paths`` from the git object store."""
        entries = self.git.tree_entries(self.info.revision, list(paths))
        blobs = self.git.cat_blobs(entries.values())
        missing = [path for path, sha in entries.items() if sha not in blobs]
        if missing:
            raise CheckError("snapshot", f"blob for {missing[0]} is unavailable locally", missing[0])
        return {path: (sha, blobs[sha]) for path, sha in entries.items()}


class IndexSnapshot(Snapshot):
    """Staged content: stage-0 index blobs, never working-tree files."""

    def __init__(self, git: Git):
        """Create a snapshot that reads stage-0 entries from the git index."""
        super().__init__(git, SnapshotInfo(origin=SnapshotOrigin.INDEX, label="staged index"))

    def load(self, paths: Iterable[str]) -> dict[str, tuple[str, bytes]]:
        """Read staged blob SHAs and bytes for ``paths`` from the git index."""
        entries, _ = self.git.index_entries(paths)
        blobs = self.git.cat_blobs(entries.values())
        missing = [path for path, sha in entries.items() if sha not in blobs]
        if missing:
            raise CheckError("snapshot", f"staged blob for {missing[0]} is unavailable", missing[0])
        return {path: (sha, blobs[sha]) for path, sha in entries.items()}


class WorktreeSnapshot(Snapshot):
    """A commit materialized as a detached, checker-owned temporary worktree.

    The worktree starts empty (``--no-checkout``) and checks out requested paths on demand, which only
    touches its own index. ``close`` removes the worktree and its administrative directory.
    """

    def __init__(self, git: Git, sha: str, label: str):
        """Create a detached temporary worktree at commit ``sha`` without checking out files."""
        commit = git.commit(sha)
        super().__init__(
            git,
            SnapshotInfo(
                origin=SnapshotOrigin.WORKTREE, label=label, revision=sha, committer_time=commit.committer_time
            ),
        )
        self.directory = Path(tempfile.mkdtemp(prefix="check-deprecations-"))
        self.path = self.directory / f"{label.replace('/', '-')}-{sha[:12]}"
        self.admin: Path | None = None
        self._present: set[str] = set()
        try:
            git.run("worktree", "add", "--detach", "--no-checkout", "--quiet", str(self.path), sha, isolated=True)
            admin = git.run("rev-parse", "--absolute-git-dir", cwd=self.path, isolated=True).decode().strip()
            self.admin = Path(admin)
        except BaseException:
            self.close()
            raise

    def load(self, paths: Iterable[str]) -> dict[str, tuple[str, bytes]]:
        """Check out missing ``paths`` into this worktree and read their bytes."""
        entries = self.git.tree_entries(self.info.revision, list(paths))
        pending = sorted(path for path in entries if path not in self._present)
        if pending:
            spec = b"\0".join(path.encode() for path in pending) + b"\0"
            self.git.run(
                "checkout",
                "--pathspec-from-file=-",
                "--pathspec-file-nul",
                self.info.revision,
                "--",
                cwd=self.path,
                input=spec,
                isolated=True,
            )
            self._present.update(pending)
        result = {}
        for path, sha in entries.items():
            try:
                result[path] = (sha, (self.path / path).read_bytes())
            except OSError as error:
                raise CheckError("snapshot", f"cannot read {path} from the worktree: {error}", path) from error
        return result

    def close(self) -> None:
        """Delete this temporary worktree and its git administrative directory."""
        if self.path.exists():
            result = self.git._run(["worktree", "remove", "--force", str(self.path)], isolated=True)
            if result.returncode != 0:
                shutil.rmtree(self.path, ignore_errors=True)
        if self.admin is not None and self.admin.exists() and self.admin.parent.name == "worktrees":
            shutil.rmtree(self.admin, ignore_errors=True)
        shutil.rmtree(self.directory, ignore_errors=True)


@dataclass
class Comparison:
    """Resolved endpoints and the diff between them; the snapshots are closed by the caller."""

    source: Snapshot
    target: Snapshot
    changes: list[ChangedPath]
    added_lines: dict[str, set[int]]
    mainline: MainlineInfo
    clock: dt.datetime
    clock_source: str

    def info(self) -> ComparisonInfo:
        """Build the serializable ComparisonInfo summary for this comparison."""
        return ComparisonInfo(
            source=self.source.info,
            target=self.target.info,
            mainline=self.mainline,
            clock=self.clock,
            clock_source=self.clock_source,
        )


def collect_comparison(settings: CheckerSettings, git: Git, stack: contextlib.ExitStack) -> Comparison:
    """Resolve the comparison endpoints, diff data, mainline reference, and clock."""
    source_rev, target_rev = settings.source_commit, settings.target_commit
    if source_rev is None and target_rev is None:
        from_ref, to_ref = os.environ.get("PRE_COMMIT_FROM_REF"), os.environ.get("PRE_COMMIT_TO_REF")
        if from_ref or to_ref:
            try:
                source_rev, target_rev = _check_revision(from_ref or None), _check_revision(to_ref or None)
            except ValueError as error:
                raise CheckError("settings", str(error)) from error
    mainline_sha = git.resolve(settings.mainline_ref)
    if source_rev is None and target_rev is None:
        _, unresolved = git.index_entries()
        if unresolved:
            raise CheckError("snapshot", f"unresolved index entries: {', '.join(sorted(unresolved)[:5])}")
        head = git.resolve("HEAD")
        source: Snapshot = TreeSnapshot(git, head, "HEAD") if head else EmptySnapshot(git, "HEAD (no commits)")
        target: Snapshot = IndexSnapshot(git)
        base = head or git.empty_tree()
        changes, added = git.diff_name_status(base, None), git.added_lines(base, None)
        clock, clock_source = (settings.clock, "clock setting") if settings.clock else (_now(), "current time")
        mainline = (
            MainlineInfo(ref=settings.mainline_ref, sha=mainline_sha, status=MainlineStatus.RESOLVED)
            if mainline_sha
            else MainlineInfo(
                ref=settings.mainline_ref, status=MainlineStatus.UNAVAILABLE, note="mainline ref is absent locally"
            )
        )
        return Comparison(source, target, changes, added, mainline, clock, clock_source)

    target_label = target_rev or "HEAD"
    target_sha = git.resolve(target_label)
    if target_sha is None:
        raise CheckError("snapshot", f"target commit {target_label} is unavailable locally")
    if source_rev is None:
        parents = git.commit(target_sha).parents
        source_sha = parents[0] if parents else None
    else:
        source_sha = git.resolve(source_rev)
        if source_sha is None:
            raise CheckError("snapshot", f"source commit {source_rev} is unavailable locally")
    source = (
        stack.enter_context(_closing(WorktreeSnapshot(git, source_sha, "source")))
        if source_sha
        else EmptySnapshot(git, "initial commit")
    )
    target = stack.enter_context(_closing(WorktreeSnapshot(git, target_sha, "target")))
    base = source_sha or git.empty_tree()
    changes, added = git.diff_name_status(base, target_sha), git.added_lines(base, target_sha)
    if settings.clock:
        clock, clock_source = settings.clock, "clock setting"
    else:
        clock, clock_source = git.commit(target_sha).committer_time, "target committer time"
    if mainline_sha and git.is_ancestor(target_sha, mainline_sha):
        mainline = MainlineInfo(
            ref=settings.mainline_ref,
            sha=target_sha,
            status=MainlineStatus.TARGET,
            note="history limited to the target's ancestry",
        )
    elif mainline_sha:
        mainline = MainlineInfo(ref=settings.mainline_ref, sha=mainline_sha, status=MainlineStatus.RESOLVED)
    else:
        mainline = MainlineInfo(
            ref=settings.mainline_ref, status=MainlineStatus.UNAVAILABLE, note="mainline ref is absent locally"
        )
    return Comparison(source, target, changes, added, mainline, clock, clock_source)


@contextlib.contextmanager
def _closing(snapshot: WorktreeSnapshot) -> Iterator[WorktreeSnapshot]:
    """Yield ``snapshot`` and close its temporary worktree on exit."""
    try:
        yield snapshot
    finally:
        snapshot.close()


def _now() -> dt.datetime:
    """Return the current UTC time truncated to whole seconds."""
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


# --------------------------------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------------------------------

_SPACE = re.compile(r"\s+")
_PUNCT_SPACE = re.compile(r"\s*([<>,*&()\[\]=])\s*")
_ARGUMENT_WHAT = re.compile(r"^the ([A-Za-z_]\w*) argument of ")
_DOC_NOTE = re.compile(r"\.\.\s+deprecated::[ \t]*(\S*)")
_DOC_NOTE_BYTES = re.compile(rb"\.\.[ \t]+deprecated::[ \t]*(\S*)")
_DEPRECATED_WORD = re.compile(rb"\bdeprecated\b", re.I)
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_CONDITION_SKIP = {
    "not",
    "is",
    "None",
    "and",
    "or",
    "self",
    "has_value",
    "if",
    "nullptr",
    "true",
    "false",
    "True",
    "False",
}


def _text(node: Node | None) -> str:
    """Decode the UTF-8 source text of ``node``, or return an empty string."""
    return "" if node is None or node.text is None else node.text.decode("utf-8", "replace")


def _squash(text: str) -> str:
    """Collapse internal whitespace runs to single spaces and trim both ends."""
    return _SPACE.sub(" ", text).strip()


def _normalize_type(text: str) -> str:
    """Normalize whitespace around punctuation in a C++ type string."""
    return _PUNCT_SPACE.sub(r"\1", _squash(text))


def _parse_access(text: str) -> Access | None:
    """Convert a C++ access specifier token into an Access enum member."""
    match text.rstrip(":").strip():
        case Access.PUBLIC:
            return Access.PUBLIC
        case Access.PROTECTED:
            return Access.PROTECTED
        case Access.PRIVATE:
            return Access.PRIVATE
        case _:
            return None


def _iter_matches(query: Query, node: Node) -> list[tuple[int, dict[str, list[Node]]]]:
    """Run a precompiled tree-sitter ``query`` over ``node`` and return pattern matches."""
    return QueryCursor(query).matches(node)


def _descendants(node: Node, stop: Callable[[Node], bool] | None = None) -> Iterator[Node]:
    """Yield named descendants in document order and skip children of nodes matching ``stop``."""
    stack = list(reversed(node.named_children))
    while stack:
        current = stack.pop()
        yield current
        if stop is None or not stop(current):
            stack.extend(reversed(current.named_children))


def _ancestor(node: Node, types: Iterable[str], limit: Node | None = None) -> Node | None:
    """Return the nearest ancestor of ``node`` with a type in ``types`` below ``limit``."""
    types = set(types)
    current = node.parent
    while current is not None and current != limit:
        if current.type in types:
            return current
        current = current.parent
    return None


def python_module(path: str) -> str:
    """Convert a Python file path into its dotted import module name."""
    module = path[len("ttnn/") :] if path.startswith(TTNN_PYTHON_ROOT) else path
    module = module.removesuffix(".py").removesuffix("/__init__")
    return module.replace("/", ".")


def is_binding_file(path: str) -> bool:
    """Return True if ``path`` is a TTNN nanobind binding source or header."""
    return path.startswith("ttnn/") and (
        "/ttnn-nanobind/" in path or "/nanobind/" in path or bool(re.search(r"_nanobind\.(cpp|hpp)$", path))
    )


_ENUM_HEAD = re.compile(
    rb"\benum\b(?:\s+(?:class|struct)\b)?\s*((?:\[\[.*?\]\]\s*)+)?([A-Za-z_]\w*)?\s*(?::\s*[A-Za-z_][\w:\s<>]*?)?\s*\{",
    re.S,
)
_ATTRIBUTE = re.compile(rb"\[\[.*?\]\]", re.S)


def _matching_brace(src: bytes, open_index: int) -> int:
    """Find the closing brace index for ``src[open_index]``, or return ``len(src)``."""
    depth, index, size = 0, open_index, len(src)
    while index < size:
        char = src[index : index + 1]
        match char:
            case b'"' | b"'":
                index += 1
                while index < size and src[index : index + 1] != char:
                    index += 2 if src[index : index + 1] == b"\\" else 1
            case b"/" if src.startswith(b"//", index):
                index = src.find(b"\n", index)
                if index < 0:
                    return size
            case b"/" if src.startswith(b"/*", index):
                index = src.find(b"*/", index)
                if index < 0:
                    return size
                index += 1
            case b"{":
                depth += 1
            case b"}":
                depth -= 1
                if depth == 0:
                    return index
        index += 1
    return size


def mask_enum_attributes(src: bytes) -> tuple[bytes, dict[int, list[tuple[int, int]]]]:
    """Blank enum ``[[...]]`` attributes for tree-sitter and return their anchor byte spans."""
    if b"[[" not in src or b"enum" not in src:
        return src, {}
    out = bytearray(src)
    anchors: dict[int, list[tuple[int, int]]] = defaultdict(list)

    def blank(start: int, end: int) -> None:
        """Overwrite non-newline bytes in ``out[start:end]`` with spaces."""
        out[start:end] = re.sub(rb"[^\n]", b" ", src[start:end])

    for head in _ENUM_HEAD.finditer(src):
        if head.group(1):
            for attribute in _ATTRIBUTE.finditer(src, head.start(1), head.end(1)):
                if head.group(2):
                    anchors[head.start(2)].append(attribute.span())
                blank(*attribute.span())
        brace = head.end() - 1
        end = _matching_brace(src, brace)
        for attribute in _ATTRIBUTE.finditer(src, brace, end):
            before = src[brace : attribute.start()].rstrip()
            name = re.search(rb"([A-Za-z_]\w*)$", before)
            if name:
                anchors[brace + name.end()].append(attribute.span())
            blank(*attribute.span())
    return bytes(out), dict(anchors)


def _cpp_string(node: Node | None) -> str | None:
    """Return the text of a C++ string literal node, or None if not a literal."""
    if node is None:
        return None
    match node.type:
        case "string_literal":
            return "".join(
                _text(child) for child in node.named_children if child.type in ("string_content", "escape_sequence")
            )
        case "raw_string_literal":
            return "".join(_text(child) for child in node.named_children if child.type == "raw_string_content")
        case "concatenated_string":
            parts = [_cpp_string(child) for child in node.named_children if child.type != "comment"]
            return None if any(part is None for part in parts) else "".join(parts)  # type: ignore[arg-type]
        case _:
            return None


def _python_string(node: Node | None) -> str | None:
    """Return the text of a Python string literal node, or None for non-literals."""
    if node is None:
        return None
    match node.type:
        case "string":
            if any(child.type == "interpolation" for child in node.named_children):
                return None
            return "".join(_text(child) for child in node.named_children if child.type == "string_content")
        case "concatenated_string":
            parts = [_python_string(child) for child in node.named_children]
            return None if any(part is None for part in parts) else "".join(parts)  # type: ignore[arg-type]
        case _:
            return None


def _condition_argument(condition: Node | None) -> str | None:
    """Return the first non-keyword identifier in a guarding condition, or None."""
    for name in _IDENTIFIER.findall(_text(condition)):
        if name not in _CONDITION_SKIP:
            return name
    return None


class _Base:
    """Shared reference construction for one blob."""

    def __init__(self, path: str, src: bytes, blob: str | None, revision: str | None):
        """Initialize line offsets and empty extraction lists for one source blob."""
        self.path = path
        self.src = src
        self.blob = blob
        self.revision = revision
        self.line_starts = [0] + [match.end() for match in re.finditer(rb"\n", src)]
        self.issues: list[ParseIssue] = []
        self.signals: list[DeprecationSignal] = []
        self.declarations: list[Declaration] = []

    def ref(self, node: Node) -> SourceRef:
        """Build a SourceRef that spans the byte range of ``node``."""
        return self.span(node.start_byte, node.end_byte)

    def span(self, start: int, end: int) -> SourceRef:
        """Build a SourceRef with 1-based line numbers for bytes ``start`` to ``end``."""
        return SourceRef(
            path=self.path,
            revision=self.revision,
            blob=self.blob,
            start_byte=start,
            end_byte=end,
            start_line=bisect.bisect_right(self.line_starts, start),
            end_line=bisect.bisect_right(self.line_starts, max(start, end - 1)),
        )

    def note_signals(self, start: int, end: int) -> list[DeprecationSignal]:
        """Extract Sphinx deprecated notes from ``start`` to ``end``, or fall back to prose."""
        notes = [
            DeprecationSignal(
                kind=SignalKind.DOCSTRING_NOTE,
                ref=self.span(match.start(), match.end()),
                version=match.group(1).decode() or None,
            )
            for match in _DOC_NOTE_BYTES.finditer(self.src, start, end)
        ]
        if notes:
            return notes
        prose = _DEPRECATED_WORD.search(self.src, start, end)
        if prose is None:
            return []
        line_start = self.src.rfind(b"\n", start, prose.start()) + 1
        line_end = self.src.find(b"\n", prose.end(), end)
        line = self.src[max(line_start, start) : line_end if line_end >= 0 else end]
        return [
            DeprecationSignal(
                kind=SignalKind.DOCSTRING_TEXT,
                ref=self.span(prose.start(), prose.end()),
                message=_squash(line.decode("utf-8", "replace"))[:200],
            )
        ]

    def collect_issues(self, root: Node, opaque: frozenset[str] = frozenset()) -> None:
        """Record ERROR and missing syntax nodes under ``root``, skipping ``opaque`` subtrees."""
        stack = [root]
        while stack and len(self.issues) < 50:
            node = stack.pop()
            if node.type in opaque:
                continue
            if node.type == "ERROR":
                self.issues.append(
                    ParseIssue(kind=ParseIssueKind.ERROR, ref=self.ref(node), detail=_squash(_text(node))[:80])
                )
            elif node.is_missing:
                self.issues.append(
                    ParseIssue(kind=ParseIssueKind.MISSING, ref=self.ref(node), detail=f"missing {node.type}")
                )
            elif node.has_error:
                stack.extend(reversed(node.children))


@dataclass(frozen=True)
class _CppContext:
    scope: QName | None = None
    access: Access | None = None
    conditions: tuple[str, ...] = ()
    class_name: str | None = None


@dataclass
class _Template:
    """Template header of the declaration being visited."""

    empty: bool
    constraints: list[QName] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)


_CLASS_TYPES = ("class_specifier", "struct_specifier", "union_specifier")
_PREPROC = ("preproc_if", "preproc_ifdef", "preproc_elif", "preproc_else", "preproc_elifdef")
_WRAPPERS = (
    "pointer_declarator",
    "reference_declarator",
    "init_declarator",
    "attributed_declarator",
    "parenthesized_declarator",
)
_PRAGMA = re.compile(
    rb'^[ \t]*#[ \t]*pragma[ \t]+(?:GCC|clang)[ \t]+diagnostic[ \t]+ignored[ \t]+"-Wdeprecated[^"]*"', re.M
)
_PRAGMA_OPERATOR = re.compile(rb'_Pragma\s*\(\s*"(?:GCC|clang) diagnostic ignored \\"-Wdeprecated[^"\\]*\\""\s*\)')
_CPP_HELPERS = {"warn_deprecated", "ttnn::warn_deprecated", "::ttnn::warn_deprecated"}
_LOG_CALLS = {"log_warning", "tt::log_warning", "log_info", "tt::log_info", "log_debug", "TT_LOG_WARNING"}

_CPP_SIGNAL_QUERY = Query(
    CPP_LANGUAGE,
    """
    (call_expression
      function: (_) @fn
      arguments: (argument_list) @args
      (#match? @fn "(warn_deprecated|PyErr_Warn(Ex|Format|Explicit)|log_(warning|info|debug)|TT_LOG_WARNING)$")) @call

    ([(raw_string_literal) (string_literal)] @doc
      (#match? @doc "deprecated::"))
    """,
)
_CPP_HELPER_CALL_QUERY = Query(
    CPP_LANGUAGE,
    """
    (call_expression
      function: (_) @fn
      (#match? @fn "warn_deprecated$"))
    """,
)
_CPP_BINDING_QUERY = Query(
    CPP_LANGUAGE,
    """
    (template_function
      name: (identifier) @tmpl_name
      (#any-of? @tmpl_name "bind_function" "class_" "enum_")) @tmpl_fn

    (call_expression
      function: (field_expression
        argument: (_) @owner
        field: (field_identifier) @member)
      (#any-of? @member "def" "def_static" "def_prop_ro" "def_prop_rw" "def_rw" "def_ro" "value")) @member_call
    """,
)
_CPP_INIT_CALL_QUERY = Query(
    CPP_LANGUAGE,
    """
    (init_declarator
      declarator: (_) @decl
      value: (call_expression) @val)
    """,
)
_CPP_INIT_STRING_QUERY = Query(
    CPP_LANGUAGE,
    """
    (init_declarator
      declarator: (_) @decl
      value: [(string_literal) (raw_string_literal) (concatenated_string)] @val)
    """,
)


class CppExtractor(_Base):
    """Extracts C++ declarations, ``[[deprecated]]`` attributes, helper calls, and nanobind registrations."""

    def __init__(self, path: str, src: bytes, blob: str | None, revision: str | None):
        """Parse ``src`` with tree-sitter-cpp after masking enum attributes."""
        super().__init__(path, src, blob, revision)
        masked, self.masked_attributes = mask_enum_attributes(src)
        self.tree = Parser(CPP_LANGUAGE).parse(masked)
        self.binding = is_binding_file(path)
        self.suppressions: list[Suppression] = []
        self._containers: dict[tuple[int, int], list[DeprecationSignal]] = defaultdict(list)
        self._doc_notes: dict[tuple[int, int], list[DeprecationSignal]] = defaultdict(list)
        self._functions: dict[str, list[tuple[Node, Declaration]]] = defaultdict(list)
        self._binding_vars: dict[tuple[int, int], dict[str, QName | _BindingOwner]] = {}

    def run(self) -> FileInventory:
        """Extract all declarations, signals, pragmas, and bindings into a FileInventory."""
        root = self.tree.root_node
        # Function bodies declare no API, except in binding files, whose registrations live in them.
        self.collect_issues(root, frozenset() if is_binding_file(self.path) else frozenset({"compound_statement"}))
        self._visit_children(root, _CppContext())
        if self.path.startswith("ttnn/"):
            self._collect_calls(root)
            self._collect_pragmas()
            for node, decl in (item for items in self._functions.values() for item in items):
                decl.deprecations.extend(self._containers.get((node.start_byte, node.end_byte), []))
            if self.binding:
                self._collect_bindings(root)
        return FileInventory(
            path=self.path,
            blob=self.blob,
            revision=self.revision,
            language=FileLanguage.CPP,
            declarations=self.declarations,
            issues=self.issues,
            signals=self.signals,
            suppressions=self.suppressions,
        )

    # Declarations -------------------------------------------------------------------------------

    def _visit_children(self, node: Node, ctx: _CppContext) -> None:
        """Visit each named child of ``node`` and track member access specifiers."""
        access = ctx.access
        for child in node.named_children:
            if child.type == "access_specifier":
                access = _parse_access(_text(child))
                continue
            self._visit(child, replace(ctx, access=access))

    def _visit(self, node: Node, ctx: _CppContext, template: _Template | None = None) -> None:
        """Dispatch a C++ AST node to the matching declaration visitor."""
        match node.type:
            case "namespace_definition":
                name = node.child_by_field_name("name")
                parts = [part for part in re.split(r"\s*::\s*", _text(name)) if part] if name else ["(anonymous)"]
                body = node.child_by_field_name("body")
                if body is not None:
                    self._visit_children(
                        body, _CppContext(scope=QName.from_parts(parts, ctx.scope), conditions=ctx.conditions)
                    )
            case "linkage_specification":
                body = node.child_by_field_name("body")
                if body is not None and body.type == "declaration_list":
                    self._visit_children(body, ctx)
                elif body is not None:
                    self._visit(body, ctx)
            case kind if kind in _PREPROC:
                self._preproc(node, ctx)
            case "template_declaration":
                self._template(node, ctx)
            case "template_instantiation":
                self._instantiation(node, ctx)
            case kind if kind in _CLASS_TYPES:
                self._class(node, ctx, template)
            case "enum_specifier":
                self._enum(node, ctx)
            case "declaration" | "field_declaration":
                self._declaration(node, ctx, template)
            case "function_definition":
                self._declaration(node, ctx, template, definition=True)
            case "alias_declaration" | "type_definition" | "using_declaration":
                self._alias(node, ctx, template)
            case "concept_definition":
                name = node.child_by_field_name("name")
                if name is not None:
                    self._add(QName(name=_text(name), scope=ctx.scope), DeclKind.CONCEPT, name, node, ctx)
            case "declaration_list" | "field_declaration_list":
                self._visit_children(node, ctx)

    def _preproc(self, node: Node, ctx: _CppContext, label: str | None = None) -> None:
        """Visit preprocessor conditional branches and record each branch condition."""
        condition = node.child_by_field_name("condition") or node.child_by_field_name("name")
        alternative = node.child_by_field_name("alternative")
        if label is None:
            directive = _text(node.children[0]) if node.children else "#if"
            label = f"{directive.strip()} {_squash(_text(condition))}".strip()
        inner = replace(ctx, conditions=ctx.conditions + (label,))
        access = ctx.access
        for child in node.named_children:
            if child == condition or child == alternative:
                continue
            if child.type == "access_specifier":
                access = _parse_access(_text(child))
                continue
            self._visit(child, replace(inner, access=access))
        if alternative is not None:
            alt_condition = alternative.child_by_field_name("condition") or alternative.child_by_field_name("name")
            alt_label = f"not ({label})" + (f" and {_squash(_text(alt_condition))}" if alt_condition else "")
            self._preproc(alternative, ctx, alt_label)

    def _template(self, node: Node, ctx: _CppContext) -> None:
        """Extract template constraints and requires clauses, then visit the templated declaration."""
        params = node.child_by_field_name("parameters")
        info = _Template(empty=params is None or params.named_child_count == 0)
        if params is not None:
            for param in params.named_children:
                if param.type in (
                    "parameter_declaration",
                    "optional_parameter_declaration",
                    "variadic_parameter_declaration",
                ):
                    param_type = param.child_by_field_name("type")
                    if param_type is not None:
                        info.constraints.append(self._type_qname(param_type))
        for child in node.named_children:
            if child.type == "requires_clause":
                info.requires.append(_squash(_text(child)))
                info.constraints.extend(self._constraint_terms(child))
        for child in node.named_children:
            if child == params or child.type in ("requires_clause", "comment"):
                continue
            self._visit(child, ctx, info)

    def _constraint_terms(self, clause: Node) -> list[QName]:
        """Extract concept names from a requires clause without template arguments."""
        terms = []
        for node in _descendants(clause, stop=lambda n: n.type in ("template_type", "qualified_identifier")):
            match node.type:
                case "template_type":
                    terms.append(QName(name=_text(node.child_by_field_name("name"))))
                case "qualified_identifier":
                    qname = self._qualified(node, None, keep_params=False)
                    if qname is not None:
                        terms.append(qname)
        return terms

    def _instantiation(self, node: Node, ctx: _CppContext) -> None:
        """Record an explicit class or function template instantiation declaration."""
        type_node = node.child_by_field_name("type")
        if type_node is not None and type_node.type in _CLASS_TYPES:
            name = type_node.child_by_field_name("name")
            if name is not None:
                qname, _ = self._resolve(name, ctx, None)
                if qname is not None:
                    self._add(
                        qname,
                        DeclKind.EXPLICIT_INSTANTIATION,
                        name,
                        node,
                        ctx,
                        template=TemplateKind.EXPLICIT_INSTANTIATION,
                    )
            return
        for declarator in node.children_by_field_name("declarator"):
            function, _ = self._function_declarator(declarator)
            if function is not None:
                name = function.child_by_field_name("declarator")
                qname, _ = self._resolve(name, ctx, None)
                if qname is not None:
                    signature = self._signature(function, type_node, "")
                    self._add(
                        qname,
                        DeclKind.EXPLICIT_INSTANTIATION,
                        name,
                        node,
                        ctx,
                        signature=signature,
                        template=TemplateKind.EXPLICIT_INSTANTIATION,
                    )

    def _class(self, node: Node, ctx: _CppContext, template: _Template | None) -> None:
        """Record a class, struct, or union definition and visit its member declarations."""
        body = node.child_by_field_name("body")
        name = node.child_by_field_name("name")
        if body is None or name is None:
            return
        qname, out_of_line = self._resolve(name, ctx, template)
        if qname is None:
            return
        match node.type:
            case "class_specifier":
                kind = DeclKind.CLASS
            case "struct_specifier":
                kind = DeclKind.STRUCT
            case _:
                kind = DeclKind.UNION
        signals, specifiers = self._attributes(node)
        decl = self._add(
            qname,
            kind,
            name,
            node,
            ctx,
            head_end=body.start_byte,
            template=self._template_kind(name, template),
            out_of_line=out_of_line,
            signals=signals,
            specifiers=specifiers,
            constraints=tuple(template.requires) if template else (),
        )
        default_access = Access.PRIVATE if kind == DeclKind.CLASS else Access.PUBLIC
        self._visit_children(
            body, _CppContext(scope=decl.qname, access=default_access, conditions=ctx.conditions, class_name=qname.name)
        )

    def _enum(self, node: Node, ctx: _CppContext) -> None:
        """Record an enum definition and visit its enumerator list."""
        name = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if name is None or body is None:
            return
        qname, _ = self._resolve(name, ctx, None)
        if qname is None:
            return
        signals, specifiers = self._attributes(node)
        signals += self._masked_signals(name.start_byte)
        decl = self._add(
            qname, DeclKind.ENUM, name, node, ctx, head_end=body.start_byte, signals=signals, specifiers=specifiers
        )
        self._enumerators(body, replace(ctx, scope=decl.qname, class_name=None))

    def _enumerators(self, body: Node, ctx: _CppContext) -> None:
        """Record enumerators inside ``body``, descending into preprocessor blocks."""
        for child in body.named_children:
            match child.type:
                case "enumerator":
                    name = child.child_by_field_name("name")
                    if name is not None:
                        signals, specifiers = self._attributes(child)
                        signals += self._masked_signals(name.end_byte)
                        self._add(
                            QName(name=_text(name), scope=ctx.scope),
                            DeclKind.ENUMERATOR,
                            name,
                            child,
                            replace(ctx, access=Access.PUBLIC),
                            signals=signals,
                            specifiers=specifiers,
                        )
                case kind if kind in _PREPROC:
                    self._enumerators(child, ctx)

    def _declaration(self, node: Node, ctx: _CppContext, template: _Template | None, definition: bool = False) -> None:
        """Record inline type bodies and every declarator in a declaration or function definition."""
        signals, specifiers = self._attributes(node)
        specifiers += tuple(
            _squash(_text(child))
            for child in node.named_children
            if child.type
            in (
                "storage_class_specifier",
                "type_qualifier",
                "virtual",
                "explicit_function_specifier",
                "virtual_specifier",
            )
        )
        type_node = node.child_by_field_name("type")
        if type_node is not None and type_node.child_by_field_name("body") is not None:
            match type_node.type:
                case kind if kind in _CLASS_TYPES:
                    self._class(type_node, ctx, template)
                case "enum_specifier":
                    self._enum(type_node, ctx)
        deleted = any(child.type == "delete_method_clause" for child in node.children)
        declarators = node.children_by_field_name("declarator")
        for declarator in declarators:
            self._declarator(node, declarator, type_node, ctx, template, signals, specifiers, deleted, definition)

    def _declarator(
        self,
        node: Node,
        declarator: Node,
        type_node: Node | None,
        ctx: _CppContext,
        template: _Template | None,
        signals: list[DeprecationSignal],
        specifiers: tuple[str, ...],
        deleted: bool,
        definition: bool,
    ) -> None:
        """Record one function, conversion operator, field, or variable declarator."""
        if declarator.type == "operator_cast":
            inner = declarator.child_by_field_name("declarator")
            qname = QName(
                name="operator " + _normalize_type(_text(declarator.child_by_field_name("type"))), scope=ctx.scope
            )
            signature = self._signature(inner, None, "") if inner is not None else Signature()
            self._add(
                qname,
                DeclKind.OPERATOR,
                declarator,
                node,
                ctx,
                signature=signature,
                signals=signals,
                specifiers=specifiers,
            )
            return
        function, suffix = self._function_declarator(declarator)
        if function is not None:
            name = function.child_by_field_name("declarator")
            if name is None:
                return
            if name.type == "operator_cast":
                self._declarator(node, name, type_node, ctx, template, signals, specifiers, deleted, definition)
                return
            qname, out_of_line = self._resolve(name, ctx, template)
            if qname is None:
                return
            requires = list(template.requires) if template else []
            requires += [_squash(_text(child)) for child in function.named_children if child.type == "requires_clause"]
            decl = self._add(
                qname,
                self._function_kind(qname, name, ctx, out_of_line),
                name,
                node,
                ctx,
                signature=self._signature(function, type_node, suffix),
                head_end=(node.child_by_field_name("body") or node).start_byte if definition else None,
                template=self._template_kind(name, template),
                out_of_line=out_of_line,
                deleted=deleted,
                signals=list(signals) + self._declarator_attributes(declarator),
                specifiers=specifiers,
                constraints=tuple(requires),
            )
            if definition and node.child_by_field_name("body") is not None:
                self._functions[qname.name].append((node, decl))
            return
        name = self._variable_name(declarator)
        if name is None:
            return
        qname, out_of_line = self._resolve(name, ctx, template)
        if qname is None:
            return
        self._add(
            qname,
            DeclKind.FIELD if ctx.class_name else DeclKind.VARIABLE,
            name,
            node,
            ctx,
            out_of_line=out_of_line,
            signals=list(signals) + self._declarator_attributes(declarator),
            specifiers=specifiers,
            template=self._template_kind(name, template),
        )

    def _alias(self, node: Node, ctx: _CppContext, template: _Template | None) -> None:
        """Record a C++ type alias, typedef, or using declaration."""
        match node.type:
            case "alias_declaration":
                name = node.child_by_field_name("name")
                target = node.child_by_field_name("type")
                names = [name] if name is not None else []
            case "type_definition":
                target = node.child_by_field_name("type")
                names = [self._variable_name(d) for d in node.children_by_field_name("declarator")]
            case _:
                qualified = next(
                    (child for child in node.named_children if child.type in ("qualified_identifier", "identifier")),
                    None,
                )
                if qualified is None or "namespace" in _text(node).split("using", 1)[-1].split()[:1]:
                    return
                target = qualified
                leaf = qualified
                while leaf.type == "qualified_identifier" and leaf.child_by_field_name("name") is not None:
                    leaf = leaf.child_by_field_name("name")
                names = [leaf]
        signals, specifiers = self._attributes(node)
        for name in names:
            if name is None:
                continue
            qname = QName(name=_text(name), scope=ctx.scope, params=tuple(template.constraints) if template else ())
            self._add(
                qname,
                DeclKind.ALIAS,
                name,
                node,
                ctx,
                signals=signals,
                specifiers=specifiers,
                alias_target=_normalize_type(_text(target)) if target is not None else None,
                template=TemplateKind.PRIMARY if template and not template.empty else None,
            )

    def _add(
        self,
        qname: QName,
        kind: DeclKind,
        name: Node,
        node: Node,
        ctx: _CppContext,
        *,
        signature: Signature | None = None,
        head_end: int | None = None,
        template: TemplateKind | None = None,
        out_of_line: bool = False,
        deleted: bool = False,
        signals: list[DeprecationSignal] | None = None,
        specifiers: tuple[str, ...] = (),
        constraints: tuple[str, ...] = (),
        alias_target: str | None = None,
    ) -> Declaration:
        """Create and store a C++ Declaration and record its attribute signals."""
        decl = Declaration(
            qname=qname,
            language=SourceLanguage.CPP,
            kind=kind,
            path=self.path,
            name_ref=self.ref(name),
            head_ref=self.span(node.start_byte, head_end if head_end is not None else node.end_byte),
            signature=signature,
            access=ctx.access,
            specifiers=specifiers,
            constraints=constraints,
            conditions=ctx.conditions,
            template=template,
            deleted=deleted,
            out_of_line=out_of_line,
            deprecations=list(signals or []),
            alias_target=alias_target,
        )
        self.declarations.append(decl)
        self.signals.extend(signal for signal in decl.deprecations if signal.kind == SignalKind.CPP_ATTRIBUTE)
        return decl

    # Names --------------------------------------------------------------------------------------

    def _resolve(self, name: Node, ctx: _CppContext, template: _Template | None) -> tuple[QName | None, bool]:
        """Resolve a declarator name in ``ctx`` and return ``(qname, is_qualified)``."""
        if name.type == "qualified_identifier":
            qname = self._qualified(name, ctx.scope, keep_params=True)
            if qname is not None and template and not template.empty and not qname.params:
                qname = QName(name=qname.name, scope=qname.scope, params=tuple(template.constraints))
            return qname, True
        leaf = self._leaf(name, ctx.scope)
        if leaf is None:
            return None, False
        if template and not template.empty and not leaf.params:
            leaf = QName(name=leaf.name, scope=leaf.scope, params=tuple(template.constraints))
        return leaf, False

    def _qualified(self, node: Node, base: QName | None, *, keep_params: bool) -> QName | None:
        """Build a QName from a qualified identifier under ``base``."""
        scope_node = node.child_by_field_name("scope")
        name = node.child_by_field_name("name")
        if scope_node is not None:
            base = self._scope_qname(scope_node, base, keep_params)
        else:
            base = None  # A leading :: names the global namespace.
        if name is None:
            return None
        if name.type == "qualified_identifier":
            return self._qualified(name, base, keep_params=keep_params)
        leaf = self._leaf(name, base)
        if leaf is not None and not keep_params:
            leaf = leaf.without_params()
        return leaf

    def _scope_qname(self, node: Node, base: QName | None, keep_params: bool) -> QName | None:
        """Convert a scope prefix AST node into a QName under ``base``."""
        match node.type:
            case "qualified_identifier":
                return self._qualified(node, base, keep_params=keep_params)
            case "template_type" | "template_function":
                params = self._template_args(node) if keep_params else ()
                return QName(name=_text(node.child_by_field_name("name")), scope=base, params=params)
            case _:
                return QName(name=_text(node), scope=base)

    def _leaf(self, name: Node, scope: QName | None) -> QName | None:
        """Convert an unqualified leaf name node into a QName under ``scope``."""
        match name.type:
            case "template_type" | "template_function":
                return QName(
                    name=_text(name.child_by_field_name("name")), scope=scope, params=self._template_args(name)
                )
            case "operator_name":
                return QName(name=_text(name).replace(" ", ""), scope=scope)
            case "destructor_name":
                return QName(name="~" + _text(name).lstrip("~").strip(), scope=scope)
            case "identifier" | "field_identifier" | "type_identifier" | "namespace_identifier" | "primitive_type":
                return QName(name=_text(name), scope=scope)
            case _:
                return None

    def _template_args(self, node: Node) -> tuple[QName, ...]:
        """Extract normalized QName arguments from a template argument list node."""
        arguments = node.child_by_field_name("arguments")
        if arguments is None:
            return ()
        return tuple(self._type_qname(arg) for arg in arguments.named_children if arg.type != "comment")

    def _type_qname(self, node: Node) -> QName:
        """Convert a type AST node into a structured QName or normalized type text."""
        match node.type:
            case "type_descriptor":
                inner = node.child_by_field_name("type")
                if inner is not None and node.child_by_field_name("declarator") is None and node.named_child_count == 1:
                    return self._type_qname(inner)
                return QName(name=_normalize_type(_text(node)))
            case "qualified_identifier":
                return self._qualified(node, None, keep_params=True) or QName(name=_normalize_type(_text(node)))
            case "template_type":
                return QName(name=_text(node.child_by_field_name("name")), params=self._template_args(node))
            case _:
                return QName(name=_normalize_type(_text(node)))

    def _template_kind(self, name: Node, template: _Template | None) -> TemplateKind | None:
        """Classify a declaration as a primary template, specialization, or non-template."""
        leaf = name
        while leaf.type == "qualified_identifier" and leaf.child_by_field_name("name") is not None:
            leaf = leaf.child_by_field_name("name")
        if leaf.type in ("template_type", "template_function"):
            return TemplateKind.SPECIALIZATION
        if template is not None:
            return TemplateKind.SPECIALIZATION if template.empty else TemplateKind.PRIMARY
        return None

    @staticmethod
    def _function_kind(qname: QName, name: Node, ctx: _CppContext, out_of_line: bool) -> DeclKind:
        """Classify a callable declaration as destructor, operator, constructor, method, or function."""
        leaf = qname.name
        if leaf.startswith("~"):
            return DeclKind.DESTRUCTOR
        if leaf.startswith("operator"):
            return DeclKind.OPERATOR
        if (ctx.class_name and leaf == ctx.class_name) or (out_of_line and qname.scope and leaf == qname.scope.name):
            return DeclKind.CONSTRUCTOR
        return DeclKind.METHOD if ctx.class_name else DeclKind.FUNCTION

    @staticmethod
    def _function_declarator(node: Node | None) -> tuple[Node | None, str]:
        """Unwrap pointer and reference declarators to find a function declarator and return suffix."""
        suffix = ""
        while node is not None:
            match node.type:
                case "function_declarator":
                    return node, suffix
                case "pointer_declarator":
                    suffix += "*"
                case "reference_declarator":
                    suffix += "&&" if _text(node).lstrip().startswith("&&") else "&"
                case kind if kind in _WRAPPERS:
                    pass
                case _:
                    return None, suffix
            node = node.child_by_field_name("declarator") or (node.named_children[0] if node.named_children else None)
        return None, suffix

    @staticmethod
    def _variable_name(node: Node | None) -> Node | None:
        """Unwrap declarator wrappers and return the identifier node of a variable or typedef."""
        while node is not None:
            if node.type in ("identifier", "field_identifier", "type_identifier", "qualified_identifier"):
                return node
            if node.type not in _WRAPPERS + ("array_declarator",):
                return None
            node = node.child_by_field_name("declarator") or (node.named_children[0] if node.named_children else None)
        return None

    @staticmethod
    def _parameter_name(node: Node | None) -> Node | None:
        """Unwrap declarator wrappers and return the identifier node of a parameter."""
        while node is not None:
            if node.type in ("identifier", "field_identifier"):
                return node
            inner = node.child_by_field_name("declarator")
            if inner is None and node.type in (
                "reference_declarator",
                "parenthesized_declarator",
                "attributed_declarator",
            ):
                inner = node.named_children[0] if node.named_children else None
            node = inner
        return None

    def _signature(self, function: Node, type_node: Node | None, suffix: str) -> Signature:
        """Extract parameter types, defaults, qualifiers, and return type into a Signature."""
        params_node = function.child_by_field_name("parameters")
        params = []
        variadic = False
        if params_node is not None:
            variadic = any(child.type == "..." for child in params_node.children)
            for param in params_node.named_children:
                if param.type not in (
                    "parameter_declaration",
                    "optional_parameter_declaration",
                    "variadic_parameter_declaration",
                ):
                    continue
                name = self._parameter_name(param.child_by_field_name("declarator"))
                default = param.child_by_field_name("default_value")
                end = default.start_byte if default is not None else param.end_byte
                if name is not None:
                    raw = self.src[param.start_byte : name.start_byte] + self.src[name.end_byte : end]
                else:
                    raw = self.src[param.start_byte : end]
                text = raw.decode("utf-8", "replace").rstrip().rstrip("=")
                if param.type == "variadic_parameter_declaration":
                    variadic = True
                params.append(
                    Parameter(
                        name=_text(name) if name is not None else None,
                        type=_normalize_type(text),
                        kind=ParameterKind.CPP,
                        default=_squash(_text(default)) if default is not None else None,
                    )
                )
        qualifiers = tuple(
            _squash(_text(child)) for child in function.children if child.type in ("type_qualifier", "ref_qualifier")
        )
        trailing = next((child for child in function.named_children if child.type == "trailing_return_type"), None)
        if trailing is not None:
            return_type = _normalize_type(_text(trailing).removeprefix("->"))
        elif type_node is not None:
            return_type = _normalize_type(_text(type_node)) + suffix
        else:
            return_type = None
        return Signature(parameters=tuple(params), return_type=return_type, qualifiers=qualifiers, variadic=variadic)

    # Attributes and signals ---------------------------------------------------------------------

    def _attributes(self, node: Node) -> tuple[list[DeprecationSignal], tuple[str, ...]]:
        """Extract deprecation signals and non-deprecation attribute names written on ``node``."""
        signals: list[DeprecationSignal] = []
        names: list[str] = []
        for child in node.children:
            match child.type:
                case "attribute_declaration":
                    for attribute in child.named_children:
                        if attribute.type != "attribute":
                            continue
                        name = _text(attribute.child_by_field_name("name"))
                        if name == "deprecated":
                            arguments = next((c for c in attribute.named_children if c.type == "argument_list"), None)
                            signals.append(self._attribute_signal(attribute, arguments))
                        else:
                            names.append(f"[[{name}]]")
                case "attribute_specifier" | "ms_declspec_modifier" if "deprecated" in _text(child):
                    signals.extend(self._text_signals(child.start_byte, child.end_byte))
        return signals, tuple(names)

    def _declarator_attributes(self, declarator: Node) -> list[DeprecationSignal]:
        """Collect deprecation signals attached to wrapper nodes around ``declarator``."""
        signals: list[DeprecationSignal] = []
        node: Node | None = declarator
        while node is not None and node.type in _WRAPPERS:
            if node.type == "attributed_declarator":
                signals.extend(self._attributes(node)[0])
            node = node.child_by_field_name("declarator") or (node.named_children[0] if node.named_children else None)
        return signals

    def _attribute_signal(self, attribute: Node, arguments: Node | None) -> DeprecationSignal:
        """Build a CPP_ATTRIBUTE signal from a ``[[deprecated]]`` AST node and its arguments."""
        message: str | None = None
        literal = True
        if arguments is not None and arguments.named_children:
            message = _cpp_string(arguments.named_children[0])
            literal = message is not None
        return DeprecationSignal(
            kind=SignalKind.CPP_ATTRIBUTE, ref=self.ref(attribute), message=message, literal=literal
        )

    def _text_signals(self, start: int, end: int) -> list[DeprecationSignal]:
        """Extract a CPP_ATTRIBUTE signal from raw GNU, MSVC, or masked attribute text."""
        text = self.src[start:end].decode("utf-8", "replace")
        if "deprecated" not in text:
            return []
        call = re.search(r"deprecated\s*\((.*)\)", text, re.S)
        message = None
        if call:
            message = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', call.group(1)))
        return [DeprecationSignal(kind=SignalKind.CPP_ATTRIBUTE, ref=self.span(start, end), message=message)]

    def _masked_signals(self, anchor: int) -> list[DeprecationSignal]:
        """Convert blanked enum attributes stored at ``anchor`` into DeprecationSignal objects."""
        return [signal for span in self.masked_attributes.get(anchor, []) for signal in self._text_signals(*span)]

    def _collect_calls(self, root: Node) -> None:
        """Scan C++ function bodies for deprecation helper, warning, log, and docstring signals."""
        for pattern_index, captures in _iter_matches(_CPP_SIGNAL_QUERY, root):
            if pattern_index == 1:
                literal = captures["doc"][0]
                container = _ancestor(literal, ("function_definition",))
                for signal in self.note_signals(literal.start_byte, literal.end_byte):
                    self.signals.append(signal)
                    if container is not None:
                        self._doc_notes[(container.start_byte, container.end_byte)].append(signal)
                continue
            call = captures["call"][0]
            callee = _squash(_text(captures["fn"][0]))
            arguments = captures["args"][0]
            args = [arg for arg in arguments.named_children if arg.type != "comment"]
            container = _ancestor(call, ("function_definition", "lambda_expression"))
            body = container.child_by_field_name("body") if container is not None else None
            signal: DeprecationSignal | None = None
            match callee:
                case name if name in _CPP_HELPERS:
                    values = [_cpp_string(arg) for arg in args]
                    what = values[0] if values else None
                    if_node = _ancestor(call, ("if_statement",), body)
                    argument_match = _ARGUMENT_WHAT.match(what or "")
                    signal = DeprecationSignal(
                        kind=SignalKind.CPP_HELPER,
                        ref=self.ref(call),
                        what=what,
                        instead=values[1] if len(values) > 1 else None,
                        earliest_removal_date=values[2] if len(values) > 2 else None,
                        argument=argument_match.group(1)
                        if argument_match
                        else _condition_argument(if_node.child_by_field_name("condition") if if_node else None),
                        literal=all(value is not None for value in values) and len(values) >= 2,
                        leading=self._leading(call, body),
                        in_try=_ancestor(call, ("try_statement",), body) is not None,
                    )
                case name if name.endswith(("PyErr_WarnEx", "PyErr_WarnFormat", "PyErr_WarnExplicit")):
                    signal = DeprecationSignal(
                        kind=SignalKind.PYERR_WARNEX, ref=self.ref(call), message=_squash(_text(arguments))[:200]
                    )
                case name if name in _LOG_CALLS and "deprecat" in _text(arguments).lower():
                    message = next((value for value in (_cpp_string(arg) for arg in args) if value), None)
                    signal = DeprecationSignal(kind=SignalKind.LOG_MESSAGE, ref=self.ref(call), message=message)
            if signal is None:
                continue
            self.signals.append(signal)
            if container is not None:
                self._containers[(container.start_byte, container.end_byte)].append(signal)

    def _leading(self, call: Node, body: Node | None) -> bool:
        """Return True if no earlier non-helper statement runs before ``call`` in ``body``."""
        if body is None:
            return True
        top = call
        while top.parent is not None and top.parent != body:
            top = top.parent
        if top.parent is None:
            return True
        for statement in body.named_children:
            if statement == top:
                return True
            if statement.type == "comment":
                continue
            if not any(
                _squash(_text(captures["fn"][0])) in _CPP_HELPERS
                for _, captures in _iter_matches(_CPP_HELPER_CALL_QUERY, statement)
            ):
                return False
        return True

    def _collect_pragmas(self) -> None:
        """Record all ``-Wdeprecated`` pragma suppressions found in this file."""
        for pattern in (_PRAGMA, _PRAGMA_OPERATOR):
            for match in pattern.finditer(self.src):
                self.suppressions.append(
                    Suppression(ref=self.span(match.start(), match.end()), text=match.group().decode())
                )

    # Bindings -----------------------------------------------------------------------------------

    def _collect_bindings(self, root: Node) -> None:
        """Extract nanobind function, class, enum, and member registrations under ``root``."""
        seen_classes: set[tuple[int, int]] = set()
        for pattern_index, captures in _iter_matches(_CPP_BINDING_QUERY, root):
            if pattern_index == 0:
                template_function = captures["tmpl_fn"][0]
                cur = template_function
                while (
                    cur.parent is not None
                    and cur.parent.type == "qualified_identifier"
                    and cur.parent.child_by_field_name("name") == cur
                ):
                    cur = cur.parent
                call = cur.parent
                if call is None or call.type != "call_expression" or call.child_by_field_name("function") != cur:
                    continue
                match _text(captures["tmpl_name"][0]):
                    case "bind_function":
                        self._bind_function(call, template_function)
                    case ("class_" | "enum_") as base if (call.start_byte, call.end_byte) not in seen_classes:
                        seen_classes.add((call.start_byte, call.end_byte))
                        qname = self._class_binding(call)
                        if qname is not None:
                            args = call.child_by_field_name("arguments").named_children
                            kind = DeclKind.ENUM if base == "enum_" else DeclKind.CLASS
                            self._binding_decl(qname, kind, args[1], call, None, None, ())
            else:
                self._binding_member(captures["member_call"][0], _text(captures["member"][0]), captures["owner"][0])

    def _bind_function(self, call: Node, template_function: Node) -> None:
        """Record one or more function overloads registered through ``ttnn::bind_function``."""
        names = [_cpp_string(arg) for arg in template_function.child_by_field_name("arguments").named_children]
        if not names or names[0] is None:
            return
        namespace = names[1] if len(names) > 1 and names[1] is not None else "ttnn."
        full_name = namespace + names[0]
        qname = QName.from_parts(full_name.split("."))
        arguments = call.child_by_field_name("arguments")
        all_args = [arg for arg in arguments.named_children if arg.type != "comment"]
        args = all_args[2:]
        overloads = [
            arg
            for arg in args
            if arg.type == "call_expression"
            and _squash(_text(arg.child_by_field_name("function"))).endswith("overload_t")
        ]
        name_node = template_function.child_by_field_name("arguments").named_children[0]
        doc_signals = self._doc_signals(call, all_args[1] if len(all_args) > 1 else None)
        if overloads:
            for overload in overloads:
                inner = [
                    arg for arg in overload.child_by_field_name("arguments").named_children if arg.type != "comment"
                ]
                if inner:
                    self._binding_decl(
                        qname, DeclKind.FUNCTION, name_node, call, inner[0], inner[1:], doc_signals, full_name
                    )
        elif args:
            self._binding_decl(qname, DeclKind.FUNCTION, name_node, call, args[0], args[1:], doc_signals, full_name)

    def _binding_member(self, call: Node, member: str, owner: Node | None) -> None:
        """Record a method, property, field, enumerator, or module function bound on ``owner``."""
        args = [arg for arg in call.child_by_field_name("arguments").named_children if arg.type != "comment"]
        if not args or owner is None:
            return
        scope = self._binding_owner(owner)
        if scope is None:
            return
        first = args[0]
        name = _cpp_string(first)
        rest = args[1:]
        if name is None:
            if first.type == "call_expression" and "init" in _text(first.child_by_field_name("function")):
                name, rest = "__init__", args
            else:
                return
        if scope == _BindingOwner.MODULE:
            if member != "def":
                return
            qname, kind = QName(name=name, scope=_BINDING_SCOPE), DeclKind.FUNCTION
        else:
            qname = QName(name=name, scope=scope)
            match member:
                case "def":
                    kind = DeclKind.CONSTRUCTOR if name == "__init__" else DeclKind.METHOD
                case "def_static":
                    kind = DeclKind.METHOD
                case "value":
                    kind = DeclKind.ENUMERATOR
                case _:
                    kind = DeclKind.FIELD
        target = rest[0] if rest and member != "value" and name != "__init__" else None
        nb_args = rest[1:] if target is not None else rest
        docs = [
            signal
            for arg in nb_args
            if arg.type in ("string_literal", "raw_string_literal", "concatenated_string")
            for signal in self.note_signals(arg.start_byte, arg.end_byte)
        ]
        self._binding_decl(qname, kind, first, call, target, nb_args if member in ("def", "def_static") else None, docs)

    def _binding_owner(self, node: Node) -> QName | _BindingOwner | None:
        """Resolve the bound class QName or module sentinel for a ``.def`` receiver expression."""
        while node.type == "call_expression":
            function = node.child_by_field_name("function")
            if function is not None and function.type == "field_expression":
                node = function.child_by_field_name("argument")
                continue
            return self._class_binding(node)
        if node.type == "identifier":
            return self._binding_variable(node)
        return None

    def _class_binding(self, call: Node) -> QName | None:
        """Return the Python QName registered by an ``nb::class_`` or ``nb::enum_`` call."""
        function = call.child_by_field_name("function")
        leaf = function
        while leaf is not None and leaf.type == "qualified_identifier":
            leaf = leaf.child_by_field_name("name")
        if (
            leaf is None
            or leaf.type != "template_function"
            or _text(leaf.child_by_field_name("name")) not in ("class_", "enum_")
        ):
            return None
        args = [arg for arg in call.child_by_field_name("arguments").named_children if arg.type != "comment"]
        name = _cpp_string(args[1]) if len(args) > 1 else None
        return QName(name=name, scope=_BINDING_SCOPE) if name else None

    def _binding_variable(self, identifier: Node) -> QName | _BindingOwner | None:
        """Look up the class QName or module sentinel bound to local variable ``identifier``."""
        function = _ancestor(identifier, ("function_definition",))
        if function is None:
            return None
        key = (function.start_byte, function.end_byte)
        if key not in self._binding_vars:
            variables: dict[str, QName | _BindingOwner] = {}
            declarator = function.child_by_field_name("declarator")
            params = declarator.child_by_field_name("parameters") if declarator is not None else None
            for param in params.named_children if params is not None else []:
                name = self._parameter_name(param.child_by_field_name("declarator"))
                param_type = _text(param.child_by_field_name("type"))
                if name is None:
                    continue
                if "module_" in param_type:
                    variables[_text(name)] = _BindingOwner.MODULE
                elif "class_<" in param_type or "enum_<" in param_type:
                    cpp_name = re.search(r"<\s*([\w:]+)", param_type)
                    if cpp_name:
                        variables[_text(name)] = QName(name=cpp_name.group(1).split("::")[-1], scope=_BINDING_SCOPE)
            for _, captures in _iter_matches(_CPP_INIT_CALL_QUERY, function):
                value = captures["val"][0]
                name = captures["decl"][0]
                qname = self._class_binding(value)
                if qname is not None:
                    variables[_text(name)] = qname
                elif "def_submodule" in _text(value.child_by_field_name("function")):
                    variables[_text(name)] = _BindingOwner.MODULE
            self._binding_vars[key] = variables
        return self._binding_vars[key].get(_text(identifier))

    def _doc_signals(self, call: Node, doc: Node | None) -> list[DeprecationSignal]:
        """Extract deprecation notes from a binding docstring argument or its enclosing function."""
        container = _ancestor(call, ("function_definition",))
        if doc is not None and doc.type == "identifier" and container is not None:
            doc = self._local_string(container, _text(doc)) or doc
        if doc is not None and doc.type in ("string_literal", "raw_string_literal", "concatenated_string"):
            return self.note_signals(doc.start_byte, doc.end_byte)
        if container is None:
            return []
        return list(self._doc_notes.get((container.start_byte, container.end_byte), []))

    def _local_string(self, function: Node, name: str) -> Node | None:
        """Find the string literal initializer for local variable ``name`` in ``function``."""
        for _, captures in _iter_matches(_CPP_INIT_STRING_QUERY, function):
            declared = self._parameter_name(captures["decl"][0])
            if declared is not None and _text(declared) == name:
                return captures["val"][0]
        return None

    def _binding_decl(
        self,
        qname: QName,
        kind: DeclKind,
        name_node: Node,
        call: Node,
        target: Node | None,
        nb_args: Sequence[Node] | None,
        doc_signals: Sequence[DeprecationSignal],
        public_name: str | None = None,
    ) -> None:
        """Create and store a nanobind Declaration with its signature and deprecation signals."""
        signals: list[DeprecationSignal] = list(doc_signals)
        if target is not None:
            target_text = _squash(_text(target))
            if target.type == "lambda_expression":
                signals += self._containers.get((target.start_byte, target.end_byte), [])
            else:
                leaf = re.sub(r"^&", "", target_text).split("::")[-1].split("<")[0].strip()
                for _, decl in self._functions.get(leaf, []):
                    signals += [s for s in decl.deprecations if s.kind != SignalKind.CPP_ATTRIBUTE]
        signature = self._nb_signature(nb_args) if nb_args is not None else None
        self.declarations.append(
            Declaration(
                qname=qname,
                language=SourceLanguage.BINDING,
                kind=kind,
                path=self.path,
                name_ref=self.ref(name_node),
                head_ref=self.ref(call),
                signature=signature,
                deprecations=signals,
                public_names=(public_name,) if public_name else (),
            )
        )

    def _nb_signature(self, nb_args: Sequence[Node]) -> Signature:
        """Build a Python-like Signature from nanobind ``arg``, ``kw_only``, and ``pos_only`` items."""
        params: list[Parameter] = []
        kind = ParameterKind.POSITIONAL_OR_KEYWORD
        for arg in nb_args:
            callee = _squash(_text(arg.child_by_field_name("function"))) if arg.type == "call_expression" else ""
            if callee.endswith("kw_only"):
                kind = ParameterKind.KEYWORD_ONLY
                continue
            if callee.endswith("pos_only"):
                params = [replace_param(p, kind=ParameterKind.POSITIONAL_ONLY) for p in params]
                continue
            parsed = self._nb_arg(arg)
            if parsed is not None:
                params.append(Parameter(name=parsed[0], kind=kind, default=parsed[1]))
        return Signature(parameters=tuple(params))

    @staticmethod
    def _nb_arg(node: Node) -> tuple[str, str | None] | None:
        """Extract ``(name, default)`` from one nanobind ``nb::arg`` or ``_a`` expression."""
        default = None
        if node.type == "assignment_expression":
            default = _squash(_text(node.child_by_field_name("right")))
            node = node.child_by_field_name("left")
        while node is not None and node.type == "call_expression":
            function = node.child_by_field_name("function")
            if function is not None and function.type == "field_expression":
                node = function.child_by_field_name("argument")
                continue
            break
        if node is None:
            return None
        if node.type == "user_defined_literal" and _text(node).endswith("_a"):
            literal = next((child for child in node.named_children if child.type == "string_literal"), None)
            name = _cpp_string(literal)
            return (name, default) if name else None
        if (
            node.type == "call_expression"
            and _squash(_text(node.child_by_field_name("function"))).split("::")[-1] == "arg"
        ):
            args = node.child_by_field_name("arguments").named_children
            name = _cpp_string(args[0]) if args else None
            return (name, default) if name else None
        return None


def replace_param(param: Parameter, **changes: str) -> Parameter:
    """Return a copy of ``param`` with fields updated from ``changes``."""
    return param.model_copy(update=changes)


_BINDING_SCOPE = QName(name="_ttnn", scope=QName(name="ttnn"))

_PY_SIGNAL_QUERY = Query(
    PYTHON_LANGUAGE,
    """
    (call
      function: (_) @fn
      arguments: (argument_list) @args
      (#match? @fn "(warn_deprecated|warn|warning)$")) @call
    """,
)
_PY_HELPER_CALL_QUERY = Query(
    PYTHON_LANGUAGE,
    """
    (call
      function: (_) @fn
      (#match? @fn "warn_deprecated$"))
    """,
)


@dataclass(frozen=True)
class _PythonContext:
    scope: QName
    class_name: str | None = None
    conditions: tuple[str, ...] = ()
    module_level: bool = True


class PythonExtractor(_Base):
    """Extracts Python declarations, exports, helper/warning/log calls, and docstring notes."""

    def __init__(self, path: str, src: bytes, blob: str | None, revision: str | None):
        """Parse ``src`` with tree-sitter-python and compute its module metadata."""
        super().__init__(path, src, blob, revision)
        self.tree = Parser(PYTHON_LANGUAGE).parse(src)
        self.module = python_module(path)
        self.is_package = path.endswith("__init__.py")
        self.exports: list[Export] = []
        self.all_names: list[str] | None = None
        self._containers: dict[tuple[int, int], Declaration] = {}

    def run(self) -> FileInventory:
        """Extract all Python declarations, exports, signals, and syntax issues into a FileInventory."""
        root = self.tree.root_node
        self.collect_issues(root)
        module_qname = QName.from_parts(self.module.split("."))
        self._block(root, _PythonContext(scope=module_qname))
        self._collect_calls(root)
        return FileInventory(
            path=self.path,
            blob=self.blob,
            revision=self.revision,
            language=FileLanguage.PYTHON,
            declarations=self.declarations,
            issues=self.issues,
            signals=self.signals,
            exports=self.exports,
            all_names=self.all_names,
        )

    def _block(self, node: Node, ctx: _PythonContext) -> None:
        """Visit every named statement inside a Python block or module node."""
        for statement in node.named_children:
            self._statement(statement, ctx)

    def _statement(self, node: Node, ctx: _PythonContext, decorators: Sequence[Node] = ()) -> None:
        """Dispatch a Python statement node to the matching extractor method."""
        match node.type:
            case "decorated_definition":
                definition = node.child_by_field_name("definition")
                if definition is not None:
                    self._statement(definition, ctx, [c for c in node.named_children if c.type == "decorator"])
            case "function_definition":
                self._function(node, ctx, decorators)
            case "class_definition":
                self._class(node, ctx, decorators)
            case "expression_statement":
                self._assignment(node, ctx)
            case "import_from_statement" if ctx.module_level and self.is_package:
                self._import_from(node)
            case "if_statement":
                condition = _squash(_text(node.child_by_field_name("condition")))
                consequence = node.child_by_field_name("consequence")
                if consequence is not None:
                    self._block(consequence, replace(ctx, conditions=ctx.conditions + (f"if {condition}",)))
                for alternative in node.children_by_field_name("alternative"):
                    label = f"not ({condition})"
                    if alternative.type == "elif_clause":
                        label += f" and {_squash(_text(alternative.child_by_field_name('condition')))}"
                    body = alternative.child_by_field_name("consequence") or alternative.child_by_field_name("body")
                    if body is not None:
                        self._block(body, replace(ctx, conditions=ctx.conditions + (label,)))
            case "try_statement":
                for child in node.named_children:
                    match child.type:
                        case "block":
                            self._block(child, replace(ctx, conditions=ctx.conditions + ("try",)))
                        case "except_clause" | "else_clause" | "finally_clause":
                            body = next((c for c in child.named_children if c.type == "block"), None)
                            if body is not None:
                                label = _squash(_text(child).split(":", 1)[0])
                                self._block(body, replace(ctx, conditions=ctx.conditions + (label,)))

    def _function(self, node: Node, ctx: _PythonContext, decorators: Sequence[Node]) -> None:
        """Record a Python function, method, or constructor declaration and register its body span."""
        name = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        qname = QName(name=_text(name), scope=ctx.scope)
        decorator_texts = tuple(_squash(_text(d)).lstrip("@").strip() for d in decorators)
        kind = DeclKind.METHOD if ctx.class_name else DeclKind.FUNCTION
        if ctx.class_name and qname.name == "__init__":
            kind = DeclKind.CONSTRUCTOR
        docstring, docstring_ref = self._docstring(body)
        decl = self._add(
            qname,
            kind,
            name,
            node,
            ctx,
            signature=self._parameters(node),
            head_end=body.start_byte if body is not None else node.end_byte,
            decorators=decorator_texts,
            docstring=docstring,
            docstring_ref=docstring_ref,
            public_names=tuple(self._registered_names(decorators)),
        )
        self._containers[(node.start_byte, node.end_byte)] = decl

    def _class(self, node: Node, ctx: _PythonContext, decorators: Sequence[Node]) -> None:
        """Record a Python class declaration and visit its body statements."""
        name = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        qname = QName(name=_text(name), scope=ctx.scope)
        docstring, docstring_ref = self._docstring(body)
        superclasses = node.child_by_field_name("superclasses")
        self._add(
            qname,
            DeclKind.CLASS,
            name,
            node,
            ctx,
            head_end=body.start_byte if body is not None else node.end_byte,
            decorators=tuple(_squash(_text(d)).lstrip("@").strip() for d in decorators),
            docstring=docstring,
            docstring_ref=docstring_ref,
            specifiers=(_squash(_text(superclasses)),) if superclasses is not None else (),
        )
        if body is not None:
            self._block(
                body, _PythonContext(scope=qname, class_name=qname.name, conditions=ctx.conditions, module_level=False)
            )

    def _assignment(self, node: Node, ctx: _PythonContext) -> None:
        """Record literal ``__all__`` lists and module or class attribute assignments."""
        for child in node.named_children:
            if child.type != "assignment":
                continue
            left = child.child_by_field_name("left")
            if left is None or left.type != "identifier":
                continue
            name = _text(left)
            right = child.child_by_field_name("right")
            if ctx.module_level and name == "__all__" and right is not None and right.type in ("list", "tuple"):
                values = [_python_string(item) for item in right.named_children]
                self.all_names = [value for value in values if value is not None]
                continue
            self._add(
                QName(name=name, scope=ctx.scope),
                DeclKind.FIELD if ctx.class_name else DeclKind.VARIABLE,
                left,
                child,
                ctx,
                specifiers=(_squash(_text(child.child_by_field_name("type"))),)
                if child.child_by_field_name("type")
                else (),
            )

    def _import_from(self, node: Node) -> None:
        """Record package re-exports from a module-level ``from ... import ...`` statement."""
        module_node = node.child_by_field_name("module_name")
        module = self._resolve_module(module_node)
        if module is None:
            return
        package = QName.from_parts(self.module.split("."))
        if any(child.type == "wildcard_import" for child in node.named_children):
            self.exports.append(Export(public=package, module=module, name=None, ref=self.ref(node)))
            return
        for item in node.children_by_field_name("name"):
            if item.type == "aliased_import":
                original, alias = _text(item.child_by_field_name("name")), _text(item.child_by_field_name("alias"))
            else:
                original = alias = _text(item)
            if "." in original:
                continue
            self.exports.append(
                Export(public=QName(name=alias, scope=package), module=module, name=original, ref=self.ref(item))
            )

    def _resolve_module(self, node: Node | None) -> str | None:
        """Resolve an absolute or relative import target node into a dotted module name."""
        if node is None:
            return None
        match node.type:
            case "dotted_name":
                return _text(node)
            case "relative_import":
                prefix = next((c for c in node.children if c.type == "import_prefix"), None)
                dots = len(_text(prefix))
                parts = self.module.split(".")
                if not self.is_package:
                    parts = parts[:-1]
                if dots > 1:
                    parts = parts[: len(parts) - (dots - 1)]
                name = next((c for c in node.named_children if c.type == "dotted_name"), None)
                return ".".join(parts + ([_text(name)] if name is not None else []))
            case _:
                return None

    def _add(
        self,
        qname: QName,
        kind: DeclKind,
        name: Node,
        node: Node,
        ctx: _PythonContext,
        *,
        signature: Signature | None = None,
        head_end: int | None = None,
        decorators: tuple[str, ...] = (),
        docstring: str | None = None,
        docstring_ref: SourceRef | None = None,
        specifiers: tuple[str, ...] = (),
        public_names: tuple[str, ...] = (),
    ) -> Declaration:
        """Create and store a Python Declaration along with any docstring deprecation signals."""
        signals = []
        if docstring and docstring_ref is not None and "deprecated" in docstring.lower():
            signals = self.note_signals(docstring_ref.start_byte, docstring_ref.end_byte)
            self.signals.extend(signals)
        decl = Declaration(
            qname=qname,
            language=SourceLanguage.PYTHON,
            kind=kind,
            path=self.path,
            name_ref=self.ref(name),
            head_ref=self.span(node.start_byte, head_end if head_end is not None else node.end_byte),
            signature=signature,
            decorators=decorators,
            conditions=ctx.conditions,
            docstring=docstring,
            docstring_ref=docstring_ref,
            specifiers=specifiers,
            deprecations=signals,
            public_names=public_names,
        )
        self.declarations.append(decl)
        return decl

    def _docstring(self, body: Node | None) -> tuple[str | None, SourceRef | None]:
        """Return the leading docstring text and SourceRef of ``body``, or ``(None, None)``."""
        if body is None or not body.named_children:
            return None, None
        first = body.named_children[0]
        if first.type == "expression_statement" and first.named_child_count == 1:
            value = first.named_children[0]
            if value.type in ("string", "concatenated_string"):
                return _python_string(value), self.ref(value)
        return None, None

    @staticmethod
    def _registered_names(decorators: Sequence[Node]) -> Iterator[str]:
        """Yield literal public names passed to ``register_python_operation`` decorators."""
        for decorator in decorators:
            call = decorator.named_children[0] if decorator.named_children else None
            if (
                call is None
                or call.type != "call"
                or not _text(call.child_by_field_name("function")).endswith("register_python_operation")
            ):
                continue
            for argument in call.child_by_field_name("arguments").named_children:
                if argument.type == "keyword_argument" and _text(argument.child_by_field_name("name")) == "name":
                    value = _python_string(argument.child_by_field_name("value"))
                    if value:
                        yield value

    def _parameters(self, node: Node) -> Signature:
        """Extract Python function parameters, kinds, defaults, and return annotation into a Signature."""
        params_node = node.child_by_field_name("parameters")
        params: list[Parameter] = []
        kind = ParameterKind.POSITIONAL_OR_KEYWORD
        for child in params_node.named_children if params_node is not None else []:
            kind_now = kind
            default = None
            annotation = None
            target = child
            match child.type:
                case "positional_separator":
                    params = [
                        replace_param(p, kind=ParameterKind.POSITIONAL_ONLY)
                        if p.kind == ParameterKind.POSITIONAL_OR_KEYWORD
                        else p
                        for p in params
                    ]
                    continue
                case "keyword_separator":
                    kind = ParameterKind.KEYWORD_ONLY
                    continue
                case "default_parameter" | "typed_default_parameter":
                    target = child.child_by_field_name("name")
                    default = _squash(_text(child.child_by_field_name("value")))
                    annotation = child.child_by_field_name("type")
                case "typed_parameter":
                    target = child.named_children[0]
                    annotation = child.child_by_field_name("type")
            if target is None:
                continue
            match target.type:
                case "list_splat_pattern":
                    kind_now, kind = ParameterKind.VAR_POSITIONAL, ParameterKind.KEYWORD_ONLY
                    target = target.named_children[0] if target.named_children else target
                case "dictionary_splat_pattern":
                    kind_now = ParameterKind.VAR_KEYWORD
                    target = target.named_children[0] if target.named_children else target
            if target.type != "identifier":
                continue
            params.append(
                Parameter(
                    name=_text(target),
                    type=_squash(_text(annotation)) if annotation is not None else None,
                    kind=kind_now,
                    default=default,
                )
            )
        return_type = node.child_by_field_name("return_type")
        return Signature(parameters=tuple(params), return_type=_squash(_text(return_type)) if return_type else None)

    def _collect_calls(self, root: Node) -> None:
        """Scan TTNN Python calls for helper, warning, and log deprecation signals."""
        if not self.path.startswith("ttnn/"):
            return
        for _, captures in _iter_matches(_PY_SIGNAL_QUERY, root):
            call = captures["call"][0]
            callee = _squash(_text(captures["fn"][0]))
            leaf = callee.rsplit(".", 1)[-1]
            arguments = captures["args"][0]
            positional = [a for a in arguments.named_children if a.type not in ("keyword_argument", "comment")]
            keywords = {
                _text(a.child_by_field_name("name")): a.child_by_field_name("value")
                for a in arguments.named_children
                if a.type == "keyword_argument"
            }
            container = _ancestor(call, ("function_definition",))
            body = container.child_by_field_name("body") if container is not None else None
            signal = None
            match leaf:
                case "warn_deprecated" if self.path != PYTHON_HELPER_PATH:
                    values = [_python_string(arg) for arg in positional[:2]]
                    for name in ("what", "instead"):
                        if name in keywords:
                            values.append(_python_string(keywords[name]))
                    date_node = keywords.get("earliest_removal_date")
                    date = _python_string(date_node) if date_node is not None else None
                    what = values[0] if values else None
                    if_node = _ancestor(call, ("if_statement",), body)
                    argument_match = _ARGUMENT_WHAT.match(what or "")
                    signal = DeprecationSignal(
                        kind=SignalKind.PYTHON_HELPER,
                        ref=self.ref(call),
                        what=what,
                        instead=values[1] if len(values) > 1 else None,
                        earliest_removal_date=date,
                        argument=argument_match.group(1)
                        if argument_match
                        else _condition_argument(if_node.child_by_field_name("condition") if if_node else None),
                        keywords=tuple(sorted(keywords)),
                        literal=len(values) >= 2
                        and all(value is not None for value in values)
                        and (date_node is None or date is not None),
                        leading=self._leading(call, body),
                        in_try=_ancestor(call, ("try_statement",), body) is not None,
                    )
                case _ if callee in ("warnings.warn", "warn", "_warnings.warn") and self.path != PYTHON_HELPER_PATH:
                    category_node = keywords.get("category") or (positional[1] if len(positional) > 1 else None)
                    category = _text(category_node).rsplit(".", 1)[-1] if category_node is not None else "UserWarning"
                    if category in DEPRECATION_CATEGORIES:
                        signal = DeprecationSignal(
                            kind=SignalKind.WARNINGS_WARN,
                            ref=self.ref(call),
                            message=_python_string(positional[0]) if positional else None,
                            category=category,
                            keywords=tuple(sorted(keywords)),
                        )
                case "warning" | "warn" if callee.split(".")[0] in (
                    "logger",
                    "logging",
                    "log",
                    "_logger",
                    "LOGGER",
                ):
                    if "deprecat" in _text(arguments).lower():
                        signal = DeprecationSignal(
                            kind=SignalKind.LOG_MESSAGE,
                            ref=self.ref(call),
                            message=_python_string(positional[0]) if positional else None,
                        )
            if signal is None:
                continue
            self.signals.append(signal)
            if container is not None and (container.start_byte, container.end_byte) in self._containers:
                self._containers[(container.start_byte, container.end_byte)].deprecations.append(signal)

    def _leading(self, call: Node, body: Node | None) -> bool:
        """Return True if no earlier non-helper statement runs before ``call`` in ``body``."""
        if body is None:
            return True
        top = call
        while top.parent is not None and top.parent != body:
            top = top.parent
        statements = [s for s in body.named_children if s.type != "comment"]
        if statements and self._docstring(body)[0] is not None:
            statements = statements[1:]
        for statement in statements:
            if statement == top:
                return True
            if not _iter_matches(_PY_HELPER_CALL_QUERY, statement):
                return False
        return True


class Extractor:
    """Parses blobs into inventories, cached by blob so history walks reuse results."""

    def __init__(self) -> None:
        """Initialize an empty extraction cache keyed by path, revision, and blob hash."""
        self._cache: dict[tuple[str, str | None, str], FileInventory] = {}

    def extract(self, path: str, content: bytes, blob: str | None, revision: str | None) -> FileInventory:
        """Parse ``content`` for ``path`` into a cached FileInventory."""
        key = (path, revision, blob or hashlib.sha1(content).hexdigest())
        if key not in self._cache:
            match path:
                case p if p.endswith(".py"):
                    inventory = PythonExtractor(path, content, blob, revision).run()
                case p if p.endswith(CPP_SUFFIXES):
                    inventory = CppExtractor(path, content, blob, revision).run()
                case _:
                    inventory = FileInventory(path=path, blob=blob, revision=revision, language=FileLanguage.OTHER)
            self._cache[key] = inventory
        return self._cache[key]


def parseable(path: str) -> bool:
    """Return True if ``path`` belongs to an API root that the checker parses."""
    if path.startswith(METALIUM_ROOT):
        return path.endswith(HEADER_SUFFIXES)
    if path.startswith(TTNN_PYTHON_ROOT):
        return path.endswith(".py")
    if path.startswith(TTNN_CPP_ROOTS):
        return path.endswith(CPP_SUFFIXES) and not is_device_code(path)
    return False


def is_device_code(path: str) -> bool:
    """Return True if ``path`` is inside a device kernel directory."""
    return bool(re.search(r"/(kernels?|kernels_\w+|kernel_lib)/", path))


def on_api_surface(path: str) -> bool:
    """Return True if ApiFilter can produce public symbols from ``path``."""
    if path.startswith(METALIUM_ROOT):
        return path.endswith(HEADER_SUFFIXES)
    if path.startswith(TTNN_PYTHON_ROOT):
        return path.endswith(".py")
    if is_binding_file(path):
        return True
    return path.startswith(TTNN_CPP_ROOTS) and path.endswith(HEADER_SUFFIXES) and not _TTNN_CPP_PRIVATE.search(path)


# --------------------------------------------------------------------------------------------------
# API filtering
# --------------------------------------------------------------------------------------------------


_TTNN_CPP_PRIVATE = re.compile(r"/(device|kernels?|kernels_\w+|kernel_lib)/")


def metalium_tier(path: str) -> Tier | None:
    """Return the Metalium stability tier for a header path under ``tt_metal/api/``."""
    rel = path[len(METALIUM_ROOT) :]
    match rel:
        case p if p.startswith(("tt-metalium/internal/", "internal/")):
            return Tier.INTERNAL
        case p if p.startswith("tt-metalium/experimental/"):
            return Tier.EXPERIMENTAL
        case p if p.startswith("tt-metalium/") and "/legacy/" in p:
            return Tier.LEGACY
        case p if p.startswith("tt-metalium/"):
            return Tier.STABLE
        case _:
            return None


def _cpp_exclusion(decl: Declaration, excluded_scopes: set[QName]) -> str | None:
    """Return an exclusion reason if ``decl`` is not part of the public C++ surface, else None."""
    names = [qname.name for qname in decl.qname.chain()]
    if decl.out_of_line:
        return "out-of-line definition of a member declared elsewhere"
    if "(anonymous)" in names:
        return "anonymous namespace"
    if any(name in ("detail", "details") for name in names[:-1]):
        return "implementation namespace"
    if decl.access == Access.PRIVATE:
        return "private member"
    if decl.deleted:
        return "deleted function"
    if decl.qname.scope is not None and any(
        decl.qname.within(scope) or decl.qname.scope == scope for scope in excluded_scopes
    ):
        return "member of an excluded scope"
    return None


class ApiFilter:
    """Selects public symbols from complete inventories and assigns their comparison keys."""

    def build(self, inventories: dict[str, FileInventory]) -> ApiSurface:
        """Filter file inventories into an ApiSurface of public symbols and exclusions."""
        surface = ApiSurface()
        python_decls: dict[QName, list[Declaration]] = defaultdict(list)
        binding_decls: dict[QName, list[Declaration]] = defaultdict(list)
        for path in sorted(inventories):
            inventory = inventories[path]
            match path:
                case p if p.startswith(METALIUM_ROOT) and p.endswith(HEADER_SUFFIXES):
                    self._cpp(inventory, surface, Surface.METALIUM)
                case p if is_binding_file(p):
                    for decl in inventory.declarations:
                        if decl.language == SourceLanguage.BINDING:
                            binding_decls[decl.qname].append(decl)
                            self._binding(decl, surface)
                case p if p.startswith(TTNN_CPP_ROOTS) and p.endswith(HEADER_SUFFIXES):
                    if _TTNN_CPP_PRIVATE.search(p):
                        surface.exclusions.append(Exclusion(symbol="*", path=p, reason="device implementation file"))
                    else:
                        self._cpp(inventory, surface, Surface.TTNN_CPP)
                case p if p.startswith(TTNN_PYTHON_ROOT) and p.endswith(".py"):
                    for decl in inventory.declarations:
                        python_decls[decl.qname].append(decl)
                    self._python(inventory, surface)
        self._exports(inventories, python_decls, binding_decls, surface)
        return surface

    def _cpp(self, inventory: FileInventory, surface: ApiSurface, kind: Surface) -> None:
        """Filter C++ declarations in ``inventory`` and add public symbols to ``surface``."""
        excluded: set[QName] = set()
        deprecated_scopes = {
            decl.qname: decl.qname
            for decl in inventory.declarations
            if decl.kind in TYPE_SCOPE_KINDS and decl.deprecations
        }
        for decl in inventory.declarations:
            reason = _cpp_exclusion(decl, excluded)
            if reason is None and decl.language != SourceLanguage.CPP:
                reason = "binding registration in a header"
            if reason is not None:
                if decl.kind in TYPE_SCOPE_KINDS:
                    excluded.add(decl.qname)
                surface.exclusions.append(Exclusion(symbol=decl.display(), path=decl.path, reason=reason))
                continue
            names = [qname.name for qname in decl.qname.chain()]
            if kind == Surface.METALIUM:
                tier = metalium_tier(decl.path) or Tier.INTERNAL
                if tier in STABLE_METALIUM_TIERS and "experimental" in names[:-1]:
                    tier = Tier.EXPERIMENTAL
                if tier in STABLE_METALIUM_TIERS and "internal" in names[:-1]:
                    tier = Tier.INTERNAL
            else:
                tier = Tier.EXPERIMENTAL if "/experimental/" in decl.path or "experimental" in names else Tier.PUBLIC
            scope = next(
                (scope for scope in reversed(decl.qname.chain()[:-1]) if scope in deprecated_scopes),
                None,
            )
            surface.symbols.append(
                ApiSymbol(
                    key=decl.qname,
                    surface=kind,
                    tier=tier,
                    confidence=Confidence.DECLARED,
                    declaration=decl,
                    deprecated_scope=scope,
                )
            )

    def _binding(self, decl: Declaration, surface: ApiSurface) -> None:
        """Add a public nanobind declaration to ``surface``, or record a private exclusion."""
        names = [qname.name for qname in decl.qname.chain()]
        tier = Tier.EXPERIMENTAL if "experimental" in names else Tier.PUBLIC
        confidence = Confidence.EXPORT if decl.public_names else Confidence.BINDING
        if names[-1].startswith("_") and not (names[-1].startswith("__") and names[-1].endswith("__")):
            surface.exclusions.append(Exclusion(symbol=decl.display(), path=decl.path, reason="private binding name"))
            return
        surface.symbols.append(
            ApiSymbol(key=decl.qname, surface=Surface.TTNN_PYTHON, tier=tier, confidence=confidence, declaration=decl)
        )

    @staticmethod
    def _python_private(decl: Declaration, module_parts: list[str]) -> str | None:
        """Return an exclusion reason if a Python declaration is private, else None."""
        if any(part.startswith("_") for part in module_parts):
            return "private module"
        scope_names = [qname.name for qname in decl.qname.chain()[len(module_parts) : -1]]
        name = decl.qname.name
        if any(part.startswith("_") and not part.endswith("__") for part in scope_names):
            return "member of a private scope"
        dunder = name.startswith("__") and name.endswith("__")
        if dunder and decl.kind not in (DeclKind.METHOD, DeclKind.CONSTRUCTOR):
            return "module or class dunder variable"
        if name.startswith("_") and not dunder:
            return "private name"
        if decl.kind == DeclKind.VARIABLE and not name.isupper():
            return "module variable that is not a constant"
        return None

    def _python(self, inventory: FileInventory, surface: ApiSurface) -> None:
        """Filter Python declarations in ``inventory`` and add public symbols to ``surface``."""
        module_parts = python_module(inventory.path).split(".")
        for decl in inventory.declarations:
            reason = self._python_private(decl, module_parts)
            for public in decl.public_names:
                key = QName.from_parts(public.split("."))
                surface.symbols.append(
                    ApiSymbol(
                        key=key,
                        surface=Surface.TTNN_PYTHON,
                        tier=_python_tier(key),
                        confidence=Confidence.EXPORT,
                        declaration=decl,
                    )
                )
            if reason is not None:
                if not decl.public_names:
                    surface.exclusions.append(Exclusion(symbol=decl.display(), path=decl.path, reason=reason))
                continue
            surface.symbols.append(
                ApiSymbol(
                    key=decl.qname,
                    surface=Surface.TTNN_PYTHON,
                    tier=_python_tier(decl.qname),
                    confidence=Confidence.MODULE,
                    declaration=decl,
                )
            )

    def _exports(
        self,
        inventories: dict[str, FileInventory],
        python_decls: dict[QName, list[Declaration]],
        binding_decls: dict[QName, list[Declaration]],
        surface: ApiSurface,
    ) -> None:
        """Resolve static package re-exports and add exported symbols and members to ``surface``."""
        by_scope: dict[QName, list[Declaration]] = defaultdict(list)
        for decls in list(python_decls.values()) + list(binding_decls.values()):
            for decl in decls:
                for scope in decl.qname.chain()[:-1]:
                    by_scope[scope].append(decl)
        module_all = {
            python_module(path): inventory.all_names
            for path, inventory in inventories.items()
            if inventory.all_names is not None
        }
        for path in sorted(inventories):
            for export in inventories[path].exports:
                if not export.module.startswith("ttnn"):
                    continue
                if export.name is None:
                    module = QName.from_parts(export.module.split("."))
                    allowed = module_all.get(export.module)
                    for decl in python_decls_in(python_decls, module):
                        if (allowed is not None and decl.qname.name in allowed) or (
                            allowed is None and not decl.qname.name.startswith("_")
                        ):
                            self._export(QName(name=decl.qname.name, scope=export.public), decl, by_scope, surface)
                    continue
                if export.module.startswith("ttnn._ttnn"):
                    target = QName(name=export.name, scope=_BINDING_SCOPE)
                    candidates = binding_decls.get(target, [])
                else:
                    target = QName.from_parts([*export.module.split("."), export.name])
                    candidates = python_decls.get(target, [])
                if not candidates:
                    alias = Declaration(
                        qname=export.public,
                        language=SourceLanguage.PYTHON,
                        kind=DeclKind.ALIAS,
                        path=path,
                        name_ref=export.ref,
                        specifiers=(UNRESOLVED_EXPORT,),
                        alias_target=f"{export.module}.{export.name}",
                    )
                    surface.symbols.append(
                        ApiSymbol(
                            key=export.public,
                            surface=Surface.TTNN_PYTHON,
                            tier=_python_tier(export.public),
                            confidence=Confidence.MODULE,
                            declaration=alias,
                        )
                    )
                for decl in candidates:
                    self._export(export.public, decl, by_scope, surface)

    @staticmethod
    def _export(
        public: QName, decl: Declaration, by_scope: dict[QName, list[Declaration]], surface: ApiSurface
    ) -> None:
        """Add ``decl`` and its public members to ``surface`` under the exported key ``public``."""
        tier = _python_tier(public)
        surface.symbols.append(
            ApiSymbol(
                key=public, surface=Surface.TTNN_PYTHON, tier=tier, confidence=Confidence.EXPORT, declaration=decl
            )
        )
        for member in by_scope.get(decl.qname, []):
            name = member.qname.name
            if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
                continue
            surface.symbols.append(
                ApiSymbol(
                    key=member.qname.rebase(decl.qname, public),
                    surface=Surface.TTNN_PYTHON,
                    tier=tier,
                    confidence=Confidence.EXPORT,
                    declaration=member,
                )
            )


def python_decls_in(decls: dict[QName, list[Declaration]], module: QName | None) -> Iterator[Declaration]:
    """Yield Python declarations whose direct enclosing scope equals ``module``."""
    for qname, items in decls.items():
        if qname.scope == module:
            yield from items


def _python_tier(key: QName) -> Tier:
    """Return EXPERIMENTAL if ``key`` contains an ``experimental`` segment, else PUBLIC."""
    return Tier.EXPERIMENTAL if any(q.name == "experimental" for q in key.chain()) else Tier.PUBLIC


# --------------------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------------------


def _signals_of(symbols: Iterable[ApiSymbol]) -> dict[tuple[str, str | None], DeprecationSignal]:
    """Collect the first deprecation signal for each signal identity across ``symbols``."""
    signals = {}
    for symbol in symbols:
        for signal in symbol.declaration.deprecations:
            signals.setdefault(signal.identity(), signal)
    return signals


def _unresolved(symbols: Sequence[ApiSymbol]) -> bool:
    """Return True if ``symbols`` is non-empty and every entry is an unresolved re-export."""
    return bool(symbols) and all(UNRESOLVED_EXPORT in s.declaration.specifiers for s in symbols)


def compare_surfaces(before: ApiSurface, after: ApiSurface) -> list[SymbolChange]:
    """Compare ``before`` and ``after`` API surfaces and return all symbol changes."""
    before_groups, after_groups = before.grouped(), after.grouped()
    changes = []
    for surface, key in sorted(set(before_groups) | set(after_groups), key=lambda item: (item[0], item[1].render())):
        old, new = before_groups.get((surface, key), []), after_groups.get((surface, key), [])
        if not new or (_unresolved(new) and old and not _unresolved(old)):
            changes.append(SymbolChange(surface=surface, key=key, status=ChangeStatus.REMOVED, before=old))
        elif not old:
            if _signals_of(new):
                changes.append(SymbolChange(surface=surface, key=key, status=ChangeStatus.ADDED, after=new))
        else:
            old_sigs = {s.declaration.signature_key() for s in old}
            new_sigs = {s.declaration.signature_key() for s in new}
            old_signals = {k: v.content() for k, v in _signals_of(old).items()}
            new_signals = {k: v.content() for k, v in _signals_of(new).items()}
            tiers_changed = {s.tier for s in old} != {s.tier for s in new}
            if old_sigs != new_sigs or old_signals != new_signals or tiers_changed:
                changes.append(
                    SymbolChange(surface=surface, key=key, status=ChangeStatus.CHANGED, before=old, after=new)
                )
    return changes


# --------------------------------------------------------------------------------------------------
# History annotation and evidence
# --------------------------------------------------------------------------------------------------


class GitEvidenceProvider:
    """Local tags only: it can name the first final release containing a commit, never upload dates."""

    name = "local-git"

    def __init__(self, git: Git):
        """Attach this evidence provider to ``git`` for local tag lookups."""
        self.git = git

    def lookup(self, request: EvidenceRequest) -> EvidenceResult | None:
        """Look up first-release tag evidence from local git, or mark PR merge dates unavailable."""
        match request.kind:
            case EvidenceKind.FIRST_RELEASE if request.commit and request.tip:
                tags = [
                    tag
                    for tag in self.git.tags(pattern="v*", merged=request.tip, contains=request.commit)
                    if re.fullmatch(r"v\d+\.\d+\.\d+", tag)
                ]
                if not tags:
                    return EvidenceResult(
                        request=request,
                        status=EvidenceStatus.UNAVAILABLE,
                        source=self.name,
                        note="no local final release tag contains the deprecation; local tags may be stale",
                    )
                first = min(tags, key=lambda tag: tuple(int(part) for part in tag[1:].split(".")))
                return EvidenceResult(
                    request=request,
                    status=EvidenceStatus.VERIFIED,
                    source=self.name,
                    value=first,
                    note="release content from the local tag; its PyPI upload time needs separate evidence",
                )
            case EvidenceKind.PR_MERGE:
                return EvidenceResult(
                    request=request,
                    status=EvidenceStatus.UNAVAILABLE,
                    source=self.name,
                    note="commit timestamps are observations, not authoritative PR merge times",
                )
            case _:
                return None


class JsonEvidenceProvider:
    """Versioned JSON evidence; entries must match the requested PR, commit, or release identity."""

    name = "json-evidence"

    def __init__(self, path: Path):
        """Load and validate a versioned JSON evidence file from ``path``."""
        try:
            self.data = EvidenceFile.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as error:
            raise CheckError("evidence", f"invalid evidence file {path}: {error}") from error

    def lookup(self, request: EvidenceRequest) -> EvidenceResult | None:
        """Return matching PR merge or release upload evidence from the JSON file."""
        match request.kind:
            case EvidenceKind.PR_MERGE:
                matches = [e for e in self.data.pr_merges if request.pr is not None and e.pr == request.pr]
                if not matches:
                    return None
                entry = matches[0]
                if entry.merge_commit and request.commit and not entry.merge_commit.startswith(request.commit[:12]):
                    return EvidenceResult(
                        request=request,
                        status=EvidenceStatus.AMBIGUOUS,
                        source=self.name,
                        note=f"PR #{entry.pr} evidence names merge commit {entry.merge_commit[:12]}",
                    )
                return self._dated(request, entry.merged_at, str(entry.pr))
            case EvidenceKind.RELEASE_UPLOAD if request.release:
                matches = [e for e in self.data.pypi_uploads if e.release.lstrip("v") == request.release.lstrip("v")]
                if not matches:
                    return None
                return self._dated(request, matches[0].uploaded_at, matches[0].release)
            case _:
                return None

    def _dated(self, request: EvidenceRequest, timestamp: dt.datetime, value: str) -> EvidenceResult:
        """Normalize ``timestamp`` to UTC and reject evidence dated after ``request.not_after``."""
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=dt.timezone.utc)
        if timestamp > request.not_after:
            return EvidenceResult(
                request=request,
                status=EvidenceStatus.UNAVAILABLE,
                source=self.name,
                value=value,
                note="dated after the evaluation clock",
            )
        return EvidenceResult(
            request=request, status=EvidenceStatus.VERIFIED, source=self.name, timestamp=timestamp, value=value
        )


class EvidenceBroker:
    """Asks providers in order and returns the first verified or ambiguous answer, else the notes."""

    def __init__(self, providers: Sequence[EvidenceProvider]):
        """Store the ordered sequence of evidence providers to query."""
        self.providers = list(providers)

    def lookup(self, request: EvidenceRequest) -> EvidenceResult:
        """Query providers in order and return the first verified, ambiguous, or fallback result."""
        notes = []
        for provider in self.providers:
            result = provider.lookup(request)
            if result is None:
                continue
            if result.status in (EvidenceStatus.VERIFIED, EvidenceStatus.AMBIGUOUS):
                return result
            notes.append(f"{provider.name}: {result.note}")
        return EvidenceResult(
            request=request,
            status=EvidenceStatus.UNAVAILABLE,
            source="none",
            note="; ".join(notes) or "no evidence provider",
        )


def _matching_decl(inventory: FileInventory, target: Declaration) -> Declaration | None:
    """Find the declaration in ``inventory`` that best matches ``target`` by name and signature."""
    candidates = [d for d in inventory.declarations if d.qname == target.qname and d.language == target.language]
    exact = [d for d in candidates if d.signature_key() == target.signature_key()]
    return (exact or candidates or [None])[0]


def _signal_class(signal: DeprecationSignal) -> frozenset[SignalKind]:
    """Return the set of signal kinds that continue the same deprecation clock as ``signal``."""
    if signal.kind in PYTHON_WARNING_SIGNALS:
        return PYTHON_WARNING_SIGNALS
    return frozenset({signal.kind})


class _Inconclusive(Exception):
    """History cannot decide whether a deprecation existed in a parent commit."""


class HistoryAnnotator:
    """Finds the commit that started an uninterrupted deprecation by blame plus inventory verification.

    Blame proposes the commit that last touched the signal; parsing the parent verifies that the
    deprecation was absent there, otherwise the walk continues from the parent. A Python warning that
    predates a move to the shared helper continues the clock; a docstring or log message does not.
    """

    def __init__(self, git: Git, extractor: Extractor, mainline: MainlineInfo, clock: dt.datetime):
        """Store git access, extractor cache, mainline metadata, and evaluation clock."""
        self.git = git
        self.extractor = extractor
        self.mainline = mainline
        self.clock = clock

    def annotate(self, subject: RemovalSubject, revision: str | None) -> DeprecationHistory:
        """Walk git blame and parent inventories to find when the deprecation of ``subject`` started."""
        if revision is None:
            return DeprecationHistory(
                status=HistoryStatus.UNAVAILABLE, limitations=["the source endpoint has no commit to blame"]
            )
        owner, signal = subject.signal_owner, subject.signal
        path, lines = signal.ref.path, (signal.ref.start_line, signal.ref.end_line)
        continuing = _signal_class(signal)
        events: list[HistoryEvent] = []
        for _ in range(MAX_HISTORY_STEPS):
            blame = self.git.blame(revision, path, *lines)
            if not blame:
                return DeprecationHistory(
                    status=HistoryStatus.UNAVAILABLE, limitations=[f"cannot blame {path}:{lines[0]} at {revision[:12]}"]
                )
            infos = {line.commit: self.git.commit(line.commit) for line in blame}
            candidate = max(infos.values(), key=lambda info: (info.committer_time, info.sha))
            previous = next((line.previous for line in blame if line.commit == candidate.sha and line.previous), None)
            try:
                parent_signal = self._parent_signal(owner, subject.argument, continuing, previous)
            except _Inconclusive as error:
                return DeprecationHistory(status=HistoryStatus.UNAVAILABLE, events=events, limitations=[str(error)])
            if parent_signal is None:
                return self._found(candidate, events, signal)
            revision, (path, ref) = previous[0], parent_signal  # type: ignore[index]
            lines = (ref.ref.start_line, ref.ref.end_line)
            events.append(
                HistoryEvent(
                    kind=HistoryEventKind.DEPRECATED,
                    commit=candidate,
                    provenance="git blame + parent inventory",
                    note="the deprecation already existed in the parent; continuing to the earlier transition",
                )
            )
        return DeprecationHistory(
            status=HistoryStatus.UNAVAILABLE, events=events, limitations=["history walk exceeded its step limit"]
        )

    def _parent_signal(
        self,
        owner: Declaration,
        argument: str | None,
        continuing: frozenset[SignalKind],
        previous: tuple[str, str] | None,
    ) -> tuple[str, DeprecationSignal] | None:
        """Find a continuing deprecation signal for ``owner`` in the parent commit ``previous``."""
        if previous is None:
            return None
        parent, parent_path = previous
        located = self._locate(parent, parent_path, owner) or self._relocated(parent, owner)
        if located is None:
            return None
        path, decl = located
        for signal in decl.deprecations:
            if signal.kind in continuing and signal.argument == argument:
                return path, signal
        return None

    def _locate(self, revision: str, path: str, owner: Declaration) -> tuple[str, Declaration] | None:
        """Extract ``path`` at ``revision`` and return ``(path, matching_decl)``, or None."""
        content = self.git.blob_at(revision, path)
        if content is None:
            return None
        decl = _matching_decl(self.extractor.extract(path, content[1], content[0], revision), owner)
        return (path, decl) if decl is not None else None

    def _relocated(self, revision: str, owner: Declaration) -> tuple[str, Declaration] | None:
        """Search other API files at ``revision`` when ``owner`` moved across files."""
        root = METALIUM_ROOT if owner.path.startswith(METALIUM_ROOT) else "ttnn/"
        name = owner.qname.name if owner.language != SourceLanguage.BINDING else f'"{owner.qname.name}"'
        paths = [p for p in self.git.grep(revision, [name], [root]) if parseable(p) or is_binding_file(p)]
        if len(paths) > MAX_MOVE_CANDIDATES:
            raise _Inconclusive(
                f"{owner.qname.name} is absent from {revision[:12]} at its path; too many files to search"
            )
        for path in paths:
            located = self._locate(revision, path, owner)
            if located is not None:
                return located
        return None

    def _found(self, commit: CommitInfo, events: list[HistoryEvent], signal: DeprecationSignal) -> DeprecationHistory:
        """Build the final DeprecationHistory for the earliest deprecating ``commit``."""
        kind = (
            HistoryEventKind.WARNING_STARTED if signal.kind in PYTHON_WARNING_SIGNALS else HistoryEventKind.DEPRECATED
        )
        if self.mainline.sha is None:
            event = HistoryEvent(kind=kind, commit=commit, provenance="git blame + parent inventory")
            return DeprecationHistory(
                status=HistoryStatus.UNAVAILABLE,
                start=event,
                events=events + [event],
                limitations=["mainline ref unavailable locally"],
            )
        integration = self.git.integration_commit(commit.sha, self.mainline.sha)
        mainline = self.git.commit(integration) if integration else None
        event = HistoryEvent(
            kind=kind, commit=commit, mainline_commit=mainline, provenance="git blame + parent inventory"
        )
        if mainline is None or mainline.committer_time > self.clock:
            return DeprecationHistory(
                status=HistoryStatus.NOT_ON_MAINLINE,
                start=event,
                events=events + [event],
                limitations=[f"the deprecating commit is not on {self.mainline.ref} as of the evaluation clock"],
            )
        return DeprecationHistory(status=HistoryStatus.FOUND, start=event, events=events + [event])


# --------------------------------------------------------------------------------------------------
# Policy evaluation
# --------------------------------------------------------------------------------------------------

_REMOVAL_NOTICE = re.compile(
    r"\b(remov|delet|will be (dropped|gone)|no longer (be )?(supported|available)|sunset|expir)", re.I
)
_INSTRUCTION = re.compile(r"\b(use|replace|switch|migrate|call|prefer|instead|pass|move|port|see)\b", re.I)
_PROMISED_DATE = re.compile(r"(after|no earlier than|not before|on or after|in|by)\s+(\d{4}-\d{2}-\d{2})", re.I)
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_WHAT_FUNCTION = re.compile(r"ttnn(\.[A-Za-z_]\w*)+")
_WHAT_ARGUMENT = re.compile(r"the [A-Za-z_]\w* argument of ttnn(\.[A-Za-z_]\w*)+")
_DEV_TAG = re.compile(r"v(\d+)\.(\d+)\.\d+-dev")


def promised_date(signal: DeprecationSignal) -> tuple[dt.date, bool] | None:
    """Return the promised removal date and whether removal must wait until after that date."""
    if signal.earliest_removal_date:
        with contextlib.suppress(ValueError):
            return dt.date.fromisoformat(signal.earliest_removal_date), False
    for text in (signal.message, signal.instead):
        match = _PROMISED_DATE.search(text or "")
        if match:
            with contextlib.suppress(ValueError):
                return dt.date.fromisoformat(match.group(2)), match.group(1).lower() == "after"
    return None


def parse_grace(value: str | None) -> dt.timedelta | None:
    """Parse a grace period string such as ``4w`` or ``30d`` into a timedelta."""
    match = re.fullmatch(r"\s*(\d+)\s*([dw])\s*", value or "")
    if not match:
        return None
    amount = int(match.group(1))
    return dt.timedelta(weeks=amount) if match.group(2) == "w" else dt.timedelta(days=amount)


@dataclass
class PolicyContext:
    """Everything policy evaluation reads; it performs no history or evidence acquisition itself."""

    comparison: Comparison
    before: ApiSurface
    after: ApiSurface
    source_inventories: dict[str, FileInventory]
    target_inventories: dict[str, FileInventory]
    changes: list[SymbolChange]
    annotations: dict[str, RemovalAnnotation]
    manifest_before: list[dict] | None
    manifest_after: list[dict] | None
    manifest_error: str | None
    latest_dev_minor: tuple[int, int] | None
    pytest_ini: str | None = None
    unchecked_moves: set[tuple[Surface, str]] = field(default_factory=set)


def subject_id(subject: RemovalSubject) -> str:
    """Return a short deterministic SHA-1 identifier for ``subject``."""
    basis = f"{subject.surface}|{subject.key.render()}|{subject.symbol.declaration.signature_key()}|{subject.argument}"
    return hashlib.sha1(basis.encode()).hexdigest()[:16]


def _manifest_entry_for(entries: list[dict] | None, decl: Declaration, leaf: str) -> dict | None:
    """Find the manifest entry in ``entries`` that matches ``decl.path`` and optionally ``leaf``."""
    for entry in entries or []:
        files = entry.get("files") if isinstance(entry.get("files"), list) else []
        if decl.path in files and leaf in str(entry.get("description", "")) + str(entry.get("id", "")):
            return entry
    for entry in entries or []:
        files = entry.get("files") if isinstance(entry.get("files"), list) else []
        if decl.path in files:
            return entry
    return None


def removal_subjects(
    changes: Sequence[SymbolChange], inventories: dict[str, FileInventory], manifest: list[dict] | None
) -> list[RemovalSubject]:
    """Collect deprecated symbols, overloads, and arguments removed by ``changes`` for history lookup."""
    removed_keys = {(c.surface, c.key) for c in changes if c.status == ChangeStatus.REMOVED}
    subjects: list[RemovalSubject] = []

    def owner_signal(symbol: ApiSymbol, argument: str | None) -> tuple[Declaration, DeprecationSignal] | None:
        """Find the strongest deprecation signal and owning declaration for ``symbol`` and ``argument``."""
        decl = symbol.declaration
        for signal in decl.deprecations:
            if signal.argument == argument and signal.kind not in DOCUMENTATION_SIGNALS:
                return decl, signal
        for signal in decl.deprecations:
            if signal.argument == argument:
                return decl, signal
        if argument is None and symbol.deprecated_scope is not None:
            inventory = inventories.get(decl.path)
            for candidate in inventory.declarations if inventory else []:
                if candidate.qname == symbol.deprecated_scope and candidate.deprecations:
                    return candidate, candidate.deprecations[0]
        return None

    for change in changes:
        match change.status:
            case ChangeStatus.REMOVED:
                if change.key.scope is not None and (change.surface, change.key.scope) in removed_keys:
                    continue
                for symbol in change.before:
                    found = owner_signal(symbol, None)
                    if found:
                        subjects.append(_subject(change, symbol, found, None, manifest))
                        break
            case ChangeStatus.CHANGED:
                after_keys = {s.declaration.signature_key() for s in change.after}
                for symbol in change.before:
                    if change.surface != Surface.TTNN_PYTHON and symbol.declaration.signature_key() not in after_keys:
                        found = owner_signal(symbol, None)
                        if found:
                            subjects.append(_subject(change, symbol, found, None, manifest))
                if change.surface == Surface.TTNN_PYTHON:
                    for argument in _removed_arguments(change):
                        for symbol in change.before:
                            found = owner_signal(symbol, argument)
                            if found:
                                subjects.append(_subject(change, symbol, found, argument, manifest))
                                break
    return subjects


def _subject(
    change: SymbolChange,
    symbol: ApiSymbol,
    found: tuple[Declaration, DeprecationSignal],
    argument: str | None,
    manifest: list[dict] | None,
) -> RemovalSubject:
    """Build a RemovalSubject record from a symbol change and its matched deprecation signal."""
    owner, signal = found
    return RemovalSubject(
        surface=change.surface,
        key=change.key,
        symbol=symbol,
        signal=signal,
        signal_owner=owner,
        argument=argument,
        manifest_entry=_manifest_entry_for(manifest, symbol.declaration, change.key.name),
    )


def _removed_arguments(change: SymbolChange) -> list[str]:
    """Return sorted keyword-capable parameter names present before ``change`` and absent after."""
    before = set().union(*(s.declaration.signature.keyword_names() for s in change.before if s.declaration.signature))
    after_sigs = [s.declaration.signature for s in change.after if s.declaration.signature]
    if not after_sigs:
        return []
    after = set().union(*(sig.keyword_names() for sig in after_sigs))
    return sorted(before - after)


class Policy:
    """Evaluates the deprecation rules on changes, annotations, and lexical findings."""

    def __init__(self, ctx: PolicyContext):
        """Initialize policy state and index target symbols by base qualified name."""
        self.ctx = ctx
        self.diagnostics: list[Diagnostic] = []
        self.clock = ctx.comparison.clock
        self._reported: set[tuple[str, str, int]] = set()
        self._by_base: dict[tuple[Surface, QName], list[QName]] = defaultdict(list)
        for surface, key in ctx.after.grouped():
            self._by_base[(surface, key.without_params())].append(key)

    def _first_report(self, aspect: str, symbols: Sequence[ApiSymbol]) -> bool:
        """Return True and record ``symbols`` under ``aspect`` when any symbol is new."""
        ids = {(aspect, s.declaration.path, s.declaration.name_ref.start_byte) for s in symbols}
        if ids and ids <= self._reported:
            return False
        self._reported |= ids
        return True

    def evaluate(self) -> list[Diagnostic]:
        """Run all symbol-level and file-level policy checks and return all diagnostics."""
        removed_keys = {(c.surface, c.key) for c in self.ctx.changes if c.status == ChangeStatus.REMOVED}
        annotated = {
            (a.subject.surface, a.subject.key, a.subject.argument, a.subject.symbol.declaration.signature_key()): a
            for a in self.ctx.annotations.values()
        }
        # Export keys first, so a declaration reachable under several names is reported once, publicly.
        rank = {Confidence.EXPORT: 0, Confidence.BINDING: 1, Confidence.DECLARED: 1, Confidence.MODULE: 2}
        ordered = sorted(
            self.ctx.changes, key=lambda c: min((rank[s.confidence] for s in c.before + c.after), default=3)
        )
        for change in ordered:
            match change.status:
                case ChangeStatus.REMOVED:
                    if change.key.scope is not None and (change.surface, change.key.scope) in removed_keys:
                        continue
                    if self._first_report(ChangeStatus.REMOVED, change.before):
                        self._removed(change, annotated)
                case ChangeStatus.CHANGED:
                    if self._first_report(ChangeStatus.CHANGED, change.before + change.after):
                        self._changed(change, annotated)
                    if self._first_report(HistoryEventKind.DEPRECATED, change.after):
                        self._new_deprecations(change)
                case ChangeStatus.ADDED:
                    if self._first_report(HistoryEventKind.DEPRECATED, change.after):
                        self._new_deprecations(change)
        self._parse_issues()
        self._added_signals()
        self._suppressions()
        self._manifest()
        self._pytest_ini()
        return self.diagnostics

    # Diagnostic construction --------------------------------------------------------------------

    def emit(
        self,
        rule: Rule,
        outcome: Outcome,
        explanation: str,
        *,
        change: SymbolChange | None = None,
        symbol: ApiSymbol | None = None,
        before: SourceRef | None = None,
        after: SourceRef | None = None,
        timeline: Sequence[HistoryEvent] = (),
        evidence: Sequence[EvidenceResult] = (),
        limitations: Sequence[str] = (),
        detail: str = "",
    ) -> None:
        """Build a Diagnostic with a deterministic identifier and append it to ``self.diagnostics``."""
        decl = symbol.declaration if symbol is not None else None
        name = change.display() if change is not None else (decl.display() if decl else None)
        signature = decl.signature.render() if decl is not None and decl.signature else None
        location = before or after
        basis = "|".join([rule, name or "", signature or "", location.path if location else "", detail])
        self.diagnostics.append(
            Diagnostic(
                id=f"{rule}#{hashlib.sha1(basis.encode()).hexdigest()[:10]}",
                rule=rule,
                outcome=outcome,
                surface=change.surface if change is not None else None,
                symbol=name,
                qname=change.key if change is not None else None,
                signature=signature,
                before=before,
                after=after,
                timeline=list(timeline),
                evidence=list(evidence),
                explanation=explanation,
                limitations=list(limitations),
            )
        )

    # Removals -----------------------------------------------------------------------------------

    def _parse_limitations(self, paths: Iterable[str]) -> list[str]:
        """Return parse-error limitation notes for target inventories of ``paths``."""
        notes = []
        for path in sorted(set(paths)):
            inventory = self.ctx.target_inventories.get(path)
            if inventory is not None and inventory.has_errors():
                notes.append(
                    f"{path} has syntax tree-sitter cannot parse in the target; the symbol may be hidden there"
                )
        return notes

    def _removed(self, change: SymbolChange, annotated: dict) -> None:
        """Evaluate removal rules and deprecation windows for a removed public symbol."""
        symbol = change.before[0]
        deprecated = [s for s in change.before if s.declaration.is_deprecated() or s.deprecated_scope is not None]
        paths = {s.declaration.path for s in change.before}
        hidden = self._parse_limitations(paths)
        if (change.surface, change.key.name) in self.ctx.unchecked_moves:
            hidden.append("the name occurs in too many files to search for a move to another file")
        rename = self._alternative_identity(change)
        match change.surface:
            case Surface.METALIUM:
                if not deprecated:
                    if symbol.tier not in STABLE_METALIUM_TIERS:
                        return
                    if rename or hidden:
                        self.emit(
                            Rule.METAL_SPECIALIZATION_CHANGE if rename else Rule.METAL_REMOVAL_WITHOUT_DEPRECATION,
                            Outcome.UNVERIFIED,
                            rename or "A stable Metalium symbol disappeared, but its file did not parse completely.",
                            change=change,
                            symbol=symbol,
                            before=symbol.declaration.name_ref,
                            limitations=hidden,
                        )
                        return
                    self.emit(
                        Rule.METAL_REMOVAL_WITHOUT_DEPRECATION,
                        Outcome.BLOCKING,
                        f"The {symbol.tier} Metalium {symbol.declaration.kind} was removed without a prior [[deprecated]] "
                        "commit on main. Deprecate it first, migrate callers, and remove it in a separate PR at least four "
                        "weeks later.",
                        change=change,
                        symbol=symbol,
                        before=symbol.declaration.name_ref,
                    )
                    return
            case Surface.TTNN_PYTHON:
                if not deprecated:
                    if symbol.tier == Tier.EXPERIMENTAL:
                        return
                    kinds_python = all(s.declaration.kind != DeclKind.ALIAS for s in change.before)
                    if symbol.confidence == Confidence.EXPORT and kinds_python and not hidden and not rename:
                        self.emit(
                            Rule.TTNN_REMOVAL_WITHOUT_DEPRECATION,
                            Outcome.BLOCKING,
                            "A public TTNN Python name was removed without a prior deprecation. Deprecate it with "
                            "warn_deprecated, migrate callers, and remove it after its removal window opens.",
                            change=change,
                            symbol=symbol,
                            before=symbol.declaration.name_ref,
                        )
                    else:
                        self.emit(
                            Rule.TTNN_REMOVAL_UNRESOLVED_EXPORT,
                            Outcome.UNVERIFIED,
                            "A TTNN Python name disappeared, but whether it is a public, statically exported name could not "
                            "be resolved.",
                            change=change,
                            symbol=symbol,
                            before=symbol.declaration.name_ref,
                            limitations=hidden
                            + ([rename] if rename else [])
                            + [f"export confidence: {symbol.confidence}"],
                        )
                    return
            case _:
                if not deprecated:
                    return
        if deprecated[0].tier not in CHECKED_REMOVAL_TIERS:
            return
        self._removal_window(change, deprecated[0], None, annotated)

    def _alternative_identity(self, change: SymbolChange) -> str | None:
        """Describe a target symbol that shares the base name of ``change`` with different template arguments."""
        for key in self._by_base.get((change.surface, change.key.without_params()), []):
            if key != change.key:
                return (
                    f"The identity {change.display()} now appears as "
                    f"{key.render('.' if change.surface == Surface.TTNN_PYTHON else '::')}; the semantic effect of the "
                    "specialization or constraint change is unverified."
                )
        return None

    def _removal_window(self, change: SymbolChange, symbol: ApiSymbol, argument: str | None, annotated: dict) -> None:
        """Check whether the deprecation grace window and release requirements elapsed before removal."""
        rule = Rule.METAL_REMOVAL_WINDOW if change.surface == Surface.METALIUM else Rule.TTNN_REMOVAL_WINDOW
        key = (change.surface, change.key, argument, symbol.declaration.signature_key())
        annotation = annotated.get(key)
        what = f"argument {argument} of {change.display()}" if argument else change.display()
        if annotation is None:
            self.emit(
                rule,
                Outcome.UNVERIFIED,
                f"The deprecated {what} was removed; its deprecation history was not annotated.",
                change=change,
                symbol=symbol,
                before=symbol.declaration.name_ref,
                limitations=["history annotation disabled or unavailable"],
                detail=argument or "",
            )
            return
        subject, history = annotation.subject, annotation.history
        if subject.signal.kind in DOCUMENTATION_SIGNALS and change.surface == Surface.TTNN_PYTHON:
            self.emit(
                Rule.TTNN_REMOVAL_LEGACY_DEPRECATION,
                Outcome.UNVERIFIED,
                f"The {what} was deprecated only by a {subject.signal.kind.replace('_', ' ')}; users never received a "
                "Python warning, so whether its removal window opened is a policy decision.",
                change=change,
                symbol=symbol,
                before=subject.signal.ref,
                timeline=history.events,
                limitations=history.limitations,
                detail=argument or "",
            )
            return
        blocking: list[str] = []
        unknown: list[str] = list(history.limitations)
        promise = promised_date(subject.signal)
        if promise is not None:
            date, exclusive = promise
            today = self.clock.date()
            if today < date or (exclusive and today == date):
                blocking.append(
                    f"the deprecation promises removal {'after' if exclusive else 'no earlier than'} {date}"
                )
        grace = FOUR_WEEKS
        if subject.manifest_entry is not None:
            entry_grace = parse_grace(subject.manifest_entry.get("grace"))
            if entry_grace is not None and entry_grace > grace:
                grace = entry_grace
        evidence = list(annotation.evidence)
        match history.status:
            case HistoryStatus.NOT_ON_MAINLINE:
                unknown.append("the deprecating commit was not found on the mainline ref; it may be stale")
            case HistoryStatus.UNAVAILABLE:
                unknown.append("the start of the deprecation could not be located")
            case HistoryStatus.FOUND if history.start is None or history.start.commit is None:
                unknown.append("the start of the deprecation could not be located")
            case HistoryStatus.FOUND:
                start = history.start
                merge = next((e for e in evidence if e.request.kind == EvidenceKind.PR_MERGE), None)
                if merge is not None and merge.status == EvidenceStatus.VERIFIED and merge.timestamp is not None:
                    if self.clock < merge.timestamp + grace:
                        blocking.append(
                            f"the deprecation PR merged {merge.timestamp:%Y-%m-%d}, less than {grace.days} days earlier"
                        )
                elif self.clock < start.commit.author_time + grace:
                    blocking.append(
                        f"even the deprecating commit's author time {start.commit.author_time:%Y-%m-%d} is less than "
                        f"{grace.days} days before the evaluation clock"
                    )
                else:
                    observed = (
                        start.mainline_commit.committer_time if start.mainline_commit else start.commit.committer_time
                    )
                    unknown.append(
                        f"commit observation ({observed:%Y-%m-%d}) suggests {(self.clock - observed).days} days elapsed "
                        f"(window: {grace.days}); the authoritative merge time is unavailable offline"
                        if self.clock >= observed + grace
                        else f"the deprecation was observed on main {observed:%Y-%m-%d}; the authoritative merge time is unavailable"
                    )
                if change.surface != Surface.METALIUM:
                    release = next((e for e in evidence if e.request.kind == EvidenceKind.FIRST_RELEASE), None)
                    upload = next((e for e in evidence if e.request.kind == EvidenceKind.RELEASE_UPLOAD), None)
                    if release is None or release.status != EvidenceStatus.VERIFIED:
                        unknown.append(
                            release.note if release else "the first release containing the deprecation is unknown"
                        )
                    elif upload is None or upload.status != EvidenceStatus.VERIFIED:
                        unknown.append(f"the PyPI upload time of {release.value} is unavailable offline")
                    elif upload.timestamp is not None and upload.timestamp > self.clock:
                        blocking.append(f"{release.value} was uploaded after the evaluation clock")
        if blocking:
            outcome = Outcome.BLOCKING
            explanation = (
                f"The deprecated {what} was removed before its removal window opened: " + "; ".join(blocking) + "."
            )
        elif unknown:
            outcome = Outcome.UNVERIFIED
            explanation = f"The deprecated {what} was removed; whether its removal window opened is unverified."
        else:
            return
        self.emit(
            rule,
            outcome,
            explanation,
            change=change,
            symbol=symbol,
            before=subject.signal.ref,
            timeline=history.events,
            evidence=evidence,
            limitations=unknown,
            detail=argument or "",
        )

    # Changes ------------------------------------------------------------------------------------

    def _changed(self, change: SymbolChange, annotated: dict) -> None:
        """Check tier downgrades, C++ overload removals, and Python argument changes for ``change``."""
        before_tiers = {s.tier for s in change.before}
        after_tiers = {s.tier for s in change.after}
        if (
            change.surface == Surface.METALIUM
            and before_tiers & STABLE_METALIUM_TIERS
            and not after_tiers & STABLE_METALIUM_TIERS
        ):
            self.emit(
                Rule.METAL_TIER_CHANGE,
                Outcome.UNVERIFIED,
                f"The symbol moved from the {'/'.join(sorted(before_tiers))} tier to {'/'.join(sorted(after_tiers))}.",
                change=change,
                symbol=change.before[0],
                before=change.before[0].declaration.name_ref,
                after=change.after[0].declaration.name_ref,
            )
        match change.surface:
            case Surface.METALIUM | Surface.TTNN_CPP:
                self._overloads(change, annotated)
            case Surface.TTNN_PYTHON:
                self._arguments(change, annotated)

    def _overloads(self, change: SymbolChange, annotated: dict) -> None:
        """Check removed or altered C++ overloads for deprecation windows and call-arity breaks."""
        after = {s.declaration.signature_key(): s for s in change.after}
        for symbol in change.before:
            decl = symbol.declaration
            if decl.signature_key() in after or decl.kind not in CALLABLE_KINDS or decl.signature is None:
                continue
            if decl.is_deprecated() or symbol.deprecated_scope is not None:
                self._removal_window(change, symbol, None, annotated)
                continue
            if change.surface != Surface.METALIUM or symbol.tier not in STABLE_METALIUM_TIERS:
                continue
            low, high = decl.signature.arity()
            counts = str(low) if high == low else f"{low}-{'any' if high is None else high}"
            replacements = [
                s for s in change.after if s.declaration.signature is not None and s.declaration.kind in CALLABLE_KINDS
            ]
            accepting = [s for s in replacements if _accepts(s.declaration.signature, low, high)]
            if not replacements:
                continue
            if accepting:
                self.emit(
                    Rule.METAL_SIGNATURE_CHANGE,
                    Outcome.UNVERIFIED,
                    f"The overload {decl.display()} changed. A remaining overload accepts the same argument counts, "
                    "but source compatibility, ABI, and whether the policy requires a deprecation are unverified.",
                    change=change,
                    symbol=symbol,
                    before=decl.name_ref,
                    after=accepting[0].declaration.name_ref,
                    limitations=["overload resolution and implicit conversions are not modelled"],
                    detail=decl.signature_key(),
                )
            elif not self._parse_limitations({s.declaration.path for s in change.after}):
                self.emit(
                    Rule.METAL_BREAKING_SIGNATURE_CHANGE,
                    Outcome.BLOCKING,
                    f"The overload {decl.display()} was removed without deprecation, and no remaining overload accepts "
                    f"{counts} argument(s). Keep the old "
                    "overload deprecated for at least four weeks.",
                    change=change,
                    symbol=symbol,
                    before=decl.name_ref,
                    after=change.after[0].declaration.name_ref,
                    detail=decl.signature_key(),
                )

    def _arguments(self, change: SymbolChange, annotated: dict) -> None:
        """Check removed keyword parameters and added required parameters on a TTNN Python callable."""
        symbol = change.before[0]
        after_sigs = [s.declaration.signature for s in change.after if s.declaration.signature is not None]
        if not after_sigs or not any(s.declaration.signature for s in change.before):
            return
        kwargs = any(p.kind == ParameterKind.VAR_KEYWORD for sig in after_sigs for p in sig.parameters)
        for argument in _removed_arguments(change):
            owner = next((s for s in change.before if s.declaration.is_deprecated(argument)), None)
            if owner is not None:
                self._removal_window(change, owner, argument, annotated)
                continue
            if symbol.tier == Tier.EXPERIMENTAL:
                continue
            if symbol.confidence == Confidence.EXPORT and not kwargs:
                self.emit(
                    Rule.TTNN_ARGUMENT_REMOVED,
                    Outcome.BLOCKING,
                    f"The argument {argument} of {change.display()} was removed or renamed without a prior deprecation. "
                    "Deprecate it with warn_deprecated first.",
                    change=change,
                    symbol=symbol,
                    before=symbol.declaration.name_ref,
                    after=change.after[0].declaration.name_ref,
                    detail=argument,
                )
            else:
                self.emit(
                    Rule.TTNN_ARGUMENT_REMOVED,
                    Outcome.UNVERIFIED,
                    f"The argument {argument} of {change.display()} disappeared.",
                    change=change,
                    symbol=symbol,
                    before=symbol.declaration.name_ref,
                    after=change.after[0].declaration.name_ref,
                    limitations=(["the new signature accepts **kwargs"] if kwargs else [])
                    + [f"export confidence: {symbol.confidence}"],
                    detail=argument,
                )
        before_names = set().union(
            *(s.declaration.signature.keyword_names() for s in change.before if s.declaration.signature)
        )
        for sig in after_sigs:
            added_required = [
                p.name
                for p in sig.parameters
                if p.default is None
                and p.kind
                in (ParameterKind.POSITIONAL_OR_KEYWORD, ParameterKind.KEYWORD_ONLY, ParameterKind.POSITIONAL_ONLY)
                and p.name not in before_names
                and p.name not in ("self", "cls")
            ]
            if added_required and symbol.tier != Tier.EXPERIMENTAL:
                self.emit(
                    Rule.TTNN_SIGNATURE_CHANGE,
                    Outcome.UNVERIFIED,
                    f"{change.display()} gained required argument(s) {', '.join(added_required)}; existing calls may break.",
                    change=change,
                    symbol=symbol,
                    after=change.after[0].declaration.name_ref,
                    detail=",".join(added_required),
                )
                break

    # New deprecations ---------------------------------------------------------------------------

    def _new_deprecations(self, change: SymbolChange) -> None:
        """Check newly added or modified deprecation markers on declarations in ``change.after``."""
        old = {k: v.content() for k, v in _signals_of(change.before).items()}
        for symbol in change.after:
            decl = symbol.declaration
            for signal in decl.deprecations:
                identity = signal.identity()
                if identity in old and old[identity] == signal.content():
                    continue
                match signal.kind:
                    case SignalKind.CPP_ATTRIBUTE if change.surface in (Surface.METALIUM, Surface.TTNN_CPP):
                        if symbol.tier in UNSTABLE_TIERS:
                            continue
                        self._attribute_message(change, symbol, signal)
                    case kind if kind in PYTHON_WARNING_SIGNALS and identity not in old:
                        self._python_deprecation(change, symbol, signal)

    def _attribute_message(self, change: SymbolChange, symbol: ApiSymbol, signal: DeprecationSignal) -> None:
        """Validate that a new C++ ``[[deprecated]]`` attribute has a removal notice and migration hint."""
        rule = Rule.METAL_DEPRECATION_MESSAGE
        if not signal.literal:
            self.emit(
                rule,
                Outcome.UNVERIFIED,
                "The [[deprecated]] message is not a string literal.",
                change=change,
                symbol=symbol,
                after=signal.ref,
            )
            return
        message = signal.message or ""
        if not message.strip():
            self.emit(
                rule,
                Outcome.BLOCKING,
                "The new [[deprecated]] attribute has no message. State that the interface will be removed and how to "
                'migrate, e.g. "X is deprecated and will be removed; replace with Y."',
                change=change,
                symbol=symbol,
                after=signal.ref,
            )
            return
        if not _REMOVAL_NOTICE.search(message):
            self.emit(
                rule,
                Outcome.BLOCKING,
                f'The [[deprecated]] message has no expiration notice: {message!r}. Add, e.g., "will be removed".',
                change=change,
                symbol=symbol,
                after=signal.ref,
            )
        if not _INSTRUCTION.search(message):
            self.emit(
                rule,
                Outcome.UNVERIFIED,
                f"No migration instruction was recognized in the [[deprecated]] message: {message!r}.",
                change=change,
                symbol=symbol,
                after=signal.ref,
                limitations=["instruction phrasing is matched lexically"],
                detail="instruction",
            )

    def _python_deprecation(self, change: SymbolChange, symbol: ApiSymbol, signal: DeprecationSignal) -> None:
        """Check that a new TTNN runtime deprecation has a docstring note and a manifest entry."""
        decl = symbol.declaration
        notes = [s for s in decl.deprecations if s.kind == SignalKind.DOCSTRING_NOTE]
        docstring_has_note = bool(notes) or bool(decl.docstring and _DOC_NOTE.search(decl.docstring))
        if not docstring_has_note:
            definite = decl.language == SourceLanguage.PYTHON and signal.argument is None
            self.emit(
                Rule.TTNN_DOCSTRING_NOTE,
                Outcome.BLOCKING if definite else Outcome.UNVERIFIED,
                "The new deprecation has no `.. deprecated:: <minor version>` note in the docstring"
                + ("" if definite else " that could be located"),
                change=change,
                symbol=symbol,
                after=signal.ref,
                limitations=[] if definite else ["binding docstrings and argument entries are located heuristically"],
                detail=signal.argument or "",
            )
        self._manifest_entry(change, symbol, signal)

    def _manifest_entry(self, change: SymbolChange, symbol: ApiSymbol, signal: DeprecationSignal) -> None:
        """Check that a new TTNN deprecation is covered by an entry in ``.github/deprecations.json``."""
        if self.ctx.manifest_after is None:
            return
        path = symbol.declaration.path
        covering = [e for e in self.ctx.manifest_after if isinstance(e.get("files"), list) and path in e["files"]]
        if covering:
            return
        new_ids = {e.get("id") for e in self.ctx.manifest_after} - {e.get("id") for e in self.ctx.manifest_before or []}
        leaf = symbol.declaration.qname.name.replace("-", "_")
        if any(
            leaf in f"{e.get('id', '')} {e.get('description', '')}".replace("-", "_")
            for e in self.ctx.manifest_after
            if e.get("id") in new_ids
        ):
            return
        self.emit(
            Rule.TTNN_MANIFEST_ENTRY,
            Outcome.UNVERIFIED if new_ids else Outcome.BLOCKING,
            f"No {MANIFEST_PATH} entry lists {path}"
            + (
                " although new entries were added; check their files."
                if new_ids
                else ". Add one entry for this deprecation."
            ),
            change=change,
            symbol=symbol,
            after=signal.ref,
            detail=signal.argument or "",
        )

    # File-level lexical rules -------------------------------------------------------------------

    def _added(self, path: str, ref: SourceRef) -> bool:
        """Return True if ``ref`` overlaps at least one added line in ``path``."""
        lines = self.ctx.comparison.added_lines.get(path, set())
        return any(line in lines for line in ref.lines())

    def _parse_issues(self) -> None:
        """Report unverified diagnostics when a changed API file has syntax errors on added lines."""
        changed = {c.path for c in self.ctx.comparison.changes}
        for path, inventory in sorted(self.ctx.target_inventories.items()):
            errors = [i for i in inventory.issues if i.kind == ParseIssueKind.ERROR]
            if (
                path in changed
                and on_api_surface(path)
                and errors
                and any(self._added(path, issue.ref) for issue in errors)
            ):
                self.emit(
                    Rule.CHECK_PARSE_INCOMPLETE,
                    Outcome.UNVERIFIED,
                    f"tree-sitter could not parse {len(errors)} region(s) of {path}, including added lines; declarations "
                    "there are not compared.",
                    after=errors[0].ref,
                    limitations=[issue.detail for issue in errors[:3]],
                )

    def _added_signals(self) -> None:
        """Evaluate lexical deprecation rules for every signal on added target lines."""
        for path, inventory in sorted(self.ctx.target_inventories.items()):
            if path not in self.ctx.comparison.added_lines:
                continue
            binding = is_binding_file(path)
            for signal in inventory.signals:
                if not self._added(path, signal.ref):
                    continue
                match signal.kind:
                    case SignalKind.WARNINGS_WARN:
                        self.emit(
                            Rule.TTNN_HAND_WRITTEN_WARNING,
                            Outcome.BLOCKING,
                            f"A new {signal.category} is raised with warnings.warn. Use ttnn._deprecation.warn_deprecated.",
                            after=signal.ref,
                        )
                    case SignalKind.PYERR_WARNEX:
                        self.emit(
                            Rule.TTNN_PYERR_WARNING,
                            Outcome.BLOCKING if binding else Outcome.UNVERIFIED,
                            "A new Python warning is raised with PyErr_WarnEx. Use ttnn::warn_deprecated in binding code.",
                            after=signal.ref,
                        )
                    case SignalKind.LOG_MESSAGE:
                        python_api = path.startswith(TTNN_PYTHON_ROOT) or binding
                        self.emit(
                            Rule.TTNN_LOG_DEPRECATION,
                            Outcome.BLOCKING if python_api else Outcome.UNVERIFIED,
                            "A deprecation is announced with a log message. Signal it with warn_deprecated (Python API) or "
                            "[[deprecated]] (C++ API).",
                            after=signal.ref,
                            limitations=[]
                            if python_api
                            else ["TTNN C++ code: whether this deprecates a Python interface is unverified"],
                        )
                    case SignalKind.PYTHON_HELPER | SignalKind.CPP_HELPER:
                        self._helper_call(path, binding, signal)
                    case SignalKind.DOCSTRING_NOTE:
                        self._doc_version(signal)

    def _helper_call(self, path: str, binding: bool, signal: DeprecationSignal) -> None:
        """Check placement, arguments, ordering, and try-block safety for a ``warn_deprecated`` call."""
        if signal.kind == SignalKind.CPP_HELPER and not binding:
            self.emit(
                Rule.TTNN_HELPER_OUTSIDE_BINDING,
                Outcome.BLOCKING,
                "ttnn::warn_deprecated is called outside binding code. Only nanobind sources may emit Python warnings; "
                "the C++ library uses [[deprecated]].",
                after=signal.ref,
            )
        problems = []
        if signal.literal:
            what, instead = signal.what or "", signal.instead or ""
            if not (_WHAT_FUNCTION.fullmatch(what) or _WHAT_ARGUMENT.fullmatch(what)):
                problems.append(
                    f"`what` must be the fully qualified public name (e.g. ttnn.op or the x argument of ttnn.op), got {what!r}"
                )
            if not instead.strip():
                problems.append("`instead` is required")
            if _ISO_DATE.search(what + instead):
                problems.append("a date may appear only through earliest_removal_date")
            if signal.earliest_removal_date is not None:
                try:
                    valid = (
                        dt.date.fromisoformat(signal.earliest_removal_date).isoformat() == signal.earliest_removal_date
                    )
                except ValueError:
                    valid = False
                if not valid:
                    problems.append(f"earliest_removal_date must be YYYY-MM-DD, got {signal.earliest_removal_date!r}")
        if "stacklevel" in signal.keywords:
            problems.append("the helper computes attribution itself; do not pass stacklevel")
        if problems:
            self.emit(Rule.TTNN_HELPER_ARGUMENTS, Outcome.BLOCKING, "; ".join(problems) + ".", after=signal.ref)
        elif not signal.literal:
            self.emit(
                Rule.TTNN_HELPER_ARGUMENTS,
                Outcome.UNVERIFIED,
                "warn_deprecated is called with computed arguments; the message contract cannot be checked statically.",
                after=signal.ref,
            )
        if not signal.leading:
            self.emit(
                Rule.TTNN_HELPER_ORDER,
                Outcome.UNVERIFIED,
                "warn_deprecated is not among the first statements of its function; it must run before any work for "
                "the deprecated path.",
                after=signal.ref,
                limitations=["control flow is approximated by statement order"],
            )
        if signal.in_try:
            self.emit(
                Rule.TTNN_HELPER_EXCEPTION,
                Outcome.UNVERIFIED,
                "warn_deprecated runs inside a try block; the FutureWarning raised under an error filter must reach the caller.",
                after=signal.ref,
            )

    def _doc_version(self, signal: DeprecationSignal) -> None:
        """Check that a Sphinx ``.. deprecated::`` note names a valid current minor version."""
        latest = self.ctx.latest_dev_minor
        match = re.fullmatch(r"(\d+)\.(\d+)", signal.version or "")
        if match is None:
            self.emit(
                Rule.TTNN_DOCSTRING_VERSION,
                Outcome.UNVERIFIED if signal.version else Outcome.BLOCKING,
                f"The `.. deprecated::` note needs a minor version such as 0.84, got {signal.version!r}.",
                after=signal.ref,
            )
            return
        if latest is None:
            return
        version = (int(match.group(1)), int(match.group(2)))
        if version < latest:
            self.emit(
                Rule.TTNN_DOCSTRING_VERSION,
                Outcome.BLOCKING,
                f"The note says {signal.version}, older than {latest[0]}.{latest[1]} from the latest -dev tag merged into "
                "the target.",
                after=signal.ref,
            )
        elif version > latest:
            self.emit(
                Rule.TTNN_DOCSTRING_VERSION,
                Outcome.UNVERIFIED,
                f"The note says {signal.version}, newer than the latest local -dev tag ({latest[0]}.{latest[1]}).",
                after=signal.ref,
                limitations=["local tags may be stale"],
            )

    def _suppressions(self) -> None:
        """Report blocking diagnostics for newly added ``-Wdeprecated-declarations`` pragmas in bindings."""
        for path, inventory in sorted(self.ctx.target_inventories.items()):
            if not is_binding_file(path):
                continue
            for suppression in inventory.suppressions:
                if self._added(path, suppression.ref):
                    self.emit(
                        Rule.TTNN_DEPRECATION_WARNING_SUPPRESSION,
                        Outcome.BLOCKING,
                        "Binding code adds a suppression of -Wdeprecated-declarations. Call the deprecated C++ function "
                        "without suppressing the warning; the build already controls it.",
                        after=suppression.ref,
                    )

    def _manifest(self) -> None:
        """Validate added, changed, and stale entries in ``.github/deprecations.json``."""
        if MANIFEST_PATH not in {c.path for c in self.ctx.comparison.changes}:
            return
        if self.ctx.manifest_error:
            self.emit(
                Rule.TTNN_MANIFEST_FIELDS,
                Outcome.BLOCKING,
                f"{MANIFEST_PATH} is not valid: {self.ctx.manifest_error}.",
            )
            return
        before = {e.get("id"): e for e in self.ctx.manifest_before or [] if isinstance(e, dict)}
        for entry in self.ctx.manifest_after or []:
            ident = entry.get("id")
            previous = before.get(ident)
            if previous == entry:
                continue
            ref = SourceRef(
                path=MANIFEST_PATH,
                revision=self.ctx.comparison.target.revision,
                start_byte=0,
                end_byte=0,
                start_line=1,
                end_line=1,
            )
            if previous is not None:
                changed = sorted(k for k in set(previous) | set(entry) if previous.get(k) != entry.get(k))
                self.emit(
                    Rule.TTNN_MANIFEST_FIELDS,
                    Outcome.UNVERIFIED,
                    f"The existing manifest entry {ident!r} changed fields {', '.join(changed)}; existing fields are "
                    "normally preserved.",
                    after=ref,
                    detail=str(ident),
                )
                continue
            problems = []
            missing = sorted(MANIFEST_FIELDS - set(entry))
            extra = sorted(set(entry) - MANIFEST_FIELDS)
            if missing:
                problems.append(f"missing {', '.join(missing)}")
            removal_fields = [k for k in extra if re.search(r"remov|date|deadline|until|expir", k)]
            if removal_fields:
                problems.append(f"do not write a removal date ({', '.join(removal_fields)}); the reaper computes it")
            grace = parse_grace(entry.get("grace"))
            if "grace" in entry and (grace is None or grace < FOUR_WEEKS):
                problems.append(f"grace must be at least 4w, got {entry.get('grace')!r}")
            if "deprecated_in" in entry and not re.fullmatch(r"\d+\.\d+", str(entry.get("deprecated_in"))):
                problems.append(
                    f"deprecated_in must be a minor version string such as \"0.84\", got {entry.get('deprecated_in')!r}"
                )
            if "deprecated_in" in entry and not isinstance(entry.get("deprecated_in"), str):
                problems.append("deprecated_in must be a string")
            if "introduced_by_pr" in entry and not isinstance(entry.get("introduced_by_pr"), int):
                problems.append("introduced_by_pr must be a PR number")
            if problems:
                self.emit(
                    Rule.TTNN_MANIFEST_FIELDS,
                    Outcome.BLOCKING,
                    f"New manifest entry {ident!r}: " + "; ".join(problems) + ".",
                    after=ref,
                    detail=str(ident),
                )
            elif set(extra) - set(removal_fields):
                self.emit(
                    Rule.TTNN_MANIFEST_FIELDS,
                    Outcome.UNVERIFIED,
                    f"New manifest entry {ident!r} has unknown fields {', '.join(sorted(set(extra) - set(removal_fields)))}.",
                    after=ref,
                    detail=str(ident),
                )
        removed_entries = {
            a.subject.manifest_entry.get("id") for a in self.ctx.annotations.values() if a.subject.manifest_entry
        }
        after_ids = {e.get("id") for e in self.ctx.manifest_after or []}
        for ident in sorted(i for i in removed_entries & after_ids if i):
            self.emit(
                Rule.TTNN_MANIFEST_NOT_REMOVED,
                Outcome.UNVERIFIED,
                f"A removed deprecated interface belongs to manifest entry {ident!r}, which still exists. The removal PR "
                "deletes the entry once all its interfaces are gone.",
                detail=str(ident),
            )

    def _pytest_ini(self) -> None:
        """Report blocking diagnostics when added lines in ``pytest.ini`` turn FutureWarning into errors."""
        lines = self.ctx.comparison.added_lines.get(PYTEST_INI)
        text = self.ctx.pytest_ini
        if not lines or text is None:
            return
        for number, line in enumerate(text.splitlines(), 1):
            if number in lines and re.search(r"error(::\s*FutureWarning|\s*$)", line.split("#", 1)[0]):
                ref = SourceRef(
                    path=PYTEST_INI,
                    revision=self.ctx.comparison.target.revision,
                    start_byte=0,
                    end_byte=0,
                    start_line=number,
                    end_line=number,
                )
                self.emit(
                    Rule.TTNN_PYTEST_INI_FUTURE_WARNING,
                    Outcome.BLOCKING,
                    "pytest.ini must not turn FutureWarning into errors; compatibility tests and migrations rely on it.",
                    after=ref,
                )


def _accepts(signature: Signature, low: int, high: int | None) -> bool:
    """Return True if ``signature`` accepts every positional argument count from ``low`` through ``high``."""
    new_low, new_high = signature.arity()
    if new_low > low:
        return False
    if new_high is None:
        return True
    return high is not None and high <= new_high


# --------------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------------


class Checker:
    """Runs the components in order: snapshots, extraction, filtering, comparison, history, policy."""

    def __init__(
        self, settings: CheckerSettings, git: Git, comparison: Comparison, providers: Sequence[EvidenceProvider]
    ):
        """Initialize the checker pipeline with settings, git access, comparison, and evidence providers."""
        self.settings = settings
        self.git = git
        self.comparison = comparison
        self.extractor = Extractor()
        self.filter = ApiFilter()
        self.broker = EvidenceBroker(providers)
        self.failures: list[ExecutionFailure] = []
        self.source_inventories: dict[str, FileInventory] = {}
        self.target_inventories: dict[str, FileInventory] = {}
        self.requested: set[str] = set()
        self.unchecked_moves: set[tuple[Surface, str]] = set()

    def _load(self, paths: Iterable[str]) -> None:
        """Load and extract each unvisited path in ``paths`` from both comparison snapshots."""
        paths = sorted(set(paths) - self.requested)
        self.requested.update(paths)
        for snapshot, inventories in (
            (self.comparison.source, self.source_inventories),
            (self.comparison.target, self.target_inventories),
        ):
            for path, (blob, content) in snapshot.load(paths).items():
                try:
                    inventories[path] = self.extractor.extract(path, content, blob, snapshot.revision)
                except (ValueError, RecursionError) as error:
                    self.failures.append(ExecutionFailure(stage="extraction", message=str(error), path=path))

    def run(self) -> tuple[list[Diagnostic], dict[str, int]]:
        """Execute extraction, filtering, comparison, history annotation, and policy evaluation."""
        changed = self.comparison.changes
        paths = {c.path for c in changed} | {c.old_path for c in changed if c.old_path}
        api_paths = {p for p in paths if parseable(p)}
        if any(p.startswith("ttnn/") for p in api_paths):
            api_paths.add("ttnn/ttnn/__init__.py")
        self._load(api_paths)
        self._load(self._export_support())
        before, after = self.filter.build(self.source_inventories), self.filter.build(self.target_inventories)
        changes = compare_surfaces(before, after)
        support = self._move_support(changes)
        if support:
            self._load(support)
            before, after = self.filter.build(self.source_inventories), self.filter.build(self.target_inventories)
            changes = compare_surfaces(before, after)
        manifest_before, _ = self._manifest(self.comparison.source)
        manifest_after, manifest_error = self._manifest(self.comparison.target)
        subjects = removal_subjects(changes, self.source_inventories, manifest_before)
        annotations = self._annotate(subjects)
        ctx = PolicyContext(
            comparison=self.comparison,
            before=before,
            after=after,
            source_inventories=self.source_inventories,
            target_inventories=self.target_inventories,
            changes=changes,
            annotations=annotations,
            manifest_before=manifest_before,
            manifest_after=manifest_after,
            manifest_error=manifest_error,
            latest_dev_minor=self._latest_dev_minor(),
            pytest_ini=self._pytest_ini(),
            unchecked_moves=self.unchecked_moves,
        )
        diagnostics = Policy(ctx).evaluate()
        stats = {
            "changed_paths": len(changed),
            "parsed_source_files": len(self.source_inventories),
            "parsed_target_files": len(self.target_inventories),
            "source_api_symbols": len(before.symbols),
            "target_api_symbols": len(after.symbols),
            "excluded_declarations": len(before.exclusions) + len(after.exclusions),
            "symbol_changes": len(changes),
            "removal_subjects": len(subjects),
        }
        return diagnostics, stats

    def _export_support(self) -> set[str]:
        """Find target modules and binding files for package re-exports that differ across endpoints."""

        def exports(inventories: dict[str, FileInventory]) -> set[tuple[str, str, str | None]]:
            """Collect ``(public_name, module, name)`` tuples for all exports in ``inventories``."""
            return {(e.public.render("."), e.module, e.name) for inv in inventories.values() for e in inv.exports}

        differing = exports(self.source_inventories) ^ exports(self.target_inventories)
        paths: set[str] = set()
        names: set[str] = set()
        for _, module, name in differing:
            if module.startswith("ttnn._ttnn"):
                if name:
                    names.add(f'"{name}"')
                continue
            rel = module.split(".", 1)[1].replace(".", "/") if "." in module else ""
            base = TTNN_PYTHON_ROOT + rel
            paths.update({base + ".py", base + "/__init__.py"} if rel else {TTNN_PYTHON_ROOT + "__init__.py"})
        if names:
            for snapshot in (self.comparison.source, self.comparison.target):
                paths.update(p for p in snapshot.grep(sorted(names), ["ttnn"], word=False) if is_binding_file(p))
        return paths

    def _move_support(self, changes: Sequence[SymbolChange]) -> set[str]:
        """Find unchanged API files that may hold moved symbols, and record skipped high-frequency names."""
        wanted: dict[tuple[str, str], set[tuple[Surface, str]]] = defaultdict(set)
        for change in changes:
            if change.status != ChangeStatus.REMOVED or not change.before:
                continue
            decl = change.before[0].declaration
            leaf = decl.qname.name.lstrip("~")
            if not re.fullmatch(r"[A-Za-z_]\w*", leaf):
                continue
            match (change.surface, decl.language):
                case (Surface.METALIUM, _):
                    patterns = [("tt_metal/api", leaf)]
                case (Surface.TTNN_CPP, _):
                    patterns = [(root.rstrip("/"), leaf) for root in TTNN_CPP_ROOTS]
                case (_, SourceLanguage.BINDING):
                    patterns = [("ttnn", f'"{leaf}"')]
                case _:
                    patterns = [
                        ("ttnn/ttnn", f"def {leaf}"),
                        ("ttnn/ttnn", f"class {leaf}"),
                        ("ttnn/ttnn", f"{leaf} ="),
                    ]
            for pattern in patterns:
                wanted[pattern].add((change.surface, change.key.name))
        by_root: dict[str, list[str]] = defaultdict(list)
        for root, pattern in wanted:
            by_root[root].append(pattern)
        files: dict[tuple[str, str], set[str]] = defaultdict(set)
        for root, patterns in by_root.items():
            for snapshot in (self.comparison.source, self.comparison.target):
                for path, match in snapshot.grep_matches(sorted(patterns), [root]):
                    if parseable(path) or is_binding_file(path):
                        files[(root, match)].add(path)
        paths: set[str] = set()
        for pattern, keys in wanted.items():
            found = files.get(pattern, set()) - self.requested
            if len(found) > MAX_MOVE_CANDIDATES:
                self.unchecked_moves.update(keys)
            else:
                paths |= found
        if len(paths) > MAX_SUPPORT_FILES:
            self.unchecked_moves.update(key for keys in wanted.values() for key in keys)
            return set()
        return paths

    def _manifest(self, snapshot: Snapshot) -> tuple[list[dict] | None, str | None]:
        """Load and validate ``.github/deprecations.json`` entries from ``snapshot``."""
        loaded = snapshot.load([MANIFEST_PATH])
        if MANIFEST_PATH not in loaded:
            return None, None
        try:
            data = json.loads(loaded[MANIFEST_PATH][1])
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            return None, str(error)
        entries = data.get("deprecations") if isinstance(data, dict) else None
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            return None, "expected an object with a 'deprecations' array of objects"
        return entries, None

    def _annotate(self, subjects: Sequence[RemovalSubject]) -> dict[str, RemovalAnnotation]:
        """Collect git deprecation history and external date evidence for each removal subject."""
        if not self.settings.history:
            return {}
        annotator = HistoryAnnotator(self.git, self.extractor, self.comparison.mainline, self.comparison.clock)
        annotations = {}
        for subject in subjects:
            try:
                history = annotator.annotate(subject, self.comparison.source.revision)
            except GitError as error:
                history = DeprecationHistory(status=HistoryStatus.UNAVAILABLE, limitations=[str(error)])
            evidence = []
            start = history.start
            if start is not None and start.commit is not None:
                mainline = start.mainline_commit or start.commit
                pr = mainline.pr
                if subject.manifest_entry and isinstance(subject.manifest_entry.get("introduced_by_pr"), int):
                    pr = subject.manifest_entry["introduced_by_pr"]
                evidence.append(
                    self.broker.lookup(
                        EvidenceRequest(
                            kind=EvidenceKind.PR_MERGE, not_after=self.comparison.clock, commit=mainline.sha, pr=pr
                        )
                    )
                )
                if subject.surface != Surface.METALIUM and self.comparison.mainline.sha:
                    release = self.broker.lookup(
                        EvidenceRequest(
                            kind=EvidenceKind.FIRST_RELEASE,
                            not_after=self.comparison.clock,
                            commit=start.commit.sha,
                            tip=self.comparison.mainline.sha,
                        )
                    )
                    evidence.append(release)
                    if release.status == EvidenceStatus.VERIFIED and release.value:
                        evidence.append(
                            self.broker.lookup(
                                EvidenceRequest(
                                    kind=EvidenceKind.RELEASE_UPLOAD,
                                    not_after=self.comparison.clock,
                                    release=release.value,
                                )
                            )
                        )
            annotations[subject_id(subject)] = RemovalAnnotation(subject=subject, history=history, evidence=evidence)
        return annotations

    def _pytest_ini(self) -> str | None:
        """Read target ``pytest.ini`` text when the diff adds lines to that file."""
        if PYTEST_INI not in self.comparison.added_lines:
            return None
        loaded = self.comparison.target.load([PYTEST_INI]).get(PYTEST_INI)
        return loaded[1].decode("utf-8", "replace") if loaded else None

    def _latest_dev_minor(self) -> tuple[int, int] | None:
        """Return the ``(major, minor)`` version from the newest ``v*-dev*`` tag on mainline."""
        tip = self.comparison.mainline.sha
        if tip is None:
            return None
        try:
            for tag in self.git.tags(pattern="v*-dev*", merged=tip):
                match = _DEV_TAG.match(tag)
                if match:
                    return int(match.group(1)), int(match.group(2))
        except GitError:
            return None
        return None


def affects_verdict(path: str) -> bool:
    """Return True if changes to ``path`` can produce a deprecation finding."""
    return parseable(path) or path in (MANIFEST_PATH, PYTEST_INI)


def run_check(settings: CheckerSettings, providers: Sequence[EvidenceProvider] | None = None) -> Report:
    """Run the full deprecation check for ``settings`` and return a finalized Report."""
    started = time.monotonic()
    report = Report()
    try:
        git = Git.discover(settings.repo)
        with contextlib.ExitStack() as stack:
            comparison = collect_comparison(settings, git, stack)
            report.comparison = comparison.info()
            report.changed_paths = comparison.changes
            if not settings.always_run and not any(
                affects_verdict(c.path) or (c.old_path and affects_verdict(c.old_path)) for c in comparison.changes
            ):
                report.skipped = "no changed path can affect the deprecation verdict"
            else:
                if providers is None:
                    providers = [GitEvidenceProvider(git)]
                    if settings.evidence_path is not None:
                        providers.insert(0, JsonEvidenceProvider(settings.evidence_path))
                checker = Checker(settings, git, comparison, providers)
                report.diagnostics, report.stats = checker.run()
                report.failures.extend(checker.failures)
    except CheckError as error:
        report.failures.append(ExecutionFailure(stage=error.stage, message=str(error), path=error.path))
    report.duration_seconds = round(time.monotonic() - started, 3)
    return report.finalize()


# --------------------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------------------


def render_json(report: Report) -> str:
    """Serialize ``report`` as indented JSON text."""
    return report.model_dump_json(indent=2)


def render_text(report: Report) -> str:
    """Format ``report`` as human-readable terminal text."""
    lines = []
    if report.comparison is not None:
        c = report.comparison
        source = c.source.label + (f" ({c.source.revision[:12]})" if c.source.revision else "")
        target = c.target.label + (f" ({c.target.revision[:12]})" if c.target.revision else "")
        lines.append(f"check-deprecations: {source} -> {target}; clock {c.clock.isoformat()} ({c.clock_source})")
    if report.skipped:
        lines.append(f"check-deprecations: skipped, {report.skipped}")
    for diagnostic in report.diagnostics:
        header = f"{diagnostic.outcome.upper():<10} {diagnostic.rule}"
        if diagnostic.symbol:
            header += f"  {diagnostic.symbol}"
        lines.append(header)
        for label, ref in (("before", diagnostic.before), ("after", diagnostic.after)):
            if ref is not None:
                lines.append(f"    {label}: {ref}")
        lines.append(f"    {diagnostic.explanation}")
        for event in diagnostic.timeline:
            if event.commit is not None:
                lines.append(
                    f"    history: {event.kind} in {event.commit.sha[:12]} ({event.commit.committer_time:%Y-%m-%d}) {event.commit.subject[:60]}"
                )
        for limitation in diagnostic.limitations:
            lines.append(f"    unverified: {limitation}")
        lines.append(f"    id: {diagnostic.id}")
    for failure in report.failures:
        lines.append(f"FAILURE    [{failure.stage}] {failure.message}" + (f" ({failure.path})" if failure.path else ""))
    blocking = sum(1 for d in report.diagnostics if d.outcome == Outcome.BLOCKING)
    lines.append(
        f"check-deprecations: {blocking} blocking, {len(report.diagnostics) - blocking} unverified, "
        f"{len(report.failures)} execution failure(s) in {report.duration_seconds:.1f}s"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI settings, run the check, print the report, and return the exit code."""
    try:
        settings = CheckerSettings(_cli_parse_args=list(sys.argv[1:] if argv is None else argv))
    except (ValidationError, SettingsError) as error:
        print(f"check-deprecations: invalid settings: {error}", file=sys.stderr)
        return 2
    report = run_check(settings)
    print(render_json(report) if settings.output_format == OutputFormat.JSON else render_text(report))
    if settings.report_path is not None:
        try:
            settings.report_path.write_text(render_json(report) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"check-deprecations: cannot write {settings.report_path}: {error}", file=sys.stderr)
            return 2
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
