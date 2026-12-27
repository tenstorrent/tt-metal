# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused decode kernels by name and the ``QWEN38_FUSED`` / ``QWEN38_FUSED_OFF`` switches.

Every fused kernel stands in for one named chain of existing ttnn ops. ``DEFAULT_ON`` kernels serve by default;
``QWEN38_FUSED_OFF`` (comma-separated names, or ``all``) falls back to the composed chains and ``QWEN38_FUSED`` switches
an opt-in kernel on. An unregistered name raises, so a typo cannot silently change what runs. Callers resolve once at
construction and keep the choice through trace capture.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZE

ENV = "QWEN38_FUSED"
OFF_ENV = "QWEN38_FUSED_OFF"
ALL = "all"
# Tolerance classes: BITWISE keeps the chain's arithmetic order; ULP re-associates or fuses the same math; COMPONENT
# moves the chain's precision points (e.g. fp32 state kept), so only the tt/ oracle can judge it.
BITWISE, ULP, COMPONENT = "bitwise", "ulp", "component"
TOLERANCE_CLASSES = (BITWISE, ULP, COMPONENT)
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
# The kernels that serve by default.
DEFAULT_ON: frozenset[str] = frozenset(
    {
        "gdn_rows_wrap",
        "gdn_rows_scan",
        "gdn_rows_solve",
        "qsa_rows_attend",
        "gdn_in_rows",
        "gdn_core",
        "gdn_step",
        "gr_read",
        "gr_recip_last",
        "gr_span",
        "mtp_mix",
        "gr_write",
        "greedy_rows",
        "draft_glue",
        "greedy_tail",
        "moe_post",
        "ple",
        "ple_rows",
        "position_derive",
        "qsa_index_tail",
        "qsa_main_tail",
        "qsa_rows",
        "qsa_rows_post_attention",
        "qsa_post_attention",
        "qsa_score_merge",
        "qsa_selection_row",
        "qsa_widen_partial",
        "qsa_attend",
        "router_tail",
        "row_gather",
        "row_reduce_scatter",
        "sampled_rows",
        "sampler_tail",
        "candidate_row",
        "lm_head",
        "lm_tail",
        "lm_sample",
        "final_mixer_gr",
        "shared_expert",
        "moe_dense",
    }
)
# The kernels proven at TP=8 (their programs were written for the TP=4 per-device shapes).  Off TP=4 every other
# registered kernel is treated as listed in QWEN38_FUSED_OFF and its caller takes the composed chain.
TP8_READY: frozenset[str] = frozenset(
    {
        "router_tail",
        "position_derive",
        "untilize_rows",
        "moe_post",
        "gr_write",
        "greedy_tail",
        "shared_expert",
        "moe_dense",
        "gdn_step",
        "qsa_index_tail",
        "qsa_main_tail",
        "qsa_post_attention",
        "qsa_widen_partial",
        "qsa_selection_row",
        "qsa_score_merge",
        "qsa_rows",
        "qsa_rows_post_attention",  # every shape derives from the per-device head count
        "gr_read",
        "ple",
        "gr_recip_last",
        "row_reduce",
        "row_gather",
        "gdn_rows_wrap",  # BITWISE with the chain at 5 rows on 1x8: tests/test_gdn_rows_wrap_tp8_device.py
    }
)

# Also serves gdn_rows_scan at TP=8 (COMPONENT class; its kernels
# take the per-device head count and projection tile offsets as compile-time args).  The verify-path gate
# (--agreement-verify, accept 4,2,0,3,1) scores 0.9543 top1 / 0.0541 KL with it against 0.9515 / 0.0547 without.
MTP_ROWS_TP8: frozenset[str] = frozenset({"gdn_rows_scan"})


@dataclass(frozen=True)
class GateSpec:
    """How the component gate feeds a kernel captured real inputs.

    ``inputs`` returns the keyword arguments both callables take (one tile row per position); ``output`` returns the
    result as a host tensor ``[rows, ...]``; ``reference`` returns the oracle's value of the same quantity, or None.
    """

    inputs: Callable[[Any, Mapping[str, Any], tuple[int, ...], int], dict[str, Any]]
    output: Callable[[Any], Any]
    reference: Callable[[Mapping[str, Any], tuple[int, ...], int], Any] | None = None
    layers: tuple[int, ...] = (0,)
    topk: int | None = None


@dataclass(frozen=True)
class FusedKernel:
    name: str
    replaces: str
    tolerance: str
    fused: Callable[..., Any]
    composed: Callable[..., Any]
    gate: GateSpec | None = None
    # Required for a COMPONENT-class kernel in DEFAULT_ON; BITWISE defaults need none.
    component_proof: str | None = None
    # Input contract over the call's arguments: ``resolve_admitted`` runs the fused program only when it holds and the
    # composed chain otherwise. None: the fused callable serves every call.
    admits: Callable[..., bool] | None = None

    @property
    def default_on(self) -> bool:
        return self.name in DEFAULT_ON

    def __post_init__(self) -> None:
        if not _NAME.match(self.name) or self.name == ALL:
            raise ValueError(f"fused kernel name must match {_NAME.pattern} and not be {ALL!r}, got {self.name!r}")
        if self.tolerance not in TOLERANCE_CLASSES:
            raise ValueError(
                f"fused kernel {self.name}: tolerance must be one of {TOLERANCE_CLASSES}, got {self.tolerance!r}"
            )


_REGISTRY: dict[str, FusedKernel] = {}


def register(kernel: FusedKernel) -> FusedKernel:
    if kernel.name in _REGISTRY:
        raise ValueError(f"fused kernel {kernel.name!r} is registered twice")
    _REGISTRY[kernel.name] = kernel
    return kernel


def kernels() -> dict[str, FusedKernel]:
    return dict(_REGISTRY)


def kernel(name: str) -> FusedKernel:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"no fused kernel {name!r}; registered: {sorted(_REGISTRY)}") from None


def _names(environ: Mapping[str, str], variable: str) -> frozenset[str]:
    tokens = [t.strip() for t in environ.get(variable, "").split(",") if t.strip()]
    if ALL in tokens:
        return frozenset(_REGISTRY)
    unknown = sorted(set(tokens) - set(_REGISTRY))
    if unknown:
        raise ValueError(f"{variable} names unregistered fused kernels {unknown}; registered: {sorted(_REGISTRY)}")
    return frozenset(tokens)


def default_names() -> frozenset[str]:
    """``DEFAULT_ON``, every name of which must be registered and BITWISE, or COMPONENT with its component-gate proof."""

    unknown = sorted(DEFAULT_ON - set(_REGISTRY))
    if unknown:
        raise ValueError(f"DEFAULT_ON names unregistered fused kernels {unknown}; registered: {sorted(_REGISTRY)}")
    unproven = sorted(
        name
        for name in DEFAULT_ON
        if _REGISTRY[name].tolerance != BITWISE
        and not (_REGISTRY[name].tolerance == COMPONENT and _REGISTRY[name].component_proof)
    )
    if unproven:
        raise ValueError(f"DEFAULT_ON kernels {unproven} are neither BITWISE nor COMPONENT with a component-gate proof")
    return DEFAULT_ON


def edge_trim_names(environ: Mapping[str, str] = os.environ) -> frozenset[str]:
    """The registry kernels the edge trims add at TP=8: ``candidate_row`` (ttnn/fused/edge_trim), only when ``QWEN38_EDGE_TRIM_OPTS`` lists it."""

    from . import edge_trim

    return frozenset({"candidate_row"} if edge_trim.on("candidate_row", environ) else ())


def enabled_names(environ: Mapping[str, str] = os.environ) -> frozenset[str]:
    """The kernels that run: ``DEFAULT_ON`` plus ``QWEN38_FUSED``, less ``QWEN38_FUSED_OFF``.  Off TP=4 only the
    kernels in ``TP8_READY`` can run."""

    edge = edge_trim_names(environ)  # kernels served at TP=8 that are not in TP8_READY yet
    defaults = default_names()
    # QWEN38_FUSED_OFF applies last, after every addition, so it can switch off any registered kernel
    names = (defaults | _names(environ, ENV) | edge | {"row_gather"}) - _names(environ, OFF_ENV)
    if TP_SIZE == 4:
        return names
    ready = TP8_READY | edge
    ready = ready | MTP_ROWS_TP8  # the MTP verify-rows kernels at TP=8
    return names & ready


def enabled(name: str, environ: Mapping[str, str] = os.environ) -> bool:
    kernel(name)
    return name in enabled_names(environ)


def resolve(name: str, environ: Mapping[str, str] = os.environ) -> Callable[..., Any]:
    """The kernel's fused callable when it runs (see ``enabled_names``), else its composed chain."""

    entry = kernel(name)
    return entry.fused if name in enabled_names(environ) else entry.composed


class AdmittedStep:
    """Per-call dispatch: the fused program when ``kernel.admits`` holds, the composed chain otherwise.

    A traced capture keeps whichever branch its real tensors took."""

    def __init__(self, entry: FusedKernel) -> None:
        if entry.admits is None:
            raise ValueError(f"fused kernel {entry.name!r} has no admission predicate")
        self.kernel = entry
        self.fused = entry.fused
        self.composed = entry.composed
        self.admits = entry.admits

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.admits(*args, **kwargs):
            return self.fused(*args, **kwargs)
        return self.composed(*args, **kwargs)


def resolve_admitted(name: str, environ: Mapping[str, str] = os.environ) -> Callable[..., Any]:
    """``resolve`` with the kernel's admission: an ``AdmittedStep`` when the kernel runs and declares ``admits``."""

    entry = kernel(name)
    if name not in enabled_names(environ):
        return entry.composed
    if entry.admits is None:
        return entry.fused
    return AdmittedStep(entry)
