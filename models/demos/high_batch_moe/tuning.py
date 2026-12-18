# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Per-shape tuning of the layer, in one place.

Each choice here was measured on a Blackhole Galaxy (8 x 4, 130 W and 160 W) and changes only speed or which
buffers fit in L1, never results. MoE() reads every shape-dependent knob from `tuning(...)`; the builders take what
they are given. To tune a new shape, add a row to SPECIAL_CASES (or change a default below) rather than adding an
`if` to layer.py.
"""
from dataclasses import dataclass, field

METHOD_GROUP = {"WS": 1, "EP4WS8": 4, "EP8WS4": 8, "EP32": 32}  # chips that share one copy of the experts


@dataclass(frozen=True)
class Case:
    """A rule's match: None matches anything."""

    method: str = None
    bits: int = None
    tokens: tuple = None  # tokens a chip the rule applies to

    def matches(self, method, bits, tokens):
        return (
            (self.method is None or self.method == method)
            and (self.bits is None or self.bits == bits)
            and (self.tokens is None or tokens in self.tokens)
        )


@dataclass(frozen=True)
class Rule:
    case: Case
    why: str
    stream: dict = field(default_factory=dict)  # StreamConfig overrides
    dispatch_piece: int = None  # EPConfig.SP: rows a dispatch piece


SPECIAL_CASES = (
    Rule(
        Case("EP4WS8", 8, (31250,)),
        "At 1M tokens the x hub reads three K blocks and a spare worker (the feeder) reads two.",
        stream=dict(hub_x=True, fk_feed=True, fk_t4_reads=16, fk_feed_reads=12),
    ),
    Rule(
        Case("EP32", None, (1216, 2400)),
        "Keep each dispatch piece within one or two calls.",
        dispatch_piece=1248,
    ),
)


@dataclass(frozen=True)
class Tuning:
    stream: dict  # StreamConfig overrides common to every method (the config's builders add their own)
    group_ns: int  # GroupConfig.NS: h ring slots of the routed experts
    shared_rings: dict  # SharedConfig overrides (NS: H ring slots, NX: X blocks)
    dispatch_piece: int  # EPConfig.SP, or None for its default
    rules: tuple  # the SPECIAL_CASES that applied, for logs


def tuning(method, bits, tokens):
    """The knobs of one (method, weight bits, tokens a chip)."""
    eight = bits == 8
    stream = dict(
        fk_tl=8,
        # BF16 x (bits 8) is twice BFP8's size: a shorter x ring and tilized-x staging fit beside the weight slots.
        fk_x_ring=2 if eight else 3,
        fk_xst=4 if eight else 8,
    )
    # Resident BFP8 weights leave room for two BF16 H rows and four X blocks.
    shared_rings = dict(NS=2, NX=4) if eight else {}
    piece, rules = None, []
    for rule in SPECIAL_CASES:
        if rule.case.matches(method, bits, tokens):
            stream.update(rule.stream)
            piece = rule.dispatch_piece if rule.dispatch_piece is not None else piece
            rules.append(rule)
    return Tuning(stream, 4 if eight else 5, shared_rings, piece, tuple(rules))


def list_handoff(C, KP, bfp8_shared):
    """Dispatch call after which the EP list build is queued (it runs on the shared expert's workers, after it).

    Queueing the lists too early stalls later dispatch calls; the longer HiFi2 shared expert does better with a later
    handoff. KP is the number of dispatch calls."""
    if C == 8:
        return (KP + 1) // 2
    if bfp8_shared and KP >= 8:
        return KP - KP // 8
    return (2 * KP + 2) // 3
