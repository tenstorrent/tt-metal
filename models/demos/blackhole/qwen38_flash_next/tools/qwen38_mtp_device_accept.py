# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The MTP pass's on-device point-mass acceptance as the sampling chain serves it.

By default a server with 3 drafts runs a sampled request's pass as a greedy one, whole and launched ahead: the body's
first head ends in ``fused/sampled_rows``, which accepts and draws by the host samplers' law in integers, on the
request's splitmix64 stream (:class:`Qwen38PassSampler`). ``QWEN38_MTP_DEVICE_ACCEPT=0``: every pass is decided on the
host. The other settings are the split form's older program, also for 4 and 5 drafts:

With ``QWEN38_MTP_DEVICE_ACCEPT=host`` an ``--mtp --sampling`` server decides its passes on the device: the third verify form runs ``fused/mtp_accept`` between the verify head and its tail under the device sampler's law (row
``j`` accepts ``d_{j+1}`` iff ``fl32(u_j * S_j) < w_j(d_{j+1})``, a tie rejects; the first rejection and the bonus row
draw with the next uniform), on the uniforms the host-decided pass would draw (the request's torch generator, rewound
after each pass to the ``a* + 2`` or ``k + 1`` draws the pass consumed), so the stream is the host-decided one except
where the table weights move a decision across its threshold. ``QWEN38_MTP_DEVICE_ACCEPT=1``: the uniforms from the
request's splitmix64 stream instead. A server without the pass loop ignores the switch. Requests this admission
refuses keep the host-decided split form (``accept_pass``). A response names its arithmetic
(``mtp_acceptance_arithmetic``) and the fingerprint carries ``-device-accept``: a seed reproduces one stream per
arithmetic, never across them.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import Qwen38DeviceSamplerPolicy, weight_table
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import enabled, mtp_accept, sampled_rows, sampler_tail
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import UniformStream

SWITCH = "QWEN38_MTP_DEVICE_ACCEPT"
ARITHMETIC_DEVICE = "device-theta"
ARITHMETIC_DEVICE_HOST_DRAWS = "device-theta-host-draws"
ARITHMETIC_PASS = "device-integer"
STREAM_SPLITMIX, STREAM_HOST, STREAM_PASS = "splitmix", "host", "pass"
ARITHMETIC_HOST = "host-fp32"
# The constants are the sampler tail's (rows <= its MAX_ROWS) and the kernel holds k + 1 rows.
ADMITTED_DRAFTS = min(mtp_accept.MAX_DRAFTS, sampler_tail.MAX_ROWS - 1)


def device_accept_switch(environ: Mapping[str, str] = os.environ, drafts: int | None = None) -> bool:
    """``QWEN38_MTP_DEVICE_ACCEPT``: ``host`` or ``1`` on, ``0`` off, unset on for the ``drafts`` that
    :class:`Qwen38PassSampler` serves, anything else refused."""

    return device_accept_stream(environ, drafts) is not None


def device_accept_stream(environ: Mapping[str, str] = os.environ, drafts: int | None = None) -> str | None:
    """The draws the device acceptance reads: ``host`` (``host``), ``splitmix`` (``1``), ``pass`` (unset, with the
    drafts and the program it needs), else None."""

    raw = environ.get(SWITCH, "").strip()
    if raw == "":
        return STREAM_PASS if drafts == sampled_rows.ROWS - 1 and enabled(sampled_rows.NAME) else None
    if raw == "0":
        return None
    if raw == "1":
        return STREAM_SPLITMIX
    if raw == STREAM_HOST:
        return STREAM_HOST
    raise ValueError(f"{SWITCH} must be 1, host or 0, got {raw!r}")


def refusal(request: Any, drafts: int) -> str | None:
    """Why a request keeps the host-decided pass, or ``None`` when the device decides it: a greedy request (the
    greedy accept program), logprobs (no row normaliser per verify row), any penalty (the kernel reads no history),
    a policy the table cannot serve (``Qwen38DeviceSamplerPolicy.refusal``), more drafts than the constants hold."""

    if request is None:
        return "refused: greedy request"
    if request.logprobs or request.top_logprobs:
        return "refused: logprobs"
    p = request.parameters
    if p.presence_penalty != 0 or p.frequency_penalty != 0 or p.repetition_penalty != 1:
        return "refused: penalties"
    why = Qwen38DeviceSamplerPolicy.refusal(p)
    if why is not None:
        return f"refused: {why}"
    if drafts > ADMITTED_DRAFTS:
        return f"refused: k {drafts} above {ADMITTED_DRAFTS}"
    return None


class Qwen38DeviceAcceptance:
    """The chain's device acceptance for one draft count: its constants and the per-request protocol (the policy at
    request start, ``k + 1`` uniforms before every verify launch, from the request's splitmix64 stream or, with the host
    stream, from its torch generator, which :meth:`settle` rewinds to the draws the pass consumed)."""

    def __init__(self, drafts: int, constants: Any, stream: str = STREAM_SPLITMIX) -> None:
        if isinstance(drafts, bool) or type(drafts) is not int or not 1 <= drafts <= ADMITTED_DRAFTS:
            raise ValueError(f"device acceptance serves 1..{ADMITTED_DRAFTS} drafts, got {drafts!r}")
        for name in ("write_policy", "write_uniforms", "release", "mark_corruptible"):
            if not hasattr(constants, name):
                raise TypeError(f"constants need {name} (the sampler tail's constants with rows = k + 1)")
        if stream not in (STREAM_SPLITMIX, STREAM_HOST):
            raise ValueError(f"stream must be {STREAM_SPLITMIX} or {STREAM_HOST}, got {stream!r}")
        self.drafts = drafts
        self.constants = constants
        self.stream = stream

    @classmethod
    def build(cls, mesh, mesh_contract, *, drafts: int, stream: str = STREAM_SPLITMIX) -> "Qwen38DeviceAcceptance":
        if drafts > ADMITTED_DRAFTS:
            raise ValueError(f"{SWITCH} serves k <= {ADMITTED_DRAFTS}, got --mtp {drafts}")
        # mtp_accept reads no presence history (penalised requests stay on the host): no L1 history shard
        constants = sampler_tail.Qwen38TTNNSamplerTailConstants.build(
            mesh, mesh_contract, rows=drafts + 1, history=False
        )
        return cls(drafts, constants, stream)

    @property
    def rows(self) -> int:
        return self.drafts + 1

    def admission(self, request: Any) -> str | None:
        return refusal(request, self.drafts)

    def begin_request(self, request: Any) -> None:
        """Request start (admitted requests only): the policy row, the request's stream restarted from its seed,
        the arithmetic named on the request."""

        why = self.admission(request)
        if why is not None:
            raise ValueError(f"device acceptance begins an admitted request only ({why})")
        policy = Qwen38DeviceSamplerPolicy.from_parameters(request.parameters)
        if policy is None:  # the admission checked the same rule
            raise ValueError("no device policy for an admitted request")
        self.constants.write_policy(policy)
        request.uniforms.clear()
        request.device_draw_state = None
        if self.stream == STREAM_HOST:
            request.mtp_arithmetic = ARITHMETIC_DEVICE_HOST_DRAWS
            return
        request.stream = UniformStream(request.parameters.seed)
        request.mtp_arithmetic = ARITHMETIC_DEVICE

    def before_verify(self, request: Any) -> Callable[[Sequence[int]], None]:
        """The pass loop's ``before_verify_sampled`` hook: ``[u_0 .. u_{k-1}, v]`` from the request's stream into
        the uniforms row, before the verify launch that reads them.  ``tokens`` is the pass's ``[t, d_1 .. d_k]``."""

        rows = self.rows

        def write(tokens: Sequence[int]) -> None:
            if len(tokens) != rows:
                raise ValueError(f"a {self.drafts}-draft pass has {rows} verify tokens, got {len(tokens)}")
            if self.stream == STREAM_HOST:
                if request.device_draw_state is not None:
                    raise RuntimeError("the previous device-decided pass was not settled")
                request.device_draw_state = request.generator.get_state()
                request.device_draws = [request.draw() for _ in range(rows)]
                self.constants.write_uniforms(request.device_draws)
            else:
                self.constants.write_uniforms([request.next_uniform() for _ in range(rows)])

        return write

    def settle(self, request: Any, accepted: int) -> None:
        """After a device-decided pass: with the host stream, the generator rewound and advanced by the draws the
        pass consumed (``a* + 2``, or ``k + 1`` with every draft accepted), where the host-decided pass leaves it."""

        if self.stream != STREAM_HOST:
            return
        state, request.device_draw_state = request.device_draw_state, None
        if state is None:
            raise RuntimeError("a device-decided pass settled without its uniforms")
        consumed = min(int(accepted) + 2, self.rows)
        if consumed == self.rows:
            return  # every uniform written was consumed: the generator already stands there
        request.generator.set_state(state)
        for _ in range(consumed):
            request.draw()

    def mark_corruptible(self) -> None:
        self.constants.mark_corruptible()

    def release(self) -> None:
        self.constants.release()


class Qwen38PassSampler:
    """The acceptance inside the whole pass (``fused/sampled_rows``), behind :class:`Qwen38DeviceAcceptance`'s interface.

    The device advances the request's stream itself, so a pass can be launched before the host has seen the one in front
    of it. The request's own stream follows by the passes it took (:meth:`settle`), and every pass that is not launched
    ahead starts from its state (:meth:`before_verify`): what a pass draws depends only on the seed and the passes
    before it."""

    stream = STREAM_PASS
    whole = True

    def __init__(self, drafts: int, constants: Any) -> None:
        if drafts != sampled_rows.ROWS - 1:
            raise ValueError(f"{sampled_rows.NAME} serves {sampled_rows.ROWS - 1} drafts, got {drafts!r}")
        self.drafts, self.constants = drafts, constants

    @property
    def rows(self) -> int:
        return self.drafts + 1

    def admission(self, request: Any) -> str | None:
        return refusal(request, self.drafts)

    def begin_request(self, request: Any) -> None:
        why = self.admission(request)
        if why is not None:
            raise ValueError(f"device acceptance begins an admitted request only ({why})")
        p = request.parameters
        policy = sampled_rows.Policy.of(top_k=p.top_k, top_p=p.top_p, min_p=p.min_p)
        self.constants.write_policy(policy, p.temperature)
        request.uniforms.clear()
        request.stream = UniformStream(p.seed)
        request.mtp_arithmetic = ARITHMETIC_PASS

    def before_verify(self, request: Any) -> Callable[[Sequence[int]], None]:
        """The hook of a pass that is not launched ahead."""

        return lambda tokens: self.constants.write_state(request.stream.state)

    def settle(self, request: Any, accepted: int) -> None:
        """After a pass: its draws, all ``k + 1`` whatever it accepted."""

        for _ in range(self.rows):
            request.next_uniform()

    def mark_corruptible(self) -> None:
        self.constants.mark_corruptible()

    def release(self) -> None:
        self.constants.release()


def for_chain(mesh, mesh_contract, *, drafts: int | None, environ: Mapping[str, str] = os.environ):
    """The chain's device acceptance under the switch, or ``None`` (switch off, or no MTP chain)."""

    stream = device_accept_stream(environ, drafts)
    if drafts is None or stream is None:
        return None
    if stream == STREAM_PASS:
        return Qwen38PassSampler(drafts, sampled_rows.Constants.build(mesh))
    return Qwen38DeviceAcceptance.build(mesh, mesh_contract, drafts=drafts, stream=stream)


# --- the gate's re-derivation ------------------------------------------------------------------------------------


def evaluated_rows(accepted: int, drafts: int) -> int:
    """The rows the kernel decided on: every draft row when all were accepted, else the rows up to the rejection."""

    return drafts if accepted == drafts else accepted + 1


def acceptance_probabilities(statistics: Sequence[float], drafts: int) -> list[float]:
    """``p_j(d_{j+1}) = w_j / S_j`` for the evaluated rows (the ledger's histogram input; the kernel divides nothing)."""

    accepted = int(statistics[mtp_accept.STAT_ACCEPTED])
    out = []
    for j in range(evaluated_rows(accepted, drafts)):
        w, s = float(statistics[mtp_accept.STAT_WEIGHT + j]), float(statistics[mtp_accept.STAT_TOTAL + j])
        if w < 0 or s <= 0:
            raise ValueError(f"row {j} was evaluated but its statistics lanes hold w={w} S={s}")
        out.append(w / s)
    return out


def guard_deviations(statistics: Sequence[float]) -> int:
    """The rows whose kept minimum did not clear the shard floor (the guard mask's set bits)."""

    return bin(int(statistics[mtp_accept.STAT_GUARD])).count("1")


def pass_uniforms(uniforms: Sequence[float], drafts: int, index: int) -> list[float]:
    """Pass ``index``'s ``k + 1`` uniforms from the request's ledger of draws."""

    rows = drafts + 1
    chunk = list(uniforms[index * rows : (index + 1) * rows])
    if len(chunk) != rows:
        raise ValueError(f"pass {index} needs {rows} uniforms, the ledger holds {len(uniforms)}")
    return chunk


@dataclass(frozen=True)
class PassCheck:
    index: int
    device: tuple[int, int]  # (a*, x*) the statistics row carries
    reference: tuple[int, int]  # accept_reference on the recorded rows, drafts and uniforms
    guard_deviations: int

    @property
    def ok(self) -> bool:
        return self.device == self.reference


def check_pass(
    record: Mapping[str, Any], policy: Qwen38DeviceSamplerPolicy, *, drafts: int, uniforms: Sequence[float], table=None
) -> PassCheck:
    """One recorded pass (``candidate_rows`` ``[(k+1) * 256]`` floats, ``tokens`` ``[t, d_1 .. d_k, ...]``,
    ``statistics`` 16 floats) against the host mirror."""

    rows = torch.tensor(record["candidate_rows"], dtype=torch.float32).reshape(drafts + 1, mtp_accept.ROW_LANES)
    draft_ids = [int(t) for t in record["tokens"][1 : drafts + 1]]
    statistics = record["statistics"]
    reference = mtp_accept.accept_reference(
        rows, draft_ids, policy, list(uniforms), table=table, sentinel=ZERO_EMBEDDING_TOKEN
    )
    device = (int(statistics[mtp_accept.STAT_ACCEPTED]), int(statistics[mtp_accept.STAT_TOKEN]))
    return PassCheck(
        int(record.get("index", 0)), device, (reference.accepted, reference.token), guard_deviations(statistics)
    )


def check_records(
    records: Sequence[Mapping[str, Any]], policy: Qwen38DeviceSamplerPolicy, *, drafts: int, uniforms: Sequence[float]
) -> dict[str, Any]:
    """Every recorded pass re-derived: the mismatch count is the wired-loop gate (0 expected)."""

    table = weight_table(policy.temperature)
    checks = [
        check_pass(record, policy, drafts=drafts, uniforms=pass_uniforms(uniforms, drafts, i), table=table)
        for i, record in enumerate(records)
    ]
    mismatches = [c for c in checks if not c.ok]
    return {
        "passes": len(checks),
        "mismatches": len(mismatches),
        "first_mismatch": None
        if not mismatches
        else {"index": mismatches[0].index, "device": mismatches[0].device, "reference": mismatches[0].reference},
        "guard_deviations": sum(c.guard_deviations for c in checks),
        "arithmetic": ARITHMETIC_DEVICE,
    }


__all__ = [
    "ADMITTED_DRAFTS",
    "ARITHMETIC_DEVICE",
    "ARITHMETIC_DEVICE_HOST_DRAWS",
    "ARITHMETIC_HOST",
    "ARITHMETIC_PASS",
    "SWITCH",
    "PassCheck",
    "Qwen38DeviceAcceptance",
    "Qwen38PassSampler",
    "acceptance_probabilities",
    "check_pass",
    "check_records",
    "device_accept_stream",
    "device_accept_switch",
    "evaluated_rows",
    "for_chain",
    "guard_deviations",
    "pass_uniforms",
    "refusal",
]
