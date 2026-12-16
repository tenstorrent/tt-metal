# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Lever ledger of the server (D-330 item 5).  Levers stay OFF in code and ON in the catalog: the adapter never calls ``ModelOptions.best()`` / ``apply_lever_defaults``; the catalog env
lists EVERY lever explicitly per B.  ``expected_levers`` runs ``apply_lever_defaults`` on a scratch environment (the table of the frozen decode for that B); ``catalog_env`` builds the entry's env from it;
``check_levers`` is the boot-time drift guard: a lever the table sets but the live env does not list means the catalog went stale against the decode (it would silently run slower), so boot fails."""

from __future__ import annotations

import contextlib
import io
import os
from unittest import mock

# a pure parameter (only read when QWEN4_QSA_KSPLIT is on): listed with the table value when the lever is on, omitted when off.  Every other lever (GDN_OUTLINE and V2_READ0 included: unset = 0 = off) takes an explicit 0 when off.
PARAMS = frozenset({"QWEN4_QSA_KSPLIT_X"})


class LeverDrift(RuntimeError):
    pass


def _model():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model

    return model


def lever_names() -> tuple:
    """Every lever env name ``apply_lever_defaults`` can set (any B)."""
    m = _model()
    pairs = (
        *m.LEVER_DEFAULTS,
        *m.HC_LEVERS,
        m.V2_ABSORB_LEVER,
        m.QSA_LL_LEVER,
        *m.STACK_LEVERS,
        m.F1_LEVER,
        m.U1_LEVER,
        m.VA_LEVER,
    )
    return tuple(dict.fromkeys(n for n, _ in pairs))


def expected_levers(B: int, k: int = 1) -> dict:
    """``{env name: value}`` the frozen decode turns on for the MTP V2 ring round at batch ``B`` (computed on a scratch environment, the live one is untouched)."""
    m = _model()  # imports ttnn: it must see the real environment (a first import inside the scratch one segfaults)
    scratch = {n: v for n, v in os.environ.items() if not n.startswith("QWEN4_")} | {"QWEN4_MTP_K": str(k)}
    with mock.patch.dict(os.environ, scratch, clear=True), contextlib.redirect_stdout(
        io.StringIO()
    ):  # the scratch run prints a 'levers on' banner of the TABLE, not of the server env (D-772)
        m.apply_lever_defaults(B, v2=True, ring=True)
        return {n: v for n, v in os.environ.items() if n.startswith("QWEN4_") and n != "QWEN4_MTP_K"}


def catalog_env(B: int, *, off: bool = False, va: bool = False, pidx: bool = False) -> dict:
    """Catalog ``env_vars`` of the levers for batch ``B``: every toggle listed explicitly (1 = on per the table, 0 = off).  ``va`` False (S1-S3, D-330 item 4) lists the verdict advance as 0 even where the table
    turns it on (the adapter drives the host-fed round); ``off``: the all-off bisect entry (every toggle 0, numeric parameters omitted).  ``pidx`` (QWEN4_PAGED_IDX=1 entry, default off = the dict is unchanged):
    adds ``QWEN4_PAGED_IDX=1`` and lists ``QWEN4_QSA_TAILFUSE=0`` EXPLICITLY (``expected_levers`` is computed without the flag and says 1: the fused tail has no ``tile_ids`` writer, so ``paged_idx.check_options``
    refuses an explicit 1, and the paged-index decode runs the two-program tail: one extra program per QSA layer per step, unmeasured); ``QWEN4_QSA_ONE_INDEX`` stays absent (off).
    """
    on = {} if off else expected_levers(B)
    va_name = _model().VA_LEVER[0]
    env = {}
    for n in lever_names():
        if n in PARAMS:
            if n in on:
                env[n] = on[n]
        else:
            env[n] = "0" if off or n not in on else on[n]
    if not va:
        env[va_name] = "0"
    if pidx:
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx, qsa_flag

        env[paged_idx.ENV] = "1"
        env[qsa_flag.ENV_TAILFUSE] = "0"
        env.pop(qsa_flag.ENV_ONE_INDEX, None)
    return env


def check_levers(B: int, environ=None, *, strict: bool = True) -> list:
    """Drift guard.  Returns the lever names that the decode's table sets for ``B`` but ``environ`` does not list at all; raises ``LeverDrift`` when any (``strict``).  A listed lever with a different value
    (the VA=0 entries, the all-off entry) is a deliberate catalog choice and not drift."""
    env = os.environ if environ is None else environ
    skip = (
        PARAMS if env.get("QWEN4_QSA_KSPLIT", "0") == "0" else ()
    )  # a pure parameter is only required next to its lever being on
    missing = [n for n in expected_levers(B) if n not in env and n not in skip]
    if missing and strict:
        raise LeverDrift(
            f"levers set by apply_lever_defaults for B={B} but absent from the server env (catalog stale?): {missing}"
        )
    return missing
