# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (slice 3b, agent A): the catalog entry of a ``QWEN4_PAGED_IDX=1`` server lists ``QWEN4_QSA_TAILFUSE=0`` explicitly (C's rule: the fused tail has no ``tile_ids`` writer, the D-148 lever default is
TAILFUSE=1 and ``catalog_env`` computes the table without the flag).  ``catalog_env(B, pidx=True)`` is that entry; ``pidx`` False is the dict as it was.  What they cannot prove: the cost of the two-program tail (unmeasured),
or that K-split at B = 4 works under the paged index on silicon (ttsim-verified, silicon smoke arm pending: D-554 / D-556)."""

import os
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import levers


def expect(exc, pattern):
    return pytest.raises(exc, match=pattern)  # allow-pytest.raises: no repo-level fixture under --confcutdir


@pytest.mark.parametrize("B", [4, 8, 16])
def test_the_flag_off_catalog_is_unchanged_and_still_says_tailfuse_1(B):
    env = levers.catalog_env(B)
    assert env == levers.catalog_env(B, pidx=False)
    assert env[qsa_flag.ENV_TAILFUSE] == "1" and pi.ENV not in env and qsa_flag.ENV_ONE_INDEX not in env


@pytest.mark.parametrize("B", [4, 8, 16])
@pytest.mark.parametrize("kw", [{}, {"va": True}, {"off": True}])
def test_the_paged_index_entry_adds_the_flag_and_forces_tailfuse_0_and_nothing_else(B, kw):
    base, env = levers.catalog_env(B, **kw), levers.catalog_env(B, pidx=True, **kw)
    assert env[pi.ENV] == "1" and env[qsa_flag.ENV_TAILFUSE] == "0" and qsa_flag.ENV_ONE_INDEX not in env
    assert {k: v for k, v in env.items() if k not in (pi.ENV, qsa_flag.ENV_TAILFUSE)} == {
        k: v for k, v in base.items() if k != qsa_flag.ENV_TAILFUSE
    }


@pytest.mark.parametrize("B", [4, 8, 16])
def test_the_entry_passes_the_drift_guard_and_the_option_check_while_the_flag_off_catalog_with_the_flag_does_not(
    B, monkeypatch
):
    for k in [k for k in os.environ if k.startswith("QWEN4_")]:
        monkeypatch.delenv(k)  # a clean QWEN4_ environment for the guard / the option check
    o = SimpleNamespace(paged=object(), mtp_k=1)
    good = levers.catalog_env(B, pidx=True)
    assert levers.check_levers(B, good, strict=True) == []  # an explicit 0 is a deliberate catalog choice, not drift
    for k, v in good.items():
        monkeypatch.setenv(k, v)
    pi.check_options(o)  # accepted
    monkeypatch.setenv(qsa_flag.ENV_TAILFUSE, "1")  # the flag-off catalog's value next to the flag
    with expect(ValueError, "TAILFUSE"):
        pi.check_options(o)
    monkeypatch.setenv(qsa_flag.ENV_TAILFUSE, "0")
    monkeypatch.setenv(qsa_flag.ENV_ONE_INDEX, "1")
    with expect(ValueError, "ONE_INDEX"):
        pi.check_options(o)
