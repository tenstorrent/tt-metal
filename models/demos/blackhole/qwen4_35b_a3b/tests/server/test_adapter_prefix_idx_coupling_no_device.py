# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (W3-A1, slice 3b, agent A): ``QWEN4_PREFIX_CACHE=1`` boots only with the paged index (``QWEN4_PAGED_IDX=1``) or with the explicit lane-bound flag
(``QWEN4_PREFIX_CACHE_LANE_BOUND_IDX=1``, set by window scripts only); both set is a contradiction.  The refusals come before the model is built."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_adapter_prefix_host as t  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402

CONTEXT = 4096
FLAGS = ("QWEN4_PAGED_IDX", ad.LANE_BOUND_ENV)


def boot(monkeypatch, **env):
    for k in FLAGS:
        monkeypatch.delenv(k, raising=False)
    cls = t.fresh(monkeypatch, QWEN4_PREFIX_CACHE="1", QWEN4_PAGED_KV="1", **env)
    g = cls.initialize_vllm_model.__func__.__globals__
    for name in ("check_width_buckets", "check_context_admissible"):
        monkeypatch.setitem(g, name, lambda *a: None)
    monkeypatch.setattr("models.demos.blackhole.qwen4_35b_a3b.ttnn.server.levers.check_levers", lambda *a, **k: [])
    monkeypatch.setattr(cls, "_build", classmethod(lambda c, *a: "built"))
    monkeypatch.setenv("QWEN4_DRAM_CHECK", "0")
    return cls, SimpleNamespace(shape=(1, 4))


def test_the_cache_without_the_paged_index_or_the_lane_bound_flag_is_refused(monkeypatch, expect_error):
    cls, mesh = boot(monkeypatch)
    with expect_error(ValueError, "QWEN4_PREFIX_CACHE=1 needs QWEN4_PAGED_IDX=1"):
        cls.initialize_vllm_model(None, mesh, 8, CONTEXT)


def test_the_refusal_names_the_hazard_and_the_way_out(monkeypatch, expect_error):
    cls, mesh = boot(monkeypatch)
    # three phrases, any order: the flag that is the way out, the hazard, the requirement file
    both = "(?s)(?=.*QWEN4_PREFIX_CACHE_LANE_BOUND_IDX)(?=.*per-lane slab)(?=.*REQ_A8_LANE_SLAB_GENERATION)"
    with expect_error(ValueError, both):
        cls.initialize_vllm_model(None, mesh, 8, CONTEXT)


def test_the_paged_index_boots(monkeypatch):
    cls, mesh = boot(monkeypatch, QWEN4_PAGED_IDX="1")
    assert cls.initialize_vllm_model(None, mesh, 8, CONTEXT) == "built"


def test_the_lane_bound_flag_boots(monkeypatch):
    cls, mesh = boot(monkeypatch, **{ad.LANE_BOUND_ENV: "1"})
    assert cls.initialize_vllm_model(None, mesh, 8, CONTEXT) == "built"


def test_both_flags_are_a_contradiction(monkeypatch, expect_error):
    cls, mesh = boot(monkeypatch, QWEN4_PAGED_IDX="1", **{ad.LANE_BOUND_ENV: "1"})
    with expect_error(ValueError, "is the form WITHOUT the paged index"):
        cls.initialize_vllm_model(None, mesh, 8, CONTEXT)


@pytest.mark.parametrize("val", ["0", "", "true", "2"])
def test_only_the_exact_value_one_counts_as_the_lane_bound_flag(monkeypatch, expect_error, val):
    cls, mesh = boot(monkeypatch, **{ad.LANE_BOUND_ENV: val})
    with expect_error(ValueError, "needs QWEN4_PAGED_IDX=1"):
        cls.initialize_vllm_model(None, mesh, 8, CONTEXT)


def test_without_the_prefix_cache_neither_flag_matters(monkeypatch):
    for k in FLAGS:
        monkeypatch.delenv(k, raising=False)
    cls = t.fresh(monkeypatch)
    monkeypatch.delenv("QWEN4_PREFIX_CACHE", raising=False)
    monkeypatch.setattr(cls, "_build", classmethod(lambda c, *a: "built"))
    g = cls.initialize_vllm_model.__func__.__globals__
    for name in ("check_width_buckets", "check_context_admissible"):
        monkeypatch.setitem(g, name, lambda *a: None)
    monkeypatch.setattr("models.demos.blackhole.qwen4_35b_a3b.ttnn.server.levers.check_levers", lambda *a, **k: [])
    monkeypatch.setenv("QWEN4_DRAM_CHECK", "0")
    assert cls.initialize_vllm_model(None, SimpleNamespace(shape=(1, 4)), 8, CONTEXT) == "built"
