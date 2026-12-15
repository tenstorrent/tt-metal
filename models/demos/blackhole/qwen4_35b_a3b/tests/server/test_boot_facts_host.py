# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: K-S first-boot facts (``server/boot_facts.py``) and the pre-weights drafter refusals (``spec_build.check_boot``).  Flag off = nothing read, nothing logged."""

import json
import logging
from types import SimpleNamespace

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import boot_facts as bf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build as sb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide

log = logging.getLogger("test.boot_facts")


class FakeTtnn:
    BufferType = SimpleNamespace(DRAM="DRAM", TRACE="TRACE", L1="L1", L1_SMALL="L1_SMALL")

    @staticmethod
    def get_memory_view(mesh, kind):
        if kind == "L1_SMALL":
            raise RuntimeError("no such view")
        n = {"DRAM": 100, "TRACE": 7, "L1": 3}[kind]
        return SimpleNamespace(
            num_banks=8,
            total_bytes_per_bank=1000 * n,
            total_bytes_allocated_per_bank=10 * n,
            total_bytes_free_per_bank=990 * n,
            largest_contiguous_bytes_free_per_bank=900 * n,
        )


def facts(caplog):
    return [json.loads(r.getMessage().split(bf.TAG + " ", 1)[1]) for r in caplog.records if bf.TAG in r.getMessage()]


def test_flag_off_reads_nothing_and_logs_nothing(monkeypatch, caplog):
    monkeypatch.delenv(bf.ENV, raising=False)
    with caplog.at_level(logging.INFO, logger=log.name):
        assert bf.note(log, object(), "x", ttnn=object()) is None  # the mesh / ttnn would blow up if touched
    assert not facts(caplog)


def test_flag_on_logs_one_json_line_per_milestone_and_survives_a_bad_view(monkeypatch, caplog):
    monkeypatch.setenv(bf.ENV, "1")
    with caplog.at_level(logging.INFO, logger=log.name):
        bf.note(log, None, "model_built", ttnn=FakeTtnn, pool_layers=10, pages=15086)
        bf.note(log, None, "drafter_built", ttnn=FakeTtnn)
    a, b = facts(caplog)
    assert (a["what"], a["pool_layers"], a["pages"]) == ("model_built", 10, 15086) and b["what"] == "drafter_built"
    assert a["DRAM"] == dict(banks=8, per_bank=100_000, allocated=1000, free=99_000, largest_free=90_000)
    assert a["TRACE"]["allocated"] == 70 and "error" in a["L1_SMALL"] and "no such view" in a["L1_SMALL"]["error"]


def test_bind_notes_stop_after_the_cap(monkeypatch, caplog):
    monkeypatch.setenv(bf.ENV, "1")
    monkeypatch.setattr(bf, "_binds", [0])
    with caplog.at_level(logging.INFO, logger=log.name):
        for i in range(bf.MAX_BINDS + 5):
            bf.note(log, None, f"after bind {i}", ttnn=FakeTtnn, bind=True)
        bf.note(log, None, "boot milestone", ttnn=FakeTtnn)  # milestones are never capped
    w = [f["what"] for f in facts(caplog)]
    assert len(w) == bf.MAX_BINDS + 1 and w[-1] == "boot milestone"


def test_pool_layers_counts_the_qsa_layers_that_hold_pages():
    qsa, gdn = SimpleNamespace(kind="qsa"), SimpleNamespace(kind="gdn")
    trunk = [qsa if i % 4 == 3 else gdn for i in range(40)]
    assert (
        bf.pool_layers(SimpleNamespace(layers=trunk, draft=SimpleNamespace(layer=SimpleNamespace(kind="none")))) == 10
    )
    assert (
        bf.pool_layers(SimpleNamespace(layers=trunk, draft=SimpleNamespace(layer=qsa))) == 11
    )  # the V2 model with the MTP head


def test_budget_terms_headroom_is_budget_minus_the_items(monkeypatch):
    for k, v in dict(
        QWEN4_PREFIX_CACHE="1",
        QWEN4_QSA_LIVE_LANES="1",
        QWEN4_QSA_KSPLIT="1",
        QWEN4_DFL_K="7",
        QWEN4_DRAM_BUDGET_BYTES="21883932115",
    ).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(dram.ROW_ENV, "576")
    monkeypatch.setenv(pk.PAGES_ENV, "15086")
    o = SimpleNamespace(users=32, live=4, mtp_pair_users=None, context=1 << 20)
    t = bf.budget_terms(dram, o)
    assert t["pages"] == 15086 and {"draft", "ring_arena"} <= set(t["terms"]) and t["total"] == sum(t["terms"].values())
    assert 0 <= t["headroom"] == t["budget"] - t["total"] < 20 << 20  # the design's 15086-page entry leaves < 20 MiB


def test_check_boot_refuses_before_the_build(tmp_path, expect_error):
    (tmp_path / "config.json").write_text("{}")
    env = {sb.sd.ENV_ROOT: str(tmp_path), "QWEN4_DFL_TAPS": "1"}
    with expect_error(ValueError, "not found"):
        sb.check_boot(4, 7, env)
    (tmp_path / "model.safetensors").write_bytes(b"")
    sb.check_boot(4, 7, env)
    with expect_error(ValueError, "QWEN4_DFL_TAPS=1 is required"):
        sb.check_boot(4, 7, {sb.sd.ENV_ROOT: str(tmp_path)})
    with expect_error(ValueError, "not a compiled verify geometry"):
        sb.check_boot(8, 7, env)
    assert wide.dfl_k.__name__
