# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (P3h boot check): ``server/dram_budget.py`` refuses a boot whose per-chip KV pool + index slab + block map + chain transient + prefix arena + other items exceed ``QWEN4_DRAM_BUDGET_BYTES``.

The catalog pool sizes are the F1 / fold rows of ``d-p5/T2_T8_POOL_ARITHMETIC.md`` 6.3 (97 % of the pages that fit the W0-measured free DRAM of 6.1), so the check is pinned to agent D's arithmetic from both sides: every catalog value
passes, 4 % more pages never does.  The item formulas are pinned to the code that allocates them (``QsaShape``, ``PagedKV``).  ``mutants_p3h_v14.py`` runs the mutants of the rules."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_adapter_prefix_host as t  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaShape  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE  # noqa: E402

GIB = 1 << 30
TIERS = {"16000": 16000, "32K": 32768, "128K": 131072, "256K": 262144, "512K": 524288, "1M": 1048576}
# B -> (free DRAM per chip before any QSA KV, GiB, 6.1; F1 row bytes, 6.3 / v1 KV_ROW; K-split; catalog pages per DP pair by tier, 6.3)
CATALOG = {
    4: (20.381, 576, True, dict(zip(TIERS, (16928, 16912, 16736, 16496, 16032, 15120)))),
    8: (24.543, 512, False, dict(zip(TIERS, (25040, 24976, 24576, 24064, 23040, 20992)))),
    16: (24.425, 512, False, dict(zip(TIERS, (24800, 24672, 23904, 22880, 20832, 16752)))),
}
CASES = [(b, tier) for b in CATALOG for tier in TIERS]


def opts(B, context, users=32):
    return SimpleNamespace(users=users, live=B, mtp_pair_users=None, context=context)


def env(monkeypatch, B, pages=None, **kw):
    gib, row, ksplit, _ = CATALOG[B]
    monkeypatch.setenv("QWEN4_PREFIX_CACHE", "1")
    monkeypatch.setenv("QWEN4_QSA_LIVE_LANES", "1")
    monkeypatch.setenv("QWEN4_QSA_KSPLIT", "1" if ksplit else "0")
    monkeypatch.setenv(dram.ROW_ENV, str(row))
    monkeypatch.setenv(dram.ENV, str(round(gib * GIB)))
    for k, v in kw.items():
        monkeypatch.setenv(k, str(v))
    if pages is None:
        monkeypatch.delenv(pk.PAGES_ENV, raising=False)
    else:
        monkeypatch.setenv(pk.PAGES_ENV, str(pages))


def refusal(o):
    """The message of the refusal (the ``expect_error`` fixture hands no exception info back)."""
    try:
        dram.check(o)
    except ValueError as e:
        return str(e)
    raise AssertionError("the check passed")


@pytest.mark.parametrize("B,tier", CASES)
def test_every_catalog_pool_size_fits_and_four_percent_more_does_not(monkeypatch, expect_error, B, tier):
    pages = CATALOG[B][3][tier]
    env(monkeypatch, B, pages)
    u = dram.check(opts(B, TIERS[tier]))
    assert u["pages"] == pages
    env(monkeypatch, B, pages * 104 // 100)
    with expect_error(ValueError, "exceeded"):
        dram.check(opts(B, TIERS[tier]))


@pytest.mark.parametrize("B,tier", [(16, "512K"), (16, "1M"), (8, "1M"), (4, "1M")])
def test_the_static_default_pool_of_a_long_tier_is_refused(monkeypatch, expect_error, B, tier):
    env(monkeypatch, B)  # no QWEN4_PAGED_KV_PAGES: reserved + users x ctx // 128 pages (D 6.2: it does not fit)
    with expect_error(ValueError, "QWEN4_PAGED_KV_PAGES <="):
        dram.check(opts(B, TIERS[tier]))


@pytest.mark.parametrize("B", sorted(CATALOG))
def test_the_static_default_pool_of_the_short_tier_fits(monkeypatch, B):
    env(monkeypatch, B)
    assert dram.check(opts(B, 16000))["pages"] < CATALOG[B][3]["16000"]


@pytest.mark.parametrize("B,tier", [(16, "1M"), (8, "128K"), (4, "16000")])
def test_the_page_count_the_message_suggests_is_the_exact_boundary(monkeypatch, expect_error, B, tier):
    env(monkeypatch, B, 100000)
    fit = int(re.search(r"QWEN4_PAGED_KV_PAGES <= ([0-9]+)", refusal(opts(B, TIERS[tier]))).group(1))
    assert CATALOG[B][3][tier] <= fit < CATALOG[B][3][tier] * 104 // 100
    env(monkeypatch, B, fit)
    dram.check(opts(B, TIERS[tier]))
    env(monkeypatch, B, fit + 1)
    with expect_error(ValueError, "exceeded"):
        dram.check(opts(B, TIERS[tier]))


def test_the_message_names_every_item_and_the_way_out(monkeypatch):
    env(monkeypatch, 16, 30000)
    msg = refusal(opts(16, 131072))
    for word in (
        "pool",
        "slab",
        "block_map",
        "transient",
        "arena = 197 records",
        "other",
        "30000 pages",
        dram.ENV,
        dram.CHECK_ENV,
        dram.SLOTS_ENV,
    ):
        assert word in msg, word


def test_nothing_fits_says_so_instead_of_a_negative_page_count(monkeypatch, expect_error):
    env(monkeypatch, 16, 100, **{dram.ENV: 5 * GIB})
    with expect_error(ValueError, "no pool fits"):
        dram.check(opts(16, 16000))


def test_a_missing_budget_is_a_refusal(monkeypatch, expect_error):
    env(monkeypatch, 16, 24800)
    monkeypatch.delenv(dram.ENV)
    msg = refusal(opts(16, 16000))
    assert f"{dram.ENV} is not set" in msg
    assert (
        "26226144051" in msg and "26352845586" in msg and "21883932115" in msg
    )  # A-D5: the value to set is in the message
    monkeypatch.setenv(dram.ENV, "")
    with expect_error(ValueError, f"{dram.ENV} is not set"):
        dram.check(opts(16, 16000))


def test_the_check_follows_the_prefix_flag_and_its_own_off_switch(monkeypatch):
    monkeypatch.delenv("QWEN4_PREFIX_CACHE", raising=False)
    monkeypatch.delenv(dram.CHECK_ENV, raising=False)
    assert not dram.enabled()  # no cache, no arena
    monkeypatch.setenv("QWEN4_PREFIX_CACHE", "1")
    assert dram.enabled()  # on by default under the cache
    monkeypatch.setenv(dram.CHECK_ENV, "0")
    assert not dram.enabled()
    monkeypatch.setenv(dram.CHECK_ENV, "1")
    assert dram.enabled()
    for v in ("", "2", "false", "off", "no"):  # A-D6: only "0" is the off switch
        monkeypatch.setenv(dram.CHECK_ENV, v)
        assert dram.enabled(), v


def test_the_arena_is_the_slots_times_a_record_and_is_the_real_payload(monkeypatch):
    env(monkeypatch, 16, 24800)
    monkeypatch.delenv(dram.SLOTS_ENV, raising=False)
    assert dram.slots() == 197
    a = dram.usage(opts(16, 16000))["arena"]
    assert (
        a == 197 * 16_244_736 == 3_200_212_992 and abs(a / GIB - 2.980) < 0.001
    )  # the real payload of ``prepare``: 15.49 MiB x 197 (D's 3.0 GiB was the PREFIX_CACHE_PLAN figure with the QSA ring, 16,326,656 B)
    monkeypatch.setenv(dram.SLOTS_ENV, "400")
    assert dram.slots() == 400 and dram.usage(opts(16, 16000))["arena"] == 400 * 16_244_736


def test_more_records_make_a_tight_pool_overflow(monkeypatch, expect_error):
    env(monkeypatch, 8, CATALOG[8][3]["1M"])
    dram.check(opts(8, 1048576))
    monkeypatch.setenv(dram.SLOTS_ENV, "400")  # D 6.5: arena 400 costs +3.1 GiB, B=8 1M keeps only 17,027 pages
    with expect_error(ValueError, "arena"):
        dram.check(opts(8, 1048576))


def test_other_items_are_overridable_and_default_to_d_list(monkeypatch, expect_error):
    env(monkeypatch, 16, CATALOG[16][3]["1M"])
    assert dram.usage(opts(16, 1048576))["other"] == round(4.165 * GIB)
    monkeypatch.setenv(dram.OTHER_ENV, str(6 * GIB))
    assert dram.usage(opts(16, 1048576))["other"] == 6 * GIB
    with expect_error(ValueError, "exceeded"):
        dram.check(opts(16, 1048576))


def test_a_budget_equal_to_the_sum_of_every_item_holds_and_one_byte_less_does_not(monkeypatch, expect_error):
    env(monkeypatch, 16, 20000)
    ctx, users = 16000 + 128, 8
    s = QsaShape(
        2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, ctx
    )  # the items from the allocating code, not from dram_budget
    total = (
        20000 * 11 * PAGE * 512
        + 11 * s.index_bytes
        + 32 * s.block_rows * 4
        + 32 * users * s.block_rows * 2
        + 2 * 32 * s.block_rows * 2
        + 197 * 16_244_736
        + round(4.165 * GIB)
    )
    monkeypatch.setenv(dram.ENV, str(total))
    dram.check(opts(16, 16000))
    monkeypatch.setenv(dram.ENV, str(total - 1))
    with expect_error(ValueError, "exceeded by 0.000 GiB"):
        dram.check(opts(16, 16000))


def test_the_row_bytes_follow_the_pool_format(monkeypatch):
    env(monkeypatch, 8, 1000)
    monkeypatch.delenv(dram.ROW_ENV)
    assert dram.usage(opts(8, 16000))["page_bytes"] == 11 * PAGE * 1024  # bf16 plain
    monkeypatch.setenv("QWEN4_QSA_KSPLIT", "1")
    assert dram.usage(opts(8, 16000))["page_bytes"] == 11 * PAGE * 1088  # bf16 K-split
    monkeypatch.setenv(dram.ROW_ENV, "576")
    assert dram.usage(opts(8, 16000))["page_bytes"] == 11 * PAGE * 576  # F1 K-split


def test_the_pool_users_follow_the_live_lanes_lever(monkeypatch):
    env(monkeypatch, 8, 1000)
    live = dram.usage(opts(8, 16000))["slab"]
    monkeypatch.setenv("QWEN4_QSA_LIVE_LANES", "0")  # the chain keeps 8 pool users instead of 4: twice the slab
    assert dram.usage(opts(8, 16000))["slab"] == 2 * live


# ------------------------------------------------------------------------------------------------------------------------ the formulas are the code's


def test_the_item_formulas_are_the_allocating_code(monkeypatch):
    env(monkeypatch, 16, None)
    o = opts(16, 16000 + 128 - 128)
    u = dram.usage(o)
    ctx, users = 16000 + 128, 8
    s = QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, ctx)
    assert u["slab"] == dram.LAYERS * s.index_bytes  # index cache + raw-key ring of every layer
    assert s.kv_bytes == users * ctx * dram.PLAIN_ROW  # bf16 [v | k] rows
    assert u["block_map"] == 32 * s.block_rows * 4  # BlockMapTable: 32 rows x block_rows fp32
    assert u["transient"] == 32 * users * s.block_rows * 2 + 2 * 32 * s.block_rows * 2


@pytest.mark.parametrize("B", sorted(CATALOG))
@pytest.mark.parametrize("pages", [None, 4321])
def test_the_pool_pages_are_the_paged_kv_the_model_builds(monkeypatch, B, pages):
    env(monkeypatch, B, pages)
    monkeypatch.delenv(pk.SHUFFLE_ENV, raising=False)
    monkeypatch.delenv(pk.MASK_ENV, raising=False)
    o = SimpleNamespace(
        mtp_lanes=True, mtp_k=1, mesh_chips=(0, 1, 2, 3), users=32, live=B, mtp_pair_users=None, context=16000
    )
    assert pk.from_options(o).n_pages == dram.usage(o)["pages"]


# ------------------------------------------------------------------------------------------------------------------------ the boot path


def boot(monkeypatch, **kw):
    cls = t.fresh(
        monkeypatch, QWEN4_PREFIX_CACHE="1", QWEN4_PAGED_KV="1", QWEN4_PREFIX_CACHE_LANE_BOUND_IDX="1"
    )  # W3-A1: the cache needs the paged index or the explicit lane-bound flag (these boots are about DRAM, not the index form)
    g = cls.initialize_vllm_model.__func__.__globals__
    for name in ("check_width_buckets", "check_context_admissible"):
        monkeypatch.setitem(g, name, lambda *a: None)
    monkeypatch.setattr("models.demos.blackhole.qwen4_35b_a3b.ttnn.server.levers.check_levers", lambda *a, **k: [])
    monkeypatch.setattr(cls, "_build", classmethod(lambda c, *a: "built"))
    env(monkeypatch, 8, 21000, **kw)
    return cls, SimpleNamespace(shape=(1, 4))


def test_boot_checks_the_batch_and_context_it_was_given(monkeypatch):
    cls, mesh = boot(monkeypatch)
    seen = []
    monkeypatch.setattr(dram, "check", seen.append)
    assert cls.initialize_vllm_model(None, mesh, 8, 15872) == "built"
    assert [(o.live, o.context) for o in seen] == [(8, 15872)]


def test_the_arena_the_server_builds_has_the_slots_the_check_counted(monkeypatch):
    cls = t.fresh(monkeypatch, QWEN4_PREFIX_CACHE="1")
    pg = pk.PagedKV(h=t.H, pool_users=t.POOL_USERS, ctx=t.CONTEXT + 128, pool_cls=t.SharedPairPool)
    model, driver = SimpleNamespace(paged=pg), SimpleNamespace(backend=SimpleNamespace(states=[]))
    monkeypatch.delenv(dram.SLOTS_ENV, raising=False)
    assert cls._make_prefix(model, driver, t.CONTEXT).arena.slots == dram.slots() == 197
    monkeypatch.setenv(dram.SLOTS_ENV, "5")
    assert cls._make_prefix(model, driver, t.CONTEXT).arena.slots == dram.slots() == 5


def test_boot_builds_when_the_budget_holds(monkeypatch):
    cls, mesh = boot(monkeypatch)
    assert cls.initialize_vllm_model(None, mesh, 8, 15872) == "built"


def test_boot_refuses_before_anything_is_built_when_it_does_not_hold(monkeypatch, expect_error):
    cls, mesh = boot(monkeypatch, **{dram.ENV: 10 * GIB})
    built = []
    monkeypatch.setattr(cls, "_build", classmethod(lambda c, *a: built.append(a)))
    with expect_error(ValueError, "exceeded"):
        cls.initialize_vllm_model(None, mesh, 8, 15872)
    assert built == []  # A-D3: refused BEFORE ``_build`` loads a weight
    monkeypatch.setenv(dram.ENV, str(100 * GIB))
    cls.initialize_vllm_model(None, mesh, 8, 15872)
    assert len(built) == 1


def test_boot_refuses_a_catalog_without_the_budget_and_the_switch_skips_it(monkeypatch, expect_error):
    cls, mesh = boot(monkeypatch)
    monkeypatch.delenv(dram.ENV)
    with expect_error(ValueError, f"{dram.ENV} is not set"):
        cls.initialize_vllm_model(None, mesh, 8, 15872)
    monkeypatch.setenv(dram.CHECK_ENV, "0")
    assert cls.initialize_vllm_model(None, mesh, 8, 15872) == "built"


def test_boot_without_the_cache_is_untouched(monkeypatch):
    cls, mesh = boot(monkeypatch, **{dram.ENV: 1})
    monkeypatch.delenv("QWEN4_PREFIX_CACHE")
    cls = t.fresh(monkeypatch)
    g = cls.initialize_vllm_model.__func__.__globals__
    for name in ("check_width_buckets", "check_context_admissible"):
        monkeypatch.setitem(g, name, lambda *a: None)
    monkeypatch.setattr(cls, "_build", classmethod(lambda c, *a: "built"))
    assert cls.initialize_vllm_model(None, mesh, 8, 15872) == "built"
