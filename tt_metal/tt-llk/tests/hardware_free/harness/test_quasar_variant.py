# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``TT_METAL_QUASAR_VARIANT`` is checked against the Quasar tree of ``LLK_HOME``.

An installed harness has no tt-llk tree around it, so the variant directories
are those of the tree being tested, and a tree without Quasar must say so
rather than fail on the missing directory.
"""

from __future__ import annotations

import pytest
from helpers.chip_architecture import quasar_variant


@pytest.fixture
def llk_home(monkeypatch, tmp_path):
    (tmp_path / "tt_llk_quasar/arch/horizon").mkdir(parents=True)
    monkeypatch.setenv("LLK_HOME", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(
    "value, variant",
    [("", ""), ("quasar", ""), ("horizon", "horizon"), ("2.0.1", "horizon")],
)
def test_a_variant_of_llk_home_is_accepted(monkeypatch, llk_home, value, variant):
    monkeypatch.setenv("TT_METAL_QUASAR_VARIANT", value)

    assert quasar_variant() == variant


def test_an_unknown_variant_names_the_ones_llk_home_has(monkeypatch, llk_home):
    monkeypatch.setenv("TT_METAL_QUASAR_VARIANT", "trinity")

    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match=r"known variants: \['horizon'\]"
    ):
        quasar_variant()


def test_a_tree_without_quasar_has_no_variants(monkeypatch, tmp_path):
    """Not a FileNotFoundError from listing a directory that is not there."""
    monkeypatch.setenv("LLK_HOME", str(tmp_path))
    monkeypatch.setenv("TT_METAL_QUASAR_VARIANT", "horizon")

    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        ValueError, match=r"known variants: \[\]"
    ):
        quasar_variant()
