# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no ttnn): the chunk scalar table's word packing (tt/chunk_scalars.pack), pone perf-trace."""

import importlib.util
import os

_P = os.path.join(os.path.dirname(__file__), "..", "tt", "chunk_scalars.py")
_spec = importlib.util.spec_from_file_location("chunk_scalars", _P)
CS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CS)


def test_word_map_is_p_range_and_unique():
    idx = list(CS.P_WORDS.values())
    assert len(idx) == len(set(idx))
    assert all(0 <= i < CS.STORE_FIRST for i in idx)


def test_pack_places_named_values_and_store_words():
    w = CS.pack({"start": 131072, "end": 136192, "chunk": 5120, "kv_len_src20": 136192}, [7] * 32)
    assert len(w) == CS.WORDS
    assert w[CS.P_WORDS["start"]] == 131072 and w[CS.P_WORDS["end"]] == 136192 and w[CS.P_WORDS["chunk"]] == 5120
    assert w[CS.P_WORDS["kv_len_src20"]] == 136192
    assert w[CS.STORE_FIRST :] == [7] * 32
    assert w[CS.P_WORDS["slot"]] == 0


def test_pack_refuses_unknown_names_bad_values_and_bad_store_length(expect_error):
    with expect_error(KeyError, "not in the v0 word map"):
        CS.pack({"nope": 1})
    with expect_error(ValueError, "is not a uint32"):
        CS.pack({"start": -1})
    with expect_error(ValueError, "is not a uint32"):
        CS.pack({"start": 1 << 32})
    with expect_error(ValueError, "store words"):
        CS.pack({}, [0] * 31)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("PONE_P_TRACE", raising=False)
    assert not CS.on()
    monkeypatch.setenv("PONE_P_TRACE", "1")
    assert CS.on()
