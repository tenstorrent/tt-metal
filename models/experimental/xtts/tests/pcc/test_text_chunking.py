# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from models.experimental.xtts.config import CHUNKING
from models.experimental.xtts.demo import xtts_demo


@pytest.mark.parametrize(
    "lang, phrase, punctuation",
    [
        ("zh-cn", "欢迎来到这里", "。"),
        ("zh-cn", "欢迎来到这里", "，"),
        ("zh-cn", "欢迎来到这里", ""),
        ("ja", "ここへようこそ", "。"),
        ("ja", "ここへようこそ", "、"),
        ("ja", "ここへようこそ", ""),
    ],
)
def test_unspaced_cjk_text_fits_chunk_budget(monkeypatch, lang, phrase, punctuation):
    def preprocess_text(text, lang):
        return SimpleNamespace(shape=(1, len(text) + 1))

    monkeypatch.setattr(xtts_demo, "preprocess_text", preprocess_text)
    first = phrase * 9 + punctuation
    second = phrase * 9

    chunks = xtts_demo._split_into_chunks(first + second, lang)

    assert len(chunks) > 1
    assert "".join(chunks) == first + second
    assert all((len(chunk) + 1) * CHUNKING.codes_per_id <= CHUNKING.max_chunk_codes for chunk in chunks)
    if punctuation:
        assert chunks == [first, second]
