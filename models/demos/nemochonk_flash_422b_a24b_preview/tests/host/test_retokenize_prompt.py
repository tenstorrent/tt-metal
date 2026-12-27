# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from models.demos.nemochonk_flash_422b_a24b_preview.reference.golden import token_hash
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.retokenize_prompt import convert_prompt


class Tokenizer:
    def __init__(self, words):
        self.words = words

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return " ".join(self.words[i] for i in ids)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[self.words.index(w) for w in text.split()])


def test_long_performance_prompt_uses_flash_vocabulary():
    source = Tokenizer(["blue", "red", "yellow"])
    flash = Tokenizer(["yellow", "blue", "red"])
    result = convert_prompt([2, 1, 0], source, flash, 3, count=2)
    assert result["perf_only"] and result["n_prompt_tokens"] == 2
    assert result["token_ids"] == [0, 2]
    assert result["derived_from"]["flash_token_count"] == 3
    assert result["derived_from"]["token_ids_sha256"] == token_hash([0, 2])


def test_long_performance_prompt_rejects_bad_inputs(expect_error):
    source = Tokenizer(["blue", "red", "red"])
    flash = Tokenizer(["red", "blue"])
    with expect_error(ValueError, "round trip"):
        convert_prompt([2], source, flash, 2, count=1)
    with expect_error(ValueError, "need 2"):
        convert_prompt([1], source, flash, 2, count=2)
    with expect_error(ValueError, "outside"):
        convert_prompt([0], source, flash, 1, count=1)
    with expect_error(ValueError, "nonempty"):
        convert_prompt([], source, flash, 2, count=1)
