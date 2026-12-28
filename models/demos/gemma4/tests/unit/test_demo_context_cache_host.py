# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the long-context demo prompts are the same on the run that downloads the book and on the runs that read
it back from the cache (gutenberg.org serves CRLF line ends; Path.read_text returns LF). No device."""
import pytest
import requests

from models.demos.gemma4.demo import text_demo, text_demo_v2

URL = "https://www.gutenberg.org/cache/epub/84/pg84.txt"
CRLF_BOOK = "Letter 1\r\n\r\nTo Mrs. Saville, England.\r\nSt. Petersburgh, Dec. 11th, 17--\r\n\r\nYou will rejoice.\r\n"


class _Response:
    status_code = 200
    text = CRLF_BOOK

    def raise_for_status(self):
        pass


@pytest.fixture
def crlf_download(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: _Response())


def test_text_demo_context_same_on_download_and_cache(crlf_download, tmp_path, monkeypatch):
    monkeypatch.setattr(text_demo, "_CONTEXT_CACHE_DIR", str(tmp_path))
    downloaded = text_demo._load_and_cache_context(URL, max_chars=40)
    assert downloaded == text_demo._load_and_cache_context(URL, max_chars=40)
    assert "\r" not in downloaded


def test_text_demo_v2_context_same_on_download_and_cache(crlf_download, tmp_path):
    downloaded = text_demo_v2.load_and_cache_context(URL, tmp_path, max_length=40)
    assert downloaded == text_demo_v2.load_and_cache_context(URL, tmp_path, max_length=40)
    assert "\r" not in downloaded
