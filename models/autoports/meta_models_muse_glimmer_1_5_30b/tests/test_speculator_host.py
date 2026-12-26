# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculation through the adapter as the plugin drives it, over the checking stand-in: every request's text equals its plain text while
requests join, leave, are cut short, are sampled on the host, cross blocks and reach the end of the context."""
import hostonly  # noqa: F401
import numpy as np
import pytest
from plugin_sim import BLOCK, CONTEXT, Plugin, plain, schedule, words
from test_adapter_host import model  # noqa: F401


@pytest.fixture
def spec(monkeypatch):
    monkeypatch.setenv("MUSE_SPECULATE", "1")


@pytest.mark.parametrize("trial", range(6))
def test_text_is_the_plain_text(spec, model, trial):  # noqa: F811
    done = schedule(Plugin(model, 350), 400, trial)
    c = model.stats.c
    assert c["spec_cycles"] > 50 and c["spec_tokens"] > 1.5 * c["spec_users"], c
    for q in done:
        assert q["text"] == plain(model, q)


def test_the_end_of_the_context(spec, model):  # noqa: F811
    for n in (CONTEXT - 60, CONTEXT - 17, CONTEXT - 2):
        p = Plugin(model, 350)
        q = p.add(words(n, n), 5, limit=10**6)
        while p.live:
            p.step()
        assert len(q["text"]) >= CONTEXT and q["text"] == plain(model, q)


def test_coverage():
    from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.speculator import Coverage

    c, b = Coverage(100, BLOCK), np.arange(10, 60)
    c.fill(b, 0, 300)
    assert c.start(b, 300) == 0 and c.start(b, 310) == 310
    c.fill(b, 310, 330)  # ten positions decoded plainly
    assert c.start(b, 330) == 310
    c.fill(b, 330, 4000)
    assert c.start(b, 700) == 310 and c.start(b, 4000) == 4000 - 2048
    c.fill(b[20:], 0, 64)  # its block 0 is another text's block 20 now
    assert c.start(b, 22 * BLOCK) == 21 * BLOCK
