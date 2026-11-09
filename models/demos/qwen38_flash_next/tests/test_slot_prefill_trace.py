# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced passes of prefill_slots (split_trace.SlotPassTrace) on the Galaxy: bit-exact equal to the
eager prefill.

Two copies of test_slot_split_prefill's bounded random-weight stack on one mesh (128 tokens per pass): one prefills
eagerly, the other with trace_slot_prefill on. Both get the same calls in the same order, and after every call the
last-token logits of every new user and the whole slot state (KV and QSA caches, running block sums, every user's GDN
state and conv carry, the PLE histories and n-gram contexts) must be bit-identical. The eager model runs its whole
sequence first, so the traced model never compiles a program and its strict warm-key check holds.

Pass keys are (start, length, columns taking part). The calls:
1. slots 6 (column 2) and 9 (column 1), 300 and 170 tokens: eager on the traced model (its keys are new to it);
   mixed lengths: the third pass has column 2 only, and every pass has waiting rows (the other rows of a column);
2. the same slots again (reused), 290 and 140 tokens: the same keys, eager + capture;
3. the same slots, 310 and 200 tokens: every pass replays (other lengths, other prompt ends);
4. new slots 14 (column 2) and 1 (column 1) while 6 and 9 stay live (they must not move), 250 and 260 tokens: the
   first two passes replay, the third (column 1 only) is a new key, captured after;
5. slots 14 and 1 again, 200 and 300 tokens: every pass replays.
Hardware only (sparse_sdpa).
"""

import pytest
import torch

from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_slot_split_prefill import _model
from models.demos.qwen38_flash_next.tests.test_split_trace import _state
from models.demos.qwen38_flash_next.tt.decoder_layer import gdn_row_prefill
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

CALLS = [
    ({6: 300, 9: 170}, 0),
    ({6: 290, 9: 140}, 0),
    ({6: 310, 9: 200}, 3),
    ({14: 250, 1: 260}, 2),
    ({14: 200, 1: 300}, 3),
]  # (slot: prompt length, passes expected to replay)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.skipif(not gdn_row_prefill(), reason="tracing needs the row GDN pass (TT_QWEN38_GDN_ROW_PREFILL)")
def test_traced_slot_prefill_equals_eager(mesh_device):
    eager, _, cfg = _model(mesh_device)
    traced, _, _ = _model(mesh_device)
    eager.trace_slot_prefill, traced.trace_slot_prefill = False, True
    g = torch.Generator().manual_seed(21)
    prompts = [
        {s: torch.randint(0, cfg.vocab_size, (n,), generator=g) for s, n in lengths.items()} for lengths, _ in CALLS
    ]

    expected = []
    for call in prompts:
        logits = eager.prefill_slots(call)
        expected.append((logits, _state(eager, mesh_device)))

    replays = 0
    for k, (call, (_, replay_expected), (logits_e, state_e)) in enumerate(zip(prompts, CALLS, expected)):
        logits_t = traced.prefill_slots(call)
        events = traced.slot_trace.events()
        replayed, replays = events["replays"] - replays, events["replays"]
        print(f"call {k + 1}: {({s: p.numel() for s, p in call.items()})}: {replayed} pass(es) replayed, {events}")
        assert set(logits_t) == set(logits_e)
        for s in logits_e:
            assert torch.equal(logits_t[s], logits_e[s]), f"call {k + 1}: slot {s} logits differ from eager"
        state_t = _state(traced, mesh_device)
        different = [name for name in state_e if not torch.equal(state_t[name], state_e[name])]
        assert not different, f"call {k + 1}: state differs from the eager prefill: {different}"
        assert replayed == replay_expected, f"call {k + 1}: {replayed} passes replayed, expected {replay_expected}"
    assert traced.slot_trace.events()["captures"] == 4
    traced.slot_trace.release()
