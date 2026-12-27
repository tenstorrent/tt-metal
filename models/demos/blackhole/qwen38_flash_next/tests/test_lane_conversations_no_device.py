# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host tests of a lane's conversation between its turns: which prompts go on from it, what an admission loads, prefills and
moves then, what drops it, and the lane a request gets.  Fakes only; no device."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_lanes_session as lanes_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_lanes

PROMPT = list(range(1000, 1700))  # its prefill's last pass starts at 640


class World:
    """A lanes session over a chain that records what it runs; a pass takes 128 rows.  A load is recorded with whether it
    copies the lane's caches back to the chain."""

    def __init__(self, monkeypatch, lanes=2):
        self.calls = calls = []
        monkeypatch.setattr(lanes_module.ttnn, "synchronize_device", lambda mesh: None)
        monkeypatch.setattr(lanes_module.ttnn, "event_synchronize", lambda event: calls.append(("wait", event)))
        monkeypatch.setattr(
            mtp_lanes,
            "import_lane_state",
            lambda model, verify, lane, **kw: calls.append(("import", lane, kw["kept_rows"], kw["position"])),
        )
        monkeypatch.setattr(
            mtp_lanes,
            "load_lane_carry",
            lambda model, verify, lane, carry, **kw: calls.append(
                ("load", lane, carry.lane, kw["position"], kw["caches"])
            ),
        )
        chain = SimpleNamespace(
            chunk_states_at=None,
            state="state",
            chunk_state="chunk",
            mtp=SimpleNamespace(alignment=SimpleNamespace(generic_state=SimpleNamespace(attention="qsa"))),
            loop_guard=nullcontext,
            read_token_row=lambda: 42,
            position=lambda: len(chat.committed),
            first_token_trace_id=None,  # an id: a prompt's first token comes from its last pass
            last_token_joins=lambda count, position: count > 1 and (position + count - 1) % 128 != 0,
            execute_first_token=lambda: calls.append(("first token",)),
            read_token_row_nonblocking=lambda: "read",
            record_event=lambda: "event",
            pending_value=lambda read: 43,
            mark_ple_fenced=lambda: None,
        )
        chat = SimpleNamespace(committed=[], ple_context=None, prefill_mode="chunked")

        def reset():
            chat.committed, chat.ple_context, chain.chunk_states_at = [], None, 0

        def prefill(suffix, *_):
            chat.committed = [*chat.committed, *suffix]
            chat.ple_context = tuple(chat.committed[-2:])

        def prefill_chunked(
            tokens, following, stop, vision, *, between_chunks, event_rows, at_boundary, after_last_row
        ):
            start = len(chat.committed)
            assert chain.chunk_states_at == start
            calls.append(("prefill", start, start + len(tokens)))
            boundary = (start + len(tokens) - 1) // 128 * 128
            if at_boundary is not None and boundary > start:
                at_boundary(boundary, (chat.committed + tokens)[boundary - 2 : boundary])
            prefill(tokens)
            assert (after_last_row is None) == (following is not None)
            if after_last_row is not None:
                after_last_row()
            return SimpleNamespace(
                stopped=None, timing=SimpleNamespace(alignment_steps=0, chunks=0, long_chunks=1, slabs=0)
            )

        chat.reset, chat._prefill, chat._prefill_chunked = reset, prefill, prefill_chunked
        chat.chunk_prefill_rows = lambda count: count
        self.session = session = lanes_module.Qwen38LanesSession(
            lanes=lanes, drafts=3, marker=lambda name: None, tower=lambda *a: (self.vision, {})
        )
        self.vision = SimpleNamespace(positions=SimpleNamespace(shift_at=lambda position: 0))
        session.session, session.chain, session.lane_chain, session.buckets = chat, chain, object(), (lanes,)
        session._transient_l1 = lambda action: None
        session.conversations = [None] * lanes
        session.carries = [
            SimpleNamespace(lane=lane, save=lambda state, chunk, lane=lane: calls.append(("save", lane)))
            for lane in range(lanes)
        ]

    def admit(self, lane, ids, images=None):
        self.calls.clear()
        ticket = SimpleNamespace(prompt_ids=ids, images=images, vision_positions=None)
        return self.session.admit(lane, ticket).prefill["reused_tokens"], list(self.calls)

    def lane_for(self, ids, free, images=None):
        return self.session.lane_for(SimpleNamespace(prompt_ids=ids, images=images), free)


def test_a_later_turn_goes_on_from_the_last_boundary_of_its_lane(monkeypatch) -> None:
    world = World(monkeypatch)
    assert world.admit(1, PROMPT) == (0, [("prefill", 0, 699), ("save", 1), ("import", 1, 0, 700)])
    turn = PROMPT[:-1] + [7] + list(range(40))  # the template closed the thinking block the last token opened
    assert world.admit(1, turn) == (
        640,
        [("load", 1, 1, 640, False), ("prefill", 640, 739), ("import", 1, 640, 740)],
    )
    # no pass met another at a later boundary: the carry stands at the first one, for the longer prompt
    kept = world.session.conversations[1]
    assert (kept.position, kept.prompt, kept.ple_context) == (640, tuple(turn), PROMPT[638:640])
    longer = turn + list(range(300))
    assert world.admit(1, longer) == (
        640,
        [("load", 1, 1, 640, False), ("prefill", 640, 1039), ("save", 1), ("import", 1, 640, 1040)],
    )
    assert world.session.conversations[1].position == 1024


def test_a_turn_after_another_lane_s_prompt_loads_its_rows_back(monkeypatch) -> None:
    """The chain's caches hold one prompt: only the turn that follows it there keeps them."""

    world = World(monkeypatch)
    world.admit(0, PROMPT)
    world.admit(1, [5] * 700)
    turn = PROMPT + list(range(40))
    assert world.admit(0, turn)[1][0] == ("load", 0, 0, 640, True)
    assert world.admit(0, turn + [1, 2])[1][0] == ("load", 0, 0, 640, False)
    world.admit(1, PROMPT[:5])  # a prompt that leaves no conversation overwrites them too
    assert world.admit(0, turn + [1, 2, 3])[1][0] == ("load", 0, 0, 640, True)


def test_the_first_token_comes_from_the_last_pass_that_holds_the_whole_prompt(monkeypatch) -> None:
    world = World(monkeypatch)
    chain = world.session.chain
    chain.first_token_trace_id = 7
    done = [("first token",), ("import", 0, 0, 700), ("wait", "event")]
    assert world.admit(0, PROMPT) == (0, [("prefill", 0, 700), ("save", 0), *done])
    ticket = SimpleNamespace(prompt_ids=PROMPT, images=None, vision_positions=None)
    admitted = world.session.admit(0, ticket)
    assert admitted.pending == 43 and admitted.prefill["forced_tokens"] == 0
    # with other lanes decoding, their pass runs between the prefill and the import
    world.calls.clear()
    world.session.admit(0, ticket, between=lambda name, rows, total: world.calls.append((name, rows)) or 0.0)
    assert world.calls[-4:] == [("first token",), ("wait", "event"), ("prefilled", 700), ("import", 0, 0, 700)]
    # a last token that would take one more pass, and an image prompt's, are forced
    for ids, images in ((PROMPT[:641], None), (PROMPT, ["image"])):
        world.calls.clear()
        admitted = world.session.admit(0, SimpleNamespace(prompt_ids=ids, images=images, vision_positions=None))
        assert admitted.pending == 42 and admitted.prefill["forced_tokens"] == 1
        assert ("prefill", 0, len(ids) - 1) in world.calls and ("first token",) not in world.calls


@pytest.mark.parametrize("changed", (0, 5, 641, 698))
def test_a_changed_token_prefills_the_whole_prompt(monkeypatch, changed) -> None:
    world = World(monkeypatch)
    world.admit(0, PROMPT)
    turn = PROMPT + list(range(40))
    turn[changed] = 3
    assert world.admit(0, turn) == (0, [("prefill", 0, 739), ("save", 0), ("import", 0, 0, 740)])


def test_the_same_or_a_shorter_prompt_and_another_lane_reuse_nothing(monkeypatch) -> None:
    world = World(monkeypatch)
    for lane, ids in ((0, PROMPT), (0, PROMPT[:-1]), (1, PROMPT + [1, 2])):
        world.admit(0, PROMPT)
        assert world.admit(lane, ids)[0] == 0


def test_a_short_prompt_or_an_image_prompt_ends_the_lane_s_conversation(monkeypatch) -> None:
    world = World(monkeypatch)
    for ids, images in ((PROMPT[:100], None), (PROMPT[:5], None), (PROMPT + list(range(40)), ["image"])):
        world.admit(0, PROMPT)
        assert world.session.conversations[0] is not None
        reused, calls = world.admit(0, ids, images)
        assert reused == 0 and ("save", 0) not in calls and world.session.conversations[0] is None
        assert world.admit(0, PROMPT + list(range(60)))[0] == 0


def test_a_failed_admission_leaves_no_conversation(monkeypatch, expect_error) -> None:
    world = World(monkeypatch)
    world.admit(0, PROMPT)
    world.session.chain.read_token_row = lambda: 1 / 0
    with expect_error(ZeroDivisionError):
        world.admit(0, PROMPT + [1, 2])
    assert world.session.conversations[0] is None


def test_a_request_gets_its_conversation_s_lane_else_the_one_that_costs_least(monkeypatch) -> None:
    world = World(monkeypatch, lanes=4)
    other = [5] * 700
    assert world.lane_for(PROMPT, [0, 1, 2, 3]) == 0
    world.admit(0, PROMPT)
    assert world.lane_for(PROMPT + [1, 2], [0, 1, 2, 3]) == 0
    assert world.lane_for(PROMPT + [1, 2], [1, 2, 3]) == 1  # its lane is busy
    assert world.lane_for(PROMPT + [1, 2], [0, 1], images=["image"]) == 1
    assert world.lane_for(other, [0, 1, 2, 3]) == 1
    for lane in (1, 2, 3):
        world.admit(lane, [lane] * 700)
    assert world.lane_for(other, [0, 1, 2, 3]) == 0  # served longest ago
    world.admit(0, PROMPT)
    assert world.lane_for(other, [0, 1, 2, 3]) == 1
    world.session.buckets = (2, 4)
    world.session.conversations[2] = None
    assert world.lane_for(other, [0, 1, 2, 3]) == 1  # the 2-lane width before a free wide lane
    assert world.lane_for(other, [2, 3]) == 2
