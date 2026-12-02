# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for device-RAM page-table parking, cache hit rate, and TTFT (device hit vs host hit)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from models.experimental.deepseek_v4_flash.tt.decode.paged_cache import (
    ZERO_BLOCK,
    PagedGroup,
    PagedKVManager,
)
from models.experimental.deepseek_v41_flash.demo.server import (
    _DeviceParkedConversation,
    _SlotReuse,
    _V41SlotPool,
)
from models.experimental.deepseek_v4_flash.demo.server import _HostConversation


def test_paged_kv_detach_attach_and_free():
    groups = {
        "g0": PagedGroup(layer_type="g0", block_size=32, sliding_window=32, max_seq=256, compress_rate=2),
    }
    mgr = PagedKVManager(groups, pool_blocks={"g0": 10})

    sid0 = mgr.open_session()
    mgr.ensure_capacity(sid0, pos=128)  # allocates compressed blocks
    free_after_alloc = mgr.pools["g0"].free_blocks
    orig_row = list(mgr._sessions[sid0].rows["g0"])

    # Detach page-table rows: blocks stay allocated in pool, session row tail is cleared.
    detached = mgr.detach_session_rows(sid0)
    assert mgr.pools["g0"].free_blocks == free_after_alloc
    ring_blocks = groups["g0"].ring_blocks
    comp_blocks = groups["g0"].compressed_blocks
    assert mgr._sessions[sid0].rows["g0"][ring_blocks:] == [ZERO_BLOCK] * comp_blocks

    # Re-attach to another session and verify exact restoration.
    sid1 = mgr.open_session()
    free_after_open1 = mgr.pools["g0"].free_blocks
    mgr.attach_session_rows(sid1, detached)
    assert mgr._sessions[sid1].rows["g0"][ring_blocks:] == orig_row[ring_blocks:]

    # Freeing detached rows returns blocks to the pool.
    mgr.detach_session_rows(sid1)
    mgr.free_detached_rows(detached)
    assert mgr.pools["g0"].free_blocks == free_after_open1 + sum(1 for b in orig_row[ring_blocks:] if b != ZERO_BLOCK)


class _FakeModel:
    def __init__(self, device_reload_s: float = 0.002, host_restore_s: float = 0.020):
        self.device_reload_s = device_reload_s
        self.host_restore_s = host_restore_s
        self.config = SimpleNamespace(vocab_size=1000)
        self._session_pos = {0: 64, 1: 64}
        self.freed = []

    def evict_session_to_device_park(self, sid: int):
        self._session_pos[sid] = 0
        return SimpleNamespace(pos=64, rows={"g0": [1, 2]})

    def reload_session_from_device_park(self, sid: int, snapshot):
        self._session_pos[sid] = snapshot.pos
        time.sleep(self.device_reload_s)

    def export_device_park(self, snapshot):
        self.freed.append(snapshot)
        return SimpleNamespace(pos=snapshot.pos, nbytes=1024)

    def free_device_park(self, snapshot):
        self.freed.append(snapshot)

    def reset_session(self, sid: int):
        self._session_pos[sid] = 0

    def import_session(self, sid: int, snapshot):
        self._session_pos[sid] = snapshot.pos
        time.sleep(self.host_restore_s)


def _make_user(sid: int, messages: list[dict], pos: int = 64):
    return SimpleNamespace(
        sid=sid,
        messages=list(messages),
        tokens=list(range(pos)),
        marks=[],
        pending_id=None,
        _next_render=len(messages),
        thinking_mode=None,
        reasoning_effort=None,
        system_prompt=None,
        pos=pos,
    )


class _FakeBaseScheduler:
    def __init__(self):
        pass

    def _offload(self, slot: int, owner: str | None) -> None:
        pool = self.server.pool
        user = self.engine.users[slot]
        pool.store(
            _HostConversation(
                owner=owner,
                messages=list(user.messages),
                tokens=list(user.tokens),
                marks=list(user.marks),
                pending_id=user.pending_id,
                next_render=user._next_render,
                thinking_mode=user.thinking_mode,
                reasoning_effort=user.reasoning_effort,
                system_prompt=user.system_prompt,
                snapshot=SimpleNamespace(pos=user.pos, nbytes=1024),
                stored_at=pool._used_at[slot],
            )
        )

    def _pool_summary(self) -> str:
        return f"tokens_left={self.engine.tokens_left()}"


class _FakeScheduler(_SlotReuse, _FakeBaseScheduler):
    def __init__(self, server, engine):
        self.server = server
        self.engine = engine
        self._cut_short = set()
        super().__init__()

    def _restore(self, user, turn) -> bool:
        if isinstance(turn.restore, _DeviceParkedConversation):
            return super()._restore(user, turn)
        if isinstance(turn.restore, _HostConversation):
            self.engine.model.import_session(user.sid, turn.restore.snapshot)
            user.pos = turn.restore.snapshot.pos
            user.messages = list(turn.restore.messages)
            return True
        return False


def test_device_park_hit_rate_and_ttft():
    model = _FakeModel(device_reload_s=0.002, host_restore_s=0.020)
    conv_a = [{"role": "user", "content": "hello A"}]
    conv_b = [{"role": "user", "content": "hello B"}]
    users = [_make_user(0, conv_a, pos=64), _make_user(1, conv_b, pos=64)]
    for u in users:
        u.reset = lambda u=u: setattr(u, "pos", 0)
    engine = SimpleNamespace(model=model, users=users, tokens_left=lambda: 1000)

    pool = _V41SlotPool(engine, host_users=4, host_bytes=1 << 30, max_running=2, idle_timeout=300.0)
    server = SimpleNamespace(pool=pool, prefiller=None, thinking_mode=None, reasoning_effort=None)
    sched = _FakeScheduler(server, engine)

    # All slots full, idle_timeout not reached, but page table has space: acquire takes oldest slot.
    pool._used_at[0] = time.time() - 5.0
    pool._used_at[1] = time.time() - 1.0
    lease = pool.acquire("user_c", [{"role": "user", "content": "hello C"}])
    assert lease.slot == 0
    sched._offload(lease.slot, lease.previous)
    users[0].messages = [{"role": "user", "content": "hello C"}]
    users[0].pos = 16
    pool.release(0)
    assert len(pool.device_parked) == 1
    assert len(pool.host) == 0

    # Measure device-park cache hit rate and time to first output token (TTFT).
    device_hits = 0
    host_hits = 0
    total_queries = 4
    device_ttft = []
    host_ttft = []

    for idx in range(2):
        lease = pool.acquire("user_a", conv_a + [{"role": "user", "content": f"follow-up {idx}"}])
        assert isinstance(lease.restore, _DeviceParkedConversation)
        device_hits += 1
        t0 = time.perf_counter()
        turn = SimpleNamespace(slot=lease.slot, user_key="user_a", restore=lease.restore, cancelled=threading.Event())
        assert sched._restore(users[lease.slot], turn)
        device_ttft.append(time.perf_counter() - t0)
        pool.release(lease.slot)
        # Re-park for next iteration.
        sched._offload(lease.slot, "user_a")
        users[lease.slot].messages = [{"role": "user", "content": "other user"}]
        users[lease.slot].pos = 16

    # Now simulate host-RAM cache hits for comparison.
    for idx in range(2):
        host_conv = _HostConversation(
            owner="user_h",
            messages=conv_b,
            tokens=list(range(64)),
            marks=[],
            pending_id=None,
            next_render=1,
            thinking_mode=None,
            reasoning_effort=None,
            system_prompt=None,
            snapshot=SimpleNamespace(pos=64, nbytes=1024),
            stored_at=time.time(),
        )
        host_hits += 1
        t0 = time.perf_counter()
        turn = SimpleNamespace(slot=1, user_key="user_h", restore=host_conv, cancelled=threading.Event())
        assert sched._restore(users[1], turn)
        host_ttft.append(time.perf_counter() - t0)

    hit_rate = (device_hits + host_hits) / total_queries
    avg_device_ttft_ms = (sum(device_ttft) / len(device_ttft)) * 1000
    avg_host_ttft_ms = (sum(host_ttft) / len(host_ttft)) * 1000

    assert hit_rate == 1.0
    assert avg_device_ttft_ms < avg_host_ttft_ms
    print(
        f"cache_hit_rate={hit_rate:.2%}, "
        f"device_hit_ttft={avg_device_ttft_ms:.2f}ms, "
        f"host_hit_ttft={avg_host_ttft_ms:.2f}ms"
    )


def test_evict_oldest_to_host_only_when_pool_full():
    model = _FakeModel()
    users = [
        _make_user(0, [{"role": "user", "content": "u0"}], pos=64),
        _make_user(1, [{"role": "user", "content": "u1"}], pos=64),
    ]
    for u in users:
        u.reset = lambda u=u: setattr(u, "pos", 0)
    free_tokens = [0]
    engine = SimpleNamespace(model=model, users=users, tokens_left=lambda: free_tokens[0])

    pool = _V41SlotPool(engine, host_users=4, host_bytes=1 << 30, max_running=2, idle_timeout=0.0)
    pool.owner = ["u0", "u1"]
    pool._used_at = [50.0, 100.0]
    pool.device_parked.append(
        _DeviceParkedConversation(
            owner="u_oldest",
            messages=[{"role": "user", "content": "oldest"}],
            tokens=list(range(64)),
            marks=[],
            pending_id=None,
            next_render=1,
            thinking_mode=None,
            reasoning_effort=None,
            system_prompt=None,
            snapshot=SimpleNamespace(pos=64, rows={"g0": [3]}),
            used_at=10.0,
        )
    )
    server = SimpleNamespace(pool=pool, prefiller=None, thinking_mode=None, reasoning_effort=None)
    sched = _FakeScheduler(server, engine)

    def tokens_left_with_eviction():
        return free_tokens[0]

    # When pool is full (tokens_left == 0), _make_room evicts oldest user (u_oldest) to host RAM first.
    orig_export = model.export_device_park

    def export_and_free(snap):
        free_tokens[0] += 64
        return orig_export(snap)

    model.export_device_park = export_and_free
    sched._make_room(64, keep=1)
    assert len(pool.device_parked) == 0
    assert [c.owner for c in pool.host] == ["u_oldest"]

    # If still short, next oldest parked slot (slot 0 at used_at=50.0, skipping keep=1) goes to host RAM.
    free_tokens[0] = 0
    orig_reset = users[0].reset

    def reset_and_free():
        free_tokens[0] += 64
        orig_reset()

    users[0].reset = reset_and_free
    sched._make_room(64, keep=1)
    assert [c.owner for c in pool.host] == ["u_oldest", "u0"]


def test_parse_args_persistent_moe_batch_rows_per_instance(monkeypatch):
    """The default server is the persistent MoE: a session per B=4 batch row on each instance (DSpark under light
    load, batch steps under heavy load), not one pipeline of users. The rows are the server's, not a flag."""
    from models.experimental.deepseek_v41_flash.demo.server import (
        _DECODE_BATCH_ROWS,
        _INSTANCES,
        _MAX_CONTEXT,
        _PERSISTENT_TOTAL_CONTEXT,
        parse_args,
    )

    monkeypatch.delenv("DEEPSEEK_V41_DECODE_BATCH", raising=False)
    args = parse_args([])
    assert args.persistent_moe and args.dspark and args.rust_host
    assert args.instances == _INSTANCES
    assert args.decode_batch == _DECODE_BATCH_ROWS
    assert args.num_users == _DECODE_BATCH_ROWS
    assert args.max_running == _DECODE_BATCH_ROWS
    assert args.max_context == _MAX_CONTEXT
    assert args.total_context == max(_PERSISTENT_TOTAL_CONTEXT, _DECODE_BATCH_ROWS * _MAX_CONTEXT)


def test_parse_args_persistent_moe_one_session_without_batch_rows(monkeypatch):
    """DEEPSEEK_V41_DECODE_BATCH=0 (and one instance, whose drafter takes row 3) keep DSpark's one session per
    instance."""
    from models.experimental.deepseek_v41_flash.demo.server import parse_args

    monkeypatch.setenv("DEEPSEEK_V41_DECODE_BATCH", "0")
    args = parse_args([])
    assert args.dspark and args.decode_batch == 0 and args.num_users == 1 and args.max_running == 1
    monkeypatch.delenv("DEEPSEEK_V41_DECODE_BATCH")
    args = parse_args(["--instances", "1"])
    assert args.dspark and args.decode_batch == 0 and args.num_users == 1


def test_parse_args_pipeline_256_slots_keeps_kv_pool_size():
    from models.experimental.deepseek_v41_flash.demo.server import parse_args

    args = parse_args(["--no-persistent-moe"])
    assert args.instances == 1
    assert args.num_users == 256
    assert args.total_context == 40 * 204800


class _PrefixModel:
    """A model whose prefix snapshots stay "on device": the pools hold ``free`` tokens, a snapshot ``held``."""

    def __init__(self, free: int):
        self.config = SimpleNamespace(vocab_size=1000)
        self.free, self.calls = free, []

    def capture_device_prefix(self, sid):
        self.calls.append(("capture", sid))
        return SimpleNamespace(pos=self.pos, nbytes=8, held=self.pos)

    def import_device_prefix(self, sid, snapshot):
        self.calls.append(("import", sid, snapshot.pos))

    def free_device_park(self, snapshot):
        self.calls.append(("free", snapshot.pos))

    def export_device_park(self, snapshot):
        self.calls.append(("export", snapshot.pos))
        self.free += snapshot.held
        return SimpleNamespace(pos=snapshot.pos, nbytes=8)

    def reset_session(self, sid):
        self.calls.append(("reset", sid))


def _prefix_scheduler(model, users):
    from collections import deque

    from models.experimental.deepseek_v4_flash.demo.server import _PrefixCache
    from models.experimental.deepseek_v41_flash.demo.server import _DevicePrefixCache, _V41Scheduler

    scheduler = _V41Scheduler.__new__(_V41Scheduler)
    scheduler._posted, scheduler._inflight = deque(), deque()
    scheduler._device_prefixes = _DevicePrefixCache()
    pool = SimpleNamespace(
        _cv=threading.Condition(), device_parked=[], _busy=[True] * len(users), _closing=False, _used_at=[0.0]
    )
    scheduler.server = SimpleNamespace(prefix_cache=_PrefixCache(1 << 20), prefiller=None, pool=pool)
    scheduler.engine = SimpleNamespace(model=model, users=users, tokens_left=lambda: model.free)
    return scheduler


def test_prefix_capture_stays_on_device_and_a_hit_shares_it():
    from models.experimental.deepseek_v4_flash.demo.server import _Turn

    model = _PrefixModel(free=1 << 20)
    user = SimpleNamespace(pos=4, sid=0, tokens=[10, 11, 12, 13], index=0)
    other = SimpleNamespace(pos=0, sid=1, tokens=[], index=1)
    scheduler = _prefix_scheduler(model, [user, other])
    model.pos = 4
    scheduler._capture_prefix(user)
    assert len(scheduler._device_prefixes) == 1 and len(scheduler.server.prefix_cache) == 0
    scheduler._capture_prefix(user)  # the same prefix again replaces (and frees) the first snapshot
    assert model.calls == [("capture", 0), ("capture", 0), ("free", 4)]

    turn = _Turn("bob", 1, {"messages": [{"role": "user", "content": "hi"}]}, None, 8)
    turn.ids = [10, 11, 12, 13, 14, 15]
    assert scheduler._share_decoded_prefix(other, turn)
    assert model.calls[-1] == ("import", 1, 4)
    assert other.pos == 4 and other.tokens == [10, 11, 12, 13] and turn.ids == [14, 15]


def test_full_pools_move_the_least_recently_used_prefix_to_host():
    model = _PrefixModel(free=0)
    user = SimpleNamespace(pos=6, sid=0, tokens=[1, 2, 3, 4, 5, 6], index=0)
    scheduler = _prefix_scheduler(model, [user])
    model.pos = 6
    scheduler._capture_prefix(user)
    user.pos, user.tokens, model.pos = 3, [7, 8, 9], 3
    scheduler._capture_prefix(user)
    scheduler._make_room(5, keep=0)
    # The older prefix (6 tokens) went to host RAM, which freed enough; the newer one stays on device.
    assert ("export", 6) in model.calls and ("export", 3) not in model.calls
    assert len(scheduler._device_prefixes) == 1
    assert scheduler.server.prefix_cache.lookup([1, 2, 3, 4, 5, 6, 7], vocab=1000)[0] == 6
