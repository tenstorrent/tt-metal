# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host proof of the key store of K slots (``frames.key_slots_for`` / ``frames.pool_for`` / ``Store.start_tables``;
PrefillDecodeModel(key_slots=)): the fewest slots of the longest conversation that hold the pool, the pool that
"auto" solves together with them, and the tables: every (pool frame, layer) of a store of K slots is a shard of its
own inside the tensor, at the address ``locate`` gives a kernel. No device, no ttnn.
"""

from __future__ import annotations

import random

import pytest

from models.experimental.hy4_preview.fused.kv_store import frames as fr

MIB = 1 << 20
# the serving form at 78 layers: the latent pool has the MTP layer's slot, the keys are the 21 full-indexer layers'
LAT = fr.Kind("latent", 79, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
IDX = fr.Kind("index", 21, fr.INDEX.width, fr.INDEX.shard_bytes, 0)


def test_slots_for_a_pool():
    assert fr.key_slots_for(1, 128) == 1 and fr.key_slots_for(128, 128) == 1 and fr.key_slots_for(129, 128) == 2
    assert fr.key_slots_for(358, 128) == 3 and fr.key_slots_for(374, 96) == 4 and fr.key_slots_for(768, 96) == 8
    assert fr.key_slots_for(16, 4) == 4 and fr.key_slots_for(16, 128) == 1
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        fr.key_slots_for(769, 96)  # (more than 8 slots of the longest conversation: no table could reach the rest)
    for _ in range(2000):
        # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
        # bearer:disable python_lang_weak_random
        cap, pool = random.randint(1, 128), random.randint(1, 1024)
        if pool > 8 * cap:
            continue
        k = fr.key_slots_for(pool, cap)
        assert (k - 1) * cap < pool <= k * cap


def test_pool_for_given_slots_is_todays_rule():
    """slots=8: the rule PrefillDecodeModel has without the switch: the key store first, the rest in latent frames,
    at most the key store's frames."""
    for _ in range(2000):
        # bearer:disable python_lang_weak_random
        cap = random.choice([4, 32, 64, 96, 128])
        # bearer:disable python_lang_weak_random
        room = random.randint(0, 16_000) * MIB
        want = min((room - 8 * cap * IDX.frame_bytes_per_chip) // LAT.frame_bytes_per_chip, 8 * cap)
        assert fr.pool_for(room, LAT, IDX, cap, slots=8) == (max(want, 0), 8)


def test_pool_for_auto_is_the_best_of_every_slot_count():
    for _ in range(3000):
        # bearer:disable python_lang_weak_random
        cap = random.choice([1, 2, 4, 32, 64, 96, 128])
        # bearer:disable python_lang_weak_random
        room = random.randint(0, 16_000) * MIB
        pool, k = fr.pool_for(room, LAT, IDX, cap)
        every = {s: fr.pool_for(room, LAT, IDX, cap, slots=s)[0] for s in range(1, 9)}
        assert pool == max(every.values()) and every[k] == pool
        assert all(every[s] < pool for s in range(1, k)), (every, k)  # (the fewest slots among equals)
        if pool:
            assert k == fr.key_slots_for(pool, cap)  # (no slot without a pool frame)
            # the two stores fit the room
            used = pool * LAT.frame_bytes_per_chip + fr.Store(IDX, k, cap).bytes_per_chip()
            assert used <= room
            assert pool >= every[8]  # (never fewer frames than with 8 slots)


def test_the_serving_form_at_one_million():
    """The arithmetic of the plan (figures of record: 374 frames beside 8 x 96 key frames at 786,432 positions):
    the same room less the workbench's growth holds about 358 frames at 1,048,576 with 3 slots, 325 with 8."""
    today = 374 * LAT.frame_bytes_per_chip + fr.Store(IDX, 8, 96).bytes_per_chip()
    assert fr.pool_for(today, LAT, IDX, 96, slots=8) == (374, 8)
    assert fr.pool_for(today, LAT, IDX, 96) == (388, 5)  # (the switch alone, the longest conversation as it is)
    # (the workbench with the stack's MTP level: 79 layer slots and 22 index slots a position)
    bench = (
        lambda positions: positions
        * (79 * fr.LATENT.shard_bytes + 22 * fr.INDEX.shard_bytes)
        * fr.BANKS
        // fr.FRAME_TOKENS
    )
    grown = bench(1_048_576) - bench(786_432)
    assert grown == 480_116_736
    room = today - grown
    pool, k = fr.pool_for(room, LAT, IDX, 128)
    assert k == 3 and 350 <= pool <= 362, (pool, k)
    assert fr.pool_for(room, LAT, IDX, 128, slots=8)[0] < pool - 30
    assert fr.Store(IDX, 3, 128).bytes_per_chip() == 384 * IDX.frame_bytes_per_chip


@pytest.mark.parametrize("slots, cap", [(1, 128), (3, 128), (4, 4), (2, 96), (8, 96), (5, 7)])
def test_every_frame_of_k_slots_is_a_shard_of_its_own(slots, cap):
    store = fr.Store(IDX, slots, cap)
    g = store.geometry
    assert g == fr.Geometry.contiguous(IDX, cap)  # (what the scan and the key append are built with: K is not in it)
    per_bank = slots * IDX.layers * cap * IDX.shard_bytes
    assert store.tensor_shape() == (slots * IDX.layers, 1, cap * fr.FRAME_ROWS, IDX.width)
    assert store.bytes_per_chip() == per_bank * fr.BANKS
    seen = set()
    for f in range(store.frames):
        base = store.base(f)
        for layer in range(IDX.layers):
            at = base + g.slot_bytes(layer)
            assert at % IDX.shard_bytes == 0 and 0 <= at < per_bank, (f, layer, at, per_bank)
            seen.add(at)
            # the tensor is slot-major: slot = store slot x layers + layer, the frame's shard inside it
            assert fr.slot_of_shard(g, at // IDX.shard_bytes, slots) == ((f // cap) * IDX.layers + layer, f % cap)
    assert len(seen) == store.frames * IDX.layers == per_bank // IDX.shard_bytes  # (a bijection: nothing unused)
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        store.base(store.frames)


@pytest.mark.parametrize("slots, cap", [(3, 128), (4, 4), (1, 128), (8, 96)])
def test_tables_of_k_slots(slots, cap):
    store = fr.Store(IDX, slots, cap)
    # the start: row r on pool frame r alone (a frame-major pool's identity tables; a row beyond slot K - 1 has no
    # slot of its own)
    start = store.start_tables(8)
    for r, table in enumerate(start):
        assert len(table) == fr.TABLE_FRAMES and table[0] == store.base(r)
        assert all(v == fr.UNMAPPED for v in table[1:])
    assert len({t[0] for t in start}) == 8
    # a conversation of the longest length whose frames lie in every slot, in any order
    rng = random.Random(slots * 1000 + cap)
    # bearer:disable python_lang_weak_random
    ids = rng.sample(range(store.frames), min(cap, store.frames))
    table = store.table(ids)
    assert all(v == fr.UNMAPPED for v in table[len(ids) :])
    for layer in (0, IDX.layers - 1):
        for k, f in enumerate(ids):
            for bank in range(fr.BANKS):
                row = (k * fr.BANKS + bank) * fr.SHARD_ROWS  # (the bank's one shard of the conversation's frame k)
                got_bank, offset = fr.locate(table, store.geometry.slot_bytes(layer), row + 5, 0)
                want = ((f // cap) * IDX.layers * cap + f % cap + layer * cap) * IDX.shard_bytes
                assert (got_bank, offset) == (bank, want)
                assert fr.stream_block(table, store.geometry.slot_bytes(layer), bank, k) == want
    # with 8 slots the start of a slot-major store stays the identity (the form without the switch)
    if slots == 8:
        assert store.table(store.frames_of_slot(3))[:cap] == store.geometry.identity_table(3)[:cap]
