# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Near-context-limit admission regression for serving.check_scheduler --capacity."""

import random

import numpy as np

from ..tt.prefix import PromptCache


class Recurrence:
    """Track lengths at the model's live and saved positions without opening the mesh."""

    def __init__(self):
        self.live = [0] * 16
        self.saved = {}

    def prefill(self, tokens, pos, slot, table, *, restore, save, save_at):
        if restore:
            assert self.saved[restore] == pos
        elif pos:
            assert self.live[slot] == pos
        self.live[slot] = pos + len(tokens)
        if save:
            assert pos < save_at <= self.live[slot] and save_at % 128 == 0
            self.saved[save] = save_at


def check_capacity(scheduler, request, pages):
    # Only called inside check_scheduler's isolated CPU platform.
    import vllm_tt_plugin
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm_tt_plugin.platform import _install_prefix_hit_clip

    assert pages - 1 >= 8192 + 2 * 16
    _install_prefix_hit_clip()

    def simulate(name, inputs, arrivals, *, shared=False, prime=False):
        s = scheduler(3)
        assert s.scheduler_reserve_full_isl and s.policy.name == "FCFS"
        init_none_hash(sha256)
        cache = PromptCache(16, 128)
        vllm_tt_plugin.prefix_hit_clip = cache.claim
        model = Recurrence()
        occupied = {}
        free = list(range(16))
        histories = {}
        admitted, finished = {}, {}
        peak = peak_pages = cursor = 0
        for step in range(30000):
            while cursor < len(inputs) and arrivals[cursor] <= step:
                if prime and cursor > 0 and "0" not in finished:
                    break
                n, limit = inputs[cursor]
                row = request(cursor, n, limit, shared=shared)
                histories[row.request_id] = np.asarray(row.prompt_token_ids, dtype=np.int32)
                s.add_request(row)
                cursor += 1
            out = s.schedule()
            ids = []
            rows = list(out.num_scheduled_tokens)
            assert rows and not out.preempted_req_ids, (name, step, out.preempted_req_ids)
            peak = max(peak, len(s.running))
            peak_pages = max(peak_pages, pages - 1 - s.kv_cache_manager.block_pool.get_num_free_blocks())
            for key in rows:
                if key not in occupied:
                    occupied[key] = free.pop()
                    admitted[key] = step
                slot = occupied[key]
                req = s.requests[key]
                end = req.num_computed_tokens
                pos = end - out.num_scheduled_tokens[key]
                assert pos < end < 1048576
                length = len(histories[key])
                if end <= length:
                    cache.prefill(model, histories[key], length, pos, end, model.live[slot], slot, None)
                else:
                    assert model.live[slot] == pos and end == pos + 1
                    model.live[slot] = end
                ids.append([] if req.is_prefill_chunk else [2500 + int(key)])
            output = ModelRunnerOutput(
                req_ids=rows,
                req_id_to_index={key: i for i, key in enumerate(rows)},
                sampled_token_ids=ids,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            )
            s.update_from_output(out, output)
            for key in list(occupied):
                if key not in s.requests:
                    free.append(occupied.pop(key))
                    finished[key] = step
            if len(finished) == len(inputs):
                break
        else:
            raise AssertionError(f"{name} failed to drain")
        assert peak <= 16
        if shared:
            assert cache.hits == len(inputs) - 1 and cache.saves == 1
            if inputs[0][1] == 128:
                assert peak == 16
        if len(inputs) == 33:
            assert all(admitted[str(i)] >= admitted["16"] for i in range(17, 33))
            prior = sum(finished[str(i)] < admitted["16"] for i in range(16))
            print(name, "wait", admitted["16"] - arrivals[16], "prior finished", prior)
        print(name, "steps", step + 1, "peak active", peak, "peak pages", peak_pages, cache.stats(), flush=True)

    try:
        for name, (n, limit), shared, prime in (
            ("distinct", (1048448, 128), False, False),
            ("identical", (1048448, 128), True, False),
            ("primed", (1048448, 128), True, True),
            ("last", (1048575, 1), True, True),
        ):
            count = 16 + int(prime)
            simulate(name, [(n, limit)] * count, [0] * count, shared=shared, prime=prime)
        for workload, low, high, shortest, longest in (
            ("ragged", 128, 65537, 128, 1025),
            ("pressure", 44000, 68000, 64, 769),
            ("long decode", 128, 2049, 128, 8193),
        ):
            for seed in (2601, 2602, 2603):
                rng = random.Random(seed)
                lengths = [(rng.randrange(low, high), rng.randrange(shortest, longest)) for _ in range(16)]
                lengths.append((1048448, 128))
                lengths.extend((rng.randrange(128, 24577), rng.randrange(32, 257)) for _ in range(16))
                arrival = [0] * 16 + [rng.randrange(5, 65)]
                for _ in range(16):
                    arrival.append(arrival[-1] + rng.randrange(1, 86))
                simulate(f"{workload} {seed}", lengths, arrival)
    finally:
        del vllm_tt_plugin.prefix_hit_clip
