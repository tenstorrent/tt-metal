# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check the origin of every reused physical KV page across multi-turn sessions."""

import json

from ..tt.prefix import PromptCache
from .check_capacity import Recurrence


def cases(folder):
    if folder is None:
        # Turn 0 completes page 1 in decode. Turn 1 recomputes it in prefill.
        # Their token hashes are identical. Turn 2 must reuse turn 1's page.
        prompt = [1001] * 200
        for count, expected in ((65, 0), (5, 128), (3, 256)):
            reply = [1002] * count
            yield {"task": "0", "prompt": prompt, "reply": reply}, expected
            prompt = prompt + reply + [1003, 1004]
        return
    with (folder / "teacher-plan.jsonl").open() as plan, (folder / "teacher-requests.jsonl").open() as logs:
        for raw, log in zip(plan, logs, strict=True):
            yield json.loads(raw), json.loads(log)["usage"]["prompt_tokens_details"]["cached_tokens"]


def audit(scheduler, folder):
    # Imported only by the TT-blocked check_scheduler CLI.
    import vllm_tt_plugin
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request
    from vllm_tt_plugin.platform import _install_prefix_hit_clip

    _install_prefix_hit_clip()
    init_none_hash(sha256)
    model = Recurrence()
    cache = PromptCache(16, 128)
    vllm_tt_plugin.prefix_hit_clip = cache.claim
    physical = {}
    prior_end = hits = turns = 0
    for case, expected in cases(folder):
        key = str(turns)
        turns += 1
        history = case["prompt"] + case["reply"]
        length = len(case["prompt"])
        params = SamplingParams(max_tokens=len(case["reply"]), ignore_eos=True, temperature=0.0, logprobs=1)
        params.update_from_generation_config({}, eos_token_id=2)
        request = Request(
            request_id=key,
            prompt_token_ids=case["prompt"],
            sampling_params=params,
            pooling_params=None,
            cache_salt=f"cascade-teacher-{case['task']}",
            block_hasher=get_request_block_hasher(128, sha256),
        )
        scheduler.add_request(request)
        first = True
        sampled = 0
        while key in scheduler.requests:
            out = scheduler.schedule()
            end = request.num_computed_tokens
            pos = end - out.num_scheduled_tokens[key]
            if end <= length:
                cache.prefill(model, history, length, pos, end, prior_end, 0, None)
            else:
                assert prior_end == pos
                model.live[0] = end
            prior_end = end
            pages = scheduler.kv_cache_manager.get_blocks(key).get_block_ids()[0]
            if first:
                first = False
                assert pos == expected, (key, pos, expected)
                for k, page in enumerate(pages[: pos // 128]):
                    src, decoded, content = physical[page]
                    assert content == history[k * 128 : k * 128 + 128]
                    assert not decoded, (key, page, k * 128, src)
                    hits += 1
            for k in range(pos // 128, end // 128):
                physical[pages[k]] = (key, k * 128 + 128 > length, history[k * 128 : k * 128 + 128])
            ids = []
            if not request.is_prefill_chunk:
                ids = [case["reply"][sampled]]
                sampled += 1
            scheduler.update_from_output(
                out,
                ModelRunnerOutput(
                    req_ids=[key],
                    req_id_to_index={key: 0},
                    sampled_token_ids=[ids],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                ),
            )
        assert sampled == len(case["reply"])
    assert hits and hits * 128 == cache.tokens
    print("KV page origins", turns, "turns", hits, "pages all prefill", cache.stats())


def audit_isolated(scheduler, request):
    """Prove which duplicate survives in the pinned allocator, including two shared users."""
    import os
    from unittest.mock import patch

    import vllm_tt_plugin
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm_tt_plugin.platform import _install_prefix_hit_clip

    _install_prefix_hit_clip()
    for mode in ("0", "1"):
        with patch.dict(os.environ, CASCADE_ISOLATED_PAGE=mode):
            s = scheduler(3)
        init_none_hash(sha256)
        cache = PromptCache(16, 128)
        pool = s.kv_cache_manager.block_pool
        model = Recurrence()

        def wave(keys, n, hit):
            pending = {str(i): request(i, n, 1, shared=True) for i in keys}
            for req in pending.values():
                s.add_request(req)
            out = s.schedule()
            rows = list(out.num_scheduled_tokens)
            assert set(rows) == set(pending) and not out.preempted_req_ids
            pages = []
            for slot, key in enumerate(rows):
                req = pending[key]
                assert req.num_computed_tokens == n
                assert n - out.num_scheduled_tokens[key] == hit
                table = s.kv_cache_manager.get_blocks(key).get_block_ids()[0]
                pages.append(table)
                cache.prefill(model, req.prompt_token_ids, n, hit, n, 0, slot, table)
            s.update_from_output(
                out,
                ModelRunnerOutput(
                    req_ids=rows,
                    req_id_to_index={key: i for i, key in enumerate(rows)},
                    sampled_token_ids=[[1234] for _ in rows],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                ),
            )
            assert not s.running and not s.waiting
            return pages, next(iter(pending.values())).block_hashes

        with patch.object(vllm_tt_plugin, "prefix_hit_clip", cache.claim, create=True):
            # Neither a new nor a repeated one-token request can restore
            # anything, even when a longer prompt shares its first token.
            wave([8], 1, 0)
            assert not cache.saved and not len(pool.cached_block_hash_to_block)
            short, hashes = wave([0], 128, 0)
            assert not cache.saved
            oldest = pool.get_cached_block(hashes[0], [0])
            if mode == "0":
                assert oldest and oldest[0].block_id == short[0][0]
            else:
                assert oldest is None and not len(pool.cached_block_hash_to_block)
            # A longer exact-page prompt saves one recurrent page. Its second
            # attention page is also published. A later turn recomputes that
            # second page, then saves a longer recurrent snapshot.
            full, _ = wave([1], 256, 0)
            middle, _ = wave([2], 417, 128)
            pair, _ = wave([3, 4], 417, 384)
            if mode == "0":
                assert full[0][0] != short[0][0]
            # A private, unpublished physical page can be recycled at
            # once. The allocator lookup above proves no hash survives.
            assert full[0][1] != middle[0][1]
            first = short[0][0] if mode == "0" else full[0][0]
            assert middle[0][0] == first
            assert pair[0][:3] == pair[1][:3] == [first, full[0][1], middle[0][2]]
            assert pair[0][3] != pair[1][3] and cache.hits == 3
            wave([9], 1, 0)
            assert cache.hits == 3
            print("Isolated page policy", mode, "short/full/middle/shared KV", short, full, middle, pair)
