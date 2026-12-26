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
