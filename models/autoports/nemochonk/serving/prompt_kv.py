# SPDX-License-Identifier: Apache-2.0
"""Limit vLLM cache publication to full prefill pages in this model's UniProc executor."""

import hashlib
import json
from functools import wraps

from ..tt.cache_size import BLOCK


class PageAudit:
    """Optional diagnostic for serial HTTP replay. No task text or token IDs are stored."""

    def __init__(self, stream):
        self.stream = stream
        self.seen = set()
        self.generated = {}

    def record(self, **data):
        print(json.dumps(data), file=self.stream, flush=True)

    def begin(self, coordinator, request):
        (manager,) = coordinator.single_type_managers
        if manager.block_size != BLOCK or not manager.enable_caching:
            raise ValueError("Expected one full-attention cache group using 32-token pages")
        rid = request.request_id
        before = manager.num_cached_block.get(rid, 0)
        if rid not in self.seen:
            self.seen.add(rid)
            used = {}
            for i, block in enumerate(manager.req_to_blocks[rid][:before]):
                if block.block_id in self.generated:
                    used[i] = (block.block_id, self.generated[block.block_id])
            self.record(
                event="hit", request=rid, prompt=request.num_prompt_tokens, cached=before * BLOCK, generated=used
            )
        return manager, before

    def end(self, manager, before, request):
        rid = request.request_id
        after = manager.num_cached_block.get(rid, 0)
        generated = {}
        for i in range(before, after):
            block = manager.req_to_blocks[rid][i]
            self.generated.pop(block.block_id, None)
            if block.block_hash is not None and (i + 1) * BLOCK > request.num_prompt_tokens:
                self.generated[block.block_id] = rid
                generated[i] = block.block_id
        if generated:
            self.record(event="published", request=rid, generated=generated)

    def logits(self, value):
        raw = value.detach().contiguous().view(-1).numpy().tobytes()
        self.record(event="logits", sha256=hashlib.sha256(raw).hexdigest(), size=len(raw))


def install(coordinator, plugin, *, prompt_only, audit=None, manager=None):
    """Only the engine owning this exact clip callback may cap cacheable tokens.

    Decode still allocates and writes its own full sequence. Capping the
    publication count leaves incomplete prompt pages and generated blocks
    private until released, so a later prefill may safely recompute them.
    """
    owner = plugin.prefix_hit_clip
    original = coordinator.cache_blocks

    @wraps(original)
    def cache_blocks(self, request, num_computed_tokens):
        if getattr(plugin, "prefix_hit_clip", None) is not owner:
            return original(self, request, num_computed_tokens)
        if audit:
            manager, before = audit.begin(self, request)
        count = min(request.num_prompt_tokens, num_computed_tokens) if prompt_only else num_computed_tokens
        result = original(self, request, count)
        if audit:
            audit.end(manager, before, request)
        return result

    if manager is not None:
        if not prompt_only:
            raise ValueError("Hit bounds require prompt-only publication")
        lookup = manager.get_computed_blocks

        @wraps(lookup)
        def get_computed_blocks(self, request):
            result = lookup(self, request)
            blocks, count = result[:2]
            if count <= request.num_prompt_tokens or getattr(plugin, "prefix_hit_clip", None) is not owner:
                return result
            # The plugin compares all generated IDs on a resumed sequence.
            # Another prompt can cover these exact IDs, using prefill math.
            # Re-clip to a model snapshot of this request's prompt and pin it
            # synchronously before returning the corresponding KV pages.
            keep = int(owner(request.all_token_ids, request.num_prompt_tokens))
            if not 0 <= keep <= request.num_prompt_tokens or keep % BLOCK:
                raise RuntimeError("Unexpected prompt-only hit length")
            limited = self.truncate_computed_blocks(blocks, keep) if keep else self.empty_kv_cache_blocks
            return (limited, keep, *result[2:])

        manager.get_computed_blocks = get_computed_blocks

    def release():
        if manager is not None and manager.get_computed_blocks is get_computed_blocks:
            manager.get_computed_blocks = lookup
        if coordinator.cache_blocks is cache_blocks:
            coordinator.cache_blocks = original
        if audit:
            audit.stream.close()

    coordinator.cache_blocks = cache_blocks
    return release
