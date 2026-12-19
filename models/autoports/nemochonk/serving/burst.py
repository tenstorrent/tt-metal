# SPDX-License-Identifier: Apache-2.0
"""Optional idle admission hint shared by one local API server and engine."""

import mmap
import os


def counter(writable=False):
    access = mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ
    with open(os.environ["NEMO_BURST_HINT"], "r+b" if writable else "rb") as fp:
        return mmap.mmap(fp.fileno(), 1, access=access)


class PendingReplies:
    """Publish one byte counting concurrent POSTs before their first output.

    This is a hint only. No request data or IDs pass between processes.
    A stale count can at most trigger a bounded extra admission window.
    """

    def __init__(self, app):
        self.app = app
        self.hint = counter(writable=True)
        self.pending = 0

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in ("/v1/completions", "/v1/chat/completions")
        ):
            return await self.app(scope, receive, send)

        self.pending += 1
        self.hint[0] = min(self.pending, 255)
        pending = True

        def release():
            nonlocal pending
            if pending:
                pending = False
                self.pending -= 1
                self.hint[0] = min(self.pending, 255)

        async def forward(message):
            if message["type"] == "http.response.body":
                release()
            await send(message)

        try:
            await self.app(scope, receive, forward)
        finally:
            release()


class BurstWindow:
    """A single deadline per burst, independent of further arrivals."""

    def __init__(self, width, milliseconds):
        self.width = width
        self.limit_ns = milliseconds * 1_000_000
        self.deadline = None

    def hold(self, now, waiting, concurrent):
        n = len(waiting)
        if (
            0 < n < self.width
            and max(n, concurrent) >= 2
            and all(
                4 < req.num_prompt_tokens <= 128
                and not req.num_computed_tokens
                and not req.num_preemptions
                and req.status.name == "WAITING"
                for req in waiting
            )
        ):
            if self.deadline is None:
                self.deadline = now + self.limit_ns
            if now < self.deadline:
                return True
        self.deadline = None
        return False


def cold_limit(running, waiting, default, issued):
    """Spend the next cold prompt's decode allowance before its first chunk.

    Only use work already queued. With a single sequence, finishing its
    requested output cannot cost more steps than the ordinary insertions
    before the next prompt's first token. Prefix reuse must be disabled.
    """
    if default != 16 or len(running) != 1 or not waiting:
        return default
    decode = running[0]
    if decode.is_prefill_chunk or decode.num_preemptions:
        return default
    prompt = next(iter(waiting))
    if prompt.status.name != "WAITING" or prompt.num_preemptions or prompt.num_computed_tokens:
        return default
    chunks = (prompt.num_prompt_tokens + 4095) // 4096
    available = min(chunks * default, 128)
    left = decode.max_tokens - decode.num_output_tokens - decode.num_output_placeholders
    total = issued + left
    return total if left > 0 and default < total <= available else default


def finish_limit(running, default, issued):
    """Bound one insertion by all credits due before the next prompt completes.

    The launcher's fixed 4096-token chunk gives a lower bound on the
    number of remaining prefill steps. Only borrow when one response can
    finish within this budget. At 6.4 ms/step 96 steps cost about 615 ms.
    """
    if len(running) != 2:
        return default
    prompt, decode = running
    if decode.is_prefill_chunk:
        prompt, decode = decode, prompt
    if not prompt.is_prefill_chunk or decode.is_prefill_chunk:
        return default
    if prompt.num_computed_tokens <= 0:
        return default
    pending = prompt.num_prompt_tokens - prompt.num_computed_tokens
    available = min(96, ((pending + 4095) // 4096) * default)
    left = decode.max_tokens - decode.num_output_tokens - decode.num_output_placeholders
    if left <= 0 or issued + left > available:
        return default
    return max(default, issued + left)
