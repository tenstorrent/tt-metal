# SPDX-License-Identifier: Apache-2.0
"""Provider request hygiene for the OpenRouter release (tbperf A, RC2; Q's OpenRouter findings). Served with
  --max-num-queued-reqs 8 --middleware models.autoports.qwen_qwen4_35b_a3b.tools.serve_guard.ServeGuard
vLLM imports this module in the API server for --middleware, which also installs the empty-messages check below.

1. Overload answers 429 + Retry-After instead of 503. vLLM 0.33's admission control (--max-num-queued-reqs /
   --max-num-queued-tokens) rejects a request over the limit with QueueOverflowError / MaxQueuedTokensError = HTTP 503
   and no Retry-After; providers signal capacity with 429 + Retry-After, a 503 reads as an outage. 8 = 4 running + 4
   waiting (vLLM counts unfinished requests, running and waiting together). The middleware rewrites a 503 on /v1/* to
   429 and adds Retry-After; vLLM's other 503s there (RetryableRequestError: transient, retry-safe) are retryable too.
   /health, /metrics and everything outside /v1/ are untouched. Pure ASGI: no body buffering, streams pass through.
2. /v1/chat/completions with "messages": [] is a 400. vLLM accepts it and generates from the bare generation prompt
   (system + <think>) with no user turn (Q's J1 F2). Checked on the parsed request, so no body is re-read.
"""

RETRY_AFTER_S = 2
"""Seconds a client is told to wait. A decode step is ~10 ms and a turn a few seconds, so a seat frees within seconds."""

EMPTY_MESSAGES = "messages must contain at least one message"


class ServeGuard:
    """ASGI middleware: 503 on /v1/* -> 429 + Retry-After."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not scope.get("path", "").startswith("/v1/"):
            return await self.app(scope, receive, send)

        async def send_429(message):
            if message.get("type") == "http.response.start" and message.get("status") == 503:
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"retry-after"]
                headers.append((b"retry-after", str(RETRY_AFTER_S).encode()))
                message = {**message, "status": 429, "headers": headers}
            await send(message)

        return await self.app(scope, receive, send_429)


def _install_empty_messages_check():
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.serve.exception_handling.error_response import create_error_response

    if getattr(OpenAIServingChat, "_serve_guard_empty", False):
        return
    orig = OpenAIServingChat.render_chat_request

    async def render_chat_request(self, request):
        if not request.messages:
            return create_error_response(EMPTY_MESSAGES, param="messages")
        return await orig(self, request)

    OpenAIServingChat.render_chat_request = render_chat_request
    OpenAIServingChat._serve_guard_empty = True


_install_empty_messages_check()
