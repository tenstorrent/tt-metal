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
3. Reasoning effort "none" (I-20; or_gate did it until RC2). Qwen4's encoder has no "none" (a 400), and vLLM's
   --reasoning-effort-map cannot map it: mapped to "off", vLLM adds enable_thinking=true (a conflict). So a request
   whose effort (after the server's map) is "none" renders with effort unset and chat_template_kwargs
   {enable_thinking: false, reasoning_effort: "off"}; the client's own chat_template_kwargs keys win. Chat
   completions (reasoning_effort) and Responses (reasoning.effort) alike, by wrapping build_chat_params.
   Also OpenRouter's chat field reasoning {effort, enabled, exclude} (vLLM ignores it): enabled false -> "none",
   effort -> reasoning_effort when that is unset, exclude true -> include_reasoning false.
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

THINKING_OFF = {"enable_thinking": False, "reasoning_effort": "off"}


def _effort(req):
    r = getattr(req, "reasoning", None)  # Responses: Reasoning(effort=...); chat: reasoning_effort
    return (
        getattr(r, "effort", None)
        if r is not None and not isinstance(r, (str, dict))
        else getattr(req, "reasoning_effort", None)
    )


def _install_effort_none():
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.renderers.params import map_reasoning_effort

    for cls in (ChatCompletionRequest, ResponsesRequest):
        if getattr(cls, "_serve_guard_effort", False):
            continue
        orig = cls.build_chat_params

        def build_chat_params(self, default_template, fmt, reasoning_effort_map=None, _orig=orig):
            eff = _effort(self)
            if "none" not in (eff, map_reasoning_effort(eff, reasoning_effort_map)):
                return _orig(self, default_template, fmt, reasoning_effort_map)
            upd = {"chat_template_kwargs": {**THINKING_OFF, **(self.chat_template_kwargs or {})}}
            if isinstance(self, ChatCompletionRequest):
                upd["reasoning_effort"] = None
            else:
                upd["reasoning"] = self.reasoning.model_copy(update={"effort": None})
            return _orig(self.model_copy(update=upd), default_template, fmt, reasoning_effort_map)

        cls.build_chat_params = build_chat_params
        cls._serve_guard_effort = True

    if getattr(OpenAIServingChat, "_serve_guard_or_reasoning", False):
        return
    orig_create = OpenAIServingChat.create_chat_completion

    async def create_chat_completion(self, request, raw_request=None):
        r = (getattr(request, "model_extra", None) or {}).get("reasoning")
        if isinstance(r, dict):  # OpenRouter's request shape
            eff = "none" if r.get("enabled") is False else r.get("effort")
            if eff and request.reasoning_effort is None:
                request.reasoning_effort = eff
            if r.get("exclude") is True:
                request.include_reasoning = False
        return await orig_create(self, request, raw_request)

    OpenAIServingChat.create_chat_completion = create_chat_completion
    OpenAIServingChat._serve_guard_or_reasoning = True


_install_effort_none()
