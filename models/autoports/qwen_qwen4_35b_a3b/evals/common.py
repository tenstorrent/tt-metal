"""Shared pieces of the eval runners: card sampling, server check, request with reply log, intervals."""
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
EXPECTED_MODEL = "Qwen/Qwen4-35B-A3B"  # served model name expected by default (override with --model)
HF_HOME_DEFAULT = "/home/vkovacevic/bringup-qwen4-p300/hf"

# Model card (Qwen/Qwen4-35B-A3B README, "API Usage"): thinking mode, reasoning_effort high (default),
# preserve_thinking on (default). top_k / min_p / reasoning controls are not OpenAI fields: sent via extra_body.
CARD_SAMPLING = dict(temperature=1.0, top_p=0.95, presence_penalty=0.0)
CARD_EXTRA_BODY = dict(top_k=20, min_p=0.0, repetition_penalty=1.0)
CARD_CHAT_TEMPLATE_KWARGS = dict(reasoning_effort="high", preserve_thinking=True)
# card: reasoning content up to 262,144 tokens, final answer up to 131,072 (one vLLM max_tokens cannot split them)
DEFAULT_MAX_TOKENS = 262144


def setup_env():
    os.environ.setdefault("HF_HOME", HF_HOME_DEFAULT)
    if not os.environ.get("HF_TOKEN"):
        # HF_HOME is moved away from ~/.cache/huggingface, so the host login is not found by default
        for p in (Path.home() / ".cache/huggingface/token", Path(os.environ["HF_HOME"]) / "token"):
            if p.exists():
                os.environ["HF_TOKEN"] = p.read_text().strip()
                break


def wilson(k, n, z=1.959964):
    """95% Wilson score interval for k successes in n trials, as fractions."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt_score(k, n):
    if n == 0:
        return "n/a (0 tasks)"
    lo, hi = wilson(k, n)
    return f"{100*k/n:.1f}% ({k}/{n}), 95% Wilson interval {100*lo:.1f}-{100*hi:.1f}%"


def http_json(url, api_key=None, body=None, timeout=60):
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def check_server(base_url, model, api_key=None, retries=3):
    """Fail unless <base_url>/models lists the expected model name. Returns the model entry."""
    last = None
    for i in range(retries):
        try:
            data = http_json(base_url.rstrip("/") + "/models", api_key)
            ids = [m["id"] for m in data.get("data", [])]
            if model not in ids:
                raise SystemExit(
                    f"server {base_url} serves {ids}, expected model name '{model}' (use --model to change)"
                )
            return next(m for m in data["data"] if m["id"] == model)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            last = e
            time.sleep(2)
    raise SystemExit(f"cannot reach {base_url}/models: {last}")


class JsonlLog:
    """Thread-safe append-only jsonl."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, obj):
        line = json.dumps(obj, ensure_ascii=False)
        with self.lock, open(self.path, "a") as f:
            f.write(line + "\n")

    def read(self):
        if not self.path.exists():
            return []
        out = []
        for l in open(self.path):
            l = l.strip()
            if l:
                try:
                    out.append(json.loads(l))
                except json.JSONDecodeError:
                    pass  # torn last line after a kill
        return out


def build_body(
    model,
    messages,
    max_tokens,
    temperature,
    top_p,
    presence_penalty,
    top_k,
    min_p,
    repetition_penalty,
    chat_template_kwargs,
    extra_body=None,
    tools=None,
):
    body = dict(model=model, messages=messages, temperature=temperature, top_p=top_p, presence_penalty=presence_penalty)
    if max_tokens:
        body["max_tokens"] = max_tokens
    body.update(top_k=top_k, min_p=min_p, repetition_penalty=repetition_penalty)
    if chat_template_kwargs:
        body["chat_template_kwargs"] = chat_template_kwargs
    if tools:
        body["tools"] = tools
    if extra_body:
        body.update(extra_body)
    return body


# vLLM: "This model's maximum context length is N tokens. However, you requested M output tokens and your prompt
# contains at least K input tokens ..." (older: "your request has K input tokens")
_CTX_RE2 = re.compile(r"maximum (?:context )?length is (\d+).*?(\d+) input tokens", re.S | re.I)
# vLLM 0.32: "max_tokens=M cannot be greater than max_model_len=N" (no prompt length in the message)
_CTX_RE3 = re.compile(r"max_tokens=(\d+) cannot be greater than max_model_len=(\d+)", re.I)


def _prompt_tokens(base_url, api_key, body, timeout=600):
    """Prompt length as the server counts it (vLLM POST /tokenize with the same messages and template kwargs)."""
    root = base_url.rstrip("/")
    root = root[: -len("/v1")] if root.endswith("/v1") else root
    req = {k: body[k] for k in ("model", "messages", "tools", "chat_template_kwargs") if k in body}
    req["add_generation_prompt"] = True
    r = http_json(root + "/tokenize", api_key, req, timeout)
    return int(r.get("count", len(r.get("tokens", []))))


def post_chat(base_url, body, api_key=None, timeout=4 * 3600, retries=30):
    """POST /chat/completions with retries on connection errors / 5xx / 429. If the server rejects max_tokens for
    exceeding the context, retries once with max_tokens = what fits. Returns (response_dict, info_dict)."""
    url = base_url.rstrip("/") + "/chat/completions"
    t0 = time.time()
    attempts = []
    clamped = False
    for a in range(retries):
        try:
            resp = http_json(url, api_key, body, timeout)
            return resp, dict(
                seconds=time.time() - t0,
                attempts=attempts,
                clamped_max_tokens=body.get("max_tokens") if clamped else None,
            )
        except urllib.error.HTTPError as e:
            txt = e.read().decode(errors="replace")[:2000]
            attempts.append(f"HTTP {e.code}: {txt[:300]}")
            if e.code == 400:
                m3 = _CTX_RE3.search(txt)
                if m3 and not clamped:
                    try:
                        n_in = _prompt_tokens(base_url, api_key, body)
                    except Exception as te:  # noqa: BLE001
                        attempts.append(f"tokenize failed: {te}")
                        raise ChatError("; ".join(attempts), fatal=True)
                    fit = int(m3.group(2)) - n_in - 1
                    if fit > 256:
                        body = {**body, "max_tokens": fit}
                        clamped = True
                        continue
                m = _CTX_RE2.search(txt)
                if m and not clamped:
                    fit = int(m.group(1)) - int(m.group(2)) - 1
                    if fit > 256:
                        body = {**body, "max_tokens": fit}
                        clamped = True
                        continue
                raise ChatError("; ".join(attempts), fatal=True)
            if e.code in (401, 403, 404):
                raise ChatError("; ".join(attempts), fatal=True)
            time.sleep(min(60, 5 * (a + 1)))
        except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError) as e:
            attempts.append(f"{type(e).__name__}: {e}")
            time.sleep(min(60, 5 * (a + 1)))
    raise ChatError("; ".join(attempts), fatal=False)


class ChatError(Exception):
    def __init__(self, msg, fatal):
        super().__init__(msg)
        self.fatal = fatal


def msg_reasoning(message):
    """vLLM returns the thinking as `reasoning` (newer) or `reasoning_content` (older). Returns (key, text)."""
    for k in ("reasoning", "reasoning_content"):
        if message.get(k):
            return k, message[k]
    return None, ""
