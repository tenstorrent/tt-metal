"""Fixed texts (token ids) for validation, goldens and the accuracy reference."""

import os

import torch

from .tokenizer import encode_chat

EOS = 248044  # <|endoftext|>: PLE n-gram segment boundary
SITE = "/home/ubuntu/bringup/ref_env/lib/python3.12/site-packages"


def _read(path):
    return open(path, encoding="utf-8").read()


def source_review_chat(paths, question):
    """User pastes real source files and asks a question (plain chat, no assistant turn)."""
    body = "\n\n".join(f"### {os.path.relpath(p, SITE)}\n```python\n{_read(p)}\n```" for p in paths)
    msgs = [{"role": "user", "content": f"{question}\n\n{body}"}]
    ids, _ = encode_chat(msgs, add_generation_prompt=True)
    return ids


def validation_tokens(n_short, n_long):
    """Short: two tiny chats separated by <|endoftext|>. Long: real source-code chat with two <|endoftext|> tokens
    near the end (prefill/decode boundary region) to exercise the PLE n-gram context across steps."""
    a, _ = encode_chat(
        [
            {"role": "user", "content": "What is the capital of France? Answer briefly."},
            {"role": "assistant", "reasoning_content": "Easy geography.", "content": "Paris."},
        ]
    )
    b, _ = encode_chat(
        [{"role": "user", "content": "Name a prime number larger than ten, and explain why."}],
        add_generation_prompt=True,
    )
    short = (a + [EOS] + b)[:n_short]
    assert len(short) == n_short
    ids = source_review_chat(
        [f"{SITE}/requests/models.py", f"{SITE}/requests/sessions.py"],
        "Please review these two modules and point out any bugs.",
    )
    assert len(ids) >= n_long, len(ids)
    ids = ids[:n_long]
    ids[n_long - 10] = EOS
    ids[n_long - 6] = EOS
    return torch.tensor(short), torch.tensor(ids)


# ----------------------------------------------------------------------------------------------------------------
# accuracy-reference texts. Each returns (ids list, cats list). Texts are fixed (hand-written assistant turns,
# real source files as code / tool output), teacher-forced; they are not model samples.

DATA = os.path.join(os.path.dirname(__file__), "data")

_CODE_TASK = (
    "Write a Python module `http_auth.py` that implements HTTP Basic, HTTP Digest and proxy authentication "
    "handlers for a `requests`-like client. Each handler should be a callable that attaches the right headers to a "
    "prepared request, and the Digest handler must follow RFC 2617 (nonce counting, qop=auth, MD5/SHA/SHA-256/"
    "SHA-512 algorithms, thread-safe state)."
)
_CODE_THINK = (
    "The request is a classic one: Basic is trivial (base64 of user:password), Digest needs state per thread because "
    "the nonce counter and the last nonce must not be shared across threads, and a 401 response hook has to replay "
    "the request with an Authorization header. I will use threading.local for the state, a response hook "
    "registered on the prepared request, and a helper to build the header from the challenge. I should also be "
    "careful to rewind the body if the request had a file-like body, and to close the first response before "
    "retrying so the connection is released. The structure below mirrors that plan."
)


def code_chat():
    code = _read(f"{SITE}/requests/auth.py")
    msgs = [
        {"role": "user", "content": _CODE_TASK},
        {
            "role": "assistant",
            "reasoning_content": _CODE_THINK,
            "content": "Here is the module.\n\n```python\n" + code + "\n```\n\nThe Digest handler keeps all mutable "
            "state in a `threading.local`, so one handler instance can be shared by many threads.",
        },
    ]
    return encode_chat(msgs)


def reasoning_chat():
    q = _read(f"{DATA}/reasoning_question.txt").strip()
    think = _read(f"{DATA}/reasoning_thinking.txt").strip()
    ans = _read(f"{DATA}/reasoning_answer.txt").strip()
    msgs = [{"role": "user", "content": q}, {"role": "assistant", "reasoning_content": think, "content": ans}]
    return encode_chat(msgs)


AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the repository and return stdout and stderr.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace",
            "description": "Replace one exact occurrence of old_str with new_str in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
]


def _sed(path, a, b):
    lines = _read(path).splitlines()
    return "\n".join(f"{i + 1:>5}\t{l}" for i, l in enumerate(lines[a - 1 : b], start=a - 1)) + "\n"


def agentic_chat():
    utils = f"{SITE}/requests/utils.py"
    cookies = f"{SITE}/requests/cookies.py"
    msgs = [
        {
            "role": "system",
            "content": "You are an autonomous software engineer working in a checked-out Python "
            "repository. Use the tools to inspect and edit files. Think before each action.",
        },
        {
            "role": "user",
            "content": "In requests/utils.py, `get_encoding_from_headers` returns None for headers that "
            "have no content-type but a text/* type with no charset returns ISO-8859-1. "
            "Please find the function, explain what it does for `application/json`, and add "
            "a short docstring line stating the return value when no charset is present.",
        },
        {
            "role": "assistant",
            "reasoning_content": "I need to locate the function first. A grep for the name in the repository will tell "
            "me the file and the line number, then I can read the surrounding code.",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": {"command": "grep -n 'def get_encoding_from_headers' -r requests/"},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": "requests/utils.py:536:def get_encoding_from_headers(headers):\n",
        },
        {
            "role": "assistant",
            "reasoning_content": "The function is at line 536. I will print a window of the file around it, enough to "
            "see the whole body and the helper it calls.",
            "content": "",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "sed -n 520,580p requests/utils.py"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": _sed(utils, 520, 580)},
        {
            "role": "assistant",
            "reasoning_content": "Reading the body: it fetches the content-type header, parses it with "
            "_parse_content_type_header, returns the charset parameter if present, returns "
            "ISO-8859-1 when the type contains text, and returns utf-8 when the type contains "
            "json. Otherwise it falls through and returns None. So for application/json with no "
            "charset the answer is utf-8. Before editing I want to double check how the cookie "
            "helpers use encodings, in case the docstring should mention them.",
            "content": "",
            "tool_calls": [
                {
                    "id": "c3",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "sed -n 1,60p requests/cookies.py"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c3", "content": _sed(cookies, 1, 60)},
        {
            "role": "assistant",
            "reasoning_content": "The cookie module does not use the encoding helper at all, so the docstring does not "
            "need to mention it. I will add one line to the docstring of get_encoding_from_headers.",
            "content": "",
            "tool_calls": [
                {
                    "id": "c4",
                    "type": "function",
                    "function": {
                        "name": "str_replace",
                        "arguments": {
                            "path": "requests/utils.py",
                            "old_str": "    :param headers: dictionary to extract encoding from.\n    :rtype: str\n",
                            "new_str": "    :param headers: dictionary to extract encoding from.\n    :rtype: str\n    "
                            "Returns 'utf-8' for application/json without a charset and None if no encoding can be "
                            "inferred.\n",
                        },
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c4", "content": "Edited requests/utils.py (1 replacement).\n"},
        {
            "role": "assistant",
            "reasoning_content": "The edit succeeded. Now I can summarize the behaviour and the change for the user.",
            "content": "`get_encoding_from_headers` reads the `content-type` header and parses it. If a `charset` "
            "parameter is present it is returned; for `text/*` types without a charset it returns "
            "`ISO-8859-1`; for `application/json` without a charset it returns `utf-8`; for anything else "
            "it returns `None`. I added a line to the docstring that states the `utf-8` and `None` cases.",
        },
        {
            "role": "user",
            "content": "Thanks. Does anything else in the repository depend on that `ISO-8859-1` default?",
        },
    ]
    return encode_chat(msgs, AGENT_TOOLS, add_generation_prompt=True)


_LONG_RESPONSE_THINK = (
    "The user pasted a large number of modules from the requests library and asked for a review of the whole "
    "thing. Rather than skim, I should pick a handful of themes that cut across the files: how errors are "
    "translated into exceptions, how the session merges settings with the request, how redirects are resolved, and "
    "how the adapters configure connection pooling. For each theme I will point at the concrete function, say what "
    "could go wrong, and suggest a small fix."
)
_LONG_RESPONSE = (
    "## Review summary\n\n"
    "**1. Settings merging.** `Session.merge_environment_settings` consults environment variables only when "
    "`trust_env` is true, which is correct, but `verify` falls back to the `REQUESTS_CA_BUNDLE` variable even when "
    "the caller explicitly passed `verify=True`. The explicit value should win, and the fix is to check for `None` "
    "rather than for falsiness.\n\n"
    "**2. Redirects.** `resolve_redirects` copies the prepared request for every hop. It strips the "
    "`Authorization` header when the host changes, which is right, but it keeps a body for 307 and 308 statuses "
    "without rewinding the stream. A file-like body that has been consumed will be sent empty on the second hop.\n\n"
    "**3. Adapters.** `HTTPAdapter.init_poolmanager` stores the pool settings in `__attrs__`, so pickling works, "
    "but `max_retries` is rebuilt through `Retry.from_int` only in the constructor and not in `__setstate__`. A "
    "round trip through pickle therefore loses a custom retry policy.\n\n"
    "**4. Models.** `PreparedRequest.prepare_body` guesses the content type for data given as a dict, which is "
    "fine, but the stream detection uses `hasattr(data, '__iter__')`, and that is also true for dictionaries and "
    "strings that were already excluded earlier. The order of the checks matters and deserves a comment.\n\n"
    "These are small problems; none of them is a crash on the main path."
)


def long_chat(n_prompt, n_resp=300):
    """Prompt of exactly n_prompt tokens (user pastes many requests modules; the tail with the generation prompt is
    kept) followed by exactly n_resp model-written tokens (an assistant review). Returns (ids, cats)."""
    import glob as _g

    files = sorted(_g.glob(f"{SITE}/requests/*.py")) + sorted(_g.glob(f"{SITE}/requests/**/*.py", recursive=True))
    files = list(dict.fromkeys(files))
    body = "\n\n".join(f"### {os.path.relpath(p, SITE)}\n```python\n{_read(p)}\n```" for p in files)
    # repeat from other packages if the requests tree is too short
    extra = sorted(_g.glob(f"{SITE}/rich/*.py")) + sorted(_g.glob(f"{SITE}/pydantic/*.py"))
    for p in extra:
        if len(body) > 6 * n_prompt:
            break
        body += f"\n\n### {os.path.relpath(p, SITE)}\n```python\n{_read(p)}\n```"
    q = "Please review all of these modules for bugs and design problems."
    full, fcats = encode_chat(
        [
            {"role": "user", "content": q + "\n\n" + body},
            {"role": "assistant", "reasoning_content": _LONG_RESPONSE_THINK, "content": _LONG_RESPONSE},
        ]
    )
    prompt, pcats = encode_chat([{"role": "user", "content": q + "\n\n" + body}], add_generation_prompt=True)
    resp_i, resp_c = full[len(prompt) :], fcats[len(prompt) :]
    assert len(prompt) >= n_prompt and len(resp_i) >= n_resp, (len(prompt), len(resp_i))
    tail = 8  # keep the <|im_end|> ... generation prompt scaffold
    head = n_prompt - tail
    ids = prompt[:head] + prompt[-tail:] + resp_i[:n_resp]
    cats = pcats[:head] + pcats[-tail:] + resp_c[:n_resp]
    return ids, cats


LONG2_RESPONSE = os.path.join(os.path.dirname(__file__), "data", "long2_response.json")
LONG2_Q = "Please review all of these modules for bugs and design problems."


def long2_prompt(n_prompt):
    """Second long text (disjoint from long_chat's requests tree): the user pastes pydantic then rich modules with the
    same review request; exactly n_prompt tokens, the tail with the generation prompt kept. Returns (ids, cats)."""
    import glob as _g

    files = sorted(_g.glob(f"{SITE}/pydantic/*.py")) + sorted(_g.glob(f"{SITE}/rich/*.py"))
    body = ""
    for p in files:
        if len(body) > 6 * n_prompt:
            break
        body += ("\n\n" if body else "") + f"### {os.path.relpath(p, SITE)}\n```python\n{_read(p)}\n```"
    prompt, pcats = encode_chat([{"role": "user", "content": LONG2_Q + "\n\n" + body}], add_generation_prompt=True)
    assert len(prompt) >= n_prompt, len(prompt)
    tail = 8  # as long_chat: keep the <|im_end|> ... generation prompt scaffold
    head = n_prompt - tail
    return prompt[:head] + prompt[-tail:], pcats[:head] + pcats[-tail:]


def long2_chat(n_prompt, n_resp=None):
    """long2_prompt(n_prompt) + the port's own greedy continuation of it (model-written, category assistant), frozen
    in reference/data/long2_response.json by tests/gen_long2.py; n_resp None = the whole frozen response"""
    import json

    ids, cats = long2_prompt(n_prompt)
    fr = json.load(open(LONG2_RESPONSE))
    assert fr["prompt_ids"] == ids, "long2 prompt changed since the response was frozen"
    resp = fr["response_ids"][:n_resp]
    return ids + resp, cats + [2] * len(resp)


LONG3_RESPONSE = os.path.join(os.path.dirname(__file__), "data", "long3_response.json")
LONG3_Q = "Explain how these modules fit together, then point out the parts you would refactor and why."


def long3_prompt(n_prompt):
    """Third long text (disjoint from long / long2): click then jinja2 modules with an explain-and-refactor request;
    exactly n_prompt tokens, the tail with the generation prompt kept. Returns (ids, cats)."""
    import glob as _g

    files = sorted(_g.glob(f"{SITE}/click/*.py")) + sorted(_g.glob(f"{SITE}/jinja2/*.py"))
    body = ""
    for p in files:
        if len(body) > 6 * n_prompt:
            break
        body += ("\n\n" if body else "") + f"### {os.path.relpath(p, SITE)}\n```python\n{_read(p)}\n```"
    prompt, pcats = encode_chat([{"role": "user", "content": LONG3_Q + "\n\n" + body}], add_generation_prompt=True)
    assert len(prompt) >= n_prompt, len(prompt)
    tail = 8
    head = n_prompt - tail
    return prompt[:head] + prompt[-tail:], pcats[:head] + pcats[-tail:]


def long3_chat(n_prompt, n_resp=None):
    """long3_prompt(n_prompt) + the port's own greedy continuation (frozen in reference/data/long3_response.json)"""
    import json

    ids, cats = long3_prompt(n_prompt)
    fr = json.load(open(LONG3_RESPONSE))
    assert fr["prompt_ids"] == ids, "long3 prompt changed since the response was frozen"
    resp = fr["response_ids"][:n_resp]
    return ids + resp, cats + [2] * len(resp)


ACCURACY_CASES = {
    "reasoning": reasoning_chat,
    "code": code_chat,
    "agentic": agentic_chat,
}


LONG131_RESPONSE = (
    "/home/ubuntu/bringup/ref_ab/accuracy/long131_response.json"  # outside git (reference/data is a link)
)
LONG131_Q = (
    "Here is the source of the huggingface_hub package. Explain how a file download flows through these modules "
    "(which functions call which), then point out the bugs and design problems you see, citing file and function names."
)
LONG131_N = 131200  # prompt tokens: every response position is >= 131072 (run_spec accuracy_long)


def long131_prompt(n_prompt=LONG131_N):
    """accuracy_long text (disjoint from long / long2 / long3): the user pastes huggingface_hub's download path
    (file_download, snapshot, local folder, constants, errors, http / headers / validators / xet / cache utils,
    hf_file_system) then hf_api.py, with a call-flow + review request; exactly n_prompt tokens, the tail with the
    generation prompt kept (as long2: hf_api.py is cut where the budget ends)."""
    names = ("file_download _snapshot_download _local_folder constants errors utils/_http utils/_headers "
             "utils/_validators utils/_xet utils/_cache_manager hf_file_system hf_api").split()  # fmt: skip
    files = [f"{SITE}/huggingface_hub/{n}.py" for n in names]
    body = ""
    for p in files:
        if len(body) > 6 * n_prompt:
            break
        body += ("\n\n" if body else "") + f"### {os.path.relpath(p, SITE)}\n```python\n{_read(p)}\n```"
    prompt, pcats = encode_chat([{"role": "user", "content": LONG131_Q + "\n\n" + body}], add_generation_prompt=True)
    assert len(prompt) >= n_prompt, len(prompt)
    tail = 8
    head = n_prompt - tail
    return prompt[:head] + prompt[-tail:], pcats[:head] + pcats[-tail:]


def long131_chat(n_prompt=LONG131_N, n_resp=None):
    """long131_prompt + the port's own greedy continuation (frozen in LONG131_RESPONSE by tools/acc131k.py
    gen)"""
    import json

    ids, cats = long131_prompt(n_prompt)
    fr = json.load(open(LONG131_RESPONSE))
    assert fr["prompt_ids"] == ids, "long131 prompt changed since the response was frozen"
    resp = fr["response_ids"][:n_resp]
    return ids + resp, cats + [2] * len(resp)
