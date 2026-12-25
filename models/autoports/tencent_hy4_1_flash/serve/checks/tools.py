# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The hy_v4 reasoning and tool parsers read what this checkpoint's template writes (host only; needs no server):
a reply with thinking, text and tool calls is rendered by the template, cut after the generation prompt, and parsed back,
whole and token by token, and the grammar of a forced call accepts them. With --port of a server that runs the real model,
also a forced call end to end (the stand-in's words never close a tag, so it cannot pass that)."""

import glob
import json
import os
import sys
from pathlib import Path

from .client import MODEL, args, post, report

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "text": {"type": "string"}, "line": {"type": "integer"}},
                "required": ["path", "text"],
            },
        },
    }
]
CALLS = [
    {"path": "/tmp/a b.py", "text": 'def f(x):\n    return "<b>" + x  # 你好 <arg_value>\n', "line": 7},
    {"path": "x", "text": ""},
]
THINK, TEXT = "Look first.\nThen edit.", "I will edit the file."


def parse(tok, snap):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    user = [{"role": "user", "content": "Edit it."}]
    calls = [{"type": "function", "function": {"name": "edit_file", "arguments": c}} for c in CALLS]
    reply = {"role": "assistant", "reasoning_content": THINK, "content": TEXT, "tool_calls": calls}
    head = tok.apply_chat_template(user, tools=TOOLS, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(user + [reply], tools=TOOLS, tokenize=False)
    assert full.startswith(head), "the generation prompt is not a prefix of the rendered reply"
    text = full[len(head) :].removesuffix(tok.eos_token)
    request = ChatCompletionRequest(model=MODEL, messages=user, tools=TOOLS, tool_choice="auto")
    out = {}

    reasoning = ReasoningParserManager.get_reasoning_parser("hy_v4")(tok)
    tools = ToolParserManager.get_tool_parser("hy_v4")(tok, request.tools)
    think, rest = reasoning.extract_reasoning(text, request)
    got = tools.extract_tool_calls(rest, request)
    out["whole: thinking"] = think.strip() == THINK
    out["whole: text"] = (got.content or "").strip() == TEXT
    out["whole: calls"] = [json.loads(c.function.arguments) for c in got.tool_calls] == CALLS

    reasoning = ReasoningParserManager.get_reasoning_parser("hy_v4")(tok)
    tools = ToolParserManager.get_tool_parser("hy_v4")(tok, request.tools)
    ids = tok.encode(text, add_special_tokens=False)
    think, content, names, arguments = "", "", [], {}
    prev_text, prev_ids, done, t_text, t_ids = "", [], False, "", []
    for i, token in enumerate(ids):
        now = tok.decode(ids[: i + 1], skip_special_tokens=False)
        if now.endswith("\ufffd"):
            continue
        new, delta = ids[len(prev_ids) : i + 1], now[len(prev_text) :]
        if not done:
            d = reasoning.extract_reasoning_streaming(prev_text, now, delta, prev_ids, ids[: i + 1], new)
            think += (d and d.reasoning) or ""
            done = reasoning.is_reasoning_end(ids[: i + 1])
        else:
            d = tools.extract_tool_calls_streaming(t_text, t_text + delta, delta, t_ids, t_ids + new, new, request)
            t_text, t_ids = t_text + delta, t_ids + new
            content += (d and d.content) or ""
            for c in (d and d.tool_calls) or []:
                if c.function.name:
                    names.append(c.function.name)
                arguments[c.index] = arguments.get(c.index, "") + (c.function.arguments or "")
        prev_text, prev_ids = now, ids[: i + 1]
    out["streamed: thinking"] = think.strip() == THINK
    out["streamed: text"] = content.strip() == TEXT
    out["streamed: calls"] = (
        names == ["edit_file"] * 2 and [json.loads(arguments[k]) for k in sorted(arguments)] == CALLS
    )
    return out


def forced(tok, snap):
    """tool_choice=required constrains the output with a structural tag. The grammar must accept the ids the template
    writes, tag tokens included, and offer the tag token itself as the first choice."""
    import xgrammar as xgr

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.tool_parsers import ToolParserManager

    user = [{"role": "user", "content": "Edit it."}]
    request = ChatCompletionRequest(model=MODEL, messages=user, tools=TOOLS, tool_choice="required")
    tag = ToolParserManager.get_tool_parser("hy_v4")(tok, request.tools).get_structural_tag(request)
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=120832)
    grammar = xgr.GrammarCompiler(info).compile_structural_tag(tag)
    calls = [{"type": "function", "function": {"name": "edit_file", "arguments": c}} for c in CALLS]
    text = tok.apply_chat_template(
        user + [{"role": "assistant", "content": "", "tool_calls": calls}], tools=TOOLS, tokenize=False
    )
    begin, end = "<tool_calls:opensource>", "</tool_calls:opensource>"
    text = text[text.rindex(begin) : text.rindex(end) + len(end)]
    ids = tok.encode(text, add_special_tokens=False)
    matcher = xgr.GrammarMatcher(grammar)
    mask = xgr.allocate_token_bitmask(1, 120832)
    matcher.fill_next_token_bitmask(mask)
    first = bool(int(mask[0, ids[0] // 32]) >> (ids[0] % 32) & 1)
    accepted = 0
    while accepted < len(ids) and matcher.accept_token(ids[accepted]):
        accepted += 1
    return {
        "forced: grammar offers the tag token first": first,
        "forced: grammar accepts the template's ids and may end": accepted == len(ids)
        and matcher.accept_token(tok.eos_token_id),
    }


def main():
    ap = args(__doc__)
    ap.set_defaults(port=0)
    a = ap.parse_args()
    # vLLM loads the TT plugin, which imports ttnn, and the real one opens the boards: always use the host stand-in here.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host_ttnn"))
    import ttnn

    if "host_ttnn" not in ttnn.__file__:
        raise RuntimeError(f"refusing to run with the real ttnn ({ttnn.__file__})")
    from transformers import AutoTokenizer

    from models.autoports.tencent_hy4_1_flash.tt import hf_config

    hf_config.register()
    home = os.environ.get("HF_HOME", "/home/ttuser/bringup-hy41-opus56/hf")
    snap = glob.glob(f"{home}/hub/models--tencent--Hy4.1-flash/snapshots/*")[0]
    tok = AutoTokenizer.from_pretrained(snap)
    checks = {**parse(tok, snap), **forced(tok, snap)}
    if a.port:
        body = dict(model=MODEL, messages=[{"role": "user", "content": "Edit it."}], tools=TOOLS, max_tokens=3000)
        body.update(tool_choice="required", chat_template_kwargs={"reasoning_effort": "no_think"}, temperature=0)
        m = post(a.port, "/v1/chat/completions", body)["choices"][0]
        calls = m["message"].get("tool_calls") or []
        checks["served: forced call names the tool"] = bool(calls) and calls[0]["function"]["name"] == "edit_file"
        checks["served: finish reason"] = m["finish_reason"] in ("tool_calls", "length")
    report(a, dict(checks=checks, failed=[k for k, ok in checks.items() if not ok]))
    sys.exit(not all(checks.values()))


if __name__ == "__main__":
    main()
