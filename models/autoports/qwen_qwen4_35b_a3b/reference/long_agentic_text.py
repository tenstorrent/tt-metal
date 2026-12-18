#!/usr/bin/env python3
"""Long agentic token file from a served DeepSWE trajectory (model-written text, real tool outputs).

    python long_agentic_text.py <traj.json> <tools.json> <out.json> [--min-tokens 33100]

<traj.json>: <run>/<task>/traj.json of evals/deepswe_run.py (every message as the agent kept it; the last one is the
final model response). <tools.json>: [BASH_TOOL] of mini-swe-agent (the tools deepswe_run sends). Messages are
cleaned the way deepswe_run's _prepare_messages_for_api sends them, then encoded with the checkpoint's reference
encoder (Qwen4ChatEncoder, reasoning_effort high, preserve_thinking), i.e. what the served path prefilled.
Writes {"name", "tokens", "role", "source"}: role per token 0 = system/user/scaffold, 1 = assistant (model-written:
reasoning, content, tool calls, closing <|im_end|>), 2 = tool output (not scored, accuracy skill).
"""
import argparse
import ast
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import DEFAULT_CKPT, load_tokenizer  # noqa: E402


def clean(m):
    m = {k: v for k, v in m.items() if k != "extra" and v is not None and v != "None"}
    if m.get("role") == "assistant":
        tc = m.get("tool_calls")
        if isinstance(tc, str):
            tc = ast.literal_eval(tc)
        if tc:
            m["tool_calls"] = [
                dict(
                    id=t.get("id"),
                    type="function",
                    function=dict(name=t["function"]["name"], arguments=t["function"]["arguments"]),
                )
                for t in tc
            ]
        else:
            m.pop("tool_calls", None)
        for k in ("reasoning", "reasoning_content"):
            if k in m and not m[k]:
                del m[k]
        for k in ("function_call", "refusal", "annotations", "audio", "provider_specific_fields"):
            m.pop(k, None)
        if m.get("content") is None:
            m["content"] = ""
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj")
    ap.add_argument("tools")
    ap.add_argument("out")
    ap.add_argument("--min-tokens", type=int, default=33100)
    a = ap.parse_args()
    roles = ("system", "user", "assistant", "tool")  # traj ends with an "exit" record (not sent to the model)
    msgs = [clean(m) for m in json.load(open(a.traj))["messages"] if m.get("role") in roles]
    tools = json.load(open(a.tools))
    tok = load_tokenizer()
    enc_mod = sys.modules[type(tok).__module__.rsplit(".", 1)[0] + ".encoding_qwen4"]
    enc = enc_mod.Qwen4ChatEncoder(tok)
    segs = enc.encode(msgs, tools, reasoning_effort="high", preserve_thinking=True)
    ids, role = [], []
    for s in segs:
        t = tok.tokenize_segment(s.text, allow_special=s.allow_special)
        ids += t
        role += [2 if s.tag.startswith("tool/content") else (1 if s.trainable else 0)] * len(t)
    # parity: the same conversation through the tokenizer's apply_chat_template (served encoding)
    full = list(
        tok.apply_chat_template(
            msgs, tools=tools, add_generation_prompt=False, tokenize=True, return_dict=False, reasoning_effort="high"
        )
    )
    cnt = {k: role.count(v) for k, v in (("prompt", 0), ("assistant", 1), ("tool_output", 2))}
    print(f"{len(msgs)} messages -> {len(ids)} tokens {cnt}; == apply_chat_template: {full == ids}")
    if len(ids) < a.min_tokens:
        print(f"WARNING: shorter than --min-tokens {a.min_tokens}")
    name = os.path.splitext(os.path.basename(a.out))[0]
    src = dict(traj=a.traj, n_messages=len(msgs), counts=cnt, template_parity=full == ids, ckpt=DEFAULT_CKPT)
    json.dump(dict(name=name, tokens=ids, role=role, source=src), open(a.out, "w"))


if __name__ == "__main__":
    main()
