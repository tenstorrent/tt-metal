# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The served tokenizer, chat template, stop ids and default sampling are the snapshot's, thinking is on by default, and
the no_think switch acts only on the request that carries it. Expected values come straight from the snapshot's files
(tokenizers + jinja2), not from vLLM or transformers."""

import json
import sys

import jinja2
import tokenizers

from .client import MODEL, args, get, post, report

CONVERSATIONS = {
    "one_turn": dict(messages=[{"role": "user", "content": "What is the capital of France? Be concise."}]),
    "system_and_history": dict(
        messages=[
            {"role": "system", "content": "You are terse.\n"},
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "And 你好 🙂 ×3?"},
        ]
    ),
    "tools": dict(
        messages=[{"role": "user", "content": "Weather in Oslo?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather by city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ],
    ),
}


def raise_exception(message):
    raise jinja2.TemplateError(message)


def main():
    ap = args(__doc__)
    a = ap.parse_args()
    cfg = json.loads(get(a.port, "/server_info?config_format=json"))["vllm_config"]
    snap = cfg["model_config"]["model"]
    read = lambda name: open(f"{snap}/{name}").read()
    tok = tokenizers.Tokenizer.from_file(f"{snap}/tokenizer.json")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, **k: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, **k
    )
    template = env.from_string(read("chat_template.jinja"))
    special = json.loads(read("tokenizer_config.json"))

    def expected(conv, **kw):
        text = template.render(
            add_generation_prompt=True, bos_token=special["bos_token"], eos_token=special["eos_token"], **conv, **kw
        )
        return tok.encode(text, add_special_tokens=False).ids

    def served(conv, **kw):
        return post(a.port, "/tokenize", dict(conv, model=MODEL, **kw))["tokens"]

    checks = {}
    for name, conv in CONVERSATIONS.items():
        no_think = {"chat_template_kwargs": {"reasoning_effort": "no_think"}}
        default = served(conv)
        checks[f"{name}: default prompt = snapshot template, thinking high"] = default == expected(
            conv, reasoning_effort="high"
        )
        off = served(conv, **no_think)
        checks[f"{name}: no_think prompt = snapshot template"] = off == expected(conv, reasoning_effort="no_think")
        checks[f"{name}: no_think differs"] = off != default
        checks[f"{name}: default unchanged after a no_think request"] = served(conv) == default
        checks[f"{name}: ends with an open thinking tag"] = tok.id_to_token(default[-1]) == "<think:opensource>"
    gen = json.loads(read("generation_config.json"))
    got = post(a.port, "/v1/chat/completions", dict(CONVERSATIONS["one_turn"], model=MODEL, max_tokens=4))
    checks["chat reply has text"] = bool(got["choices"][0]["message"])
    sampling = {k: gen[k] for k in ("temperature", "top_p", "top_k")}
    checks["generation config = 0.9 / 1 / -1"] = sampling == {"temperature": 0.9, "top_p": 1, "top_k": -1}
    checks["served with the model's generation config"] = cfg["model_config"]["generation_config"] == "auto"
    checks["no sampling override"] = not cfg["model_config"].get("override_generation_config")
    checks["eos id is the snapshot's"] = tok.token_to_id(special["eos_token"]) == gen["eos_token_id"] == 120025
    report(a, dict(checks=checks, snapshot=snap, failed=[k for k, ok in checks.items() if not ok]))
    sys.exit(not all(checks.values()))


if __name__ == "__main__":
    main()
