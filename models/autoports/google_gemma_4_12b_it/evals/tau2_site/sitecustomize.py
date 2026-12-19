"""Loaded by every Python process of the tau2 run (PYTHONPATH=evals/tau2_site, set by tau2_run.py), including worker
processes tau2 spawns: routes tau2's LLM judges to the served model. See ../tau2_judged.py."""
import os

if os.environ.get("TAU2_JUDGE_MODEL"):
    import sys

    import tau2.config as _C  # loads tau2 (its __init__ imports modules that copy these names); patched below

    _args = dict(
        api_base=os.environ["TAU2_JUDGE_BASE"],
        api_key="x",
        temperature=0.0,
        max_tokens=4096,
        extra_body=dict(chat_template_kwargs=dict(enable_thinking=False)),
    )
    # importing tau2.config runs tau2/__init__, which already imported modules holding copies of these names
    for _mod in [_C] + [m for k, m in list(sys.modules.items()) if k.startswith("tau2.")]:
        for _n in ("DEFAULT_LLM_NL_ASSERTIONS", "DEFAULT_SEMANTIC_COMMUNICATE_MODEL", "DEFAULT_LLM_ENV_INTERFACE"):
            if hasattr(_mod, _n):
                setattr(_mod, _n, os.environ["TAU2_JUDGE_MODEL"])
                setattr(_mod, _n + "_ARGS", dict(_args))

    # the served model writes its JSON verdict inside a ```json fence; tau2 json.loads the raw content
    import re as _re

    import tau2.evaluator.evaluator_nl_assertions as _N

    _gen = _N.generate

    def _generate_json(*a, **k):
        msg = _gen(*a, **k)
        txt = msg.content or ""
        m = _re.search(r"\{.*\}", txt, _re.S)
        if m:
            msg.content = m.group(0)
        return msg

    _N.generate = _generate_json

    assert _N.DEFAULT_LLM_NL_ASSERTIONS == os.environ["TAU2_JUDGE_MODEL"], "tau2 judge routing not applied"

if os.environ.get("TAU2_PRESERVE_THINKING") == "1":
    # The card's agentic setup keeps the model's thinking across tool-call turns. tau2 sends assistant history without
    # it (litellm message dicts carry content and tool_calls only), so pass each assistant message's served reasoning
    # back as "reasoning" (the key vLLM 0.32 hands to the chat template; "reasoning_content" is dropped). The Gemma 4
    # template renders it for assistant turns after the last user message, i.e. the tool-call turns of the current
    # step. The user simulator's view is built from fresh messages (flip_roles), so the agent's thinking never reaches it.
    import tau2.utils.llm_utils as _L
    from tau2.data_model.message import AssistantMessage as _AM

    _to = _L.to_litellm_messages

    def _to_with_reasoning(messages):
        out = _to(messages)
        src = [m for m in messages if m is not None]
        if len(src) != len(out):
            return out
        for m, d in zip(src, out):
            if isinstance(m, _AM) and d.get("role") == "assistant" and isinstance(m.raw_data, dict):
                ch = (m.raw_data.get("choices") or [{}])[0].get("message") or {}
                r = ch.get("reasoning_content") or ch.get("reasoning")
                if r:
                    d["reasoning"] = r
        return out

    _L.to_litellm_messages = _to_with_reasoning
