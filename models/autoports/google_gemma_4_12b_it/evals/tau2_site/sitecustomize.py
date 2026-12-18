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
