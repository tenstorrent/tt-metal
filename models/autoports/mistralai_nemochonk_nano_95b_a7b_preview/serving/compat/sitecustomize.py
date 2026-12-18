"""Compat shim (stub/dev only): vLLM 0.32.0's vllm/parser/mistral.py calls
GrammarFactory.get_lark_from_jinja(...) without `force_tool_names`, which mistral_common 1.13.x made a required
argument (mistral_common 1.12.0 has no such argument and works unpatched). With 1.13.1 installed every chat request on
a v11+ tokenizer fails with HTTP 400 "missing 1 required positional argument: 'force_tool_names'".
This shim defaults it to False in-process, without touching the installed packages. REMOVE it once the environment
pins a compatible mistral_common (recorded in serving/STACK.md); the real server must not depend on it silently.
Active only when SERVING_COMPAT_MISTRAL=1.
"""
import os

if os.environ.get("SERVING_COMPAT_MISTRAL") == "1":
    try:
        import inspect

        from mistral_common.guidance.grammar_factory import GrammarFactory

        _orig = GrammarFactory.get_lark_from_jinja
        if "force_tool_names" in inspect.signature(_orig).parameters:

            def _patched(self, *a, force_tool_names=False, **kw):
                return _orig(self, *a, force_tool_names=force_tool_names, **kw)

            GrammarFactory.get_lark_from_jinja = _patched
    except Exception:  # pragma: no cover
        pass
