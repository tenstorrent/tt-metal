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

# Debug aid (SERVING_DEBUG_SAMPLING=1): log why the plugin routes a step to host sampling.
if os.environ.get("SERVING_DEBUG_SAMPLING") == "1":
    import importlib.abc
    import sys

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "vllm_tt_plugin.model_runner":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            sys.meta_path.insert(0, self)
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module):
                orig_exec(module)
                cls = module.TTModelRunner
                orig = cls.check_perform_device_sampling

                def wrapped(self, is_decode, has_structured_outputs, *, sampling_rows=None):
                    last = []
                    def tr(frame, event, arg):
                        if frame.f_code.co_name == "check_perform_device_sampling":
                            if event == "line":
                                last.append(frame.f_lineno)
                            return tr
                        return None
                    sys.settrace(tr)
                    try:
                        r = orig(self, is_decode, has_structured_outputs, sampling_rows=sampling_rows)
                    finally:
                        sys.settrace(None)
                    if not r and getattr(self, "_dbg_n", 0) < 3:
                        print("[sampling-debug] last lines", last[-4:], flush=True)
                    ib = self.input_batch
                    n = getattr(self, "_dbg_n", 0)
                    if n < 12 or not r:
                        self._dbg_n = n + 1
                        if n < 40:
                            print(
                                f"[sampling-debug] decode={is_decode} -> device={r} mode={self.sample_on_device_mode} "
                                f"no_pen={ib.no_penalties} no_allowed={ib.no_allowed_token_ids} "
                                f"logitprocs={ib.sampling.has_active_logitsprocs()} maxlp={ib.max_num_logprobs} "
                                f"caps={self.model.model_capabilities} badw={bool(ib.sampling.bad_words_token_ids)} lp_cfg={bool(self.model_config.logits_processors)} pol={self.seeded_sampling_policy} "
                                f"temp={ib.sampling.temperature[: max(1, len(ib.req_id_to_index))].tolist()} "
                                f"topk={ib.sampling.top_k[: max(1, len(ib.req_id_to_index))].tolist()}",
                                flush=True,
                            )
                    return r

                cls.check_perform_device_sampling = wrapped

            loader.exec_module = exec_module
            return spec

    import importlib.util  # noqa: E402

    sys.meta_path.insert(0, _Hook())
