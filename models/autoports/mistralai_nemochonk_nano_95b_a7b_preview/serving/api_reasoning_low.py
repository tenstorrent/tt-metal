"""pytest plugin for the API parameter suite (probe run only, never the reported run): adds reasoning_effort="low" to
every chat request that does not set it. NemoChonk always thinks (reasoning_effort accepts only low/high/max, absent =
high; vLLM rejects chat_template_kwargs for Mistral tokenizers), so the suite's content checks with short max_tokens
see an empty `content`. This probe shows whether each parameter works once the reasoning leaves room for content.
Use: PYTHONPATH=<this dir>:$PYTHONPATH pytest ... -p api_reasoning_low"""
import requests

_post = requests.post


def _post_low(url, *a, json=None, **kw):
    if isinstance(json, dict) and "messages" in json and "reasoning_effort" not in json:
        json = {**json, "reasoning_effort": "low"}
    return _post(url, *a, json=json, **kw)


requests.post = _post_low
