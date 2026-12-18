"""mini-SWE-agent model class for Gemma 4 served by vLLM (loaded with --model-class swe_model.GemmaLitellmModel).

mini sends back every field of the previous assistant messages, including litellm's `provider_specific_fields`.
This class sends `reasoning_content` back only when KEEP_REASONING=1 (the card keeps thinking across the tool
calls of one turn; the chat template renders it as a thought channel after the last user message) and always
drops `provider_specific_fields`.
"""

import os

from minisweagent.models.litellm_model import LitellmModel


class GemmaLitellmModel(LitellmModel):
    def _prepare_messages_for_api(self, messages):
        keep = os.environ.get("KEEP_REASONING", "1") == "1"
        prepared = super()._prepare_messages_for_api(messages)
        out = []
        for m in prepared:
            m = dict(m)
            m.pop("provider_specific_fields", None)
            if not keep:
                m.pop("reasoning_content", None)
                m.pop("reasoning", None)
            out.append(m)
        return out
