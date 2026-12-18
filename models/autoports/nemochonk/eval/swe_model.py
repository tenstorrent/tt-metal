"""Capture successful API responses before mini-SWE-agent parses tool calls."""

import json
import os
import threading
import time
from pathlib import Path

from minisweagent.models.litellm_model import LitellmModel

LOG_LOCK = threading.Lock()


class LoggedModel(LitellmModel):
    def _query(self, messages, **kwargs):
        start = time.monotonic()
        response = super()._query(messages, **kwargs)
        row = {"elapsed_s": time.monotonic() - start, "response": response.model_dump(mode="json")}
        with LOG_LOCK, Path(os.environ["NEMOCHONK_SWE_REPLY_LOG"]).open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
        return response
