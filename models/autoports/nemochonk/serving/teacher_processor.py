# SPDX-License-Identifier: Apache-2.0
"""vLLM-only entry point for the single-client diagnostic."""

from pathlib import Path

from vllm.v1.sample.logits_processor.interface import LogitsProcessor

from .teacher import ScheduledReplay


class Forced(ScheduledReplay, LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(Path.cwd())
