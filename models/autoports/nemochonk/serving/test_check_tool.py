# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the normally terminated tool reply."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import check_tool


class TestFramed(unittest.TestCase):
    def test_tokens(self):
        prompt = list(range(197))
        choice = dict(prompt_token_ids=prompt, token_ids=[34, 2], finish_reason="stop")
        usage = dict(completion_tokens=2, prompt_tokens=197, prompt_tokens_details=dict(cached_tokens=192))
        response = dict(id="id", choices=[choice], usage=usage)
        self.assertEqual(check_tool.validate(response, prompt, 512)["tokens"], [34, 2])
        for change in (dict(prompt_token_ids=prompt[::-1]), dict(token_ids=[34]), dict(finish_reason="length")):
            with self.assertRaises(AssertionError):
                check_tool.validate(dict(response, choices=[{**choice, **change}]), prompt, 512)

    def test_replay(self):
        prompt = list(range(197))
        cold = dict(tokens=[34, 123, 2], finish="stop", cached=0, id="a")
        warm = dict(cold, cached=192, id="b")
        with TemporaryDirectory() as tmp, patch.object(check_tool, "reset"), patch.object(
            check_tool, "generation"
        ) as generate:

            def run(second):
                generate.side_effect = [cold, second]
                return check_tool.probe(None, prompt, [34, 45, 2], 512, Path(tmp) / "reply.json")

            self.assertEqual(run(warm), 192)
            for changed in (dict(warm, cached=0), dict(warm, tokens=[34, 45, 2]), dict(warm, finish="length")):
                with self.assertRaises(AssertionError):
                    run(changed)
