# SPDX-License-Identifier: Apache-2.0
"""Check scaled history words without loading the device runtime."""

import os
import unittest
from unittest.mock import patch

import torch

from .gdp import history


class HistoryTest(unittest.TestCase):
    @patch.dict(os.environ, NEMO_GDP_HISTORY="native")
    def test_words(self):
        # Include both signs, subnormals and the largest finite half.
        words = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        magnitudes = words.bitwise_and(32767)
        raw = words[magnitudes < 0x7C00].view(torch.bfloat16)
        logical = history.unpack(raw)
        self.assertEqual(logical.dtype, torch.float32)
        self.assertTrue(torch.equal(logical, raw.view(torch.float16).float() / 64))
        self.assertTrue(torch.equal(raw.view(torch.int16), history.encode(logical).view(torch.int16)))

    def test_nonfinite(self):
        for v in (1024.0, -1024.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                history.encode(torch.tensor([v]))

    @patch.dict(os.environ, NEMO_GDP_HISTORY="explicit")
    def test_taps(self):
        values = torch.tensor([-0.75, 2.0**-30, 0.0, 0.015625, 0.875, 0.5, 0.25, -1.0])
        x = values.repeat(24, 374).bfloat16()
        old = x.clone()
        packed = history.tap_parameters(x)
        self.assertTrue(torch.equal(old, x))
        self.assertTrue(torch.equal(packed[:, :2816].view(torch.float16).float() / 32768, x[:, :2816].float()))
        self.assertTrue(torch.equal(packed[:, 2816:], x[:, 2816:]))

    def test_input_switch(self):
        for mode in ("decode", "prompt", "both", "off"):
            with patch.dict(os.environ, NEMO_GDP_INPUT=mode):
                self.assertEqual(history.wide_input("decode"), mode in ("decode", "both"))
                self.assertEqual(history.wide_input("prompt"), mode in ("prompt", "both"))
                with self.assertRaises(ValueError):
                    history.wide_input("prefill")
        with patch.dict(os.environ, NEMO_GDP_INPUT="native"):
            with self.assertRaises(ValueError):
                history.wide_input("prompt")

    def test_switch(self):
        with patch.dict(os.environ, NEMO_GDP_HISTORY="off"):
            t = torch.tensor([19.0])
            self.assertIs(history.unpack(t), t)
            self.assertIs(history.tap_parameters(t), t)
            self.assertEqual(history.flags(), [])
        for mode, value in [("native", "1"), ("explicit", "2"), ("nearest", "3")]:
            with patch.dict(os.environ, NEMO_GDP_HISTORY=mode):
                self.assertEqual(history.flags(), [("NEMO_GDP_HALF", value)])
        with patch.dict(os.environ, NEMO_GDP_HISTORY="auto"):
            with self.assertRaises(ValueError):
                history.enabled()
