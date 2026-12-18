# SPDX-License-Identifier: Apache-2.0
"""CPU validation of penalty transitions, padding and reuse."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch

from ...tt.test_generator import engine
from ..launch import command, options
from ..test_adapter import prefill
from .check_penalties import case
from .penalties import PROMPT, initial_history


class Penalties(unittest.TestCase):
    def test_initial_history(self):
        _, params, prompts, outputs, positions = case(4)
        with self.assertRaisesRegex(ValueError, "Missing decode"):
            initial_history(8, params, None, None, outputs[:, -1:], positions)
        positions[1] = -1
        controls, counts = initial_history(8, params, prompts, outputs, outputs[:, -1:], positions)
        self.assertEqual(counts[0, 0, 0], PROMPT + 2)
        self.assertEqual(counts[0, 0, 1023], 1001)
        self.assertEqual(counts[3, 0, -1], PROMPT + 2)
        self.assertEqual(counts[2, 2, 1023], 1001)
        self.assertFalse(counts[:, [1, 3, 4, 5, 6, 7]].any())
        self.assertFalse(controls[[1, 3, 4, 5, 6, 7]].any())
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            initial_history(8, params, prompts, outputs, outputs[:, -1:] + 1, positions)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            initial_history(8, params, prompts, outputs, outputs[:, -1:], positions + 1)
        order = [2, 0]
        for attr in vars(params):
            setattr(params, attr, [getattr(params, attr)[i] for i in order])
        _, moved = initial_history(8, params, prompts[order], outputs[order], outputs[order, -1:], positions[order])
        self.assertTrue(np.array_equal(moved[:, :2], counts[:, order]))

    def test_policy(self):
        for flag in ([], ["--device-penalties"]):
            with TemporaryDirectory() as scratch:
                env, _ = command(options(flag), scratch)
            self.assertEqual(env["NEMO_DEVICE_PENALTIES"], str(len(flag)))

    def test_resident_history_only_on_transition(self):
        model, _, runtime, _ = engine(2)
        runtime.sampler = Mock()
        table = torch.tensor([[3, 0, 0]])
        prompt = torch.arange(11).reshape(1, -1)
        first = prefill(model, prompt, table, slots=[1]).argmax(-1)
        _, params, _, _, _ = case(1)
        arguments = dict(
            tokens=first,
            start_pos=[11],
            page_table=table,
            kv_cache=model.cache,
            enable_trace=True,
            read_from_device=True,
            reload_page_table=False,
            sampling_params=params,
            prompt_tokens=prompt,
            output_tokens=first,
        )
        with patch.dict(model.model_capabilities, supports_device_penalties=True):
            model.decode_forward(
                **arguments,
                reload_inputs=True,
                reload_sampling_params=True,
                reset_sampling_state=True,
                slot_remap=[1, 0],
            )
            runtime.sampler.reload_history.assert_called_once_with(params, prompt, first, first, [11])
            model.decode_forward(
                **arguments, reload_inputs=False, reload_sampling_params=False, reset_sampling_state=False
            )
            self.assertEqual(runtime.sampler.reload_history.call_count, 1)
