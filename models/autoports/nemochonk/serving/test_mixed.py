# SPDX-License-Identifier: Apache-2.0
"""Mixed seed defaults and paired CPU readbacks on the fake device."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ..tt.test_generator import engine
from .launch import command, options
from .sampler.reference import VOCAB, pack, pick


def mixed(rows, n):
    params = SimpleNamespace(
        seed=[2**61 + i for i in range(n)],
        temperature=[0.9 if i in rows else 0.0 for i in range(n)],
        min_p=[0.005] * n,
        top_p=[1.0] * n,
        top_k=[VOCAB] * n,
    )
    return SimpleNamespace(rows=rows, policy=params, tokens=torch.full((n,), -1, dtype=torch.long))


def start():
    model, gen, runtime, backend = engine(4, first=True)
    model.model_capabilities.update(device_seeded_companions=True)
    return model, gen, runtime, backend


class TestMixed(unittest.TestCase):
    def test_cli(self):
        flag = "--device-seeded-companions"
        disabled = "--no-device-seeded-companions"
        for flags, expected in [([], "1"), ([flag], "1"), ([disabled], "0"), (["--prefix-slots", "4"], "1")]:
            with TemporaryDirectory() as temp:
                env, _ = command(options(flags), temp)
            self.assertEqual(env["NEMO_DEVICE_SEEDED_COMPANIONS"], expected)
        for bad in (
            ["--standin"],
            ["--device-penalties"],
            ["--seeded-sampling-policy", "host"],
            ["--no-device-prefill"],
            ["--prefix-slots", "2", "--prefix-generated"],
            ["--dev-mode", "--prefix-slots", "2", "--audit-prefix-pages", "dummy"],
        ):
            self.assertFalse(options(bad).device_seeded_companions)
            self.assertFalse(options([disabled, *bad]).device_seeded_companions)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                options([flag, *bad])

    def test_negative_control(self):
        from . import check_mixed

        enable, disable = "--device-seeded-companions", "--no-device-seeded-companions"
        for switches, active in (
            ([], True),
            ([enable], True),
            ([disable], False),
            (["--control"], False),
            (["--control", disable], False),
        ):
            with (
                patch("sys.argv", ["probe", "dummy", *switches]),
                patch.object(check_mixed.torch, "load", return_value={"input_ids": torch.arange(512)}),
                patch.object(check_mixed, "server") as server,
                patch.object(check_mixed, "run") as run,
            ):
                check_mixed.main()
                flags = server.call_args.args[0]
                self.assertEqual(options(flags).device_seeded_companions, active)
                self.assertEqual(run.call_args.args[-1], active)
                self.assertEqual(flags.count(disable), int(not active))
                self.assertEqual(flags.count(enable), int(enable in switches))
        with (
            patch("sys.argv", ["probe", "dummy", "--control", enable]),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit),
        ):
            check_mixed.main()

    def test_masked_prefill(self):
        model, gen, runtime, _ = start()
        plan = mixed((0, 2), 3)
        kwargs = dict(
            tokens=torch.arange(24).reshape(3, 8),
            page_table=torch.tensor([[2], [3], [1]]),
            start_pos=[0] * 3,
            prompt_lens=[6, 7, 8],
            prefill_sampling_mask=[True, False, True],
            empty_slots=[1, 3, 0],
            enable_trace=False,
        )
        with self.assertRaisesRegex(ValueError, "Intermediate"):
            model.prefill_forward(**kwargs, kv_cache=model.cache, seeded_plan=mixed((1,), 3))
        before = gen.policy.copy()
        raw = model.prefill_forward(**kwargs, kv_cache=model.cache, seeded_plan=plan)
        host, *_ = start()
        control = host.prefill_forward(**kwargs, kv_cache=host.cache)
        self.assertTrue(torch.equal(raw, control))
        self.assertTrue((before == gen.policy).all())
        self.assertEqual([pos for _, pos in runtime.first_draws], [5, 7])
        self.assertEqual(runtime.logit_reads, [True, False])
        device, *_ = start()
        expected = device.prefill_forward(**kwargs, kv_cache=device.cache, sampling_params=plan.policy)
        self.assertEqual(plan.tokens.tolist(), [int(expected[0, 0]), -1, int(expected[2, 0])])

    def test_queued_decode(self):
        model, gen, runtime, _ = start()
        b = gen.bindings[4]

        # Replace the fake runtime's greedy-only shortcut with the full oracle.
        def stochastic():
            active = gen.positions[0, :4] >= 0
            got = pick(b.logits[:, 0], runtime.policy, gen.positions[0, :4])
            gen.tokens[0, :4][active] = got[:4][active]
            gen.positions[0, :4][active] += 1

        b.sample_trace = runtime.capture(stochastic)
        kwargs = dict(
            tokens=torch.tensor([[1], [2], [3], [0]]),
            page_table=torch.tensor([[2], [4], [1], [0]]),
            kv_cache=model.cache,
            enable_trace=True,
            read_from_device=False,
            reload_inputs=True,
            reload_page_table=False,
            reload_sampling_params=False,
            reset_sampling_state=False,
        )

        def submit(pos, remap):
            plan = mixed((0, 2), 4)
            output = model.decode_forward(**kwargs, start_pos=[pos] * 3 + [-1], slot_remap=remap, seeded_plan=plan)
            expected = pick(b.logits[:, 0], pack(plan.policy), [pos] * 3 + [-1])[:3]
            handles, events = model.read_decode_output(output, async_read=True)
            self.assertEqual(len(events), 2)
            self.assertEqual(plan.tokens.tolist(), [-1] * 4)
            self.assertIsNone(gen.resident)
            return plan, expected, handles, b.logits.clone()

        a = submit(0, [1, 3, 0, 2])
        b2 = submit(1, None)
        for plan, expected, handles, logits in (b2, a):
            raw = model.process_decode_output_host(handles, is_tokens=False)
            self.assertTrue(torch.equal(raw, logits))
            self.assertTrue(torch.equal(plan.tokens[:3], expected))
        self.assertEqual(gen.ends, [2, 2, 0, 2])
        kwargs.update(reload_sampling_params=True, reset_sampling_state=True, read_from_device=True)
        normal = mixed((1,), 4)
        chosen = model.decode_forward(**kwargs, start_pos=[2] * 3 + [-1], sampling_params=normal.policy)
        self.assertTrue(torch.equal(chosen[:3, 0], pick(b.logits[:, 0], pack(normal.policy), [2, 2, 2, -1])[:3]))

    def test_reject_bad_plan(self):
        model, *_ = start()
        for plan in (mixed((1,), 1), mixed((0, 0), 1), mixed((), 1), mixed((0,), 2)):
            with self.assertRaisesRegex(ValueError, "Invalid mixed seed plan"):
                model._check_seeded(plan, None, 1)
        model.model_capabilities.update(device_seeded_companions=False)
        with self.assertRaisesRegex(ValueError, "Invalid mixed seed plan"):
            model._check_seeded(mixed((0,), 1), None, 1)

    def test_probe_routing(self):
        from .check_mixed import check_coverage, scores

        case = dict(
            draws=dict(prefill=1, decode=6),
            steps=dict(device_first_tokens=1, host_steps=6, decode_steps=6, decode_buckets={1: 6}),
        )
        check_coverage("scored", case, True)
        with self.assertRaises(AssertionError):
            check_coverage("scored", case, False)
        case["steps"].update(decode_buckets={2: 3, 1: 3}, host_steps=3)
        check_coverage("staggered", case, True)
        case["draws"]["decode"] = 2
        with self.assertRaises(AssertionError):
            check_coverage("staggered", case, True)
        valid = dict(tokens=[3], logprobs=dict(token_logprobs=[-0.25], top_logprobs=[{"token_id:3": -0.25}]))
        self.assertEqual(scores(valid), [-0.25])
        with self.assertRaises(AssertionError):
            scores(dict(valid, tokens=[7]))
