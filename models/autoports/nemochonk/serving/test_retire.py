# SPDX-License-Identifier: Apache-2.0
"""CPU-only coverage of the B8 retirement probe and server isolation."""

import array
import io
import json
import os
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ..tt.prefix.cache import PrefixCache
from . import check_retire, launch
from .adapter import NemoChonkForCausalLM
from .project_eval import Agents, IDs
from .prompt_kv import PageAudit
from .retire_adapter import RetirementProbe, observe_aborts

FLAGS = [
    "--users",
    "8",
    "--prefix-slots",
    "32",
    "--dev-mode",
    "--kv-tokens",
    "524288",
    "--prefill-1024",
    "--context",
    "131072",
    "--chunk",
    "2048",
]


class TestRetire(unittest.TestCase):
    def test_scoped_worker(self):
        check_retire.check_geometry(launch.options(FLAGS))
        for key, val in dict(
            users=7,
            prefix_slots=31,
            context=65536,
            chunk=4096,
            kv_tokens=524256,
            dev_mode=False,
            no_resume_hit_cap=True,
            no_replay_generated=True,
            prefix_generated=True,
            prefix_tail=True,
            prefix_prompt_only=False,
            prefill_1024=False,
            pack_prefill=4,
            standin=True,
        ).items():
            opt = launch.options(FLAGS)
            setattr(opt, key, val)
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_retire.check_geometry(opt)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            launch.options([*FLAGS, "--prefix-retire"])
        with (
            patch.dict(os.environ),
            patch.object(launch, "TARGET", launch.TARGET),
            patch.object(launch, "serve") as serve,
            patch.object(sys, "argv", ["check_retire", "--worker", *FLAGS]),
        ):
            check_retire.worker()
            self.assertTrue(launch.TARGET.endswith(":RetirementProbe"))
            self.assertEqual(os.environ["NEMO_RETIRE_PROBE"], "retire")
            self.assertFalse(serve.call_args.args[0].prefix_retire)
        self.assertTrue(launch.TARGET.endswith(":NemoChonkForCausalLM"))

    def test_adapter_guards(self):
        prefix = PrefixCache(SimpleNamespace(capacity=32))
        gen = SimpleNamespace(max_seq_len=131072, prefix=prefix)
        model = RetirementProbe(gen, 8, 262144)
        model.prefix_slots = 32
        model.release_kv_gate = lambda: None
        with TemporaryDirectory() as tmp:
            env, _ = launch.command(launch.options(FLAGS), tmp)
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(NemoChonkForCausalLM, "allocate_kv_cache", return_value=1),
        ):

            def allocate(pages=16392):
                return model.allocate_kv_cache((pages, 1, 32, 256), torch.bfloat16, 72)

            with self.assertRaises(ValueError):
                allocate()
            os.environ["NEMO_RETIRE_PROBE"] = "retire"
            for key in (
                "NEMO_PREFIX_PROMPT_ONLY",
                "NEMO_RESUME_HIT_CAP",
                "NEMO_REPLAY_GENERATED",
                "VLLM_SERVER_DEV_MODE",
            ):
                with patch.dict(os.environ, {key: "0"}), self.assertRaises(ValueError):
                    allocate()
            with self.assertRaises(ValueError):
                allocate(16384)
            self.assertFalse(prefix.retire)
            self.assertEqual(allocate(), 1)
            self.assertTrue(prefix.retire)

    def test_contested_slot_and_abort(self):
        # The two scheduler owners share a snapshot. A cancelled
        # admission cannot make the second owner safe to evict.
        bank = SimpleNamespace(capacity=32, copy=lambda *a, **kw: None)
        cache = PrefixCache(bank, retire=True)
        ids = torch.arange(96)
        cache.save(0, ids)
        cache.release(0)
        left, right = IDs(range(120), 0), IDs(range(130), 0)
        self.assertEqual(cache.clip(left, 96), 96)
        self.assertEqual(cache.clip(right, 96), 96)
        del left
        cache.restore(1, ids)
        self.assertEqual(cache.retired, 0)
        for n in range(1, 41):
            cache.save(2, ids + n)
            cache.release(2)
        self.assertEqual(cache.clip(right, 96), 96)
        del right
        self.assertFalse(cache.pins)
        owner = IDs(range(130), 0)
        owner.data[31] += 1
        self.assertEqual(cache.clip(owner, 96), 0)
        owner.data[31] -= 1
        self.assertEqual(cache.clip(owner, 96), 96)
        cache.restore(3, ids)
        cache.save(3, torch.arange(128))
        self.assertEqual(cache.retired, 1)
        self.assertEqual(cache.clip(owner, 96), 0)
        with self.assertRaises(RuntimeError):
            cache.restore(0, ids)

    def test_abort_confirmation(self):
        class Manager:
            def free(self, request):
                return request.request_id

            pop_blocks_for_free = free

        manager = Manager()
        original = Manager.free
        audit = PageAudit(io.StringIO())
        audit.seen.add("cancelled")
        release = observe_aborts(Manager, audit)
        for rid, status in (
            ("other", "FINISHED_ABORTED"),
            ("cancelled", "FINISHED_STOPPED"),
            ("cancelled", "FINISHED_ABORTED"),
        ):
            self.assertEqual(manager.free(SimpleNamespace(request_id=rid, status=SimpleNamespace(name=status))), rid)
        self.assertEqual(
            manager.pop_blocks_for_free(
                SimpleNamespace(request_id="cancelled", status=SimpleNamespace(name="FINISHED_ABORTED"))
            ),
            "cancelled",
        )
        release()
        self.assertIs(Manager.pop_blocks_for_free, original)
        self.assertIs(Manager.free, original)
        row, deferred = map(json.loads, audit.stream.getvalue().splitlines())
        self.assertEqual(row, deferred)
        self.assertEqual(row, dict(event="abort", request="cancelled"))
        for rid in ("cancelled", "different"):
            with (
                patch.object(check_retire, "lines", return_value=[dict(event="hit", request=rid), row]),
                patch.object(
                    check_retire, "urlopen", return_value=io.BytesIO(b'data: {"choices":[{"token_ids":[17]}]}\n')
                ),
            ):

                def run():
                    check_retire.disconnect(
                        "http://127.0.0.1", [1], 1, SimpleNamespace(stat=lambda: SimpleNamespace(st_size=0))
                    )

                if rid == "cancelled":
                    run()
                else:
                    with self.assertRaises(AssertionError):
                        run()

    def test_pressure_guard(self):
        tasks = [[(0.01, array.array("i", range(n)), 7) for n in [65, 130, 195]]]
        costs = {n: (1, 1) for n in (128, 512, 1024, 2048)}
        for users, slots, pressure in [(7, 32, True), (8, 16, True), (8, 32, False)]:
            with self.assertRaises(ValueError):
                Agents(tasks, users, slots, retire=True, pressure=pressure, costs=costs)
        result = Agents(tasks, 8, 32, count=8, retire=True, pressure=True, costs=costs).run()
        self.assertEqual(result["retired_pins"], 16)
        self.assertEqual(result["lost_hits"], 0)
