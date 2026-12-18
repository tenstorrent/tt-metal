# SPDX-License-Identifier: Apache-2.0
"""Check the API, benchmark and direct-run L1 budget on CPU."""

import argparse
import json
import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ..tt.dispatch import ring_option, worker_l1_size
from .adapter import NemoChonkForCausalLM
from .launch import command, options
from .sweep import flags, settings


class TestDispatch(unittest.TestCase):
    def test_release_defaults_and_overrides(self):
        with patch.dict(os.environ, VLLM_SERVER_DEV_MODE="1"):
            for flags, dev, budget in (
                ([], "0", 524288),
                (["--users", "4", "--context", "4096"], "0", 16384),
                (["--users", "16", "--context", "131072"], "0", 524288),
                (["--users", "1", "--context", "1048576"], "0", 1048576),
                (["--prefix-slots", "16"], "0", 524288),
                (["--dev-mode", "--kv-tokens", "32800"], "1", 32800),
            ):
                args = options(flags)
                with TemporaryDirectory() as temp:
                    env, argv = command(args, temp)
                self.assertEqual(env["VLLM_SERVER_DEV_MODE"], dev)
                self.assertEqual(int(env["NEMO_KV_TOKENS"]), budget)
                self.assertEqual(args.trace_bytes, 64000000)
                self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
                with patch.dict(os.environ):
                    os.environ.pop("NEMO_KV_TOKENS", None)
                    if "--kv-tokens" in flags:
                        os.environ["NEMO_KV_TOKENS"] = str(args.kv_tokens)
                    self.assertEqual(
                        NemoChonkForCausalLM.get_max_tokens_all_users(
                            max_model_len=args.context, max_num_seqs=args.users
                        ),
                        budget,
                    )

    def test_worker_budget(self):
        benchmark = argparse.ArgumentParser()
        ring_option(benchmark)
        p = argparse.ArgumentParser()
        settings(p, context=4096)
        for args, kib, size in (
            ([], 133, 1394784),
            (["--ring-kib", "101"], 101, 1427552),
            (["--ring-kib", "133"], 133, 1394784),
            (["--ring-kib", "69"], 69, 1460320),
        ):
            values = benchmark.parse_args(args)
            self.assertEqual(worker_l1_size(values.ring_kib), size)
            low = options(flags(p.parse_args(args)))
            self.assertEqual(low.ring_kib, kib)
            self.assertEqual(low.trace_bytes, 64000000)
            with TemporaryDirectory() as temp:
                _, cmd = command(low, temp)
                tt = json.loads(cmd[cmd.index("--additional-config") + 1])["tt"]
                self.assertEqual(tt["worker_l1_size"], size)

    def test_too_small(self):
        with self.assertRaises(ValueError):
            worker_l1_size(32)
