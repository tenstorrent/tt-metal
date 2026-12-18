# SPDX-License-Identifier: Apache-2.0
"""Exercise lossless agent capture through a fake vLLM chat generator."""

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .test_scan import save, turn
from .trajectory import install_token_log, load_turns, overlap


class TestTrajectory(unittest.TestCase):
    def test_capture_and_load(self):
        class Handler:
            async def chat_completion_full_generator(self, request, result_generator, request_id, *args, **kwargs):
                return [x async for x in result_generator]

        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "swe-easy"
            (folder / "agent_dataset").mkdir(parents=True)
            replies = root / "replies"
            replies.mkdir()
            save(folder / "manifest.json", {})
            save(folder / "agent_dataset/test.json", [dict(instance_id="task", problem_statement="Find a file")])
            path = root / "token-ids.jsonl"
            install_token_log(Handler, path)
            install_token_log(Handler, path)
            for i in range(2):
                rid = "id" + str(i)
                prompt = list(range(340 + i * 10))
                output = [11] * 51 + [2]
                items = [
                    SimpleNamespace(finished=False),
                    SimpleNamespace(
                        finished=True, prompt_token_ids=prompt, outputs=[SimpleNamespace(token_ids=output)]
                    ),
                ]

                async def stream():
                    for raw in items:
                        yield raw

                result = asyncio.run(Handler().chat_completion_full_generator(None, stream(), rid))
                self.assertEqual(result, items)
                body = turn(rid)
                body["usage"]["prompt_tokens"] = len(prompt)
                save(replies / f"{i}.body", body)
                save(replies / f"{i}.request", dict(messages=[dict(role="user", content="Find a file")]))
            turns = load_turns(root)
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[1], dict(id="id1", prompt=prompt, output=output))
            self.assertEqual(overlap(turns[0]["prompt"], prompt), 320)
            body["usage"]["prompt_tokens"] = 1
            save(replies / "1.body", body)
            with self.assertRaisesRegex(ValueError, "Token counts differ"):
                load_turns(root)

    def test_alignment(self):
        self.assertEqual(overlap([1] * 96, [1] * 96), 64)
        self.assertEqual(overlap([1] * 96, [1] * 96 + [2]), 96)
        self.assertEqual(overlap([1] * 96, [1] * 35 + [2]), 32)
        self.assertEqual(overlap([1] * 96, [2] * 96), 0)
