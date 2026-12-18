# SPDX-License-Identifier: Apache-2.0
"""Request correlation and independent long-cap diagnostics on CPU."""

import json
import unittest
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ..report_api import explain
from .api_evidence import evidence, replay, summary


class TestApiEvidence(unittest.TestCase):
    def test_correlation(self):
        key = "test_non_uniform_seeding"
        case = dict(
            test_start_ts=datetime.fromtimestamp(10).isoformat(),
            test_end_ts=datetime.fromtimestamp(11).isoformat(),
            test_node_name=key,
            status="failed",
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "replies"
            directory.mkdir()
            for i, seed in enumerate((0, 0, 1, 2, 3)):
                stamp = 10_000_000_000 + 300_000_000 * i
                request = dict(seed=seed, max_tokens=50, temperature=0.9)
                message = dict(content=None, reasoning="thinking")
                reply = dict(id=f"token{i}", choices=[dict(finish_reason="length", message=message)])
                (directory / f"{stamp}-id.request").write_text(json.dumps(request))
                (directory / f"{stamp}-id.body").write_text(json.dumps(reply))
            original = dict(results={key: [case]})
            traced = evidence(root, original)
            self.assertEqual([r["seed"] for r in traced[key]["requests"]], [0, 0, 1, 2])
            self.assertEqual(traced[key]["requests"][0]["visible_chars"], [0])

            def reply(request, timeout):
                body = json.loads(request.data)
                self.assertEqual(body["max_tokens"], 512)
                self.assertEqual(body["temperature"], 0.9)
                data = dict(id="sample", choices=[dict(finish_reason="stop", message=dict(content=str(body["seed"])))])
                return BytesIO(json.dumps(data).encode())

            with patch("models.autoports.nemochonk.serving.api_evidence.urlopen", side_effect=reply):
                replay(root, "http://invalid", traced)
            self.assertEqual(original["results"][key][0]["status"], "failed")
            counts = json.loads((root / f"diagnostic-{key}.json").read_text())["counts"]
            self.assertEqual(counts, dict(unique_zero=1, unique_varied=2, visible=4, requests=4))

    def test_stop_during_reasoning(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "replies"
            directory.mkdir()
            request = dict(stop=["Stop"], max_tokens=1024)
            path = directory / "case.request"
            path.write_text(json.dumps(request))
            groups = {"test_stop[0]": dict(group="test_stop", status="failed", requests=[dict(file=path.name)])}

            def reply(request, timeout):
                body = json.loads(request.data)
                self.assertEqual(body["seed"], 42)
                self.assertEqual(body["max_tokens"], 1024)
                stopped = "stop" in body
                reason = "Stop" if stopped else None
                message = dict(reasoning="Say " if stopped else "Say StopIt", content=None if stopped else "1 2 3")
                choice = dict(message=message, finish_reason="stop", stop_reason=reason)
                return BytesIO(json.dumps(dict(id="sample", choices=[choice])).encode())

            with patch("models.autoports.nemochonk.serving.api_evidence.urlopen", side_effect=reply):
                replay(root, "http://invalid", groups)
            self.assertEqual(json.loads(path.read_text()), request)
            (row,) = json.loads((root / "diagnostic-test_stop[0].json").read_text())
            self.assertTrue(row["exact_prefix"])
            self.assertIsNone(row["stopped"]["content"])
            self.assertEqual(groups["test_stop[0]"]["status"], "failed")

    def test_echo_requires_matching_prefix_and_limit(self):
        key = "test_coherence_verbatim_echo"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "replies").mkdir()
            path = root / "replies/echo.request"
            sent = dict(messages=[dict(content="Echo: Two.")], max_tokens=4)
            path.write_text(json.dumps(sent))
            choice = dict(finish_reason="length", message=dict(content="Two", reasoning="Plan"))
            original = dict(id="chatcmpl-echo", choices=[choice], usage=dict(completion_tokens=4))
            path.with_suffix(".body").write_text(json.dumps(original))
            group = dict(group=key, requests=[summary(path, sent, original)])
            for prefix, expected in (("Wrong", "Needs investigation"), ("Plan", "Output cap")):
                probe = dict(original=path.name, content="Two.", reasoning=prefix, usage=dict(completion_tokens=5))
                (root / f"diagnostic-{key}.json").write_text(json.dumps(dict(results=[probe])))
                self.assertEqual(explain(root, key, group, "failure", {})[0], expected)
            original["id"] = "wrong"
            path.with_suffix(".body").write_text(json.dumps(original))
            with self.assertRaises(ValueError):
                explain(root, key, group, "failure", {})
