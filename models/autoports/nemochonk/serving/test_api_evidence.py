# SPDX-License-Identifier: Apache-2.0
"""Request correlation and independent long-cap diagnostics on CPU."""

import json
import unittest
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .api_evidence import evidence, replay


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
