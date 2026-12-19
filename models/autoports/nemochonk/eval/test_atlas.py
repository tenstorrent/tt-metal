# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for the Atlas client, Vibe bridge and blinded vote scorer."""

import gzip
import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import atlas, atlas_grade, vibe
else:
    import atlas
    import atlas_grade
    import vibe


class Sampling(unittest.TestCase):
    def test_order(self):
        rows = [dict(category="Q", repository_url="a", task_id=f"a{i}") for i in range(4)]
        rows += [dict(category="R", repository_url="b", task_id=f"b{i}") for i in range(4)]
        rows.append(dict(rows[0], category="Security", task_id="unsafe"))
        ranked = atlas.order(rows)
        self.assertEqual(sorted(r["task_id"] for r in ranked), sorted(r["task_id"] for r in rows[:-1]))
        self.assertEqual(len({r["repository_url"] for r in ranked[:2]}), 2)
        self.assertEqual(ranked, atlas.order(list(reversed(rows))))
        self.assertEqual(atlas.exclusion(25, rows[0]), "prompt scope")
        self.assertEqual(
            atlas.exclusion(0, dict(rows[0], repository_url="paperless-ngx/paperless-ngx")), "reset denied"
        )
        with self.assertRaises(ValueError):
            atlas.selection(rows, 0, 1)

    def test_reject_unpinned(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for p in ("runtime.tar", atlas.DATA):
                (base / p).write_text("tampered")
            with self.assertRaises(ValueError):
                vibe.verify_bundle(base, portable=True)
            with self.assertRaises(ValueError):
                atlas.data(base)


class Bridge(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model="test", api_base="http://127.0.0.1:8888/v1", timeout=1)
        self.request = dict(model="test", messages=[dict(role="user", content="hello")], stream=True)

    def test_local_only(self):
        self.assertEqual(vibe.endpoint(self.args.api_base), ("127.0.0.1", 8888))
        for url in (
            "http://example.org:88/v1",
            "http://192.0.2.1:88/v1",
            "http://secret@127.0.0.1:99/v1",
            "http://127.0.0.1:88/v1/other",
        ):
            with self.assertRaises(ValueError):
                vibe.endpoint(url)
        for bad in (
            dict(model="different"),
            dict(messages=[dict(role="user", content=[dict(type="image_url")])]),
            dict(tools=[dict(type="web_search")]),
        ):
            with self.assertRaises(ValueError):
                vibe.chat_request(self.args, {**self.request, **bad})

    def test_settings(self):
        params = vibe.chat_request(
            self.args,
            {
                **self.request,
                "chat_template_kwargs": {},
                "stream_options": {"bad": 1},
                "temperature": 0,
                "reasoning_effort": "low",
                "max_tokens": 20,
                "api_key": "bad",
            },
        )
        self.assertEqual(
            params,
            dict(
                **self.request,
                stream_options=dict(include_usage=True),
                temperature=1,
                top_p=1,
                min_p=0.005,
                reasoning_effort="max",
            ),
        )

    def test_reject_mounts_or_credentials(self):
        cid = "c" * 64
        host = dict(
            NetworkMode="none",
            Privileged=False,
            CapAdd=None,
            CapDrop=["ALL"],
            Devices=[],
            DeviceRequests=None,
            PidMode="",
            IpcMode="private",
            SecurityOpt=["no-new-privileges"],
        )
        meta = dict(Id=cid, HostConfig=host, Mounts=[], Image="img", Config=dict(Env=["X=1"]))
        with patch.object(vibe.subprocess, "check_output", side_effect=[json.dumps([meta]), json.dumps([meta])]):
            vibe.verify_container(cid)
        for update in (
            dict(Mounts=[{}]),
            dict(HostConfig=dict(host, NetworkMode="bridge")),
            dict(HostConfig=dict(host, Privileged=True)),
            dict(Config=dict(Env=["Y=1"])),
        ):
            with patch.object(
                vibe.subprocess, "check_output", side_effect=[json.dumps([{**meta, **update}]), json.dumps([meta])]
            ):
                with self.assertRaises(ValueError):
                    vibe.verify_container(cid)

    def test_stream(self):
        class Response(list):
            status = 200

        response = Response()
        delta = [
            {"reasoning": "think"},
            {"tool_calls": [{"index": 0, "function": {"name": "bash", "arguments": "{"}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]},
        ]
        for i, d in enumerate(delta):
            obj = dict(id="x", choices=[dict(delta=d, finish_reason="tool_calls" if i == 2 else None)])
            response.append(b"data: " + json.dumps(obj).encode() + b"\n")
        response.extend([b'data: {"id":"x","usage":{"prompt_tokens":2,"completion_tokens":3}}\n', b"data: [DONE]\n"])
        with TemporaryDirectory() as tmp, patch.object(vibe.http.client, "HTTPConnection") as conn:
            conn.return_value.getresponse.return_value = response
            frames = []
            record = {}
            path = Path(tmp) / "history.gz"
            self.assertEqual(vibe.relay(self.args, self.request, frames.append, record, path), "")
            self.assertEqual(
                hashlib.sha256(gzip.decompress(path.read_bytes()).strip()).hexdigest(), record["request_sha256"]
            )
            self.assertEqual(record["id_response"], "x")
            self.assertEqual(record["calls"], [dict(name="bash", arguments="{}")])
            self.assertGreaterEqual(record["ttft_s"], 0)
            self.assertEqual(record["finish_reason"], "tool_calls")
            self.assertEqual(frames[:-1], response)
            response.pop()
            with self.assertRaises(ValueError):
                vibe.relay(self.args, self.request, frames.append, {})


class Vote(unittest.TestCase):
    def setUp(self):
        self.yes = dict(reason="Evidence matches.", evidence=["result"], verdict="YES")
        self.no = dict(reason="Absent.", evidence=[], verdict="NO")
        self.polarity = {"a": True, "b": False}
        self.ballots = [dict(a=self.yes, b=self.no) for _ in range(3)] + [dict(a=self.no, b=self.yes) for _ in range(2)]

    def test_majority_then_polarity(self):
        passed, criteria = atlas_grade.tally(self.polarity, self.ballots)
        self.assertTrue(passed)
        self.assertEqual(criteria["b"]["yes"], 2)
        self.ballots[2]["b"] = self.yes
        self.assertFalse(atlas_grade.tally(self.polarity, self.ballots)[0])
        del self.ballots[0]["a"]
        result, criteria = atlas_grade.tally(self.polarity, self.ballots)
        self.assertIsNone(result)
        self.assertEqual(criteria["a"]["missing"], [1])

    def test_strict_json(self):
        for bad in (
            dict(self.yes, evidence="bad"),
            dict(self.yes, other=1),
            dict(self.yes, verdict="yes"),
            {"verdict": "NO"},
        ):
            with self.assertRaises(ValueError):
                atlas_grade.vote(bad)
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=atlas_grade.unique)
        with self.assertRaises(ValueError):
            atlas_grade.tally(self.polarity, self.ballots[:-1])

    def test_exact_template(self):
        config = dict(
            model_id="test",
            user_prompt_template="{problem_statement} {answer_date} {model_answer} {title}",
            system_prompt="judge",
            reasoning_effort="xhigh",
            max_completion_tokens=16384,
            response_format={},
        )
        packet = dict(
            problem_statement="Question", model_answer="answer", answer_date="2026-12-19", criteria={"id": 'a "quote"'}
        )
        request = atlas_grade.render(config, packet, "id")
        self.assertEqual(request["messages"][1]["content"], "Question 2026-12-19 answer " + json.dumps('a "quote"'))

    def test_automatic_zeros(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "judges"
            records = {
                name: (None, {}, dict(category="C", repo="R", language="L", automatic_zero=name))
                for name in ("tracked_changes", "task_limit", "attempt_error")
            }
            atlas_grade.export(root, {}, records)
            result = atlas_grade.score(root, {}, records)["summary"]
            self.assertEqual(result["overall"]["n"], 3)
            self.assertEqual(result["overall"]["correct"], 0)
            self.assertTrue(result["complete"])

    def test_unscored_and_score(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "judges"
            records = {"task": ({"question": "x"}, self.polarity, dict(category="C", repo="R", language="L"))}
            atlas_grade.export(root, {}, records)
            self.assertEqual(atlas_grade.score(root, {}, records)["summary"]["missing_votes"], 10)
            for i, item in enumerate(self.ballots, 1):
                atlas.dump(root / "votes" / str(i) / "task.json", item)
            self.assertEqual(atlas_grade.score(root, {}, records)["summary"]["pending_refusals"], ["task"])
            atlas.dump(root / "refusals.json", {"task": dict(blocked=True, reason="refusal")})
            self.assertEqual(atlas_grade.score(root, {}, records)["summary"]["overall"]["correct"], 0)
            atlas.dump(root / "refusals.json", {"task": dict(blocked=False, reason="answered")})
            summary = atlas_grade.score(root, {}, records)["summary"]
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["overall"]["correct"], 1)
            other = deepcopy(records)
            other["task"][0]["question"] = "y"
            with self.assertRaises(ValueError):
                atlas_grade.score(root, {}, other)


if __name__ == "__main__":
    unittest.main()
