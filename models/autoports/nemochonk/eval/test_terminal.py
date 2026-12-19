# SPDX-License-Identifier: Apache-2.0
"""Host-side tests. These tests neither open a device nor run a container."""

import contextlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import terminal
else:
    import terminal


def archive(name, kind=tarfile.REGTYPE):
    out = io.BytesIO()
    with tarfile.open(mode="w", fileobj=out) as f:
        entry = tarfile.TarInfo(name)
        entry.type = kind
        entry.size = 1 if entry.isfile() else 0
        f.addfile(entry, io.BytesIO(b"x"))
    return out.getvalue()


class TerminalTests(unittest.TestCase):
    def test_only_expected_regular_files(self):
        with patch.object(terminal, "docker", return_value=(0, archive("model/f.py"))):
            result = terminal.collect("container", "/app/model", 1 << 20)
        with tarfile.open(fileobj=io.BytesIO(result)) as f:
            self.assertEqual(f.getnames(), ["app/model/f.py"])
            self.assertEqual(f.extractfile("app/model/f.py").read(), b"x")
        for name in ["other", "/app/model", "model/../other"]:
            with patch.object(terminal, "docker", return_value=(0, archive(name))):
                with self.assertRaises(ValueError):
                    terminal.collect("container", "/app/model", 1 << 20)
        for mode in [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE]:
            with patch.object(terminal, "docker", return_value=(0, archive("model/entry", mode))):
                with self.assertRaises(ValueError):
                    terminal.collect("container", "/app/model", 1 << 20)

    def test_missing_artifact_differs_from_transfer_failure(self):
        with patch.object(terminal, "docker", return_value=(1, b"Could not find the file")):
            self.assertIsNone(terminal.collect("container", "/app/model", 1 << 20))
        with patch.object(terminal, "docker", return_value=(1, b"unexpected EOF")):
            with self.assertRaises(ValueError):
                terminal.collect("container", "/app/model", 1 << 20)

    def verify(self, rc, text=None, value=None):
        missing = (1, b"No such file or directory")
        calls = [
            (0, b""),
            (rc, b""),
            (0, str(text).encode()) if text is not None else missing,
            (0, json.dumps({"reward": value}).encode()) if value is not None else missing,
        ]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(terminal, "run_container", return_value=contextlib.nullcontext("container")),
            patch.object(terminal, "docker", side_effect=calls),
        ):
            return terminal.score_solution({"timeout": 1}, {}, Path(d))

    def test_verifier_status(self):
        self.assertEqual(self.verify(0, text=1), 1)
        self.assertEqual(self.verify(0, value=1), 1)
        self.assertEqual(self.verify(0, text=0, value=0), 0)
        self.assertEqual(self.verify(1, text=0), 0)
        with self.assertRaises(RuntimeError):
            self.verify(1, text=1)
        with self.assertRaises(RuntimeError):
            self.verify(0, text=1, value=0)
        with self.assertRaises(RuntimeError):
            self.verify(2, text=1, value=1)
        with self.assertRaises(RuntimeError):
            self.verify(0)
        with self.assertRaises(ValueError):
            self.verify(0, value=0.8)


if __name__ == "__main__":
    unittest.main()
