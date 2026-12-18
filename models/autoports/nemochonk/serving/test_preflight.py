# SPDX-License-Identifier: Apache-2.0
"""CPU checks for missing plugin support and incomplete local snapshots."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .preflight import CAPABILITIES, SPEC, capability_calls, check_weights


class Preflight(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shard = self.root / "fixture.safetensors"
        self.params = self.root / "params.json"
        self.params.write_bytes(b"{}")
        header = b'{"example":{"dtype":"U8","data_offsets":[0,3],"shape":[3]}}'
        payload = len(header).to_bytes(8, "little") + header + b"abc"
        self.shard.write_bytes(payload)
        self.manifest = dict(
            model=SPEC["hf_model"],
            revision=SPEC["hf_revision"],
            metadata={self.params.name: hashlib.sha256(b"{}").hexdigest()},
            shards={
                self.shard.name: dict(
                    header_sha256=hashlib.sha256(header).hexdigest(),
                    bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest(),
                )
            },
        )

    def test_snapshot(self):
        info = check_weights(self.root, self.manifest, full=True)
        self.assertEqual(info["shards"], 1)
        self.assertTrue(info["full_sha256"])
        initial = self.shard.read_bytes()
        self.shard.write_bytes(initial[:-1] + b"d")
        self.assertFalse(check_weights(self.root, self.manifest)["full_sha256"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            check_weights(self.root, self.manifest, full=True)
        self.shard.write_bytes(initial[:8] + b"!" + initial[9:])
        with self.assertRaisesRegex(ValueError, "header"):
            check_weights(self.root, self.manifest)
        self.shard.write_bytes(initial[:-1])
        with self.assertRaisesRegex(ValueError, "bytes"):
            check_weights(self.root, self.manifest)
        self.shard.unlink()
        with self.assertRaises(FileNotFoundError):
            check_weights(self.root, self.manifest)
        self.params.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "metadata"):
            check_weights(self.root, self.manifest)

    def test_plugin(self):
        for stem, names in CAPABILITIES.items():
            (self.root / f"{stem}.py").write_text(
                "\n".join(f"get_model_capability_flag(model, {key!r})" for key in names)
            )
        capability_calls(self.root)
        runner = self.root / "model_runner.py"
        runner.write_text(
            runner.read_text().replace("host_resume_sampling_history", "obsolete") + "\n# host_resume_sampling_history"
        )
        with self.assertRaisesRegex(ValueError, "host_resume_sampling_history"):
            capability_calls(self.root)
        runner.unlink()
        with self.assertRaisesRegex(ValueError, "Missing plugin module"):
            capability_calls(self.root)
