# SPDX-License-Identifier: Apache-2.0
"""Instrument the ephemeral test server only, after both revisions are checked out."""
import os
from pathlib import Path


def insert(path, anchor, code):
    source = path.read_text()
    assert source.count(anchor) == 1, (path, "missing or ambiguous insertion point")
    updated = source.replace(anchor, anchor + code)
    compile(updated, str(path), "exec")
    path.write_text(updated)


if __name__ == "__main__":
    insert(
        Path(os.environ["PLUGIN_DIR"]) / "src/vllm_tt_plugin/async_decode.py",
        "        self.count_decode_submission(model_input)",
        """
        import audit_worker
        audit_worker.record(runner, model_input, perform_device_sampling)""",
    )

    insert(
        Path("models/demos/gemma4_31b_qb2/tt/generator_vllm.py"),
        '        self.generator.replay(self.entry, sample=sample)',
        """
        import audit_worker
        audit_worker.check(self.generator.sampler.full_vocab, self.entry["logits"], self.entry["tokens"], self.entry["positions"])""",
    )
