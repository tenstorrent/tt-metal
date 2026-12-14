# SPDX-License-Identifier: Apache-2.0
"""Instrument the ephemeral test server only, after both revisions are checked out."""
import os
from pathlib import Path


def insert(path, anchor, code):
    source = path.read_text()
    assert source.count(anchor) == 1, (path, "missing or ambiguous insertion point")
    updated = source.replace(anchor, ('        import audit_worker\n        audit_worker.before(self, slot["input"],key.penalties_on)\n' if "execute_trace" in anchor else "") + anchor + code)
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
        Path("models/common/sampling/generator.py"),
        '        ttnn.execute_trace(self.mesh_device, slot["id"], cq_id=self.cq_id, blocking=False)',
        """
        import audit_worker
        audit_worker.check(self.tt_sampling, slot["input"], slot["output"][0])""",
    )
