# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Stand-in for ``claude -p`` in the orchestrator tests (BRINGUP_AGENT_CMD="python mock_agent.py").

Reads the brief path from the prompt, looks up ``<brief file name>`` in the JSON script at $MOCK_AGENT_SCRIPT, and
does what the entry says: {"write": {path: text}, "bash": [commands to report], "exit": rc, "probe": {...}}. It
writes files relative to its cwd (the repo) and prints stream-json events like the real CLI: init, one Bash tool_use
per reported command, and the result.
F340: a perf brief's agent probes as the rules say: unless its entry has "probe": null, it writes the task's probe
record through core/probe.py (``probe`` overrides the record's verdict / evidence / op / model / tests; default: pays,
one op row and one ladder cell faster on than off).
"""

import json
import os
import re
import sys
from pathlib import Path


def write_probe(tid: str, over: dict) -> None:
    """F340: the perf agent's probe record, as `python -m models.demos.common.bringup.core.probe write` writes it."""
    from models.demos.common.bringup.core import probe
    from models.demos.common.bringup.core.ledger import Ledger
    from models.demos.common.bringup.core.spec import Spec

    spec = Spec.load(os.environ["BRINGUP_SPEC"])
    led = Ledger(spec.ledger_dir)
    rec = {
        "verdict": "pays",
        "evidence": "mock: the op and the ladder cell are faster on",
        "op": [probe.op_row("op 128", 2.0, 1.5)],
        "model": [probe.model_cell("last", 300.0, 250.0, 100.0, 90.0)],
        "tests": [],
    }
    rec.update(over)
    probe.write(spec, led, led.task(tid), rec["verdict"], rec["evidence"], rec["op"], rec["model"], rec["tests"])


def main():
    prompt = sys.argv[-1]
    agent = sys.argv[sys.argv.index("--agent") + 1] if "--agent" in sys.argv else None
    brief = Path(re.search(r"brief at (\S+) and", prompt).group(1))
    script = json.loads(Path(os.environ["MOCK_AGENT_SCRIPT"]).read_text())
    act = script.get(brief.name, {})
    calls = Path(os.environ["MOCK_AGENT_SCRIPT"]).with_suffix(".calls")
    with open(calls, "a") as f:
        f.write(f"{brief.name} {agent}\n")
    print(json.dumps({"type": "system", "subtype": "init", "session_id": f"sess-{brief.stem}", "model": "mock-model"}))
    for path, text in act.get("write", {}).items():
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    if ".perf." in brief.name and act.get("probe", {}) is not None and os.environ.get("BRINGUP_SPEC"):
        write_probe(brief.name.split(".perf.")[0], act.get("probe") or {})
    for cmd in act.get("bash", []):
        print(
            json.dumps(
                {
                    "type": "assistant",
                    "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": cmd}}]},
                }
            )
        )
    rc = act.get("exit", 0)
    result = act.get("result", "done")  # FIX.31: e.g. "API Error: 403 ..." (an outage ends the agent)
    print(json.dumps({"type": "result", "result": result, "is_error": rc != 0, "session_id": f"sess-{brief.stem}"}))
    sys.exit(rc)


if __name__ == "__main__":
    main()
