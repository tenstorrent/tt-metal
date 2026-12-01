#!/usr/bin/env python3
"""t1070: judge the readback cell of a reuse job again from its recorded rows, with no device.

drive_t1070_reuse.py counted every `local_device_to_torch` call of a clip against the readbacks of the encode a clip
may do (0, or 1 for a `second` clip). The pipeline itself reads the video and the audio latents back with that call
at the end of every clip (pipeline_minimax_h3.py, `_tt_video.value` and `_tt_audio.value`), so the driver's check
failed on every clip, whatever the reuse did. RULE-reuse.txt's cell is "only a second clip reads the encode back
(once)": here a clip's readbacks of the encode are its calls beyond the fewest any clip of the job made, and the
pipeline must hold a kept encode exactly from the first `second` clip on.

usage: rejudge_reuse.py <job output folder>   (writes verdict-rejudged.json there; verdict.json stays as it is)"""
import json
import sys
from pathlib import Path

ENCODE_READBACKS = {"warm": 0, "off": 0, "first": 0, "second": 1, "hit": 0, "two": 0, "one": 0}
KEPT_AFTER = {"warm": 0, "off": 0, "first": 0, "second": 1, "hit": 1, "two": 1, "one": 1}
ENCODES = {"warm", "off", "first", "second"}

out = Path(sys.argv[1])
rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
verdict = json.loads((out / "verdict.json").read_text())
own = min(len(row["readback_s"]) for row in rows)
calls = {arm: sorted({len(row["readback_s"]) for row in rows if row["arm"] == arm}) for arm in ENCODE_READBACKS}
checks = dict(verdict["checks"])
(name,) = [key for key in checks if "read its encode back" in key]
checks[name] = all(
    row["encoded"] == (row["arm"] in ENCODES) and row["reused"] != (row["arm"] in ENCODES)
    and len(row["readback_s"]) - own == ENCODE_READBACKS[row["arm"]] and row["kept"] == KEPT_AFTER[row["arm"]]
    for row in rows)
result = {"pass": all(checks.values()), "checks": checks, "rejudged": name,
          "driver_said": verdict["checks"][name], "clips": len(rows), "readback_calls_every_clip_makes": own,
          "readback_calls_by_arm": calls,
          "encode_readback_s": [row["readback_s"][0] for row in rows if row["arm"] == "second"]}
(out / "verdict-rejudged.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result))
