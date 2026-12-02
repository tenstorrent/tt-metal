#!/usr/bin/env python3
"""valid1112.py LABEL...   RULE 4: is an arm what it says? Read only; prints one VALID1112 JSON line a label.

attn / mlp: every tensor in pick.json's handed_picked has the Mystic 0.25 file's sha256 in keyset.json and not
Turbo's; every one in handed_other_kind has Turbo's. cand: pick.json's proof_match and counts, and its 3 attention
tensors are Turbo's. Every label: each kept clip's renders.jsonl row says dense and the job's run log holds no
'attention: Sol-Attn' line (with H3_SOL_ATTN=0 at load no schedule is asked for, so the pipeline logs no attention
line at all; the driver asserts `_requested_sol_schedule() is None` before the first clip), and the frames' crc32
differ between the labels given, seed by seed."""
import json
import sys
from pathlib import Path

# The data folder was removed at the task's end (19:45 PST 12-01); the jobs' records are kept under jobs/ of the results.
R = Path("/home/smarton/fasth3/data/t1112")
if not R.exists():
    R = Path("/home/smarton/fasth3/private/fine-noise/repaint-layers/jobs")
KEYSET = Path("/home/smarton/fasth3/private/fine-noise/repaint-layers/keyset.json")


def rows(label):
    p, out = R / "out" / label / "renders.jsonl", {}
    for line in p.read_text().splitlines() if p.exists() else []:
        r = json.loads(line)
        if "crc32" in r and (R / "out" / label / f"{r['name']}.ok").exists():
            out[r["name"]] = r
    return out


def main(labels):
    sha, crcs, bad = json.loads(KEYSET.read_text())["sha"], {}, 0
    for label in labels:
        pick = json.loads((R / "out" / label / "pick.json").read_text())
        rec = {"label": label, "job": pick.get("job")}
        if label in ("cand", "c050", "c100"):
            rec["fused"], rec["proof_match"] = pick["fused"], pick["proof_match"]
            rec["picked_ok"] = bool(pick["proof_match"]) and pick["fused"] == pick["fused_differ_from_base"] == 82
        else:
            rec["picked"] = pick["picked"]
            rec["picked_ok"] = (pick["picked"] == pick["picked_differ_from_base"] == 100 and len(pick["handed_picked"]) >= 3 and all(
                h == sha[k]["mystic"] and h != sha[k]["turbo"] for k, h in pick["handed_picked"].items()))
        other = {k: h for k, h in pick["handed_other_kind"].items() if k in sha}
        rec["other_kind_ok"] = len(other) >= 3 and all(h == sha[k]["turbo"] for k, h in other.items())
        rec["clips"] = {}
        runlog = (R / "out" / label / "run.log").read_text(errors="replace")
        rec["sol_lines_in_run_log"] = runlog.count("attention: Sol-Attn")
        for name, r in sorted(rows(label).items()):
            log = r.get("attention_log") or []
            dense = r.get("attention", "").startswith("dense") and not any("Sol" in x for x in log) and not rec["sol_lines_in_run_log"]
            rec["clips"][name] = {"crc32": r["crc32"], "forwards": r.get("forwards"), "frames": r.get("frames"), "dense_all": dense,
                                  "noise_video": (r.get("noise") or {}).get("video", [None])[0]}
            crcs.setdefault(name.rsplit("-s", 1)[1], {})[label] = r["crc32"]
        rec["dense_ok"] = bool(rec["clips"]) and all(c["dense_all"] for c in rec["clips"].values())
        bad += not (rec["picked_ok"] and rec["other_kind_ok"] and rec["dense_ok"])
        print("VALID1112 " + json.dumps(rec))
    for seed, by in sorted(crcs.items()):
        same = len(set(by.values())) < len(by)
        bad += same
        print("VALID1112 " + json.dumps({"seed": seed, "frames_crc32": by, "all_differ": not same}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
