#!/usr/bin/env python3
"""proof997.py <out-land dir> <cell>=<sol|dense>...: the landing job's proof table (t979's bgland979.sh, step 1) with
each default clip (no Sol switch set) checked against the arm it must equal in #979's renders
(/home/smarton/fasth3/data/t979/out/<cell>/<arm>_s<seed>.mp4): sol = sparse forwards on every step after the third
and the Sol arm's file; dense = no sparse forward and the dense arm's file. Exit 0 only when every named cell has
its timed default clips and all of them agree. CPU only, reads files."""
import hashlib
import json
import sys
from pathlib import Path

REF = Path("/home/smarton/fasth3/data/t979/out")


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(out, wants):
    bad = 0
    for want in wants:
        cell, arm = want.split("=")
        log = out / cell / "results.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        timed = [r for r in rows if r["kind"] == "timed" and r["arm"] == "default"]
        if not timed:
            bad += 1
            print(cell, "NO TIMED DEFAULT CLIP")
        for r in rows:
            line = [cell, r["arm"], f"s{r['seed']}", r["kind"], "env", json.dumps(r["env"]), "sparse_forwards", r["sparse_forwards"],
                    "flags", r["sol_flags"], "wall_s", round(r["wall_s"], 2), "job", r["job"]]
            if r in timed:
                sparse = r["forwards"] - 3 if arm == "sol" else 0
                ref = REF / cell / f"{arm}_s{r['seed']}.mp4"
                same = ref.exists() and md5(ref) == r.get("mp4_md5") == md5(out / cell / f"default_s{r['seed']}.mp4")
                audio = REF / cell / f"{arm}_s{r['seed']}.audio.npy"
                same_audio = audio.exists() and md5(audio) == r.get("audio_md5")
                ok = r["sparse_forwards"] == sparse and r["env"] == {} and same and same_audio
                bad += not ok
                line += [f"want {arm}: sparse {sparse}", f"mp4 md5 {'equal' if same else 'DIFFERS'}",
                         f"audio md5 {'equal' if same_audio else 'DIFFERS'}", "OK" if ok else "FAIL"]
            print(*line)
    for proof in sorted(out.glob("trace_proof_*.json")):
        print(proof.name, proof.read_text().strip())
    print("proof997:", "pass" if not bad else f"FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2:]))
