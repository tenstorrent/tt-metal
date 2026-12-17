#!/usr/bin/env python3
"""Task 2068 part A: rewrite the pair manifests of tasks 2058, 2064 and 2065 (CPU only, files only; no clip, frame or row changes).
Run: tt-project/harness/bin/fasth3-cpu env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python fixmanifests.py [--dry]
Each manifest.json is kept as manifest.earlier-copy.json (first run only), then rewritten from the rows, setup.jsonl,
audio arrays and the driver's own input binding (tt-project/t2058/manifest2068.py)."""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t2058")
import manifest2068 as m68  # noqa: E402

DRY = "--dry" in sys.argv
Q58, Q65 = Path("/home/smarton/fasth3/data/t2058"), Path("/home/smarton/fasth3/data/t2065")
P58, P65 = Path("/home/smarton/fasth3/private/t2058/pairs"), Path("/home/smarton/fasth3/private/t2065/pairs")


def arm_dir(task, arm, token, kind):
    if task == "t2058" or arm == "ohd":
        return Q58 / "out" / arm
    phase = "se" if kind == "first+last" else "st"
    return Q65 / "out" / f"{phase}-{(Q65 / 'out' / f'complete-{phase}').read_text().split()[1]}"


def main():
    report = []
    for task, root in (("t2058", P58), ("t2065", P65)):
        for d in sorted(root.iterdir()):
            mf = d / "manifest.json"
            if not mf.exists():
                continue
            old_copy = d / "manifest.earlier-copy.json"
            if not old_copy.exists() and not DRY:
                shutil.copy2(mf, old_copy)
            old = json.loads(old_copy.read_text() if old_copy.exists() else mf.read_text())
            token, kind, case = old["token"], old["kind"], old["case"]
            new = json.loads(json.dumps(old))
            fixes = []
            inp = m68.inputs(case, kind)
            if "prompt_error" in new:
                del new["prompt_error"]
                fixes.append("prompt: the earlier copy holds prompt_error KeyError 'vo' (the vo case is in cases2064.json); prompt and sha256 now bound")
            elif new.get("prompt_sha256") != inp["prompt_sha256"]:
                fixes.append("prompt differs from the earlier copy")
            new["prompt"], new["prompt_sha256"], new["prompt_source"] = inp["prompt"], inp["prompt_sha256"], inp["prompt_source"]
            if json.dumps(old.get("pictures", {}), sort_keys=True) != json.dumps({k: {"path": v["path"], "sha256": v["sha256"]} for k, v in inp["pictures"].items()}, sort_keys=True):
                fixes.append("pictures: earlier copy named " + (",".join(old.get("pictures", {})) or "none") + "; now " + (",".join(inp["pictures"]) or "none") + f" with roles for kind '{kind}'")
            new["pictures"], new["voice"] = inp["pictures"], inp["voice"]
            if inp["voice"]:
                fixes.append("voice: earlier copy named no voice file; now voice.wav with sha256")
            for arm, a in new["arms"].items():
                ad = arm_dir(task, arm, token, kind)
                row = json.loads((ad / f"{arm}-{token}.json").read_text())
                assert row["frames_sha256"] == a["frames_sha256"], (d.name, arm, "row frames hash differs from the manifest")
                setup = json.loads((ad / "setup.jsonl").read_text().strip().splitlines()[-1])
                same = [json.loads(f.read_text()) for f in sorted(ad.glob(f"{arm}-*.json")) if f.name != f"{arm}-{token}.json" and f'"job": "{row.get("job")}"' in f.read_text()]
                a["process_env_at_load"] = a.pop("switches", None)
                eff = m68.effective(row, setup, same)
                a["effective"] = eff
                a["sound"] = m68.sound(ad / f"{arm}-{token}.audio.npy", row, d / f"{arm}-{token}.mp4")
                pe = (a["process_env_at_load"] or {})
                if eff.get("sol_on") is True and pe.get("H3_SOL_ATTN") == "0":
                    fixes.append(f"{arm}: process env at load read H3_SOL_ATTN=0 but the request keys ran Sol on (tau {eff.get('tau')}, dense steps {eff.get('dense_steps')}, dense layers {eff.get('dense_layers')}, sinks {eff.get('sinks')})")
                if a["sound"]["raw_sha256"] == m68.NR:
                    fixes.append(f"{arm}: no raw sound array on disk ({a['sound']['raw_file']})")
            fixes.append("every arm: `switches` renamed process_env_at_load (it is the env at model load, not the call's settings); `effective` and `sound` added")
            new["manifest_version"] = "2068 (corrected copy; the earlier copy is manifest.earlier-copy.json beside it)"
            new["earlier_copy"] = "manifest.earlier-copy.json"
            new["corrections"] = fixes
            new["tree_binding"] = "tasks 2058 and 2064: ours 0f426385c2fe, proxy a1a797985f28 ('proxy; Console deployed identity unverified'); task 2065: 11f4a10239ba, dense arm ohd from task 2058 on 0f426385c2fe"
            if not DRY:
                (d / "manifest.json.tmp").write_text(json.dumps(new, indent=1) + "\n")
                os.replace(d / "manifest.json.tmp", mf)
            report.append({"task": task, "folder": d.name, "kind": kind, "fixes": fixes})
    print(json.dumps(report, indent=1))


main()
