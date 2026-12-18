#!/usr/bin/env python3
"""Verify SWE-bench Verified patches with the SWE-bench harness (run with the swe venv's python).

  swe_verify.py --preds OUT/preds.json --out OUT/verify          # patches from mini-SWE-agent
  swe_verify.py --gold psf__requests-1142 --out DIR              # the dataset's gold patch (mechanics check)

Reads the pinned dataset parquet (princeton-nlp/SWE-bench_Verified @ c104f840), writes predictions.jsonl, runs
swebench.harness.run_evaluation (local images swebench/sweb.eval.x86_64.<id>:latest, no pull when present), and
writes verify.json: {instance_id: {resolved, image, image_id, image_created}} plus the harness report path.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

DATASET = common.WORK / "data" / "swe_verified_c104f840" / "data" / "test-00000-of-00001.parquet"
DATASET_JSONL = common.WORK / "data" / "swe_verified_c104f840.jsonl"  # swebench 4.1.0 reads json/jsonl


def image_info(image: str) -> dict:
    r = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}} {{.Created}}"], capture_output=True, text=True
    )
    if r.returncode:
        return {"image": image, "present": False}
    iid, created = r.stdout.split(" ", 1)
    return {"image": image, "present": True, "image_id": iid, "image_created": created.strip()}


def image_name(iid: str) -> str:
    return f"swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_')}:latest".lower()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", help="mini-SWE-agent preds.json")
    ap.add_argument("--gold", nargs="*", help="instance ids: verify the gold patch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1800, help="test run timeout per instance (s)")
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import datasets  # in the swe venv

    ds = datasets.load_dataset("parquet", data_files=str(DATASET), split="train")
    gold = {r["instance_id"]: r["patch"] for r in ds}
    if not DATASET_JSONL.exists():
        ds.to_json(str(DATASET_JSONL))
    preds = []
    if a.gold:
        for i in a.gold:
            preds.append({"instance_id": i, "model_name_or_path": "gold", "model_patch": gold[i]})
    else:
        for i, v in json.loads(Path(a.preds).read_text()).items():
            preds.append(
                {
                    "instance_id": i,
                    "model_name_or_path": v.get("model_name_or_path", "model"),
                    "model_patch": v.get("model_patch") or "",
                }
            )
    pj = out / "predictions.jsonl"
    pj.write_text("".join(json.dumps(p) + "\n" for p in preds))
    ids = [p["instance_id"] for p in preds]
    run_id = a.run_id or f"v{int(time.time())}"
    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "-d",
        str(DATASET_JSONL),
        "-s",
        "test",
        "-i",
        *ids,
        "-p",
        str(pj),
        "--max_workers",
        str(a.max_workers),
        "-t",
        str(a.timeout),
        "-id",
        run_id,
        "--report_dir",
        str(out),
        "-n",
        "swebench",
        "--cache_level",
        "instance",
    ]
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=out)
    res = {}
    for p in preds:
        i = p["instance_id"]
        rep = out / "logs" / "run_evaluation" / run_id / p["model_name_or_path"].replace("/", "__") / i / "report.json"
        resolved = None
        if rep.exists():
            resolved = bool(json.loads(rep.read_text()).get(i, {}).get("resolved"))
        elif not p["model_patch"]:
            resolved = False  # empty patch is never resolved
        res[i] = {"resolved": resolved, "empty_patch": not p["model_patch"], **image_info(image_name(i))}
    (out / "verify.json").write_text(
        json.dumps({"run_id": run_id, "harness_rc": r.returncode, "results": res}, indent=1)
    )
    n = sum(1 for v in res.values() if v["resolved"])
    print(f"resolved {n}/{len(res)}: " + ", ".join(f"{k}={v['resolved']}" for k, v in res.items()))
    return 0 if r.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
