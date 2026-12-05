# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""record what a served eval ran on into its flags.json (key "serving"): the snapshot rev, every env flag the model
folder reads with its default (os.environ.get("NAME", "default") in the snapshot's source) and its value in the
server's environment, the vllm serve command and the KV pool line of the server log.
  python tools/run_flags.py --flags OUT/flags.json --serve-dir SERVE_OUT [--src MODEL_FOLDER]"""

import argparse
import json
import os
import re
import subprocess

GET = re.compile(r"""os\.environ\.get\(\s*["']([A-Z0-9_]+)["']\s*(?:,\s*([^)]*?))?\)""")


def env_defaults(src):
    out = {}
    for root, _, files in os.walk(src):
        if "/evals" in root or "/tests" in root:
            continue
        for f in files:
            if f.endswith(".py"):
                for m in GET.finditer(open(os.path.join(root, f), errors="replace").read()):
                    d = (m.group(2) or "None").strip()
                    out.setdefault(m.group(1), set()).add(d.strip("\"'"))
    return {k: sorted(v)[0] if len(v) == 1 else sorted(v) for k, v in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", required=True)
    ap.add_argument("--serve-dir", required=True)
    ap.add_argument("--src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    a = ap.parse_args()
    src = os.path.abspath(a.src)
    snap = re.search(r"/snapshots/([0-9a-f]+)/", src + "/")
    rev = snap.group(1) if snap else subprocess.run(["git", "-C", src, "rev-parse", "--short", "HEAD"],
                                                     capture_output=True, text=True).stdout.strip()  # fmt: skip
    defaults = env_defaults(src)
    set_env = {k: v for k, v in os.environ.items() if k in defaults or re.match(r"^(QWEN4|QMK|QSA|TT_|VLLM)", k)}
    log = os.path.join(a.serve_dir, "server.log")
    pool = []
    if os.path.exists(log):
        pool = [
            ln.strip()[:400]
            for ln in open(log, errors="replace")
            if re.search(r"DRAM plan|pool_tokens|KV pool|num_vblocks", ln) and "QWEN4_DRAM_PEAK" not in ln
        ][:4]
    cmd = open(os.path.join(a.serve_dir, "cmd.txt")).read().strip() if os.path.exists(
        os.path.join(a.serve_dir, "cmd.txt")) else None  # fmt: skip
    d = json.load(open(a.flags)) if os.path.exists(a.flags) else {}
    d["serving"] = dict(snapshot_rev=rev, model_src=src, serve_cmd=cmd, kv_pool_log=pool,
                        env_set=set_env, env_defaults=defaults)  # fmt: skip
    json.dump(d, open(a.flags, "w"), indent=1)
    print(f"[run_flags] {a.flags}: rev {rev}, {len(defaults)} env flags, {len(set_env)} set, pool lines {len(pool)}")


if __name__ == "__main__":
    main()
