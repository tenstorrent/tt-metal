#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Choose the Quasar perf test ids the gate simulates.

An id is simulated when the PR can change its cycles:
- one of its ELFs differs between base and head (debug sections stripped first),
- the shared firmware ELFs (``shared*/``) differ: every id,
- it hashed no variant ids, or an ELF of one is missing, so its ELFs are unknown,
- the PR changes its test module, or the shared harness (helpers, fuser, conftest), which
  changes the stimuli and runtime arguments without touching an ELF,
- it is new on head (simulated on head only).

The simulator is deterministic, so an id whose inputs are the same on both sides gives the
same cycles and needs no simulation.
"""

import argparse
import glob
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY_TESTS = "tt_metal/tt-llk/tests/python_tests/"
# A change here can move every test without changing an ELF.
HARNESS = (
    PY_TESTS + "helpers/",
    PY_TESTS + "fuser/",
    PY_TESTS + "conftest.py",
    PY_TESTS + "pytest.ini",
    "tt_metal/tt-llk/tests/requirements.txt",
)


def elf_digest(path, objcopy):
    if not objcopy:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    with tempfile.NamedTemporaryFile() as tmp:
        subprocess.run([objcopy, "--strip-debug", str(path), tmp.name], check=True)
        return hashlib.sha256(Path(tmp.name).read_bytes()).hexdigest()


def variant_digests(artefacts, objcopy):
    """{variant id: digest of its ELFs}. A variant's ELFs are in ``.../<variant id>/elf/`` (fused:
    ``fused-kernels/<variant id>/``), the shared firmware's in ``shared*/elf/``. ``trisc/`` only
    caches copies of them."""
    elfs = {}
    for e in artefacts.rglob("*.elf"):
        if e.relative_to(artefacts).parts[0] == "trisc":
            continue
        vdir = e.parent.parent if e.parent.name == "elf" else e.parent
        elfs.setdefault(vdir, []).append(e)
    elfs = {vdir: sorted(es) for vdir, es in elfs.items()}
    flat = [e for es in elfs.values() for e in es]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        digest = dict(zip(flat, pool.map(lambda e: elf_digest(e, objcopy), flat)))
    out = {}
    for vdir, es in elfs.items():
        if es:
            h = hashlib.sha256()
            for e in es:
                h.update(e.relative_to(vdir).as_posix().encode())
                h.update(digest[e].encode())
            out[vdir.name] = h.hexdigest()
    return out


def load_map(prefix):
    """{node id: [variant ids]} of every id that passed the hashing run, from all its processes."""
    out = {}
    for path in glob.glob(f"{prefix}.*.json"):
        out.update(json.loads(Path(path).read_text()))
    if not out:
        raise SystemExit(f"no variant map at {prefix}.*.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-map", required=True, help="quasar_gate_variant_map.py output prefix"
    )
    ap.add_argument(
        "--head-map", required=True, help="quasar_gate_variant_map.py output prefix"
    )
    ap.add_argument("--base-artefacts", type=Path, required=True)
    ap.add_argument("--head-artefacts", type=Path, required=True)
    ap.add_argument(
        "--changed", type=Path, required=True, help="git diff --name-only base head"
    )
    ap.add_argument("--objcopy", default="")
    ap.add_argument("--out-both", type=Path, required=True)
    ap.add_argument("--out-head-only", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    a = ap.parse_args()

    base_map, head_map = load_map(a.base_map), load_map(a.head_map)
    base_ids, head_ids = set(base_map), sorted(head_map)
    changed = [l for l in a.changed.read_text().splitlines() if l.strip()]

    harness = any(c.startswith(HARNESS) for c in changed)
    modules = {c[len(PY_TESTS) :] for c in changed if c.startswith(PY_TESTS)}
    base_d = variant_digests(a.base_artefacts, a.objcopy)
    head_d = variant_digests(a.head_artefacts, a.objcopy)

    shared = sorted(k for k in base_d.keys() | head_d.keys() if k.startswith("shared"))
    firmware = any(base_d.get(k) != head_d.get(k) for k in shared)

    both, head_only, reasons = [], [], {}
    for tid in head_ids:
        module = tid.split("::")[0]
        if tid not in base_ids:
            head_only.append(tid)
            reasons[tid] = "new"
            continue
        if harness:
            why = "harness"
        elif firmware:
            why = "firmware"
        elif module in modules:
            why = "module"
        elif not head_map[tid] or not base_map[tid]:
            why = "no-variant-ids"
        elif sorted(head_map[tid]) != sorted(base_map[tid]):
            why = "variant-ids"
        elif any(v not in head_d or v not in base_d for v in head_map[tid]):
            why = "no-elf"
        elif any(head_d[v] != base_d[v] for v in head_map[tid]):
            why = "elf"
        else:
            continue
        both.append(tid)
        reasons[tid] = why

    a.out_both.write_text("".join(t + "\n" for t in both))
    a.out_head_only.write_text("".join(t + "\n" for t in head_only))
    counts = {}
    for why in reasons.values():
        counts[why] = counts.get(why, 0) + 1
    a.summary.write_text(
        json.dumps(
            {
                "ids": len(head_ids),
                "simulate": len(both),
                "head_only": len(head_only),
                "why": counts,
            },
            indent=1,
        )
    )
    print(a.summary.read_text())


if __name__ == "__main__":
    main()
