#!/usr/bin/env python3
"""Task 1754: make drive1754.py and job1754.sh from task 1725's drive1725u.py and job1725u.sh.

Every edit is an exact-string replacement that must match a set number of times, so a changed original stops the make.
The driver gets two plan flags: n before the arm (the clip runs with MINIMAX_H3_PROMPT_REUSE=0) and q after it (the
clip's prompt has one word changed). The job script moves to the lane folder t1754 and takes the new tokens.
Usage: mk1754.py   (no arguments; writes /home/smarton/fasth3/data/t1754/u/drive1754.py and job1754.sh)"""
import hashlib
import os
from pathlib import Path

SRC = Path("/home/smarton/fasth3/data/t1725/tip/u")
DST = Path("/home/smarton/fasth3/data/t1754/u")
PLAN = (
    "wanc-s42,a8-s42,a5-s42,a8-s42,anc-s42,anc-s42,a8-s42,a8q-s42,ancq-s42,"
    "nanc-s42,na8-s42,na5-s42,na8-s42,nanc-s42,na8q-s42,nancq-s42"
)
BASELINE_NAMES = ["wanc-s42", "a8-s42", "a5-s42", "a8-s42-r2", "anc-s42"]  # job tipu2-023907's five clips

# (old, new, times it must match)
DRIVER = [
    (
        'PLAN_TOKEN = re.compile(r"(w)?(fl|anc|a5|a65|a8)-s([0-9]{1,6})")\n',
        "# task 1754: n before the arm = MINIMAX_H3_PROMPT_REUSE=0 for that clip, q after it = one word of the prompt changed\n"
        'PLAN_TOKEN = re.compile(r"(w)?(n)?(fl|anc|a5|a65|a8)(q)?-s([0-9]{1,6})")\n',
        1,
    ),
    ("': [w](fl|anc|a5|a65|a8)-s<seed>\")", "': [w][n](fl|anc|a5|a65|a8)[q]-s<seed>\")", 1),
    ("        arm = m.group(2)\n", "        arm = m.group(3)\n", 1),
    (
        '                "seed": int(m.group(3)),\n',
        '                "seed": int(m.group(5)),\n'
        '                "no_reuse": bool(m.group(2)),\n'
        '                "new_prompt": bool(m.group(4)),\n',
        1,
    ),
    (  # at import, as the missing-file check: a prompt the q clips cannot change is refused before the device opens
        "if _GONE:\n    raise RuntimeError(f\"T1707 refused: missing {', '.join(_GONE)}\")\n",
        "if _GONE:\n    raise RuntimeError(f\"T1707 refused: missing {', '.join(_GONE)}\")\n"
        'if any(c["new_prompt"] for c in PLAN):  # task 1754\n'
        '    _P1754 = PROMPT_FILE.read_text().split("Generated video:", 1)[-1].strip()\n'
        '    if _P1754.replace(" the ", " a ", 1) == _P1754:\n'
        "        raise RuntimeError(\"T1707 refused: the prompt has no ' the ', a q clip would get the same prompt\")\n",
        1,
    ),
    (
        '    arm, seed, name = c["arm"], c["seed"], c["name"]\n    wall0 = time.perf_counter()\n',
        '    arm, seed, name = c["arm"], c["seed"], c["name"]\n    wall0 = time.perf_counter()\n'
        '    if c.get("new_prompt"):  # task 1754: another prompt, so nothing kept for the base prompt fits it\n'
        '        base_prompt, prompt = prompt, prompt.replace(" the ", " a ", 1)\n'
        "        assert prompt != base_prompt, \"T1754: the prompt has no ' the ' to change\"\n",
        1,
    ),
    (
        '        if MODE == "fl":\n'
        "            out = pipeline(prompt, image=pics[0], last_image=pics[1], **kw)\n"
        "        else:\n"
        "            out = pipeline(prompt, references=refs, **kw)\n"
        "        total_s = time.perf_counter() - t\n",
        "        # task 1754: the pipeline reads the switch from os.environ at each call; unset (reuse on) but for an n clip\n"
        '        os.environ.pop("MINIMAX_H3_PROMPT_REUSE", None)\n'
        '        if c.get("no_reuse"):\n'
        '            os.environ["MINIMAX_H3_PROMPT_REUSE"] = "0"\n'
        "        try:\n"
        '            if MODE == "fl":\n'
        "                out = pipeline(prompt, image=pics[0], last_image=pics[1], **kw)\n"
        "            else:\n"
        "                out = pipeline(prompt, references=refs, **kw)\n"
        "            total_s = time.perf_counter() - t\n"
        "        finally:\n"
        '            os.environ.pop("MINIMAX_H3_PROMPT_REUSE", None)\n',
        1,
    ),
    (
        '        "warm_up": c["warm_up"],\n',
        '        "warm_up": c["warm_up"],\n'
        '        "no_reuse": bool(c.get("no_reuse")),\n'
        '        "new_prompt": bool(c.get("new_prompt")),\n'
        '        "prompt_sha16": hashlib.sha256(prompt.encode()).hexdigest()[:16],\n'
        '        "reuse_table": [\n'
        '            "seen" if v is None else "kept" for v in (getattr(pipeline, "_prompt_reuse", None) or {}).values()\n'
        "        ],\n",
        1,
    ),
]

JOB = [
    (
        "# t1725, lane side on yyz2-d30u08 (no broker there): one process",
        "# t1754 (made by mk1754.py from task 1725's job1725u.sh: change mk1754.py, not this file), lane side on\n"
        "# yyz2-d30u08 (no broker there): one process",
        1,
    ),
    ("drive1725u.py", "drive1754.py", 5),
    ("for the driver t1725/drive1754.py", "for the driver t1754/drive1754.py", 1),
    ("job1725.sh ", "job1754.sh ", 3),
    (
        "# plan: comma list of [w](anc|a5|a65|a8)-s<seed>; a leading w marks an untimed warm-up clip.\n",
        "# plan: comma list of [w][n](anc|a5|a65|a8)[q]-s<seed>; a leading w marks an untimed warm-up clip, n a clip with\n"
        "# MINIMAX_H3_PROMPT_REUSE=0 (set by the driver for that call alone), q a clip whose prompt has one word changed.\n",
        1,
    ),
    ("The tree is t1725/tree-<12 hex>", "The tree is t1754/tree-<12 hex>", 1),
    ("# Writes only under t1725/ (out/", "# Writes only under t1754/ (out/", 1),
    ('*) echo "job1725: this is', '*) echo "job1754: this is', 1),
    ("Q=$T/t1725; BK=", "Q=$T/t1754; BK=", 1),
    ('job_say() { echo "job1725 ', 'job_say() { echo "job1754 ', 1),
    ("a staged t1725/tree-<commit>", "a staged t1754/tree-<commit>", 1),
    (
        'echo "plan: tokens [w](anc|a5|a65|a8)-s<seed>, joined by commas"',
        'echo "plan: tokens [w][n](anc|a5|a65|a8)[q]-s<seed>, joined by commas"',
        1,
    ),
    ("A65=$Q/in/ref-a65.wav;", "A65=$T/t1725/in/ref-a65.wav;", 1),
    (
        "[[ $k =~ ^w?(anc|a5|a65|a8)-s[0-9]{1,6}$ ]] || { echo \"plan token '$k': [w](anc|a5|a65|a8)-s<seed>\"; exit 2; }",
        "[[ $k =~ ^w?n?(anc|a5|a65|a8)q?-s[0-9]{1,6}$ ]] || { echo \"plan token '$k': [w][n](anc|a5|a65|a8)[q]-s<seed>\"; exit 2; }",
        1,
    ),
    ('WHY="TERMED the stop file t1725/stop/$JOB"', 'WHY="TERMED the stop file t1754/stop/$JOB"', 1),
]


def derive(text, edits, what):
    for old, new, times in edits:
        got = text.count(old)
        assert got == times, f"{what}: {got} matches, not {times}, of {old[:100]!r}"
        text = text.replace(old, new)
    return text


def main():
    driver = derive((SRC / "drive1725u.py").read_text(), DRIVER, "drive1725u.py")
    job = derive((SRC / "job1725u.sh").read_text(), JOB, "job1725u.sh")

    # the two checks job1754.sh makes on its driver copy, and the syntax
    lines = driver.splitlines()
    assert any(l.startswith("# READY1707") for l in lines), "the driver lost its READY1707 line"
    assert sum("T1725_KEEP" in l for l in lines) == 1, "T1725_KEEP must stay on exactly one line of the driver"
    compile(driver, "drive1754.py", "exec")

    # the plan parser alone (the block is self-contained): names and flags of the job's plan
    block = "#" + driver.split("# PLAN-PARSER-BEGIN", 1)[1].split("# PLAN-PARSER-END", 1)[0]
    ns = {}
    exec(compile(block, "plan-parser", "exec"), ns)
    rows = ns["parse_plan"](PLAN, "ref")
    names = [r["name"] for r in rows]
    assert len(rows) == 16 and len(set(names)) == 16, names
    assert names[:5] == BASELINE_NAMES, names[:5]
    assert [r["warm_up"] for r in rows] == [True] + [False] * 15
    assert [r["no_reuse"] for r in rows] == [False] * 9 + [True] * 7
    assert [r["name"] for r in rows if r["new_prompt"]] == ["a8q-s42", "ancq-s42", "na8q-s42", "nancq-s42"]
    assert all(r["seed"] == 42 and r["arm"] in ("anc", "a5", "a8") for r in rows)
    for bad in ("qanc-s42", "anc-s42q", "wwanc-s42", "nwanc-s42", "ancn-s42", "a9-s42"):
        try:
            ns["parse_plan"](bad, "ref")
        except ValueError:
            continue
        raise AssertionError(f"the parser took the bad token {bad}")

    # the job script: no path of task 1725's folder but the 6.5 s soundtrack it is told to read there
    left = [l for l in job.splitlines() if "t1725/" in l]
    assert len(left) == 1 and "A65=$T/t1725/in/ref-a65.wav;" in left[0], left
    assert "drive1725" not in job and job.count("$Q/drive1754.py") == 4

    DST.mkdir(parents=True, exist_ok=True)
    for name, text, mode in (("drive1754.py", driver, 0o644), ("job1754.sh", job, 0o755)):
        (DST / name).write_text(text)
        os.chmod(DST / name, mode)
        print(f"{DST / name}: {len(text.splitlines())} lines, sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}")
    for r in rows:
        flags = [k for k in ("warm_up", "no_reuse", "new_prompt") if r[k]]
        print(f"  {r['idx']:2d} {r['name']:12s} arm {r['arm']:3s} seed {r['seed']} {' '.join(flags) or '-'}")
    for name, text in (("drive1754.py", driver), ("job1754.sh", job)):
        for i, l in enumerate(text.splitlines(), 1):
            if "1725" in l:
                print(f"  1725 left in {name}:{i}: {l.strip()[:110]}")


if __name__ == "__main__":
    main()
