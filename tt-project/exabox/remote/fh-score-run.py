#!/usr/bin/env python3
"""fh-score-run.py: score one batch of clips on an exabox node's CPUs. Runs inside a cpu job
(fh-submit.sh --mode cpu) as the batch folder's job.sh; harness/bin/fasth3-score-exabox on blx04 writes
the folder and reads the logs. User msg 1108: FastH3 scoring beyond blx04's 4 places runs here.

The batch folder (the working directory) has list.txt, one clip per line: <n> <tag> <dims or ->, and
the clip itself at clips/<n>.mp4. Each line is split into parts (the fast dimensions together,
motion_smoothness alone, dynamic_degree alone) and the parts run in a pool, longest first, each the same
process blx04 runs: bin/fasth3-score-clip.py with 2 threads, the staged models, no network needed.
logs/<n>.log gets the parts' output and, once every part has scored, the line `VB {json}` with the
dimensions in the order asked. A part that already scored (logs/<n>.p<k>.out has its line) is not run
again, so a second job on the same folder finishes what the first left.

The pool: FH_SCORE_PAR processes, else as many as fit: 2 CPUs and 9 G of free memory each, at most 24.
It starts nothing new 30 s before FH_DEADLINE (set by fh-job.sbatch) and stops its own processes there.
Exit 0: every line scored. 1: a part failed. 75: out of time, parts left (submit the folder again).
"""
import json
import os
import subprocess
import sys
import time

F = "/data/smarton/fasth3"
VC = F + "/vbench_cache"
PY = F + "/vbench_env/bin/python"
CLIP = F + "/bin/fasth3-score-clip.py"
ALL = ["subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree", "imaging_quality"]
ALONE = {"dynamic_degree": 2, "motion_smoothness": 1}  # run alone; the number orders the pool (longest first)
THREADS = 2


def vb_line(path):
    try:
        for line in open(path, errors="replace"):
            if line.startswith("VB "):
                return json.loads(line[3:])
    except (OSError, ValueError):
        pass
    return None


def pool_size(n):
    if os.environ.get("FH_SCORE_PAR"):
        return max(1, int(os.environ["FH_SCORE_PAR"]))
    mem_g = 64
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            mem_g = int(line.split()[1]) // 1048576
    return max(1, min(n, 24, (len(os.sched_getaffinity(0)) - 4) // THREADS, (mem_g - 16) // 9))


def mine(n):
    """does this job score clip n? The first link of logs/<n>.claim decides: while the job waits in Slurm's
    queue blx04 takes clips one by one (fasth3-score-exabox: `local`), and each row is written once"""
    claim = "logs/%s.claim" % n
    with open(claim + ".j", "w") as fh:
        fh.write("job\n")
    try:
        os.link(claim + ".j", claim)
    except FileExistsError:
        pass
    os.unlink(claim + ".j")
    return open(claim).read().strip() == "job"


def main():
    deadline = float(os.environ.get("FH_DEADLINE") or time.time() + 1500)
    env = dict(os.environ, VBENCH_CACHE_DIR=VC, TORCH_HOME=VC + "/torch_hub", HF_HOME=VC + "/hf", XDG_CACHE_HOME=VC + "/xdg",
               HOME=VC + "/home", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", FASTH3_SCORE_THREADS=str(THREADS))
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(THREADS)
    os.makedirs("logs", exist_ok=True)
    lines, todo = [], []  # lines: (n, tag, dims, [part files]); todo: (order, n, tag, part dims, part file)
    for raw in open("list.txt"):
        f = raw.split()
        if len(f) < 2:
            continue
        n, tag = f[0], f[1]
        if not mine(n):
            continue
        dims = f[2].split(",") if len(f) > 2 and f[2] != "-" else ALL
        parts = [[d for d in dims if d not in ALONE]] + [[d] for d in dims if d in ALONE]
        files = []
        for k, part in enumerate(p for p in parts if p):
            out = "logs/%s.p%d.out" % (n, k)
            files.append(out)
            if vb_line(out) is None:
                todo.append((-ALONE.get(part[0], 0), int(n), tag, part, out))
        lines.append((n, tag, dims, files))
    todo.sort(key=lambda t: t[:2])
    par = pool_size(len(todo))
    print("[score] %d clips, %d parts to run, %d at once, %d s to the deadline" % (len(lines), len(todo), par, deadline - time.time()), flush=True)
    t0, running, failed, left = time.time(), {}, 0, 0
    while todo or running:
        while todo and len(running) < par and time.time() < deadline - 30:
            _, n, tag, part, out = todo.pop(0)
            p = subprocess.Popen(["nice", "-n", "10", PY, CLIP, "clips/%d.mp4" % n, tag, ",".join(part)],
                                 stdout=open(out, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
            running[p] = (n, tag, part, out, time.time())
        if not running:
            break
        time.sleep(2)
        for p in list(running):
            rc = p.poll()
            if rc is None and time.time() >= deadline:
                p.terminate()
                continue
            if rc is None:
                continue
            n, tag, part, out, start = running.pop(p)
            ok = rc == 0 and vb_line(out) is not None
            failed += 0 if ok or time.time() >= deadline else 1
            left += 1 if not ok and time.time() >= deadline else 0
            with open(out, "a") as fh:
                fh.write("[score] part %s rc=%d in %d s\n" % (",".join(part), rc, time.time() - start))
            print("[score] %d %s %s rc=%d in %d s" % (n, tag, ",".join(part), rc, time.time() - start), flush=True)
    left += len(todo)
    scored = 0
    for n, tag, dims, files in lines:
        got, text = {}, []
        for out in files:
            for line in open(out, errors="replace") if os.path.exists(out) else []:
                text.append("part " + line if line.startswith("VB ") else line)
            got.update(vb_line(out) or {})
        if all(d in got for d in dims):
            text.append("VB " + json.dumps(dict([("tag", tag)] + [(d, got[d]) for d in dims])) + "\n")
            scored += 1
        with open("logs/%s.log.tmp" % n, "w") as fh:
            fh.writelines(text)
        os.replace("logs/%s.log.tmp" % n, "logs/%s.log" % n)
    print("SCORE_DONE scored=%d of %d failed_parts=%d parts_left=%d wall=%d s par=%d" % (scored, len(lines), failed, left, time.time() - t0, par), flush=True)
    return 1 if failed else 75 if left else 0


if __name__ == "__main__":
    sys.exit(main())
