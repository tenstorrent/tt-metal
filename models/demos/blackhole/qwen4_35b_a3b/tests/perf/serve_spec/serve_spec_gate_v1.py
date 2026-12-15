#!/usr/bin/env python3
"""serve_spec_gate_v1.py (K-S, SERVE_SPEC_WINDOWS.md): the verdict of the eval window = the coordinator's gates over the UNCHANGED harness reports of ONE spec-server session.  Stdlib only; CPU.
  python3 -I serve_spec_gate_v1.py RUNDIR       RUNDIR/{gpqa,tau,image}/ hold what eval_think_report_v4.py (gpqa, tau: report.txt) and b8 eval_report.py (image: image_report.txt, image_paired.txt) printed
Gates (E1-E3 are the ask; E4 / E5 say the numbers are a full run through a clean server):
  E1 GPQA Diamond strict >= 153 / 198   (AR on the final config: 156 / 198 = 78.8 %, D-645; the harness' own G6 baseline gate 0.72 is looser and stays INFO)
  E2 tau2 airline pass^1 strict >= 31 / 50   (AR: 39 / 50, D-649; harness T6 gate 0.61 = 31 / 50)
  E3 image suite: spec accuracy no more than 1.5 pp below the AR run on the same 950 samples (AR 705 / 950 = 74.2 %, D-657): paired 'drop pts' of eval_report (host column = the AR dir) <= 1.5
  E4 every eval ran to the end: 198 / 198 rows attempted (G3), 50 / 50 tasks finished (T3), 950 / 950 images answered
  E5 the server stopped clean (release 'done' 1, force-kill 0, stuck 0) and the log holds no forbidden string before the shutdown (G4 / T4)
INFO (never a gate): the harness' boot gate G1 / T1 (<= 2400 s: a cold JIT cache exceeds it), AL per eval phase (round log), the harness G6 / T6 lines.
Exit 0 all PASS | 1 a gate FAILS | 10 a report is missing (partial run).  Self-check: python3 -I serve_spec_gate_v1.py selftest"""
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
GPQA_MIN, TAU_MIN, IMG_DROP_MAX, IMG_AR = 153, 31, 1.5, 74.2


def rd(p):
    return open(p, errors="replace").read() if os.path.exists(p) else None


def verdicts(d):
    """-> list of (id, ok|None, msg); None = missing input."""
    g, out = [], []
    rg, rt, ri, rp = (
        rd(f"{d}/gpqa/report.txt"),
        rd(f"{d}/tau/report.txt"),
        rd(f"{d}/image/image_report.txt"),
        rd(f"{d}/image/image_paired.txt"),
    )
    m = rg and re.search(r"^RESULT strict accuracy.*?(\d+)/(\d+) = ([\d.]+) %", rg, re.M)
    out.append(
        (
            "E1",
            None if not m else int(m[1]) >= GPQA_MIN,
            f"GPQA {m and m[1]}/{m and m[2]} (gate >= {GPQA_MIN}/198; AR 156)",
        )
    )
    m = rt and re.search(r"^RESULT pass\^1 strict.*?(\d+)/(\d+) = ([\d.]+) %", rt, re.M)
    out.append(
        ("E2", None if not m else int(m[1]) >= TAU_MIN, f"tau2 {m and m[1]}/{m and m[2]} (gate >= {TAU_MIN}/50; AR 39)")
    )
    acc = ri and re.search(r"^\s*ALL\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s", ri, re.M)
    pr = rp and re.search(r"^\s*ALL\s+(\d+)\s+(\d+\.\d)\s+(\d+\.\d)\s+(-?\d+\.\d+)\s+(\d+)\s+(\d+)\s", rp, re.M)
    drop = float(pr[4]) if pr else (IMG_AR - float(acc[4]) if acc else None)
    out.append(
        (
            "E3",
            None if drop is None else drop <= IMG_DROP_MAX,
            f"image spec {acc and acc[4]} % vs AR {pr[2] if pr else IMG_AR} %: drop {drop} pp (gate <= {IMG_DROP_MAX}); paired file {'yes' if pr else 'no (AR constant)'}",
        )
    )
    g3 = rg and re.search(r"^GATE G3: (\w+)", rg, re.M)
    t3 = rt and re.search(r"^GATE T3: (\w+)", rt, re.M)
    full = (
        None if not (g3 and t3 and acc) else (g3[1] == "PASS" and t3[1] == "PASS" and int(acc[1]) == int(acc[2]) >= 950)
    )
    out.append(
        (
            "E4",
            full,
            f"rows attempted G3 {g3 and g3[1]}, tasks finished T3 {t3 and t3[1]}, images sent/answered {acc and acc[1]}/{acc and acc[2]}",
        )
    )
    sg = [re.findall(r"^GATE ([GT][45]): (\w+)", r, re.M) for r in (rg, rt) if r]
    flat = [x for s in sg for x in s]
    out.append(
        ("E5", None if not flat else all(v == "PASS" for _, v in flat), f"clean stop / no forbidden string: {flat}")
    )
    return out


def info(d):
    lines = []
    for k, r in (("G", rd(f"{d}/gpqa/report.txt")), ("T", rd(f"{d}/tau/report.txt"))):
        for m in re.finditer(rf"^GATE ({k}[16]): (\w+)\s+(.*)$", r or "", re.M):
            lines.append(f"INFO harness {m[1]} {m[2]}: {m[3][:160]}")
    log, marks = f"{d}/server.log", f"{d}/marks.txt"
    if os.path.exists(log) and os.path.exists(marks):
        sys.path.insert(0, HERE)
        import serve_spec_facts_v1 as F

        reqs = F.parse_requests(open(log, errors="replace").read().splitlines())
        for n, rs in F.by_phase(reqs, F.read_marks(marks)).items():
            if rs and n not in ("booted", "end"):
                lines.append(f"INFO AL {n}: {F.phase_al(rs)}")
    return lines


def main(d):
    v = verdicts(d)
    for i, ok, msg in v:
        print(f"GATE {i}: {'PENDING' if ok is None else 'PASS' if ok else 'FAIL'}  {msg}")
    for line in info(d):
        print(line)
    rc = 1 if any(ok is False for _, ok, _ in v) else (10 if any(ok is None for _, ok, _ in v) else 0)
    print(
        f"SERVE SPEC EVAL: {' '.join(f'{i} ' + ('PENDING' if ok is None else 'PASS' if ok else 'FAIL') for i, ok, _ in v)} | rc {rc}"
    )
    return rc


def selftest():
    d = tempfile.mkdtemp(prefix="gate_selftest_")
    for k in ("gpqa", "tau", "image"):
        os.makedirs(f"{d}/{k}")
    open(f"{d}/gpqa/report.txt", "w").write(
        "GATE G1: FAIL  boot 3000\nGATE G3: PASS  198/198\nGATE G4: PASS  0\nGATE G5: PASS  ok\nRESULT strict accuracy (x): 153/198 = 77.3 %  Wilson95 [1, 2]\n"
    )
    open(f"{d}/tau/report.txt", "w").write(
        "GATE T3: PASS  50/50\nGATE T4: PASS  0\nGATE T5: PASS  ok\nRESULT pass^1 strict (x): 30/50 = 60.0 %  Wilson95 [1, 2]\n"
    )
    open(f"{d}/image/image_report.txt", "w").write(
        "  ALL            950   950     700  73.7      70.7-76.4      61       68   142   3.06\n"
    )
    open(f"{d}/image/image_paired.txt", "w").write(
        "  ALL           950    74.2    73.7      0.50        48       42      0.2992      0.5984   -1.3 .. 2.6\n"
    )
    v = {i: ok for i, ok, _ in verdicts(d)}
    assert v == dict(
        E1=True, E2=False, E3=True, E4=True, E5=True
    ), v  # tau 30 < 31 fails; GPQA exactly 153 passes; drop 0.50 <= 1.5
    open(f"{d}/image/image_paired.txt", "w").write(
        "  ALL           950    74.2    72.6      1.60        48       42      0.2992      0.5984   -1.3 .. 2.6\n"
    )
    assert {i: ok for i, ok, _ in verdicts(d)}["E3"] is False
    os.remove(f"{d}/tau/report.txt")
    assert main(d) == 1 and {i: ok for i, ok, _ in verdicts(d)}["E2"] is None
    print("SERVE SPEC GATE SELFTEST PASS")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 2:
        sys.exit(main(sys.argv[1].rstrip("/")))
    else:
        print(__doc__)
        sys.exit(2)
