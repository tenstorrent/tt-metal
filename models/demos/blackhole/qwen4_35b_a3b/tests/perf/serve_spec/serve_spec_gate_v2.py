#!/usr/bin/env python3
"""serve_spec_gate_v2.py (K-S, KS_B8_B16_SERVE.md, D-759): v1's gates E1 - E5 for the steps that RAN (a window with STEPS="agentx" has no GPQA) + E6 the AgentX served run vs the AR run of the same B.  Stdlib only; CPU.
  python3 -I serve_spec_gate_v2.py RUNDIR --B 4|8|16     RUNDIR/{gpqa,tau,image}/ as v1, RUNDIR/agentx/agentx.json (agentx_client_v4.py run), RUNDIR/shutdown.txt
Gate sets: E1 needs gpqa/, E2 tau/, E3 image/, E4 all three, E5 gpqa/ or tau/ (else the shutdown.txt of the window: release 1, force-kill 0, stuck 0), E6 agentx/.  Exit 0 all that apply PASS | 1 a gate FAILS | 10 an applicable gate is PENDING.
GPQA / tau2 / image thresholds are accuracy gates of the SAME model: they do not move with B (the AR runs they compare with are the B = 8 / B = 4 final-config runs, D-645 / D-649 / D-657)."""
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve_spec_agentx_v1 as AX  # noqa: E402
import serve_spec_gate_v1 as V1  # noqa: E402


def verdicts(d, B):
    have = {k for k in ("gpqa", "tau", "image") if os.path.isdir(f"{d}/{k}")}
    want = {"E1": {"gpqa"}, "E2": {"tau"}, "E3": {"image"}, "E4": {"gpqa", "tau", "image"}}
    v = [
        (i, ok, m)
        for i, ok, m in V1.verdicts(d)
        if i in want and want[i] <= have or i == "E5" and have & {"gpqa", "tau"}
    ]
    sd = V1.rd(f"{d}/shutdown.txt")
    if not have & {"gpqa", "tau"}:
        m = sd and re.findall(r"rel=(\d+) fk=(\d+) stuck=(\d+)", sd)
        v.append(
            (
                "E5",
                None if not m else m[-1] == ("1", "0", "0"),
                f"clean stop (shutdown.txt): {m and m[-1]} (expect rel 1, force-kill 0, stuck 0)",
            )
        )
    if os.path.exists(f"{d}/agentx/agentx.json"):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = AX.report(f"{d}/agentx/agentx.json", B)
        v.append(("E6", None if rc == 10 else rc == 0, " | ".join(x for x in buf.getvalue().splitlines())[:600]))
    return v


def main(d, B):
    v = verdicts(d, B)
    for i, ok, msg in v:
        print(f"GATE {i}: {'PENDING' if ok is None else 'PASS' if ok else 'FAIL'}  {msg}")
    for line in V1.info(d):
        print(line)
    rc = 1 if any(ok is False for _, ok, _ in v) else (10 if any(ok is None for _, ok, _ in v) or not v else 0)
    print(
        f"SERVE SPEC EVAL B={B}: {' '.join(f'{i} ' + ('PENDING' if ok is None else 'PASS' if ok else 'FAIL') for i, ok, _ in v)} | rc {rc}"
    )
    return rc


def selftest():
    d = tempfile.mkdtemp(prefix="gate2_selftest_")
    os.makedirs(f"{d}/agentx/agentx")
    open(f"{d}/shutdown.txt", "w").write("rel=1 fk=0 stuck=0\n")
    import json

    json.dump(
        dict(
            output_token_throughput=200.0, output_token_throughput_per_user=62.0, median_ttft_ms=1000.0, completed=300
        ),
        open(f"{d}/agentx/agentx/parsed.json", "w"),
    )
    json.dump(
        dict(
            dir=f"{d}/agentx/agentx",
            submission_valid=True,
            error_request_count=0,
            context_overflow_count=0,
            aborted_by_aiperf=False,
            elapsed_s=1900,
        ),
        open(f"{d}/agentx/agentx.json", "w"),
    )
    assert main(d, 8) == 0  # an agentx-only window: E5 from shutdown.txt + E6 (1.157x total, 1.131x per user)
    open(f"{d}/shutdown.txt", "w").write("rel=0 fk=1 stuck=0\n")
    assert main(d, 8) == 1  # a force-killed server fails E5
    os.remove(f"{d}/shutdown.txt")
    assert main(d, 8) == 10  # no shutdown evidence: PENDING


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
        print("SERVE SPEC GATE V2 SELFTEST PASS")
    elif len(sys.argv) == 4 and sys.argv[2] == "--B":
        sys.exit(main(sys.argv[1].rstrip("/"), int(sys.argv[3])))
    else:
        print(__doc__)
        sys.exit(2)
