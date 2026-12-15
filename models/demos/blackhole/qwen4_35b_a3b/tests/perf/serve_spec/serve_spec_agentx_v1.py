#!/usr/bin/env python3
"""serve_spec_agentx_v1.py (K-S, KS_B8_B16_SERVE.md, D-759): the AgentX served-run numbers of the spec server against the AR server of the same B.  Stdlib only; CPU.
  python3 -I serve_spec_agentx_v1.py report AGENTX_JSON --B 4|8|16        agentx_client_v4.py's agentx.json (its 'dir' holds aiperf's parsed.json)  -> lines + exit 0 PASS | 1 FAIL | 10 no valid run
  python3 -I serve_spec_agentx_v1.py selftest
AR baselines (the same harness, 1M tier, e4m3 pool, tip prefix cache, c = B; the plan's A of the A/B):
  B = 4   W-B0   agentx_B4wb0_1215_1041Z   118.2 tok/s total, 69.85 tok/s/user avg, TTFT p50 1674 ms        (DFLASH2_PLAN W-B0; 225 requests)
  B = 8   B8stepA agentx_B8stepA_1213_2231Z  172.8 tok/s total, 54.83 tok/s/user avg, TTFT p50 993 ms         (the '173 tok/s' baseline; B8ctl 174.1 / 53.57, B8lev2 170.2 / 53.23 are the same within 2 %)
  B = 16  B16chunked agentx_B16chunked_1213_0732Z  224.7 tok/s total, 22.46 tok/s/user avg, TTFT p50 6716 ms   (chunked prefill ON there; the VLM spec class has none (D-656): TTFT is INFO at B = 16)
Gate E6 (the D-708 G3 rule, per B): the run is valid (submission_valid, 0 errors, 0 overflow, not aborted) AND tok/s/user >= 1.10 x AR AND tok/s total >= 1.10 x AR; TTFT p50 <= 1.25 x AR is reported and gates B = 4 / 8 only.
The result line also prints the ratios (the number the coordinator reads even when the gate fails) and the AR run's effective decode concurrency (an AgentX c = B run decodes on ~2 / ~3.7 / ~12 lanes on average: the rows of a W-row round are not full)."""
import json
import os
import sys
import tempfile

AR = {  # B: (label, total tok/s, per-user tok/s, TTFT p50 ms, effective decode concurrency)
    4: ("W-B0 agentx_B4wb0_1215_1041Z", 118.2, 69.85, 1674.0, 1.97),
    8: ("agentx_B8stepA_1213_2231Z", 172.84, 54.83, 992.7, 3.75),
    16: ("agentx_B16chunked_1213_0732Z", 224.69, 22.46, 6716.1, 12.32),
}
GAIN, TTFT_MAX = 1.10, 1.25


def metrics(path):
    a = json.load(open(path))
    p = (
        json.load(open(os.path.join(a["dir"], "parsed.json")))
        if os.path.exists(os.path.join(a.get("dir", ""), "parsed.json"))
        else {}
    )
    return a, p


def report(path, B):
    a, p = metrics(path)
    lab, tot0, pu0, tt0, dc0 = AR[B]
    valid = (
        bool(a.get("submission_valid"))
        and not a.get("aborted_by_aiperf")
        and not a.get("error_request_count")
        and not a.get("context_overflow_count")
        and bool(p)
    )
    if not valid:
        print(
            f"GATE E6: PENDING  no valid AgentX run: verdict {a.get('verdict')}, valid {a.get('submission_valid')}, errors {a.get('error_request_count')}, overflow {a.get('context_overflow_count')}, parsed {'yes' if p else 'no'}"
        )
        return 10
    tot, pu, tt = p["output_token_throughput"], p["output_token_throughput_per_user"], p["median_ttft_ms"]
    r_pu, r_tot, r_tt = pu / pu0, tot / tot0, tt / tt0
    ok = r_pu >= GAIN and r_tot >= GAIN and (B == 16 or r_tt <= TTFT_MAX)
    print(
        f"AGENTX B={B} c={B}: {tot:.1f} tok/s total ({r_tot:.3f}x AR {tot0}), {pu:.2f} tok/s/user avg ({r_pu:.3f}x AR {pu0}), median/user {p.get('median_output_token_throughput_per_user', 0):.1f}, "
        f"TTFT p50 {tt:.0f} ms ({r_tt:.3f}x AR {tt0:.0f}), ITL p50 {p.get('median_tpot_ms', 0):.1f} ms, completed {p.get('completed')}, hit {a.get('measured_prefix_cache_hit_pct', 0):.1f} %, "
        f"effective decode concurrency {p.get('effective_decode_concurrency', 0):.2f} (AR {dc0}), elapsed {a.get('elapsed_s')} s; AR = {lab}"
    )
    print(
        f"GATE E6: {'PASS' if ok else 'FAIL'}  per-user {r_pu:.3f}x and total {r_tot:.3f}x of the AR B={B} run (gate >= {GAIN}x), TTFT p50 {r_tt:.3f}x (<= {TTFT_MAX}x; {'INFO at B = 16' if B == 16 else 'gate'})"
    )
    return 0 if ok else 1


def selftest():
    d = tempfile.mkdtemp(prefix="agentx_selftest_")
    for B, mult, rc in ((8, 1.25, 0), (8, 1.05, 1), (4, 1.12, 0), (16, 1.12, 0)):
        _, tot0, pu0, tt0, _ = AR[B]
        os.makedirs(f"{d}/{B}/agentx", exist_ok=True)
        json.dump(
            dict(
                output_token_throughput=tot0 * mult,
                output_token_throughput_per_user=pu0 * mult,
                median_ttft_ms=tt0 * (3 if B == 16 else 1.0),
                completed=300,
            ),
            open(f"{d}/{B}/agentx/parsed.json", "w"),
        )
        json.dump(
            dict(
                dir=f"{d}/{B}/agentx",
                submission_valid=True,
                error_request_count=0,
                context_overflow_count=0,
                aborted_by_aiperf=False,
                measured_prefix_cache_hit_pct=96.0,
                elapsed_s=1900,
                verdict="RAN",
            ),
            open(f"{d}/{B}/agentx.json", "w"),
        )
        assert report(f"{d}/{B}/agentx.json", B) == rc, (B, mult)
    json.dump(dict(dir=f"{d}/8/agentx", submission_valid=False), open(f"{d}/8/agentx.json", "w"))
    assert report(f"{d}/8/agentx.json", 8) == 10
    print("SERVE SPEC AGENTX SELFTEST PASS")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 5 and sys.argv[1] == "report" and sys.argv[3] == "--B":
        sys.exit(report(sys.argv[2], int(sys.argv[4])))
    else:
        print(__doc__)
        sys.exit(2)
