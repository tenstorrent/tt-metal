"""t902: clip times of dense and the two Sol arms at 6 s, and what the fourth dense step costs. CPU only.

Reads the timed gens of /home/smarton/fasth3/data/t902/out/v1/<arm>/results.jsonl (the untimed first gen of a prompt
is left out). A gen's wall = to_denoise + the 8 steps + denoise tail + decode + hook; the first step also holds the
denoise set-up, so a step time is read from steps 2 to 8. A dense step is a step inside the arm's dense count
(steps 2..k), a sparse step one after it (k+1..8). The decode of the first two gens of a process is left out of the
decode row (host-side joining is slow there). The cost of the fourth dense step is given three ways: step 4 of the
4-step arm minus step 4 of the 3-step arm, the 8 steps' sum, and the whole clip. It is set beside task 863's step
times (fasth3-reconcile bucket). The 10 s line is arithmetic from job 828's step times, an estimate, not a measurement.
Writes /home/smarton/fasth3/data/t902/time902.json and prints the tables.
Usage: time902.py
"""
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells902 as C  # noqa: E402

RECONCILE = Path(__file__).resolve().parents[1] / "harness" / "bin" / "fasth3-reconcile"
T863 = dict(dense_step=1047.0, sparse_step=751.0, dense_denoise=8.480, d3_denoise=6.986, d3_wall=8.389)  # task 863, blx04, 6 s
TEN_S = dict(dense_step=1875.0, sparse_step=1381.0, dense_wall=16.885, card_wall=13.837)  # t828, blx04 job 828, 10 s text job
PARTS = ("to_denoise_s", "steps_s", "denoise_tail_s", "decode_s", "hook_s")


def bucket(name, ms, saving, label):
    p = subprocess.run([str(RECONCILE), "bucket", name, f"{ms:.1f}", "1", f"{saving:.1f}", label], capture_output=True, text=True)
    text = p.stdout.strip()
    return dict(name=name, ms=ms, ab_ms=saving, ab=label, rc=p.returncode, text=(json.loads(text).get("text", text) if text.startswith("{") else text) or "within the bound")


def early(recs):
    """ids of the first two gens of every job (their decode is left out)."""
    seen, out = {}, set()
    for r in recs:
        seen[r.get("job")] = seen.get(r.get("job"), 0) + 1
        if seen[r.get("job")] <= 2:
            out.add(id(r))
    return out


def arm_row(arm, rs, skip):
    k = C.DENSE_STEPS[arm]
    for r in rs:
        r["steps_s"] = sum(r["step_ms"]) / 1000
    parts = {p: mean(r[p] for r in rs) for p in PARTS}
    wall = mean(r["wall_s"] for r in rs)
    by_step = [median(r["step_ms"][i] for r in rs) for i in range(8)]
    dense = [r["step_ms"][i] for r in rs for i in range(1, k)]
    sparse = [r["step_ms"][i] for r in rs for i in range(k, 8)]
    dec = [r["decode_s"] for r in rs if id(r) not in skip] or [r["decode_s"] for r in rs]
    d, s = median(dense), (median(sparse) if sparse else None)
    model = (by_step[0] + (k - 1) * d + (8 - k) * (s or 0.0)) / 1000  # the first step as measured, the rest at their medians
    return dict(
        arm=arm, clips=len(rs), dense_steps=k, wall=wall, wall_min=min(r["wall_s"] for r in rs), wall_max=max(r["wall_s"] for r in rs), parts=parts,
        residue_s=wall - sum(parts.values()), by_step_ms=by_step, first_step_ms=by_step[0], dense_step_ms=d, sparse_step_ms=s,
        dense_min=min(dense), dense_max=max(dense), sparse_min=min(sparse) if sparse else None, sparse_max=max(sparse) if sparse else None,
        steps_model_s=model, steps_residue_s=parts["steps_s"] - model, decode=dict(min=min(dec), median=median(dec), max=max(dec), n=len(dec)),
        load=[min(r.get("load1", 0) for r in rs), max(r.get("load1", 0) for r in rs)], mem_free_gb=[min(r.get("mem_free_gb", 0) for r in rs), max(r.get("mem_free_gb", 0) for r in rs)],
        jobs=sorted({str(r.get("job")) for r in rs}), errors=sum(len(r.get("errors") or []) for r in rs),
        per_clip={f"{r['prompt']}_s{r['seed']}": dict(wall=r["wall_s"], steps_s=r["steps_s"], step_ms=r["step_ms"], decode_s=r["decode_s"]) for r in rs},
    )


def main():
    recs = [r for arm in C.ARMS for r in C.records(arm)]
    skip = early(recs)
    out = dict(records=len(recs), arms={}, buckets=[], t863=T863, ten_s=TEN_S)
    for arm in C.ARMS:
        rs = [r for r in recs if r["arm"] == arm and r["kind"] == "timed"]
        if rs:
            out["arms"][arm] = arm_row(arm, rs, skip)
    A = out["arms"]
    print(f"{len(recs)} gens recorded ({sum(r['kind'] == 'timed' for r in recs)} timed); jobs {sorted({str(r.get('job')) for r in recs})}")
    print("| arm | clips | whole clip s (min-max) | first step ms | dense step ms (min-max) | sparse step ms (min-max) | decode s (median; min-max) | load | free memory GB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm, r in A.items():
        sp = f"{r['sparse_step_ms']:.0f} ({r['sparse_min']:.0f}-{r['sparse_max']:.0f})" if r["sparse_step_ms"] is not None else "-"
        print(f"| {C.SHORT[arm]} | {r['clips']} | {r['wall']:.2f} ({r['wall_min']:.2f}-{r['wall_max']:.2f}) | {r['first_step_ms']:.0f} | "
              f"{r['dense_step_ms']:.0f} ({r['dense_min']:.0f}-{r['dense_max']:.0f}) | {sp} | {r['decode']['median']:.2f}; {r['decode']['min']:.2f}-{r['decode']['max']:.2f} | "
              f"{r['load'][0]:.0f}-{r['load'][1]:.0f} | {r['mem_free_gb'][0]:.0f}-{r['mem_free_gb'][1]:.0f} |")
    print("\nwhole clip = stages + 8 steps (s, means over the timed clips):")
    for arm, r in A.items():
        p, k = r["parts"], r["dense_steps"]
        sp = f" + {8 - k} x {r['sparse_step_ms'] / 1000:.3f}" if r["sparse_step_ms"] is not None else ""
        print(f"  {C.SHORT[arm]}: to denoise {p['to_denoise_s']:.3f} + 8 steps {p['steps_s']:.3f} + tail {p['denoise_tail_s']:.3f} + decode {p['decode_s']:.3f} + hook {p['hook_s']:.3f} "
              f"= {sum(p.values()):.3f}; clip {r['wall']:.3f}; residue {r['residue_s']:+.3f}")
        print(f"    8 steps = first {r['first_step_ms'] / 1000:.3f} + {k - 1} x {r['dense_step_ms'] / 1000:.3f}{sp} = {r['steps_model_s']:.3f}; measured {p['steps_s']:.3f}; "
              f"residue {r['steps_residue_s']:+.3f} (steps off their median)")
        print("    median by step (ms): " + " ".join(f"{v:.0f}" for v in r["by_step_ms"]))

    if "d3" in A and "d4" in A:
        d3, d4 = A["d3"], A["d4"]
        cost = dict(
            step4_ms=d4["by_step_ms"][3] - d3["by_step_ms"][3], steps_s=d4["parts"]["steps_s"] - d3["parts"]["steps_s"], wall_s=d4["wall"] - d3["wall"],
            decode_s=d4["parts"]["decode_s"] - d3["parts"]["decode_s"],
            dense_minus_sparse_ms=mean([d3["dense_step_ms"], d4["dense_step_ms"]]) - mean([d3["sparse_step_ms"], d4["sparse_step_ms"]]),
            ten_s_estimate_s=(TEN_S["dense_step"] - TEN_S["sparse_step"]) / 1000,
        )
        out["fourth_step"] = cost
        print(f"\nthe fourth dense step at 6 s: step 4 {cost['step4_ms']:+.0f} ms; the 8 steps {cost['steps_s']:+.3f} s; the whole clip {cost['wall_s']:+.3f} s "
              f"(decode {cost['decode_s']:+.3f} s of it); a dense step minus a sparse step {cost['dense_minus_sparse_ms']:.0f} ms")
        print(f"  10 s clip, by arithmetic from job 828's steps (estimate, not measured): {TEN_S['dense_step']:.0f} - {TEN_S['sparse_step']:.0f} ms = +{cost['ten_s_estimate_s']:.2f} s a clip for each added dense step")
        B = out["buckets"]
        ref = T863["dense_step"] - T863["sparse_step"]
        B.append(bucket("one dense step instead of a sparse one at 6 s (step 4, 4 dense steps minus 3)", cost["step4_ms"], ref, "#863: dense step 1047 ms minus sparse step 751 ms"))
        B.append(bucket("the 8 steps at 6 s, 4 dense steps minus 3", cost["steps_s"] * 1000, ref, "#863: dense step 1047 ms minus sparse step 751 ms"))
        B.append(bucket("dense step at 6 s, 3-dense-step arm (steps 2-3)", d3["dense_step_ms"], T863["dense_step"], "#863's dense step"))
        B.append(bucket("sparse step at 6 s, 3-dense-step arm (steps 4-8)", d3["sparse_step_ms"], T863["sparse_step"], "#863's sparse step"))
    if "dense" in A:
        for arm in ("d3", "d4"):
            if arm in A:
                save = A["dense"]["wall"] - A[arm]["wall"]
                out.setdefault("saving", {})[arm] = dict(wall_s=save, steps_s=A["dense"]["parts"]["steps_s"] - A[arm]["parts"]["steps_s"])
                print(f"{C.SHORT[arm]} against dense: {-save:+.3f} s a clip ({A['dense']['wall']:.3f} -> {A[arm]['wall']:.3f}); the 8 steps {-out['saving'][arm]['steps_s']:+.3f} s")
    if out["buckets"]:
        print("\nbeside task 863 (fasth3-reconcile bucket; rc 1 = apart by more than 25% and 20 ms):")
        for b in out["buckets"]:
            print(f"  {b['name']}: {b['ms']:.0f} ms; {b['ab']}: {b['ab_ms']:.0f} ms; rc {b['rc']}: {b['text'][:300]}")
    C.save(C.R / "time902.json", out)


if __name__ == "__main__":
    main()
