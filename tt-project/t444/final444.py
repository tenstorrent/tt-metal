# t444 on_pass: read RESULTS.txt (PCC/PSNR) + vb/*.log VB lines, write the final hand-off JSON to $TTP_RESULT.
import glob, json, os, re, statistics as st

d = os.path.dirname(os.path.abspath(__file__))
vb = {}
for f in glob.glob(f"{d}/vb/*.log"):
    for l in open(f):
        if l.startswith("VB "):
            j = json.loads(l[3:])
            vb[j.pop("tag")] = j
arms = {a: [vb.get(f"{a}_s{s}") for s in range(5)] for a in ("bf8nf", "bf16nf", "bf16")}
lines = []
for a, rows in arms.items():
    ok = [r for r in rows if r]
    if ok:
        m = {k: round(st.mean(r[k] for r in ok), 4) for k in ok[0]}
        lines.append(f"{a} (n={len(ok)}): " + " ".join(f"{k}={v}" for k, v in m.items()))
open(f"{d}/VBENCH.txt", "w").write("\n".join(lines) + "\n")
psnr = re.findall(
    r"^(bf8nf_vs_bf16nf|bf16_vs_bf16nf)_s(\d): .*PCC=([\d.]+) PSNR=([\d.]+)", open(f"{d}/RESULTS.txt").read(), re.M
)
pp = "; ".join(f"{t.split('_vs_')[0]} s{s} {p} dB/PCC {c}" for t, s, c, p in psnr)
done = all(all(r) for r in arms.values())
summ = (
    "Verdict: full bf8 (LTX_QUANT=all_bf8_lofi + DISABLE_FABRIC_AGMM=1) is NOT quality-neutral vs bf16 on LTX-2.3 8+3; it is degrading in the "
    "#194 sense (content drift well past the bf16 noise floor), though frames stay plausible. 5 seeds, blx01 jobs 906 (bf8nf), 909 (bf16nf), 923 (bf16), "
    "main 3ba039aee20, unmodified standard test. bf8nf vs bf16nf PSNR 25.7/15.8/22.7/19.6/17.0 dB (seeds 0-4) vs noise floor bf16 vs bf16nf "
    "28.7/22.0/26.7/28.9/24.3 dB. Stills: seed 4 bf8 swaps the whole background (houses/dark treeline vs open horizon), seed 1 moves reeds and boat, "
    "seed 3 boat rim gets a torn notch; the bf16 arms keep the same composition. VBench means (CPU, 5 dims): "
    + " | ".join(lines)
    + ("" if done else " (VBench incomplete)")
    + ". Keep bf8 out of the #194 PR."
)
res = {
    "status": "done" if done else "needs_review",
    "summary": summ,
    "artifacts": [
        f"{d}/RESULTS.txt",
        f"{d}/VBENCH.txt",
        f"{d}/out/still_bf8nf_vs_bf16nf_s4_f72.png",
        f"{d}/out/still_bf8nf_vs_bf16nf_s1_f72.png",
        f"{d}/out/still_bf8nf_vs_bf16nf_s3_f72.png",
        f"{d}/out/bf8nf/ltx_av_fast_1920x1088_1004.mp4",
        f"{d}/out/bf16nf/ltx_av_fast_1920x1088_1004.mp4",
    ],
    "metrics": {"per_seed": pp, "vbench": " | ".join(lines)},
}
json.dump(res, open(os.environ.get("TTP_RESULT", f"{d}/final.json"), "w"), indent=1)
print(res["status"])
