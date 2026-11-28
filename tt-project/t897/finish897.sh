#!/bin/bash
# t897: model-free finish (the hand-off's on_pass_cmd), run by the daemon once chain897 has ended. Reads the one 6 s
# job's verdict and rows, writes RESULT.md and the done hand-off to $TTP_RESULT. Exit 0 only when the job passed with
# every decode identical; else it prints the log tails for the worker that wakes. Safe to run twice.
# T897_DIR / T897_OUT point it at copies for a dry run (no note, no commit).
P=/home/smarton/fasth3/tt-metal/tt-project; D=${T897_DIR:-$P/t897}; O=${T897_OUT:-/home/smarton/fasth3/data/t897/out}
fail() {
  echo "[t897] $1"; echo "--- verdict: $(cat $D/decode.verdict 2>/dev/null)"
  echo "--- chain log tail"; tail -5 $D/chain897.log 2>/dev/null
  echo "--- first error line"; grep -m1 -nE 'error|Error|FAILED|Traceback|refus|did not pass|out of time|missing|stale|differs' $O/run.last.log 2>/dev/null
  echo "--- last 20 lines of run.last.log"; tail -20 $O/run.last.log 2>/dev/null; exit 1; }
v=$(cat $D/decode.verdict 2>/dev/null)
case "$v" in "PASS job "*) ;; *) fail "the device job did not pass" ;; esac
[ -e $O/len6.ok ] || fail "the job passed but wrote no len6.ok"
python3 - "$v" "$D" "$O" <<'EOF' || fail "the rows do not show 11 identical decodes"
import datetime, json, os, re, statistics, sys

job, D, O = sys.argv[1].split()[2], sys.argv[2], sys.argv[3]
HEAD = "d61da8794a202bd0a60b4ef9c094c0498d4a591c"
rows = [json.loads(line) for line in open(O + "/results.jsonl")]
dec = [r for r in rows if r["kind"] == "decode"]
clips = [r for r in rows if r["kind"] == "clip"]
shas = [r for r in rows if r["kind"] == "clip_sha"]
if not (len(dec) == 11 and len(clips) == 1 and len(shas) == 1 and all(r["same"] and r["sha"] == shas[0]["sha"] for r in dec)):
    print(f"decodes {len(dec)}, same {sum(bool(r['same']) for r in dec)}, clips {len(clips)}, clip shas {len(shas)}")
    sys.exit(1)
med = lambda arm, key: statistics.median(r["profile"][key] for r in dec if r["arm"] == arm and not r["dropped"])
utc = datetime.datetime.strptime(shas[0]["utc"], "%Y-%m-%d %H:%M:%S")
pst = (utc - datetime.timedelta(hours=8)).strftime("%H:%M PST %m-%d")
job_s = re.findall(r"job_s=(\d+)", open(O + "/run.log").read())[-1]
sha = shas[0]["sha"]
as888 = "the same sha256 as job 888's clip" if sha.startswith("45780c18") else "a different sha256 from job 888's clip (45780c18...): the clip itself differs between jobs, the joining does not"
m = dict(job=job, job_s=int(job_s), clip_wall_s=clips[0]["wall_s"], clip_vae_s=clips[0]["sections_s"]["vae"],
         clip_join_s=clips[0]["profile"]["blend"], join_new_median_s=med("new", "blend"), join_base_median_s=med("base", "blend"),
         decode_new_median_s=med("new", "total"), decode_base_median_s=med("base", "total"), decodes_identical=len(dec),
         clip_sha256=sha, load1=shas[0]["load1"])
device = (f"The 6 s device job on that head passed (blx04 job {job}, through the broker, {job_s} s, clip at {pst}, box load {m['load1']}): "
          f"all 11 decodes of the same latents (6 with the base joining, 5 with the new) are identical to the whole clip's frames "
          f"(sha256 {sha[:8]}..., {as888}). Joining took {m['join_new_median_s']:.3f} s with the new code against "
          f"{m['join_base_median_s']:.3f} s with the base joining (median of 5; job 888 on 1cdb067a3e4a: 0.012 against 0.025 s); "
          f"the whole second clip took {m['clip_wall_s']:.2f} s, its decode {m['clip_vae_s']:.2f} s.")
fix = ("Review #888's finding is fixed in one commit, d61da8794a2, on #864's head 1cdb067a3e4a: MiniMaxH3VaeConfig.num_decode_chunks "
       "gives the chunk count for a latent frame count, and _decode and reserve_decode_output both call it (+6/-4, one file, same values, "
       "no new switch or test). The three host test files pass (53 passed) and the project's 4 checks pass on d61da8794a20.")
tail = "ltx-rt was still at 98bac7b10f3 at 17:14 PST 11-27, so no rebase. Not pushed: re-review #898 lands it."
open(D + "/RESULT.md", "w").write(f"#897, the fix of review #888's finding on #864, head {HEAD}.\n\n{fix}\n\n{device}\n\n{tail}\n\n"
                                  f"Rows: {O}/results.jsonl (table: python3 ../t864/sum864.py <that file> 6).\n")
R = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/3262"
result = dict(
    status="done", outcome="kept", summary=f"{fix} {device} {tail}", metrics=m,
    artifacts=["branch ttp/t897-h3-vae-decode-join-the-decoded-chunks-th at " + HEAD,
               "/home/smarton/fasth3/tt-metal/tt-project/t897/RESULT.md", O + "/results.jsonl", O + "/run.log",
               R + "/out/clip-1.log", R + "/checks.log"],
    self_check=[
        "No new test (the spec says none), so there is no new-test-on-base result. The three host test files by exact path, "
        "TTP_NO_DEVICE=1, built tree t764, through state/runs/3250/pytest888.sh: 53 passed in 9.18 s (state/runs/3262/out/clip-1.log).",
        "Mutation: the helper without '- int(self.token_drop > 0)' -> test_vae_decode_stream_minimax_h3.py 1 failed, 17 passed "
        "(test_the_streamed_decode_hands_each_clip_to_the_assembly); restored.",
        "Same values: the helper equals both old forms for token_drop 0-8, chunk size 1-11, latent frames 1-199 (brute force).",
        "ttp checks --target origin/ltx-rt: rc 0, 4 checks passed on d61da8794a20; its rerun of added tests was SKIPPED (the harness "
        "script collects none of them), not passed.",
        "Opus tt-ponytail-review, fresh context, on git diff 1cdb067a3e4..HEAD: verdict ship, no block finding, no nit.",
        "ttp slop --diff 1cdb067a3e4..HEAD: nothing flagged; its duplicate check was limited to this change's files.",
        "Diff 1cdb067a3e4..d61da8794a2: 1 file, +6/-4. Committed with SKIP=black,isort,prefer-expect-error,check-models-do-not-import-tests: "
        "isort rewrites an import line this change does not touch; the changed lines pass black -l 120.",
        f"Device: one preemptable job through the blx04 broker (timeout 168 s = job 888's 112 s + 50%), after box-health, occupancy and "
        f"device-lint in t864/blx04-submit.sh; job {job} took {job_s} s. No profiling, no new arms. Data folder in the change ledger (#6476).",
        "Not pushed. tp-commit --check lists none of t897's files.",
    ],
    tried=[], context_gaps=[], followups=[])
out = os.environ.get("TTP_RESULT")
if out:
    tmp = out + ".tmp"; json.dump(result, open(tmp, "w"), indent=1); os.replace(tmp, out)
print(device)
EOF
[ -n "$T897_DIR" ] && exit 0
cd $P/.. || exit 1
keep=""; for f in RESULT.md decode.verdict chain897.log chain897.state chain897.done; do
  [ -e tt-project/t897/$f ] && ! git check-ignore -q tt-project/t897/$f && keep="$keep tt-project/t897/$f"; done
tt-project/harness/bin/tp-commit "tt-project: t897 6 s device job result" $keep >/dev/null 2>&1 || echo "[t897] tp-commit of the result files failed"
$P/harness/bin/ttp note "t897: 6 s device job on d61da8794a2 passed, 11 decodes identical ($v); ready for re-review #898" >/dev/null 2>&1
exit 0
