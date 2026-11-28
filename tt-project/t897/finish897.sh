#!/bin/bash
# t897: model-free end of the device check; chain897.sh runs it when it ends. Reads the one 6 s job's verdict and rows,
# writes RESULT.md (git-ignored, like the chain's log and state) and tells the project either way (a note and a
# progress report).
# Exit 0 only when the job passed with every decode identical. Safe to run twice.
# T897_DIR / T897_OUT point it at copies for a dry run (no note, no report).
P=/home/smarton/fasth3/tt-metal/tt-project; D=${T897_DIR:-$P/t897}; O=${T897_OUT:-/home/smarton/fasth3/data/t897/out}
HEAD_SHA=3a8e260ebf231bce5ba218ca38f6a884b12820a4
tell() {  # kind, text
  [ -n "$T897_DIR" ] && return
  $P/harness/bin/ttp note "t897: $2" >/dev/null 2>&1; $P/harness/bin/ttp progress report $1 "$2" >/dev/null 2>&1; }
fail() {
  echo "[t897] $1"; echo "--- verdict: $(cat $D/decode.verdict 2>/dev/null)"
  echo "--- chain log tail"; tail -5 $D/chain897.log 2>/dev/null
  echo "--- first error line"; grep -m1 -nE 'error|Error|FAILED|Traceback|refus|did not pass|out of time|timed out|was cut|missing|stale|differs' $O/run.last.log $O/run.log 2>/dev/null
  echo "--- last 20 lines of run.log"; tail -20 $O/run.log 2>/dev/null
  tell failure "6 s device job on ${HEAD_SHA:0:11}: $1 ($(cat $D/decode.verdict 2>/dev/null)); a worker reads tt-project/t897/chain897.log and $O/run.log"
  exit 1; }
v=$(cat $D/decode.verdict 2>/dev/null)
case "$v" in "PASS job "*) ;; *) fail "the device job did not pass" ;; esac
[ -e $O/len6.ok ] || fail "the job passed but wrote no len6.ok"
python3 - "$v" "$D" "$O" "$HEAD_SHA" <<'EOF' || fail "the rows do not show 11 identical decodes"
import datetime, json, re, statistics, sys

job, D, O, HEAD = sys.argv[1].split()[2], sys.argv[2], sys.argv[3], sys.argv[4]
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
device = (f"The 6 s device job on {HEAD[:11]} passed (blx04 job {job}, through the broker, {job_s} s of a 240 s budget, clip at {pst}, "
          f"box load {shas[0]['load1']}): all 11 decodes of the same latents (6 with the base joining, 5 with the new) are identical to "
          f"the whole clip's frames (sha256 {sha[:8]}...). Joining took {med('new', 'blend'):.3f} s with the new code against "
          f"{med('base', 'blend'):.3f} s with the base joining (median of 5; job 925 on d61da8794a2: 0.012 against 1.789 s; job 888 on "
          f"1cdb067a3e4a: 0.012 against 0.025 s); the whole second clip took {clips[0]['wall_s']:.2f} s, its decode "
          f"{clips[0]['sections_s']['vae']:.2f} s.")
fix = ("Review #888's finding is fixed in one commit, 3a8e260ebf2, on #864's commit c95f144212e, both rebased onto ltx-rt 006e48b30d3 "
       "at 19:18 PST 11-27 (before: d61da8794a2 on 1cdb067a3e4a; git range-diff shows both patches unchanged). "
       "MiniMaxH3VaeConfig.num_decode_chunks gives the chunk count for a latent frame count, and _decode and reserve_decode_output "
       "both call it (+6/-4, one file, same values, no new switch or test). On the rebased head the three host test files pass "
       "(53 passed) and the project's 4 checks pass.")
open(D + "/RESULT.md", "w").write(f"#897, the fix of review #888's finding on #864, head {HEAD}.\n\n{fix}\n\n{device}\n\n"
                                  f"Not pushed: re-review #898 lands it.\n\n"
                                  f"Rows: {O}/results.jsonl (table: python3 ../t864/sum864.py <that file> 6).\n")
print(device)
EOF
[ -n "$T897_DIR" ] && exit 0
tell result "6 s device job on ${HEAD_SHA:0:11} passed ($v), 11 decodes identical to the clip; tt-project/t897/RESULT.md"
exit 0
