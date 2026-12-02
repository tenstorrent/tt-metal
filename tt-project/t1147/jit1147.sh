#!/bin/bash
# t1147 JIT row, run model-free by the daemon once its time has come (the waiting hand-off's on_pass_cmd).
# Deletes the JIT caches task #1147's spec approved, each only 24 h after its last write:
#   the t789 group (t789/jit and its hard-linked copies; never t925's copy) from 17:16 PST 12-02,
#   t1115/jit from 20:57 PST 12-02.
# Before the deletes it reads the task list, the broker's job list and the data folder's symlinks again and
# runs plan1147.py's checks on them (finished task, not named by an open task's files or a broker job, no
# symlink resolving into it); a folder written to after the list's time is left. Every run writes to its
# own folder jitrun-<time>/, so nothing tracked changes. Safe to run twice: a folder that is gone is skipped.
# Exit 0 with a done hand-off in $TTP_RESULT; any other exit means a model run must look.
# JIT1147_DRY=1: checks and plan only (no delete, note, commit or hand-off); JIT1147_NOW=<epoch> then sets the clock.
set -u
R=/home/smarton/fasth3/tt-metal
T=$R/tt-project/t1147
D=/home/smarton/fasth3/data
CPU=$R/tt-project/harness/bin/fasth3-cpu
DRY=${JIT1147_DRY:-0}
export TTP_TASK_ID=${TTP_TASK_ID:-1147}
O=$T/jitrun-$(TZ=America/Los_Angeles date +%m%d-%H%M%S)
[ "$DRY" = 1 ] && O=$O-dry
export T1147_OUT=$O
mkdir -p "$O" || exit 1
cd "$R" || exit 1
say() { echo "$(TZ=America/Los_Angeles date '+%T %Z') $*" | tee -a "$O/run.log"; }
fail() { say "jit1147 stops: $*"; exit 1; }
now=$(date +%s)
[ "$DRY" = 1 ] && now=${JIT1147_NOW:-$now}
T_A=1796260560   # 2026-12-02 17:16 PST: the t789 group
T_B=1796273820   # 2026-12-02 20:57 PST: t1115/jit
targets=()
if [ "$now" -ge $T_A ]; then
  for t in t789 t811 t856 t864 t865 t875 t884 t893 t897 t903 t906 t913 t955; do
    targets+=("$t/jit|2026-12-01 17:17:00 -0800")
  done
fi
[ "$now" -ge $T_B ] && targets+=("t1115/jit|2026-12-01 20:58:00 -0800")
[ ${#targets[@]} -gt 0 ] || fail "too early: nothing may go before 17:16 PST 12-02"

# 1. the task list, the broker's job list and the symlinks, read again
command -v ttp > /dev/null || fail "ttp not on PATH"
timeout 60 ttp task FastH3 list --all 2>> "$O/run.log" \
  | awk -F'\t' '$1 ~ /^#[0-9]+$/ {print substr($1,2)"\t"$2"\t"$4}' > "$O/task-status.tsv"
[ "$(wc -l < "$O/task-status.tsv")" -ge 1147 ] || fail "the task list came back short"
awk -F'\t' '$2 !~ /^(done|failed|cancelled|superseded)$/ {print $1" "$2}' "$O/task-status.tsv" > "$O/open-tasks.txt"
timeout 40 tt-device-mcp status > "$O/broker-status.txt" 2>&1 || fail "no answer from the blx04 broker"
grep -q '^RUNNING' "$O/broker-status.txt" || fail "the broker's answer has no job list"
"$CPU" timeout 240 "$T/scan1147.sh" > "$O/scan.out" 2>&1
grep -q '^scan rc=0 ' "$O/scan.out" || fail "the symlink scan did not end clean: $(tail -2 "$O/scan.out" | tr '\n' ' ')"
say "read again: $(wc -l < "$O/open-tasks.txt") open tasks, $(wc -l < "$O/links.raw") symlinks"

# 2. a folder written to after the list's time is left
args=(); gone=(); late=()
for e in "${targets[@]}"; do
  rel=${e%%|*}; base=${e#*|}
  [ -d "$D/$rel" ] || { gone+=("$rel"); continue; }
  new=$("$CPU" timeout 100 find "$D/$rel" -xdev -type f -newermt "$base" -print -quit 2>> "$O/run.log") \
    || fail "could not read the file times of $rel"
  if [ -n "$new" ]; then late+=("$rel"); else args+=("dir:$rel"); fi
done
say "targets: ${#args[@]} to check, ${#gone[@]} gone already, ${#late[@]} written to after the list's time (${late[*]:-none})"

# 3. the checks, and the sizes in one count (kept folders first, so files they share are theirs)
: > "$O/plan-jit.out"; oks=""; skips=""
if [ ${#args[@]} -gt 0 ]; then
  python3 "$T/plan1147.py" jit "${args[@]}" > "$O/plan-jit.out" 2>> "$O/run.log" || fail "plan1147.py failed"
  tee -a "$O/run.log" < "$O/plan-jit.out"
  oks=$(awk '$1=="OK" {sub(/^dir:/,"",$2); print $2}' "$O/plan-jit.out")
  skips=$(awk '$1=="SKIP" {sub(/^dir:/,"",$2); sub(/:$/,"",$2); print $2}' "$O/plan-jit.out")
fi
planned=0
if [ -n "$oks" ]; then
  keep=""
  for k in t925/jit $skips "${late[@]}"; do [ -d "$D/$k" ] && keep="$keep $D/$k"; done
  # shellcheck disable=SC2086
  "$CPU" timeout 200 du -sxBM $keep $(for o in $oks; do echo "$D/$o"; done) > "$O/jit-du.txt" 2>> "$O/run.log"
  for o in $oks; do
    m=$(awk -v p="$D/$o" '$2==p {sub(/M$/,"",$1); print $1}' "$O/jit-du.txt")
    [ -n "$m" ] || fail "no size for $o"
    echo "$o $m" >> "$O/ok-sizes.txt"; planned=$((planned + m))
  done
fi
say "planned: $planned M in $(echo $oks | wc -w) folders; left by the checks: ${skips:-none}"
[ "$DRY" = 1 ] && { say "dry run ends here: $O"; exit 0; }

# 4. the deletes (del-jit.sh: every rm with a literal absolute path, lsof before each, niced on cores 16-23)
freed=0; kept=""
if [ -n "$oks" ]; then
  "$CPU" timeout 420 bash "$O/del-jit.sh" > "$O/del-jit.out" 2>&1
  grep -q '^del-jit-end$' "$O/del-jit.out" || fail "del-jit.sh did not reach its end: $(tail -2 "$O/del-jit.out" | tr '\n' ' ')"
  grep -q 'rm-rc [1-9]' "$O/deleted.log" && fail "an rm failed: $(grep 'rm-rc [1-9]' "$O/deleted.log" | head -2 | tr '\n' ' ')"
  while read -r o m; do
    if [ ! -e "$D/$o" ]; then freed=$((freed + m)); else kept="$kept $o"; fi
  done < "$O/ok-sizes.txt"
fi
[ "$now" -ge $T_B ] || fail "t789 group done ($freed M); t1115/jit is not due before 20:57 PST: no hand-off yet"

# 5. the note, the commit of this run's small files, the hand-off
home_free=$(df -BG --output=avail /home | tail -1 | tr -dc 0-9)
left="$(echo $skips ${late[*]:-} $kept | tr -s ' ')"
gb=$(awk -v m="$freed" 'BEGIN {printf "%.1f", m / 1024}')
say "freed $gb G; left: ${left:-none}; /home free $home_free G"
ttp note "t1147 JIT row at $(TZ=America/Los_Angeles date '+%H:%M %Z'): $gb G freed ($(echo $oks | wc -w) folders of the t789 group and t1115/jit checked and deleted); left: ${left:-none}; /home free $home_free G" > /dev/null 2>&1
commit=no
files=()
for f in deleted.log plan-jit.out del-jit.sh jit-du.txt ok-sizes.txt; do [ -s "$O/$f" ] && files+=("$O/$f"); done
if [ ${#files[@]} -gt 0 ]; then
  "$R/tt-project/harness/bin/tp-commit" "tt-project: t1147 JIT row: $gb G deleted, the checks and the delete log

Co-Authored-By: Claude <noreply@anthropic.com>" "${files[@]}" \
    >> "$O/commit.out" 2>&1 && commit=yes
fi
RES=${TTP_RESULT:-$O/result.json}
FREED_G=$gb LEFT="$left" HOME_FREE=$home_free COMMIT=$commit OUT=$O OKS="$(echo $oks)" GONE="${gone[*]:-}" \
  python3 "$T/jit_result1147.py" "$RES" || fail "could not write the hand-off"
echo "jit1147 done: $gb G freed, hand-off in $RES"
