#!/usr/bin/env bash
# Task 1456: runs the two wait-stage scripts (ff1456.sh, landed1456.sh) against a scratch repository and a
# stand-in ttp. Usage: test_wait_scripts.sh <ff script> <landed script>. Prints one line per case; exit 1 on a miss.
set -uo pipefail
FF=$(readlink -f "$1"); LANDED=$(readlink -f "$2")
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
FLASH=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py
fail=0
ok() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "MISS $1: got '$2', want '$3'"; fail=1; fi; }

mkrepo() {   # a base commit as origin/ltx-rt, the land branch one commit on, t1463-land one more
    R=$T/$1; rm -rf "$R"; mkdir -p "$R/bin"; git -C "$R" init -q -b base
    git -C "$R" -c user.name=t -c user.email=t@t commit -q --allow-empty -m base
    git -C "$R" update-ref refs/remotes/origin/ltx-rt HEAD
    git -C "$R" checkout -q -b ttp/t1456-flash-land; echo a > "$R/a"; git -C "$R" add a
    git -C "$R" -c user.name=t -c user.email=t@t commit -q -m land
    git -C "$R" checkout -q -b t1463-land; echo b > "$R/b"; git -C "$R" add b
    git -C "$R" -c user.name=t -c user.email=t@t commit -q -m "host mix"
    git -C "$R" checkout -q base
    cat > "$R/bin/ttp" <<STUB
#!/usr/bin/env bash
case "\$*" in
    "task FastH3 show 1463") cat "$R/show.txt" 2>/dev/null;;
    note*) echo "\$*" >> "$R/notes.log";;
    "task FastH3 superseded"*) echo "\$*" >> "$R/sup.log"; if [ -e "$R/sup.refuse" ]; then echo "error: not recorded: task #1456 is waiting, not done" >&2; exit 2; fi; echo recorded;;
    *) exit 9;;
esac
STUB
    chmod +x "$R/bin/ttp"
    echo "summary: new land head $(git -C "$R" rev-parse t1463-land | cut -c1-12)" > "$R/show.txt"
}
ff() { T1456_ROOT=$R T1456_TTP=$R/bin/ttp bash "$FF" >"$R/out.txt" 2>&1; echo $?; }
landed() { T1456_ROOT=$R T1456_TTP=$R/bin/ttp TTP_RESULT=$R/result.json bash "$LANDED" >"$R/out.txt" 2>&1; echo $?; }
land_ref() { git -C "$R" rev-parse ttp/t1456-flash-land; }
tip() { git -C "$R" rev-parse t1463-land; }
land_flash() {   # the Flash file reaches origin/ltx-rt
    git -C "$R" checkout -q -b pushed t1463-land; mkdir -p "$R/$(dirname $FLASH)"; echo f > "$R/$FLASH"; git -C "$R" add "$FLASH"
    git -C "$R" -c user.name=t -c user.email=t@t commit -q -m "flash lands"; git -C "$R" update-ref refs/remotes/origin/ltx-rt HEAD
    git -C "$R" checkout -q base
}

mkrepo a; old=$(land_ref)
ok "ff: branch checked out nowhere, exit" "$(ff)" 0
ok "ff: branch at task 1463's tip" "$(land_ref)" "$(tip)"
ok "ff: one note" "$(wc -l < "$R/notes.log")" 1
ok "ff: second run, exit" "$(ff)" 0
ok "ff: second run adds no note" "$(wc -l < "$R/notes.log")" 1
ok "ff: writes no hand-off" "$(test -e "$R/result.json"; echo $?)" 1

mkrepo b; git -C "$R" worktree add -q "$R-wt" ttp/t1456-flash-land
ok "ff: branch checked out in a worktree, exit" "$(ff)" 0
ok "ff: the worktree's HEAD moved" "$(git -C "$R-wt" rev-parse HEAD)" "$(tip)"

mkrepo c; git -C "$R" worktree add -q "$R-wt" ttp/t1456-flash-land; old=$(land_ref); echo dirty > "$R-wt/a"
ok "ff: dirty worktree, exit" "$(ff)" 3
ok "ff: dirty worktree, branch unchanged" "$(land_ref)" "$old"

mkrepo d; old=$(land_ref); echo "summary: new land head 000000000000" > "$R/show.txt"
ok "ff: a head task 1463 does not name, exit" "$(ff)" 3
ok "ff: unnamed head, branch unchanged" "$(land_ref)" "$old"

mkrepo e; old=$(land_ref); git -C "$R" checkout -q -B t1463-land base; echo z > "$R/z"; git -C "$R" add z
git -C "$R" -c user.name=t -c user.email=t@t commit -q -m other; git -C "$R" checkout -q base
echo "summary: new land head $(tip | cut -c1-12)" > "$R/show.txt"
ok "ff: a head that does not descend from the branch, exit" "$(ff)" 3
ok "ff: no descent, branch unchanged" "$(land_ref)" "$old"

mkrepo f; old=$(land_ref); git -C "$R" branch -q -D t1463-land
ok "ff: no t1463-land, exit" "$(ff)" 3

mkrepo g; old=$(land_ref); land_flash
ok "ff: already landed, exit" "$(ff)" 0
ok "ff: already landed, branch unchanged" "$(land_ref)" "$old"

mkrepo h
ok "landed: not on ltx-rt yet, exit" "$(landed)" 3
ok "landed: not yet, no hand-off" "$(test -e "$R/result.json"; echo $?)" 1
land_flash; want=$(git -C "$R" rev-parse origin/ltx-rt)
ok "landed: record taken, exit" "$(landed)" 0
ok "landed: hand-off is done" "$(python3 -c "import json;d=json.load(open('$R/result.json'));print(d['status'], d['metrics']['landing_commit']==\"$want\", 'followups' in d, bool(d['no_push']))")" "done True False True"
ok "landed: second run, exit" "$(landed)" 0
ok "landed: no TTP_RESULT, exit" "$(T1456_ROOT=$R T1456_TTP=$R/bin/ttp bash "$LANDED" >/dev/null 2>&1; echo $?)" 3

mkrepo i; land_flash; touch "$R/sup.refuse"
ok "landed: record refused, exit" "$(landed)" 0
ok "landed: refused record becomes a follow-up" "$(python3 -c "import json;d=json.load(open('$R/result.json'));print(d['status'], len(d.get('followups', [])), 'refused' in d['summary'])")" "done 1 True"
ok "landed: the note says refused" "$(grep -c refused "$R/notes.log")" 1
exit $fail
