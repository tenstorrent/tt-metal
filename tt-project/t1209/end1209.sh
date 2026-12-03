#!/bin/bash
# t1209: model-free ending (on_pass_cmd), run by the daemon from the project root once wake1209.sh passes.
# Ends the task only when the wait is over (the urgent-order marker exists, or 06:00 PST 12-03 has come) and
# /home has 372 G free or more. Then it reads /home and the data folder once more (read only), appends an End
# section to NOTES.md, commits this task's files, sends one note and writes the done hand-off to $TTP_RESULT.
# Any other case (free room under 372 G: step 3 of the spec, a delete, needs a model) exits 3, which wakes
# the task. Deletes nothing. Safe to run twice (the closing read, the NOTES section and the note are made once).
R=/home/smarton/fasth3/tt-metal
T=$R/tt-project/t1209
M=/home/smarton/fasth3/private/urgent-2698-answered
END=1796306400
: "${TTP_RESULT:?TTP_RESULT not set}"
# END1209_TEST=<scratch dir> (a test of this script): its copy of t1209/ and its own marker; no commit, no note.
if [ -n "$END1209_TEST" ]; then T=$END1209_TEST/t1209; M=$END1209_TEST/marker
else case "$TTP_RESULT" in "$R"/tt-project/state/runs/*/result.json) ;; *) echo "end1209: TTP_RESULT is outside the project's run folders: $TTP_RESULT"; exit 4;; esac; fi
cd "$R" || exit 4
a=$(df --output=avail -BM /home/smarton/fasth3/data 2>/dev/null | tail -1 | tr -dc 0-9)
[ -n "$a" ] || { echo "end1209: df gave no number"; exit 4; }
now=$(date +%s)
if [ -e "$M" ]; then why="the urgent order is answered (marker file exists)"
elif [ "$now" -ge "$END" ]; then why="06:00 PST 12-03 reached"
else echo "end1209: wait not over (no marker, before 06:00 PST): /home $((a/1024)) G free; step 3 needs a model"; exit 3; fi
if [ "$a" -lt $((372*1024)) ]; then
  echo "end1209: $why, but /home has $((a/1024)) G free, under 372 G: a model decides the ending"; exit 3
fi
E=$T/end; mkdir -p "$E"
[ -s "$E/why" ] || printf '%s\n' "$why" > "$E/why"
[ -s "$E/free" ] || printf '%s\t%s\n' "$a" "$(TZ=America/Los_Angeles date '+%H:%M:%S %Z')" > "$E/free"
[ -s "$E/done" ] || bash "$R/tt-project/t1147/end1147.sh" "$E" || { echo "end1209: data folder read failed"; exit 4; }
if [ ! -s "$E/s3.tsv" ]; then
  for p in /home/smarton/fasth3/data/t1187/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln \
           /home/smarton/fasth3/data/t1188/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln; do
    if [ -d "$p" ]; then
      printf '%s\t%s\n' "$p" "$(timeout 120 btrfs filesystem du -s --raw "$p" 2>/dev/null | awk 'NR==2 {printf "%.1f\t%.1f\t%.1f", $1/2^30, $2/2^30, $3/2^30}')"
    else printf '%s\tgone\n' "$p"; fi
  done > "$E/s3.tsv"
fi
python3 - "$T" "$E" "$TTP_RESULT" "$R/tt-project/t1147/deleted.log" <<'PY' || { echo "end1209: hand-off not written"; exit 4; }
import json, os, re, sys
T, E, RES, LOG = sys.argv[1:5]
rd = lambda p: open(p).read().strip()
why = rd(E + '/why')
fm, ft = rd(E + '/free').split('\t')
free_end = int(fm) / 1024
def dsum(p):
    rows = [l.rstrip('\n').split('\t') for l in open(p) if '\t' in l]
    ok = [(n, int(re.sub(r'\D', '', s))) for n, s in rows if s != 'timeout']
    return sum(m for _, m in ok) / 1024, sorted(ok, key=lambda x: -x[1]), len(rows) - len(ok)
g0, _, _ = dsum(T + '/s1/du.tsv')
g1, top, tmo = dsum(E + '/du.tsv')
tops = ', '.join('%s %.1f' % (n, m / 1024) for n, m in top[:12])
s3 = []
for l in open(E + '/s3.tsv'):
    f = l.rstrip('\n').split('\t')
    name = f[0].split('/data/')[1].split('/')[0]
    s3.append('%s gone' % name if f[1:] == ['gone'] or len(f) < 4 else '%s Exclusive %s G of %s G' % (name, f[2], f[1]))
dels = []
if os.path.exists(LOG):
    for l in open(LOG):
        f = l.rstrip('\n').split('\t')
        if len(f) >= 4 and 'task #1209' in f[3]:
            du = re.match(r'([\d.]+) G by du', f[1]); ex = re.search(r'btrfs Exclusive ([\d.]+) G', f[1])
            dels.append((f[2], float(du.group(1)) if du else 0.0, float(ex.group(1)) if ex else 0.0, f[0]))
if dels:
    dtxt = '%d deletes, %.1f G by du, %.1f G btrfs Exclusive: ' % (len(dels), sum(d[1] for d in dels), sum(d[2] for d in dels)) + \
        '; '.join('%s (%.1f G by du, Exclusive %.1f G, %s)' % d for d in dels)
else:
    dtxt = 'no delete: /home never went under 372 G free while this task waited, so step 3 was not reached'
gone = [x for x in s3 if x.endswith('gone')]
if not gone: s3tail = 'Deleting one Sulphur 3 copy frees 0 G; both together hold at most 38.6 G.'
elif len(gone) == 1: s3tail = ('One Sulphur 3 copy is gone (task #1188 removed its own at about 01:19 PST 12-03, at its hand-off; '
                               'not this task), so the other holds its 38.6 G alone and can go once task #1187 is done.')
else: s3tail = 'Both Sulphur 3 copies are gone.'
risk = ('Neither line is at risk now: /home has %.1f G free against the 372 G a new leaf needs and the 300 G floor, '
        'and the data folder holds %.1f G against its 1300 G line.' % (free_end, g1))
summary = (
    'Task #1209 ended: %s. /home had 393.9 G free at 00:11 PST 12-03 and %.1f G at %s; the data folder held 1173.6 G at 00:14 PST '
    'and %.1f G at the end (sum of its entries%s). Sharing: nothing to do. The two Sulphur 3 cache copies (data/t1187 and data/t1188, '
    '38.6 G each) already shared every byte with each other at 00:11 PST: btrfs Exclusive 0 G on both before, and 530 of 530 files sit '
    'on the same disk extents (the one 17-byte file is equal), so no file was changed; at the end: %s. Deletes: %s. '
    'Largest holders now (G): %s. %s %s'
) % (why, free_end, ft, g1, ', %d entries timed out' % tmo if tmo else '', '; '.join(s3), dtxt, tops, risk, s3tail)
cells = {
    's3-share': 'done: skipped as the spec says: btrfs Exclusive 0 G on both copies before (00:11 PST), 530/530 files on the same extents, nothing changed; at the end: ' + '; '.join(s3),
    'wait-372': 'done: waited model-free on /home under 372 G free; ended because ' + why + ' with %.1f G free at %s' % (free_end, ft),
    'jit-list': ('done: see deletes in the summary' if dels else 'not reached: /home never went under 372 G free; t1196/jit, t1122/jit-main, t1104/jit and t1168/jit stay (about 9.5 G of btrfs Exclusive together at 00:15 PST)'),
    'ended-caches': ('done: see deletes in the summary' if dels else 'not reached: /home never went under 372 G free; the Sulphur 3 copies and t807 stay'),
    'emergency': ('see deletes in the summary and NOTES.md' if dels else 'not reached: nothing of task #1197 under data/t1123 was touched'),
    'end-state': 'done: /home %.1f G free at %s (floor 300 G, new-leaf line 372 G); data folder %.1f G (line 1300 G)' % (free_end, ft, g1),
}
# A run that did step 3 (deletes) writes its own row for a cell to tt-project/t1209/cells/<cell>.txt: it wins here.
for k in list(cells):
    cp = T + '/cells/' + k + '.txt'
    if os.path.exists(cp) and open(cp).read().strip():
        cells[k] = open(cp).read().strip()
res = {
    'status': 'done',
    'no_push': 'disk housekeeping on the project host; notes and a log only',
    'summary': summary,
    'artifacts': ['tt-project/t1209/NOTES.md', 'tt-project/t1209/s1/extents-t1187-t1188.tsv', 'tt-project/t1209/s1/du.tsv',
                  'tt-project/t1209/end/du.tsv', 'tt-project/t1209/end/s3.tsv', 'tt-project/t1147/deleted.log'],
    'metrics': {'home_free_g_start_0011_pst': 393.9, 'home_free_g_end': round(free_end, 1), 'data_folder_g_start_0014_pst': 1173.6,
                'data_folder_g_end': round(g1, 1), 's3_exclusive_g_before_t1187': 0.0, 's3_exclusive_g_before_t1188': 0.0,
                's3_files_on_same_extents': '530/530', 'deleted_items': len(dels), 'deleted_g_by_du': round(sum(d[1] for d in dels), 1),
                'deleted_g_btrfs_exclusive': round(sum(d[2] for d in dels), 1), 'submit_floor_g': 300, 'new_leaf_line_g': 372},
    'cells': cells,
    'tried': [{'title': 'share the bytes of the two Sulphur 3 cache copies', 'outcome': 'rejected',
               'result': 'already shared: btrfs Exclusive 0 G on both, 530/530 files on the same extents'}],
}
if dels:
    jit = [d for d in dels if d[0].endswith('/jit') or d[0].endswith('/jit-main')]
    em = [d for d in dels if '/data/t1123/' in d[0]]
    lb = [d for d in dels if d not in jit and d not in em]
    gs = lambda x: '%d items, %.1f G by du, %.1f G btrfs Exclusive' % (len(x), sum(d[1] for d in x), sum(d[2] for d in x))
    res['tried'] += [
        {'title': 'delete the four JIT caches of list (a)', 'outcome': 'kept', 'result': gs(jit)},
        {'title': 'delete ended weight caches of list (b)', 'outcome': 'kept' if lb else 'shelved',
         'result': gs(lb) if lb else 'none free while this task ran: see the ended-caches cell'},
        {'title': 'emergency: rebuildable weights of paused task #1197 under data/t1123', 'outcome': 'kept' if em else 'shelved',
         'result': gs(em) if em else 'not used'},
    ]
notes = T + '/NOTES.md'
if '## End (written by end1209.sh)' not in (open(notes).read() if os.path.exists(notes) else ''):
    with open(notes, 'a') as f:
        f.write('\n## End (written by end1209.sh)\n\n' + summary + '\n')
tmp = RES + '.tmp1209'
json.dump(res, open(tmp, 'w'), indent=1)
os.replace(tmp, RES)
open(E + '/note.txt', 'w').write('task #1209 ended: %s. /home %.1f G free at %s (393.9 G at 00:11 PST), data folder %.1f G (1173.6 G). The two Sulphur 3 copies already shared all bytes (nothing changed). %s' % (why, free_end, ft, g1, 'Deletes: %d, %.1f G by du.' % (len(dels), sum(d[1] for d in dels)) if dels else 'No delete: /home never went under 372 G free.'))
PY
if [ -z "$END1209_TEST" ]; then
  "$R/tt-project/harness/bin/tp-commit" "tt-project: t1209 end reads and notes

Co-Authored-By: Claude <noreply@anthropic.com>" tt-project/t1209/NOTES.md tt-project/t1209/end >/dev/null 2>&1 || echo "end1209: commit of the end records failed (left for the next run)"
  if [ ! -e "$E/noted" ]; then
    "$R/tt-project/harness/bin/ttp" note "$(cat "$E/note.txt")" >/dev/null 2>&1 && touch "$E/noted"
  fi
fi
echo "end1209: done hand-off written to $TTP_RESULT"
exit 0
