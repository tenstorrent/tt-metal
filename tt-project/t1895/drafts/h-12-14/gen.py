import json, re, collections, sys
A = '/home/smarton/fasth3/data/flash-sol/a-fl-acceptance'
T = '/home/smarton/fasth3/tt-metal/tt-project/t1895'
CASES = [f'{sc}-s{s}' for sc in ('ex4', 'ex2', 'ex5') for s in (45, 46)]
STATS = ("F_full", "F_worst", "P_full", "P_worst")
RULE2 = '924524bfee8ab1291048beb63015ce4e27da0a9839bed9ed701e4fcc21ee6cd6'
PROTO = '0a99173556d1aaadb5c52e922055ef440481952ba053b8b3d8d30d2cda7492a5'
LUMA = 'luma lines are read on raw clips; the serving host corrects them for users'
JOB = {'ex4': ('ex4r', 250), 'ex2': ('ex2r', 258), 'ex5': ('ex5r', 261)}
rows = {c: json.load(open(f'{A}/rows-v2/{c}.json')) for c in CASES}
for c in CASES:
    assert rows[c]['rule_sha256'] == RULE2 and rows[c]['case'] == c
side = {}
for l in open('/tmp/t1895h/side.jsonl'):
    r = json.loads(l); side[r['clip']] = r
box = {}
for l in open(A + '/box-sha256.txt'):
    h, p = l.split(); box[p.split('/')[-1]] = h
first = collections.OrderedDict()
for l in open(A + '/rows/rows.log'):
    m = re.match(r'(ex\d-s\d+) (lossless|delivered) (joint|strict) \[(\d+) blocks\] (flicker|pulse): .*: mean (\w+), worst (\w+)', l)
    if m:
        k = first.setdefault(m.group(1), dict(miss=0, n=0, strict=None))
        k['miss'] += (m.group(6) == 'MISS') + (m.group(7) == 'MISS'); k['n'] += 2
        if m.group(3) == 'strict': k['strict'] = int(m.group(4))
    m = re.match(r'(ex\d-s\d+): (\w+) by the frozen rule', l)
    if m: first[m.group(1)]['line'] = m.group(2)
bg = {}
for l in open(A + '/diag/bg.jsonl'):
    r = json.loads(l); bg[r['label']] = r

def gates(d):
    out = []
    for rep in ('lossless', 'delivered'):
        for m in ('joint', 'strict'):
            r = d['rows'][rep][m]
            for st in STATS:
                out.append((rep, m, st, r['gates'][st], r.get(st + '_aligned_diff_no_pass_line')))
    return out

G = {c: gates(rows[c]) for c in CASES}
MISS = {c: [g for g in G[c] if not g[3]['pass']] for c in CASES}
o = []
w = o.append
w('# Task 1895: rows by RULE-v2, Flash arm A (first + last frame), six cases')
w('')
w('Written about 10:10 PST 2026-12-14 (run 7447, helper). Figures are luma grey levels of 255. No verdict from FastH3:')
w('ltx-rt-mac judges. Cases are never averaged. ' + LUMA + '.')
w('')
w(f'- Rule: `RULE-v2.json` sha256 {RULE2} (version 2, all epsilons 0), tool `acc1895v2.py` 7388edfc...8be8;')
w('  box copies have the same hashes. First rule `RULE.json` bb774f6c...8887 (`acc1895.py`) is run beside it.')
w(f'- Protocol SHA256 {PROTO}. MANIFEST sha256')
w('  dea5981011cd0b91fa0f5560633f2368709a6d568b96b2b955941d548c141da9 (ex4, ex2, ex5 x seeds 45, 46).')
w('- Arm A (clip suffix `-d0`): Flash, 243 frames 1344x768, 6 forwards, schedule DDSSSS. Dense twin D (`-d5`): 6 dense')
w('  forwards from the same noise.')
w('- Chronology: RULE-v2 hash sent 09:52 PST (reply 6766bd15594064c5). First cohort record opened 09:53 PST (job records')
w('  09:53:08, first sidecar 09:54). Rows by RULE-v2 09:54:49-09:56:39 PST (box load 7.84 before, 5.71 at the end), by')
w('  the first rule 09:56:47-09:57:27 PST (5.68 before, 5.20 at the end). Quality rows, no timing.')
w(f"- Decoder: {rows['ex4-s45']['decoder']}.")
w('- Gates: X = F (flicker) or P (pulse); `X_full(A) - X_full(D) <= 0` and `max_w X_A(w) - max_w X_D(w) <= 0`, per mask')
w('  (joint, strict) and representation (lossless frames, delivered mp4): 16 gates a case. One miss = case MISS.')
w('')
w('## Case lines')
w('')
w('| case | RULE-v2 | gates missed | joint / strict blocks | first rule | first-rule checks missed | first-rule strict blocks |')
w('| --- | --- | --- | --- | --- | --- | --- |')
for c in CASES:
    d = rows[c]; f = first[c]
    note = ' (*)' if c.startswith('ex5') else ''
    w(f"| {c}{note} | {d['case_temporal']} | {len(MISS[c])} of 16 | {d['masks']['joint']['blocks']} / {d['masks']['strict']['blocks']} | {f['line']} | {f['miss']} of {f['n']} | {f['strict']} |")
w('')
w('No case is PENDING: every file was there and no strict mask is empty. (*) job ex5r\'s `.libs` list is not byte-equal')
w('to the other two (one extra line, `/usr/bin/sleep`): see Identity. The first rule compares each worst window on the')
w('same window (stricter) and uses its own statistics, so its figures differ from RULE-v2\'s.')
w('')
w('## Gates per case')
w('')
w('`same window` = max over windows of (A - D) on the same window: diagnostic, no pass line (the first rule\'s figure).')
for c in CASES:
    d = rows[c]
    w('')
    w(f"### {c}: {d['case_temporal']} ({len(MISS[c])} of 16 gates missed); first rule: {first[c]['line']} ({first[c]['miss']} of {first[c]['n']})")
    w('')
    w(f"Mask blocks: joint {d['masks']['joint']['blocks']}, strict {d['masks']['strict']['blocks']}. Rows sha256 {d['rows_sha256'][:16]}... Own stillest blocks F_full (no pass line):")
    w(f"lossless dense {d['own']['lossless']['dense']:.4f} arm {d['own']['lossless']['arm']:.4f}; delivered dense {d['own']['delivered']['dense']:.4f} arm {d['own']['delivered']['arm']:.4f}.")
    w('')
    w('| representation | mask | gate | dense | arm | A-D | ratio | eps | result | same window |')
    w('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for rep, m, st, g, al in G[c]:
        w(f"| {rep} | {m} | {st} | {g['dense']:.4f} | {g['arm']:.4f} | {g['arm_minus_dense']:+.4f} | {g['ratio']:.3f} | {g['epsilon']:g} | {'pass' if g['pass'] else 'MISS'} | {'' if al is None else format(al, '+.4f')} |")
w('')
w('## Identity and job bindings')
w('')
w('| job | broker job | rc | AICLK and load at start | load at clip ends | AICLK at clip ends | `.ident` sha256 | `.libs` |')
w('| --- | --- | --- | --- | --- | --- | --- | --- |')
w('| ex4r | 250 | 0 | 32 x 800, load 6.91 | 11.50-16.60 | 1168-1350 (32 x 1350 on clips 4, 5) | 7e5f69d4...4699 | 387 files, 41df00d7...eba8 |')
w('| ex2r | 258 | 0 | 32 x 800, load 10.53 | 14.03-16.30 | 1143-1350 (32 x 1350 on clips 2, 5) | 7e5f69d4...4699 | 387 files, 41df00d7...eba8 |')
w('| ex5r | 261 | 0 | 32 x 800, load 6.47 | 12.78-15.63 | 1150-1350 (32 x 1350 on clip 5) | 7e5f69d4...4699 | 388 files, 2f5c5f9f...747c |')
w('')
w('- `.ident`: equal in the three jobs. It holds 12 sha256 lines: drive1895.py 799b55cc..., job1895.sh 32f231e8...,')
w('  r1895.sh 59eed18f..., cases1895.json d29d2ab5..., the six first / last pictures, the keys file')
w('  `tasks/nvsched-bd5ff4ccf50e-a29b7b89691c.env` 6b68f60a..., and the tree\'s COMMIT file b7aa45f5.... It holds NO')
w('  weights sha256.')
w('- `.libs` (files mapped executable by the job\'s processes after the warm clip): ex4r and ex2r byte-equal. ex5r is')
w('  NOT byte-equal: one extra line, `c488c4fb...8d64  /usr/bin/sleep`; its other 387 lines equal the other jobs\'.')
w('  Reported as it is, not fixed: whether this voids the two ex5 pairs is the reviewer\'s call.')
w('- Keys: the logs do not print the H3_SOL keys by name. Shown by: the keys file above (same hash in each `.ident`; our')
w('  copy with that hash holds H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2')
w('  T1882_EDGE_LAST=2), the same five keys in each folder\'s `ARM-nvsched` mark, and every sidecar:')
w('  `SolSchedule(tau=1.25, dense_steps=2, dense_layers=2, sinks=True, max_frames=None, pooled=True)`, edge_last 2.')
w('  The log\'s `T1700 keys` line (fidelity keys all unset, arm served, build a29b7b89691c) is equal in the three jobs.')
w('  The job summary line says `dense_steps=1`: stale text, the count behind it greps dense_steps=2, dense_layers=2.')
w('- `T1882 edge ... ok=True`: 5 of 5 clips in each job (warm clip, two D, two A), 0 with ok=False. Arm clips: sparse')
w('  forwards 4, blocks 0, 1, 45, 46 dense. Dense twins: sparse forwards 0.')
w('- Sidecars (12 cohort clips): tree and overlay commit bd5ff4ccf50e, build a29b7b89691c, model flash, 6 forwards,')
w('  request 243 frames 768x1344, frames 243 (lossless and delivered, counted by the rows tool), arm DDSSSS, twin')
w('  DDDDDD, noise_error none. Lossless file sha256 = sidecar `frames_sha256` for all 12. Loaded model folder names')
w('  equal in the three jobs (transformer `..._flash_fl2va_bf16_914cbb9c38f9`): a name, not a content hash.')
w('- The warm clip (arm, seed 45) of each job has the same frames and audio sha256 as that job\'s arm clip of seed 45.')
w('- These bindings do not prove that the loaded Python, config and weights were identical.')
w('')
w('Start noise (sidecar `noise_sha256.video` / `.audio`), D and A:')
w('')
w('| case | video D = A | audio D = A | video | audio | author rig (seed 45) |')
w('| --- | --- | --- | --- | --- | --- |')
V45 = 'c7dde3354b3cd9e030eafe8cb0a6d830bbb127765a726f79ec7d8c5e14a1d265'; A45 = '63a343c5686eec86c1779da8e4c650d4c09fbab71bfa38695d88467d4ecdcbe7'
for c in CASES:
    sc, s = c.split('-s')
    d = side[f'{sc}s-n243-f6-e-s{s}-d5']; a = side[f'{sc}s-n243-f6-e-s{s}-d0']
    assert len(d['nv']) == 64 and len(d['na']) == 64
    au = ('equal, all 64 hex, video and audio' if (d['nv'] == V45 and d['na'] == A45 and a['nv'] == V45 and a['na'] == A45) else 'NOT equal') if s == '45' else 'no author hash given'
    w(f"| {c} | {'yes' if d['nv'] == a['nv'] else 'NO'} | {'yes' if d['na'] == a['na'] else 'NO'} | {d['nv'][:16]}... | {d['na'][:16]}... | {au} |")
w('')
w('Delivered mp4 (fetched; local sha256 = box sha256 = the rows tool\'s `file_sha256`):')
w('')
w('| clip | sha256 | lossless frames sha256 |')
w('| --- | --- | --- |')
for c in CASES:
    sc, s = c.split('-s')
    for x, t in (('d5', 'D'), ('d0', 'A')):
        n = f't1895{sc}-served-{sc}s-n243-f6-e-s{s}-{x}'
        cl = rows[c]['clips'][('dense' if t == 'D' else 'arm') + ' delivered']
        ll = rows[c]['clips'][('dense' if t == 'D' else 'arm') + ' lossless']
        assert cl['file_sha256'] == box[n + '.mp4'] and cl['frames'] == 243 and ll['frames'] == 243
        w(f"| {c}-{t} `{n}.mp4` | {box[n + '.mp4']} | {ll['file_sha256'][:16]}... |")
w('')
w('## Background stability (diagnostic, no pass line)')
w('')
w('`tt-project/t990/bgstab.py --pairs` on the fetched delivered mp4s (default reading: grey from the mp4), 10:00-10:02 PST')
w('on blx04 through fasth3-cpu. swim = px a frame of background motion that is not the camera\'s.')
w('')
w('| case | dense swim_mean | arm swim_mean | ratio_own | ratio_mean | static_frac D / A | mask_iou | camera px D / A | stride |')
w('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
for c in CASES:
    r = bg[c]; d = r['dense']; a = r['arm']
    w(f"| {c} | {d['swim_mean']:.4f} | {a['swim_mean']:.4f} | {r['ratio_own']:.3f} | {r['ratio_mean']:.3f} | {d['static_frac']:.3f} / {a['static_frac']:.3f} | {a['mask_iou']:.3f} | {d['cam_px']:.3f} / {a['cam_px']:.3f} | {d['stride']} |")
w('')
w('The sheet counts a pair only when both cameras move 0.5 px a frame or more: the two ex4 pairs (still camera, 0.004')
w('px) are outside that rule, their figures are given as read. Rows: `$A/diag/bg.jsonl`, pictures `$A/diag/bgviz/`.')
w('')
w('## Console (diagnostic only)')
w('')
w('`tt-project/t1883/flickfair1883.py --other`, own stillest 20 % of blocks, frames 24-242, on the delivered mp4s.')
w('Console LightX2V clips exist only for ex4 (first + last, seeds 42, 43, 44: other content, other seeds):')
w('`/home/smarton/fasth3/data/console-lines/clips/ttc-lx-ex4s-e-s4{2,3,4}/`. Task 1883\'s own record is scene st1 only.')
w('')
w('| case | dense own | arm own | Console own (s42 / s43 / s44) | arm at or under Console |')
w('| --- | --- | --- | --- | --- |')
for s in (45, 46):
    j = json.load(open(f'{A}/diag/console-ex4-s{s}.json'))
    dn = j['clips']['D']['own']['clip']; an = j['clips']['A']['own']['clip']
    cons = [j['others'][f'console{k}']['own'] for k in (42, 43, 44)]
    w(f"| ex4-s{s} | {dn:.3f} | {an:.3f} | {cons[0]:.3f} / {cons[1]:.3f} / {cons[2]:.3f} | {'yes' if an <= min(cons) else 'no'} |")
for c in ('ex2-s45', 'ex2-s46', 'ex5-s45', 'ex5-s46'):
    w(f'| {c} | | | no Console figure for this case | |')
w('')
w('Encodes differ: ours is the job\'s export, Console\'s clip is its own crf 23 export (task 1883\'s rule sets both at crf')
w('23; no re-encode was made here, no extra clip). Nothing was rendered. Outputs: `$A/diag/console-ex4-s45.txt|.json`,')
w('`-s46`.')
w('')
w('## Still missing (other steps or owners)')
w('')
w('Author fp32 rows (author renders running; the author gate tool and its calibration are owed), VBench (list filed, no')
w('scoring started by task 1895), playback / listening.')
w('')
w('## Files')
w('')
w('- `A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance`: `rows-v2/<case>.json|.txt` and `rows-v2/rows-v2.log`,')
w('  `rows/<case>.json` and `rows/rows.log` (first rule), `clips/`, `jobs/`, `box-sha256.txt`, `diag/`,')
w('  `scorer/LIST-a-fl-cohort.txt` (15 lines; LIST note filed 10:01:23 PST).')
w('- Box: `/mnt/raid/smarton/fasth3-d30u08/t1895/rows-v2/`, `rows/`; lossless frames stay there.')
w('- Draft notes (not sent): `tt-project/t1895/draft-rows-flicker.txt` (line 1 = the rows note, line 3 = bindings and')
w('  diagnostics).')
open(T + '/ROWS-v2.md', 'w').write('\n'.join(o) + '\n')

# ---- draft notes
ab = {'lossless': 'L', 'delivered': 'V'}
def misses(c):
    by = collections.OrderedDict()
    for rep, m, st, g, al in MISS[c]:
        by.setdefault(st, []).append(f"{ab[rep]}{m[0]} {g['dense']:.4f}/{g['arm']:.4f}/{g['arm_minus_dense']:+.4f}")
    return '; '.join(f"{st} " + ', '.join(v) for st, v in by.items())
parts = []
for c in CASES:
    d = rows[c]; star = '*' if c.startswith('ex5') else ''
    if MISS[c]:
        parts.append(f"{c}{star}: {misses(c)}")
    else:
        rep, m, st, g, al = max(G[c], key=lambda x: x[3]['arm_minus_dense'])
        parts.append(f"{c}: all 16 pass, largest A-D {g['arm_minus_dense']:+.4f} ({st}, {rep} {m}, dense {g['dense']:.4f} arm {g['arm']:.4f})")
lines = ', '.join(f"{c}{'*' if c.startswith('ex5') else ''} {rows[c]['case_temporal']} ({len(MISS[c])} of 16 gates miss; first rule {first[c]['line']}, {first[c]['miss']} of 16)" for c in CASES)
n1 = (f"ROWS a-fl acceptance flicker: per case on FastH3's temporal lines by RULE-v2 (sha256 {RULE2}, all epsilons 0; first rule bb774f6c...8887 result beside): {lines}. "
      f"No case PENDING (joint mask 754 blocks, strict 600 to 744). No verdict from FastH3. No averages across cases. "
      f"Misses in grey levels of 255 as dense/arm/A-D (L = lossless frames, V = delivered mp4; j = joint, s = strict mask). {'. '.join(parts)}. "
      f"Protocol SHA256 {PROTO}. MANIFEST dea59810...1da9. "
      f"Job bindings: broker jobs 250 (ex4r), 258 (ex2r), 261 (ex5r) on yyz2-d30u08, each rc 0. .ident equal in the three (7e5f69d4...). "
      f".libs: ex4r = ex2r (387 files, 41df00d7...); * ex5r is not byte-equal (388, 2f5c5f9f...): one extra line, /usr/bin/sleep, its other 387 lines equal. "
      f"Start noise equal for D and A in all six pairs, video and audio; seed 45 equals the author rig's (video c7dde335..., audio 63a343c5...). 243 frames each. "
      f"These bindings do not prove that the loaded Python, config and weights were identical. "
      f"RULE-v2 hash was sent 09:52 PST; first cohort record opened 09:53 PST. "
      f"Still missing (other steps or owners): author fp32 rows, VBench, playback and listening. "
      f"{LUMA}.")
b = lambda c: f"{c} dense {bg[c]['dense']['swim_mean']:.3f} arm {bg[c]['arm']['swim_mean']:.3f} ratio_own {bg[c]['ratio_own']:.3f}"
cj = {s: json.load(open(f'{A}/diag/console-ex4-s{s}.json')) for s in (45, 46)}
con = '; '.join(f"ex4-s{s} arm {cj[s]['clips']['A']['own']['clip']:.3f} (dense {cj[s]['clips']['D']['own']['clip']:.3f}) against Console {cj[s]['others']['console42']['own']:.3f} / {cj[s]['others']['console43']['own']:.3f} / {cj[s]['others']['console44']['own']:.3f}: at or under Console: {'yes' if cj[s]['clips']['A']['own']['clip'] <= min(cj[s]['others'][k]['own'] for k in cj[s]['others']) else 'no'}" for s in (45, 46))
n2 = (f"ROWS a-fl acceptance flicker: bindings and diagnostics beside the rows note (RULE-v2 sha256 {RULE2}; protocol SHA256 {PROTO}; MANIFEST dea59810...1da9). "
      f"Case lines by RULE-v2: " + ', '.join(f"{c} {rows[c]['case_temporal']}" for c in CASES) + ". No verdict from FastH3. No averages across cases. "
      f"Jobs on yyz2-d30u08: ex4r = broker job 250, ex2r = 258, ex5r = 261, each rc 0; chips at 800 before each start, host load 6.91 / 10.53 / 6.47 at the start and 11.5 to 16.6 at clip ends (seconds are not clean, no timing row). "
      f".ident (12 sha256 lines: driver, job script, runner, cases file, six first / last pictures, keys file, tree COMMIT file; no weights hash) is equal in the three jobs: 7e5f69d4...4699. "
      f".libs (files mapped executable after the warm clip): ex4r and ex2r byte-equal (387 files, 41df00d7...eba8); ex5r is not (388 files, 2f5c5f9f...747c): one extra line, /usr/bin/sleep, the other 387 lines equal. Reported as it is. "
      f"Keys by the keys file (hash 6b68f60a... in each .ident) and each sidecar: tau 1.25, dense steps 2, dense layers 2, edge last 2; arm DDSSSS, twin DDDDDD; 'T1882 edge ... ok=True' on 5 of 5 clips in each job. "
      f"Tree bd5ff4ccf50e, build a29b7b89691c in all 12 sidecars. Start noise D = A per pair: seed 45 video c7dde3354b3c..., audio 63a343c5686e... (equal to the author rig's, all 64 hex); seed 46 video b37fc92522a0..., audio 691cca40dc54.... "
      f"Lossless frames sha256 = sidecar for all 12; delivered mp4 sha256 here = on the box. "
      f"These bindings do not prove that the loaded Python, config and weights were identical. "
      f"Diagnostics, no pass line. Background stability (swim_mean px a frame, delivered mp4): {'; '.join(b(c) for c in CASES)}; the ex4 camera is still (0.004 px), outside the sheet's rule. "
      f"Console LightX2V (own stillest blocks, frames 24-242; seeds 42 / 43 / 44, other content; our export against its crf 23 export, not the same encode): {con}. No Console figure for ex2 and ex5. "
      f"Still missing (other steps or owners): author fp32 rows, VBench, playback and listening. "
      f"{LUMA}.")
open(T + '/draft-rows-flicker.txt', 'w').write(n1 + '\n\n' + n2 + '\n')
print('note1', len(n1), 'note2', len(n2))
print(n1[:700])
