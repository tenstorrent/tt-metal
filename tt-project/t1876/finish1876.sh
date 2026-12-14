#!/bin/bash
# Task 1876, last step (after the detached `final50` ended): RESULT.md from the 50-block table, one line to read.
# finish1876.sh   -> prints "FINISH1876 <verdict> blocks <n> last <block> b0 <ratio> ge2 <n>/<read>" ; exit 4: no table yet
D=/home/smarton/fasth3/data/lightx2v-block-read
H=$(cd "$(dirname "$0")" && pwd)
[ -s "$D/tables/T-blocks-all.rule.json" ] || { echo "FINISH1876 no tables/T-blocks-all.rule.json yet"; exit 4; }
python3 -I "$H/mkresult1876.py" T-blocks-all --time "$(TZ=America/Los_Angeles date '+%H:%M PST')" || exit 5
python3 -I -c "
import json
r=json.load(open('$D/tables/T-blocks-all.rule.json'))
print('FINISH1876', r['verdict'], 'blocks', r['blocks_with_all_three_arms'], 'last', r['last_block'], 'b0', round(r['block0_ratio'],2),
      'ge2', str(r['blocks_0_29_ratio_ge_2'])+'/'+str(r['blocks_0_29_read']), 'ratio', round(r['ratio_min'],2), 'to', round(r['ratio_max'],2))
t=json.load(open('$D/tables/T-blocks-all.json'))['points']
for k in sorted(t):
    if k.startswith('block') and int(k[5:]) < 46 and int(k[5:]) % 9: continue
    e=t[k].get('video') or t[k].get('audio') or {}
    f=lambda x: '-' if x is None else round(x['rel'],3) if isinstance(x,dict) else round(x,2)
    print(' ', k, f(e.get('ours_vs_fp32')), f(e.get('bf16_vs_fp32')), f(e.get('ours_over_bf16')))
"
