#!/bin/bash
# Task 1854: is every result file of out, t1736, t1735, t1812 on yyz2-d35u02 also on blx04, by sha256?
# Reads box.sha256 (shabox.sh), checks the copies in d35u02-out with sha256sum -c and the files
# that were on blx04 before (blx04-cand-map.tsv, blx04-cand.sha256) by equal hash.
# Writes covered.tsv (box path, sha256, path on blx04) and uncovered.txt; exit 0 only when uncovered is empty.
set -u
cd "$(dirname "$0")"
DST=/home/smarton/fasth3/data/d35u02-out
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
[ -s box.sha256 ] || { echo "VERIFY: box.sha256 missing"; exit 2; }
# 1. the copies: every box file that has a file of the same path in d35u02-out
awk -v d="$DST" '{p=$2; cmd="test -f \"" d "/" p "\""; if (system(cmd)==0) print $1 "  " p}' box.sha256 > in-dst.sha256
( cd "$DST" && "$CPU" sha256sum -c --quiet "$OLDPWD/in-dst.sha256" ) > dst-check.out 2>&1
echo "VERIFY: copies in d35u02-out: $(wc -l < in-dst.sha256) checked, $(grep -c 'FAILED' dst-check.out) failed"
python3 -I - <<'PY'
import collections
dst='/home/smarton/fasth3/data/d35u02-out/'
box={}
for l in open('box.sha256'):
    h,p=l.rstrip('\n').split(None,1); box[p]=h
bad=set()
for l in open('dst-check.out'):
    if 'FAILED' in l: bad.add(l.split(':')[0])
indst={l.rstrip('\n').split(None,1)[1] for l in open('in-dst.sha256')}
cand={}
for l in open('blx04-cand.sha256'):
    h,p=l.rstrip('\n').split(None,1); cand[p]=h
cmap=collections.defaultdict(list)
for l in open('blx04-cand-map.tsv'):
    b,c=l.rstrip('\n').split('\t'); cmap[b].append(c)
cov=[];unc=[]
for p,h in sorted(box.items()):
    if p in indst and p not in bad: cov.append((p,h,dst+p)); continue
    m=[c for c in cmap.get(p,[]) if cand.get(c)==h]
    if m: cov.append((p,h,m[0]))
    else: unc.append(p)
open('covered.tsv','w').write(''.join('\t'.join(r)+'\n' for r in cov))
open('uncovered.txt','w').write(''.join(u+'\n' for u in unc))
top=collections.Counter(p.split('/')[0] for p,_,_ in cov); tu=collections.Counter(p.split('/')[0] for p in unc)
for t in ('out','t1736','t1735','t1812'): print(f"VERIFY: {t}: {top[t]} files on blx04 with equal sha256, {tu[t]} not")
print("VERIFY: uncovered", len(unc))
PY
[ ! -s uncovered.txt ]
