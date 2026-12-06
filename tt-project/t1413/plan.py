import os, re, subprocess, collections
T='/home/smarton/fasth3/tt-metal/tt-project/t1413'
D='/home/smarton/fasth3/data'
# private mp4 stems
out=subprocess.run(['timeout','200','find','/home/smarton/fasth3/private','-name','*.mp4','-printf','%f\n'],capture_output=True,text=True).stdout
priv=set(l[:-4] for l in out.split('\n') if l)
print('private mp4 stems',len(priv))
status={}
for l in open(f'{T}/status.tsv'):
    p=l.rstrip('\n').split('\t')
    if len(p)==2 and p[0]!='DONE': status[p[0]]='status: done' in p[1]
EXCL={'1342','1106','1125','1412','707','807','808'}
keep=[];dele=[];rows=collections.OrderedDict()
for l in open(f'{T}/scan.tsv'):
    p=l.split('\t')
    if p[0]=='DONE\n' or p[0]=='DONE': continue
    tid=p[0]
    if tid in EXCL or not status.get(tid): continue
    for line in open(f'{T}/cand.{tid}.tsv'):
        sz,path=line.rstrip('\n').split('\t'); sz=int(sz)
        base=os.path.basename(path)
        reason=None
        if re.search(r'(^|[^0-9A-Za-z])s44([^0-9]|$)',base) and tid=='1388': reason='t1388 seed 44 kept'
        if not reason:
            d=os.path.dirname(path)
            stem=re.sub(r'\.(yuv|y4m|rgb|raw)$','',base)
            names=set(os.listdir(os.path.join(D,d)))
            stems=[stem, re.sub(r'\.back$','',stem), re.sub(r'\.(back|dec|ref)$','',stem)]
            ok=any(s+'.mp4' in names or s in priv for s in stems)
            if not ok: reason='no mp4 export'
        (keep if reason else dele).append((tid,path,sz,reason))
open(f'{T}/delete.list','w').write('\0'.join(p for _,p,_,_ in dele)+'\0')
with open(f'{T}/PLAN.txt','w') as f:
    f.write('Task 1413 PLAN: lossless frame dumps (.yuv/.y4m/.rgb/.raw, older than 6 h) of done tasks 1299-1409; png/npy dirs found hold block tensors/audio/latents, not frame dumps: left alone\n')
    ts=collections.OrderedDict()
    for tid,p,sz,r in dele: ts.setdefault(tid,{}); e=os.path.splitext(p)[1]; c=ts[tid].setdefault(e,[0,0]); c[0]+=1;c[1]+=sz
    tot=0
    for tid,d in ts.items():
        sizes=open(f'{T}/scan.tsv').read()
        folder=[l.split('\t')[1] for l in sizes.split('\n') if l.startswith(tid+'\t')][0]
        s=sum(c[1] for c in d.values());tot+=s
        f.write(f't{tid} (folder {folder}): delete '+', '.join(f'{e} x{c[0]} {c[1]/1e9:.1f}G' for e,c in d.items())+f' = {s/1e9:.1f}G\n')
    f.write(f'TOTAL delete {tot/1e9:.1f}G in {len(dele)} files\n')
    kk=collections.Counter()
    for tid,p,sz,r in keep: kk[(tid,r)]+=sz
    for (tid,r),s in kk.items(): f.write(f'kept t{tid}: {r}: {s/1e9:.1f}G\n')
print(open(f'{T}/PLAN.txt').read())
