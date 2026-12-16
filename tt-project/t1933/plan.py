import sys,os,collections
R=sys.argv[1]
def sums(f):
    d={}
    for l in open(f):
        h,p=l.rstrip('\n').split('  ',1); d[p]=h
    return d
def sizes(f):
    d={}
    for l in open(f):
        s,p=l.rstrip('\n').split('\t',1); d[p]=int(s)
    return d
host=set(sums(R+'/host.sha256').values())
have=set(host)
for box in ('c21','d26'):
    sm=sums(R+'/'+box+'.sha256'); sz=sizes(R+'/'+box+'.sizes')
    pull=[]; skip_repo=0
    by=collections.Counter(); byn=collections.Counter(); dup=0; dupb=0
    for p,h in sorted(sm.items()):
        if h in have: dup+=1; dupb+=sz.get(p,0); continue
        pull.append(p); top='/'.join(p.split('/')[1:3]) if p.count('/')>1 else p
        by[top]+=sz.get(p,0); byn[top]+=1
    for p in pull: have.add(sm[p])
    open(R+'/'+box+'.pull','w').write(''.join(p[2:]+'\n' for p in pull))
    print(box,'files',len(sm),'already on host (same sha256)',dup,dupb//2**20,'MB; to pull',len(pull),sum(sz.get(p,0) for p in pull)//2**20,'MB')
    for t,b in sorted(by.items(),key=lambda x:-x[1])[:25]: print('   %8.1f MB %4d %s'%(b/2**20,byn[t],t))
