import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flip import plan, read_prefix, UnrecognizedFile
from derive import dst_name, LAYER_RE
from concurrent.futures import ThreadPoolExecutor
C=sys.argv[1]
names=sorted(n for n in os.listdir(C+'/mesh4x4.tpaxis0') if n.endswith('.tensorbin'))
def one(n):
    try:
        pre,sz=read_prefix(f'{C}/mesh4x4.tpaxis0/{n}'); p=plan(pre,sz,n)
    except UnrecognizedFile as e: return ('UNRECOGNIZED', str(e))
    d=f'{C}/mesh4x4.tpaxis1/{dst_name(n)}'
    hdr_eq=None
    if os.path.exists(d):
        ref,rsz=read_prefix(d); hdr_eq = (ref==p.header and rsz==p.file_size)
    return (p.kind, hdr_eq)
with ThreadPoolExecutor(32) as ex: r=list(ex.map(one,names))
c=collections.Counter(r if True else None)
for k,v in sorted(c.items(), key=str): print(v,k)
bad=[(n,x) for n,x in zip(names,r) if x[0]=='UNRECOGNIZED' or x[1] is False]
for b in bad[:10]: print('BAD',b)
