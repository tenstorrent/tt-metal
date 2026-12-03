import sys, os, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tbin import read_header
from concurrent.futures import ThreadPoolExecutor
C=sys.argv[1]
names=sorted(n for n in os.listdir(C+'/mesh4x4.tpaxis1') if n.endswith('.tensorbin'))
def cat(n): return re.sub(r'\d+','N',n.split('_dtype')[0])
def coordmap(h):
    # coord -> (offset,size)
    return {tuple(s.coord.values):(s.offset,s.size) for s in h.shards}
def one(n1):
    n0=n1.replace('.mesh4x4.tpaxis1_','.mesh4x4.tpaxis0_')
    d=read_header(f'{C}/mesh4x4.tpaxis0/{n0}'); f=read_header(f'{C}/mesh4x4.tpaxis1/{n1}')
    dm,fm=coordmap(d),coordmap(f)
    # identify which D shard's buffer F's shard at coord uses, by offset (ok only as a layout signature)
    ident = all(fm[k]==dm[k] for k in dm)
    tr = all(fm[(r,c)]==dm[(c,r)] for (r,c) in dm)
    key=(cat(n1), tuple(d.placements), tuple(f.placements), 'offs_same' if ident else '', 'offs_T' if tr else '', d.mesh_shape==f.mesh_shape==[4,4], [c.values for c in d.topo_coords]==[c.values for c in f.topo_coords], len(d.shards), len(f.shards), d.header_size==f.header_size)
    return key
with ThreadPoolExecutor(32) as ex:
    cnt=collections.Counter(ex.map(one,names))
for k,v in sorted(cnt.items()): print(v,k)
