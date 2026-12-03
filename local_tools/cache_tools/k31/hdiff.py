import sys,os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tbin import read_header,_u64
C=sys.argv[1]
for n in sys.argv[2:]:
    a=open(f'{C}/mesh4x4.tpaxis0/{n}','rb').read(4096); b=open(f'{C}/mesh4x4.tpaxis1/{n.replace("tpaxis0_","tpaxis1_")}','rb').read(4096)
    hs=_u64(a,0); h=read_header(f'{C}/mesh4x4.tpaxis0/{n}')
    diffs=[i for i in range(8+hs) if a[i]!=b[i]]
    print(n[:50], 'hs',hs,'ndiff',len(diffs))
    print('  placement tables at (hdr pos+8):',[p+8 for p in h.placement_pos], 'shard coord pos', [s.coord.pos+8 for s in h.shards][:3])
    # group runs
    runs=[];
    for i in diffs:
        if runs and i==runs[-1][1]+1: runs[-1][1]=i
        else: runs.append([i,i])
    for s,e in runs: print('   ',s,e, a[s:e+1].hex(), '->', b[s:e+1].hex())
