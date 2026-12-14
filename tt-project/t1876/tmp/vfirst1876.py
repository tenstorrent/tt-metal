import torch, json, sys
d='/home/smarton/fasth3/data/lightx2v-block-read/dev/dev-f1-ptext/'
def ld(p): return torch.load(p, map_location='cpu', weights_only=False)
v=ld(d+'v.pt'); va=ld(d+'va.pt')
def T(x):
    if isinstance(x,dict):
        for k in ('v','value','tensor','data'):
            if k in x: return x[k]
        print('keys',list(x.keys())); sys.exit(1)
    return x
v=T(v).float().reshape(-1,96); va=T(va).float().reshape(-1,32)
print('ours v',tuple(v.shape),'va',tuple(va.shape))
out={}
def rel(a,b): return float((a-b).norm()/b.norm())
def pcc(a,b):
    a=a.flatten().double(); b=b.flatten().double(); a=a-a.mean(); b=b-b.mean()
    return float((a*b).sum()/(a.norm()*b.norm()))
refs={'fp32':'/home/smarton/fasth3/data/t1740/swap/ref/forward00.pt','fold':'/home/smarton/fasth3/data/fold-check/read/out-rest/forward00.pt'}
R={}
for n,p in refs.items():
    f=ld(p); rv=f['v'].float().reshape(-1,96); rva=f['va'].float().reshape(-1,32)
    R[n]=(rv,rva)
    tv=rv[1008:]
    out[n]={'video_rel_pct':100*rel(v,tv),'video_pcc':pcc(v,tv),'audio_rel_pct':100*rel(va,rva),'audio_pcc':pcc(va,rva),'norm_ours':float(v.norm()),'norm_ref':float(tv.norm())}
    fr=[100*rel(v[i*1008:(i+1)*1008],tv[i*1008:(i+1)*1008]) for i in range(32)]
    out[n]['video_rel_pct_by_latent_frame']=[round(x,2) for x in fr]
out['fold_vs_fp32']={'video_rel_pct':100*rel(R['fold'][0][1008:],R['fp32'][0][1008:]),'video_pcc':pcc(R['fold'][0][1008:],R['fp32'][0][1008:]),'audio_rel_pct':100*rel(R['fold'][1],R['fp32'][1])}
# frame match matrix: our frame f against the authors' frame g (fp32 arm)
tv=R['fp32'][0][1008:]
best=[]
for f in range(32):
    a=v[f*1008:(f+1)*1008]
    e=[rel(a,tv[g*1008:(g+1)*1008]) for g in range(32)]
    g=min(range(32),key=lambda i:e[i]); best.append((f,g,round(100*e[g],1),round(100*e[f],1)))
out['best_matching_authors_frame_for_our_frame(f,g,err_g,err_f)']=best
# authors' own neighbour-frame distance for scale
out['authors_frame_f_vs_f+1_rel_pct']=[round(100*rel(tv[(f+1)*1008:(f+2)*1008],tv[f*1008:(f+1)*1008]),1) for f in range(0,31,5)]
# per-frame norm ratio and pcc
out['norm_ratio_by_frame']=[round(float(v[i*1008:(i+1)*1008].norm()/tv[i*1008:(i+1)*1008].norm()),3) for i in range(32)]
out['pcc_by_frame']=[round(pcc(v[i*1008:(i+1)*1008],tv[i*1008:(i+1)*1008]),4) for i in range(32)]
json.dump(out,open('/home/smarton/fasth3/data/lightx2v-block-read/velocity-first.json','w'),indent=1)
for k,x in out.items(): print(k, json.dumps(x)[:900])
