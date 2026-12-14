# velocity level: ours (same noise arm, fed arm) and the authors' bf16 control, each against the authors' kept fp32
import torch, json, sys
D='/home/smarton/fasth3/data/lightx2v-block-read/'
def ld(p): return torch.load(p, map_location='cpu', weights_only=False)
def T(x):
    if isinstance(x,dict):
        for k in ('v','value','tensor','data'):
            if k in x: return x[k]
        print('keys',list(x.keys())); sys.exit(1)
    return x
def rel(a,b): return float((a-b).norm()/b.norm())
def pcc(a,b):
    a=a.flatten().double(); b=b.flatten().double(); a=a-a.mean(); b=b-b.mean()
    return float((a*b).sum()/(a.norm()*b.norm()))
f=ld('/home/smarton/fasth3/data/t1740/swap/ref/forward00.pt')
rv=f['v'].float().reshape(-1,96)[1008:]; rva=f['va'].float().reshape(-1,32)
def arm(d):
    v=T(ld(d+'v.pt')).float().reshape(-1,96); va=T(ld(d+'va.pt')).float().reshape(-1,32)
    if v.shape[0]==33264: v=v[1008:]
    return v,va
arms={'ours_same_noise':arm(D+'dev/dev-f1-ptext/'),'ours_fed':arm(D+'dev/dev-fed/'),'bf16':arm(D+'ctl-bf16/')}
out={'shapes':{k:[list(v.shape),list(va.shape)] for k,(v,va) in arms.items()}}
for k,(v,va) in arms.items():
    out[k+'_vs_fp32']={'video_rel_pct':round(100*rel(v,rv),3),'video_pcc':round(pcc(v,rv),5),'audio_rel_pct':round(100*rel(va,rva),3),
      'video_rel_pct_by_frame_group':{g:round(100*rel(v[a*1008:b*1008],rv[a*1008:b*1008]),2) for g,(a,b) in {'f0':(0,1),'f1-7':(1,8),'f8-15':(8,16),'f16-23':(16,24),'f24-31':(24,32)}.items()}}
bv,bva=arms['bf16']
for k in ('ours_same_noise','ours_fed'):
    v,va=arms[k]
    out[k+'_vs_bf16']={'video_rel_pct':round(100*rel(v,bv),3),'audio_rel_pct':round(100*rel(va,bva),3)}
    out[k+'_over_bf16']={'video':round(out[k+'_vs_fp32']['video_rel_pct']/out['bf16_vs_fp32']['video_rel_pct'],2),'audio':round(out[k+'_vs_fp32']['audio_rel_pct']/out['bf16_vs_fp32']['audio_rel_pct'],2)}
json.dump(out,open(sys.argv[1],'w'),indent=1)
for k,x in out.items(): print(k, json.dumps(x)[:400])
