# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# fp32 on two odd Omniscience replies of b15: omni-289 (loop to the cap), omni-002 (ended inside a sentence)
import json,glob,sys,time,torch
B='/home/ttuser/bringup-muse-opus56/'; M=B+'tt-metal/models/autoports/meta_models_muse_glimmer_1_5_30b/'
sys.path[:0]=[M+'reference',M+'evals']
import qa
from pathlib import Path
from transformers import AutoTokenizer
torch.set_num_threads(6)
tok=AutoTokenizer.from_pretrained(sorted(glob.glob(B+'hf/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*'))[0])
R={}
for l in open(B+'work/evals/results/omniscience/b15/replies.jsonl'):
    r=json.loads(l)
    if r['task'] in ('omni-289','omni-002'): R[r['task']]=r
data=next(d for d in (B+'work/data',B+'work/evals/data') if Path(d).exists())
Q={q['id']:q for q in qa.questions('omniscience',Path(data),json.load(open(M+'evals/tasks.json')))}
T=[]
for t,cut in (('omni-002',None),('omni-289',9000)):
    pr=tok.apply_chat_template(Q[t]['messages'],chat_template=open(M+'serve/chat_template.jinja').read(),tokenize=False,add_generation_prompt=True,reasoning_effort="xhigh")
    P=tok(pr,add_special_tokens=False).input_ids; u=R[t]['response']['usage']; m=R[t]['response']['choices'][0]['message']
    O=tok(" to=self<|message|>"+(m.get('reasoning') or m['reasoning_content']),add_special_tokens=False).input_ids
    print(t,'prompt',len(P),'served',u['prompt_tokens'],'reply',len(O),'served',u['completion_tokens'],flush=True)
    assert len(P)==u['prompt_tokens'],'not the served prompt'
    T.append((t,P,O[:cut]))
if '--dry' in sys.argv: sys.exit()
import model as ref
w=ref.Weights(); t0=time.time(); H=ref.run_layerwise([p+o for _,p,o in T],w,verbose=False); print('fp32 s',round(time.time()-t0),flush=True)
nw,hd=w.final_norm(),w.lm_head()
for (t,P,O),h in zip(T,H):
    pos=torch.arange(len(P)-1,len(P)+len(O)); L=[]
    for a in range(0,len(pos),256): L.append(ref.softcap(ref.raw_logits(h[pos[a:a+256]],nw,hd)).log_softmax(-1))
    lp=torch.cat(L); n=torch.tensor(O); q=lp[:-1].gather(-1,n[:,None])[:,0].exp()
    v,i=lp[:-1].topk(64); c=v.exp(); keep=(c.cumsum(-1)-c)<0.95*c.sum(-1,keepdim=True); hit=((i==n[:,None])&keep).any(-1); single=keep.sum(-1)==1
    qn=torch.where(keep,c,0); qn=qn/qn.sum(-1,keepdim=True); lq=torch.where(keep,qn.clamp_min(1e-30).log(),0); e=-(qn*lq).sum(-1); va=(qn*lq**2).sum(-1)-e**2; nll=-(lq*((i==n[:,None])&keep)).sum(-1)
    z=lambda s: float((nll-e)[s][hit[s]].sum()/va[s][hit[s]].sum().sqrt()) if float(va[s][hit[s]].sum())>0 else float('nan')
    print('==',t,'tokens',len(O),'outside fp32 nucleus',int((~hit).sum()),'z %.2f'%z(slice(None)))
    for j in (~hit).nonzero()[:,0].tolist()[:25]: print('  ',j,repr(tok.decode(O[max(0,j-8):j])),'->',repr(tok.decode([O[j]])),'p %.2e'%q[j])
    if t=='omni-002':
        b=lp[-1].topk(8); print('after the cut, best:',[(tok.decode([a]),round(float(x.exp()),4)) for x,a in zip(b.values,b.indices.tolist())])
        for k in (200001,200008): print(tok.decode([k]),'p %.3e'%lp[-1,k].exp(),'rank',int((lp[-1]>lp[-1,k]).sum()))
    else:
        for a in range(0,len(O),500): s=slice(a,min(a+500,len(O))); print(f'   reply tokens {a}..{s.stop}: p of the served token mean {q[s].mean():.3f} median {q[s].median():.3f}; only one in the nucleus at {int(single[s].sum())}; outside {int((~hit[s]).sum())}; z {z(s):.2f}')
