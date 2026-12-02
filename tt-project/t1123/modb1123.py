"""modb1123.py <pruned file>: why check B of mod1123.py fails elementwise yet the time path matches. Prints the column
norms of adaln_t_table, the 8x8 column cross-correlation of W_file against W_base @ adaln_basis.T (columns 4-7 are
sign-flipped) and block 0 AdaLN outputs of the file against base H3 at five t (3-4 % apart). Host CPU, python -I, through fasth3-cpu.
"""
import glob, json, math, struct, sys, torch
from safetensors import safe_open
BASE="/home/smarton/models/minimax-h3/transformer"; FILE=sys.argv[1]
def header(p):
    with open(p,"rb") as f: return json.loads(f.read(struct.unpack("<Q",f.read(8))[0]))
sh={}
for p in sorted(glob.glob(f"{BASE}/*.safetensors")):
    for k in header(p): sh[k]=p
def base(k):
    with safe_open(sh[k],"pt") as f: return f.get_tensor(k).float()
torch.set_printoptions(precision=3, linewidth=200, sci_mode=False)
with safe_open(FILE,"pt") as f:
    table,basis,mean=(f.get_tensor(k).float() for k in ("adaln_t_table","adaln_basis","adaln_mean"))
    wf,bf=f.get_tensor("blocks.0.adaln_proj.linear.weight").float(),f.get_tensor("blocks.0.adaln_proj.linear.bias").float()
wb,bb=base("transformer_blocks.0.adaln_proj.linear.weight"),base("transformer_blocks.0.adaln_proj.linear.bias")
fold=wb@basis.T
print("col norms file",wf.norm(dim=0)); print("col norms fold",fold.norm(dim=0))
c=(wf/wf.norm(dim=0)).T@(fold/fold.norm(dim=0)); print("cross corr\n",c)
print("table col rms",table.pow(2).mean(0).sqrt())
grid=table.shape[0]; t=torch.tensor([0.0,0.068494,0.5,0.931506,1.0])
half=128; fr=torch.exp(-math.log(10000)*torch.arange(half,dtype=torch.float32)/half); a=t[:,None]*fr[None]
proj=torch.cat([torch.cos(a),torch.sin(a)],-1)
h=torch.nn.functional.silu(proj@base("time_embedder.linear_1.weight").T+base("time_embedder.linear_1.bias"))
e=torch.nn.functional.silu(h@base("time_embedder.linear_2.weight").T+base("time_embedder.linear_2.bias"))
pos=t*(grid-1); i0=pos.floor().long().clamp(max=grid-2); fr2=(pos-i0.float()).unsqueeze(-1); cur=torch.lerp(table[i0],table[i0+1],fr2)
ob=e@wb.T+bb; of=cur@wf.T+bf
for i in range(len(t)): print("t",float(t[i]),"out rel err",round(float((of[i]-ob[i]).norm()/ob[i].norm()),5),"out norm",round(float(ob[i].norm()),2),"bias-only rel",round(float((bb-ob[i]).norm()/ob[i].norm()),4))
