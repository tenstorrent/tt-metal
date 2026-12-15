import torch,ttnn
from pathlib import Path
from audit_rows import draws
from audit_reference import reference
marker=Path("/tmp/.vl3repeat")
target=None
prev={}
def record(runner,model_input,device):
    global target
    target=None
    if not marker.exists():
        return
    phase=marker.read_text().strip()
    slots=model_input.live_rows
    for i,r in enumerate(model_input.row_req_ids):
        req=runner.requests[r]
        if req.sampling_params.seed!=123:
            continue
        slot=i if slots is None else slots[i]
        position=int(torch.as_tensor(model_input.input_positions).reshape(-1)[slot])
        print("SEED_SLOT",phase,int(device),slot,position,len(model_input.row_req_ids),req.sampling_params.repetition_penalty,flush=True)
        if device:
            target=(phase,slot,position)
def check(sampler,logits,tokens,penalties):
    global target
    if target is None:
        return
    phase,slot,pos=target
    target=None
    words=ttnn.to_torch(ttnn.get_device_tensors(sampler.state.controls)[0]).reshape(-1,16).long()[slot] % 2**32
    shards=[ttnn.to_torch(x).reshape(32,-1)[slot].clone() for x in ttnn.get_device_tensors(logits)]
    scores=torch.cat(shards)[:151936].float()
    seed=int(words[4])
    count=int(words[5])-1
    from models.common.sampling.generator import _hash_request_seed_to_device_seed,FULL_VOCAB_SEED_MAX
    expected=_hash_request_seed_to_device_seed(123,pos+1,limit=FULL_VOCAB_SEED_MAX)
    ids=[int(ttnn.to_torch(x).flatten()[slot]) for x in ttnn.get_device_tensors(tokens)]
    assert len(set(ids))==1
    u=draws(seed,count)
    finite=bool(torch.isfinite(scores).all())
    match=finite and int(reference([scores],[(50,1,1,0)],[u])[0])==ids[0]
    x,winner,sd=prev.setdefault((phase,pos),(scores,ids[0],seed))
    print("SEED_RESULT",phase,slot,pos,"seed_ok",int(expected==seed),"same_seed",int(seed==sd),"counter",count,"k",int(words[0]),"pen",int(penalties),"finite",int(finite),"raw_draw",int(match),"score_delta",float((x-scores).abs().max()),"changed",int((x!=scores).sum()),"same_choice",int(winner==ids[0]),flush=True)

