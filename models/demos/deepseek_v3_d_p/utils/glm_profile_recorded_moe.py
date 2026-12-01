# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Matched isolated replays using an eager model layer's actual routes and weights.

This changes only an explicitly requested untimed warm pass. It is not production
overlap timing. Standalone flat-expert numerics remain a separate accuracy gate.
"""
import os
from pathlib import Path
import torch
import ttnn
from .glm_profile import HostLedger, profile_context, write_json, glm_flat_activation_code


def recorded_moe_pair(block, head, dispatched, weights, original, *, dims, activation, layer, prefix):
    activation_code=glm_flat_activation_code(activation)
    mesh=block.mesh_device
    assert tuple(mesh.shape)==(8,4) and block.splits==1 and block.resources.config.chunk_tokens==5120
    out=Path(os.environ['GLM_PROFILE_OUT'])/f'recorded-moe-L{layer}-p{prefix}'
    out.mkdir(exist_ok=False)
    ttnn.synchronize_device(mesh)
    reference=[ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(original)]
    api=ttnn.experimental.moe_block
    helpers=ttnn._ttnn.operations.experimental.moe_block
    kw=block.expert_kw
    plan=helpers.flat_routed_expert_plan(mesh,dims.routed_width,dims.routed_expert_hidden_dim,
        dims.num_experts//32,dims.num_experts,kw['max_tokens_per_expert'],
        weights_bf8=False,pin=1,layout=kw['layout'])
    done=helpers.create_flat_routed_expert_done_words(mesh,plan,buffer_type=ttnn.BufferType.L1_SMALL)
    flat=None
    traces=[]
    outputs=[]
    ledger=HostLedger(out/'host.jsonl',mesh_device=mesh)
    def experts():
        return api.flat_routed_expert(dispatched,head.counts,head.regions,
            weights.expert_ids,weights.gate_up,weights.down,done,
            dims.routed_expert_hidden_dim,kw['max_tokens_per_expert'],activation=activation_code,pin=1,
            token_index=head.token_index,x_pages_per_row=dims.routed_width//dispatched.shape[-1],
            y_row_major=True,down_fp32=True,layout=kw['layout'],output=flat)
    def rec():
        arena=ttnn.allocate_tensor_on_device(block.arena_spec,mesh)
        try:
            return api.routed_experts_combine(dispatched,head.counts,head.regions,head.token_index,
                head.table,head.plan,weights.expert_ids,weights.gate_up,weights.down,
                block.resources,arena=arena,**kw)
        finally:
            ttnn.deallocate(arena)
    try:
        assert dims.routed_width % dispatched.shape[-1] == 0
        flat=experts()
        warm=rec()
        ttnn.synchronize_device(mesh)
        assert all(torch.equal(ttnn.to_torch(t),ref) for t,ref in zip(ttnn.get_device_tensors(warm),reference)), 'REC warm replay changed output'
        # REC outputs are resource-owned persistent buffers; do not deallocate them.
        for label,fn in (('experts',experts),('rec',rec)):
            with profile_context(layer,'recorded_'+label):
                tid=ttnn.begin_trace_capture(mesh,cq_id=0)
                result=fn()
                ttnn.end_trace_capture(mesh,tid,cq_id=0)
            traces.append((label,tid));outputs.append(result)
        for repeat in range(3):
            for label,tid in traces:
                ledger.replay(lambda:ttnn.execute_trace(mesh,tid,cq_id=0,blocking=False),
                              lambda:ttnn.synchronize_device(mesh),layer=layer,prefix=prefix,
                              path=label,routing='recorded_model_head',repeat=repeat)
        assert all(torch.equal(ttnn.to_torch(t),ref) for t,ref in zip(ttnn.get_device_tensors(outputs[1]),reference)), 'REC traced replay changed output'
        write_json(out/'matched-inputs.json',dict(layer=layer,prefix=prefix,
            prompt_id=os.environ['GLM_PROFILE_PROMPT_ID'],checkpoint_id=os.environ['GLM_PROFILE_CHECKPOINT_ID'],
            source_commit=os.environ['GLM_PROFILE_SOURCE_COMMIT'],flat_plan=plan.as_dict(),
            splits=block.splits,accumulators=block.accumulators,row_blocks=head.row_blocks,
            real_routes=True,real_weights=True,identical_buffers=True,
            activation_name=activation,native_activation_code=activation_code,
            rec_vs_model_numerics='bitwise PASS before and after trace',
            standalone_numerics='requires separate flat accuracy tests; not proven by REC equality',
            differences=['standalone DRAM result versus fused combine handoff', 'compare actual factory plans'],
            interpretation='Isolated replay of live captured inputs; excess REC time alone is not interference'))
    finally:
        ledger.close()
        for _,tid in traces:ttnn.release_trace(mesh,tid)
        if flat is not None:ttnn.deallocate(flat)
        ttnn.deallocate(done)
