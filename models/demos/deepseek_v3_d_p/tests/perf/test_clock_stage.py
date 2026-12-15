"""GLM-5.3 packed middle-stage workload. Run with run_subtorus_4x4_tests.sh."""
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import time

import pytest
import torch
import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

payload = moe_block_fabric_payload_size(GLM53Config, moe_fabric_payload(GLM53Config))
out = Path(os.environ['PROFILE_DIR'])
clock = time.perf_counter_ns


@pytest.mark.parametrize('mesh_device,device_params', [pytest.param((4,4),
    torus_xy_device_params(fabric_payload_size=payload, l1_small_size=GLM53Adapter.l1_small_size,
                          trace_region_size=512*1024*1024),
    marks=pytest.mark.requires_mesh_topology(mesh_shape=(4,4), topology='mesh-4x4'), id='galaxy-xy4')],
    indirect=['mesh_device','device_params'])
@pytest.mark.parametrize('variant',['glm_5_3'],indirect=True,ids=['glm53'])
def test_glm_clock_stage(variant,config_only,mesh_device,device_params):
    first=int(os.getenv('FIRST','29'))
    nl=int(os.getenv('NL','10'))
    chunk=2560
    config=config_only
    config.max_seq_len=1064960
    torch.manual_seed(78)
    mesh_device.enable_program_cache()
    cache=Path(GLM53Adapter.ttnn_cache_default)/'glm_5_3_bh_16dev/4x4'
    real=cache.is_dir() and not os.getenv('SYNTHETIC')
    print('STAGE',first,nl,cache,real,payload,flush=True)
    cfg=TtPrefillRuntimeConfig(num_layers=nl,max_seq_len=config.max_seq_len,mesh_shape=(4,4),chunk_size=chunk,
        forward_tokens_budget=4*chunk,num_users=1,num_links=2,topology=per_axis_topology(device_params['fabric_config']),
        capacity_factor=8,gate_fallback_mode=GateComputeMode.DEVICE_FP32,model_cfg=GLM53Config,
        routing_use_l1_small_for_semaphores=GLM53Adapter.routing_use_l1_small_for_semaphores,
        sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,use_trace=True,tp_shard_kv=True,
        first_layer_idx=first,is_first_rank=False,is_last_rank=False,weight_cache_path=cache if real else None)
    sd={} if real else glm_random_transformer_state_dict(config,GLM53Config,nl,first_layer_idx=first,share_experts=True)
    rt=TtPrefillRuntime(mesh_device,config,sd,cfg)
    del sd
    caches=GLM53Adapter().allocate_kv_cache(mesh_device=mesh_device,hf_config=config,params=cfg)
    rt.compile(caches)
    rt.capture_trace(caches)
    try:
        x=torch.randn(1,rt.activation_planes,2560,1536,dtype=torch.bfloat16)
        def prepare(step):
            start=step*10240
            chunks=[PrefillChunk(0,start+i*chunk,start+(i+1)*chunk) for i in range(4)]
            act=ttnn.from_torch(x,device=mesh_device,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,
                 memory_config=ttnn.DRAM_MEMORY_CONFIG,mesh_mapper=ttnn.create_mesh_mapper(mesh_device,
                 ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(),ttnn.PlacementReplicate()])))
            idx=rt.make_placeholder_indices() if rt.receives_indexer_indices else None
            rt.prefill_forward(act,caches,chunks,indexer_indices=idx)
            ttnn.synchronize_device(mesh_device)
            return rt._dispatch_captures[0] if rt._dispatch_captures is not None and rt._dispatches_at(start+3*chunk) else rt._controller

        proc=subprocess.Popen([sys.executable,os.environ['CLKTOOLS']+'/sampler.py',str(out)])
        try:
            coord=mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(0,0))
            read=ttnn.cluster.read_reg
            def tick(i):
                a=clock()
                c=read(i,coord.x,coord.y,0xFFB121F0)
                return a,c,clock()
            def snapshot():
                return [tick(i) for i in range(16)]
            prev=-1
            rng=torch.Generator().manual_seed(19)
            for step in (0,4,9,24,50,75,93,101):
                # Materialize the complete KV prefix, keeping the hidden input independent of the reader.
                for fill in range(prev+1,step):
                    x.normal_(generator=rng)
                    prepare(fill)
                prev=step
                x.normal_(generator=rng)
                ct=prepare(step)
                def run():
                    ct.replay(variant=None)
                    ttnn.synchronize_device(mesh_device)
                time.sleep(.30)
                counters=[snapshot()]
                t=[clock()]
                for i in range(9):
                    run()
                    t.append(clock())
                    counters.append(snapshot())
                ms=[(b-a)/1e6 for a,b in zip(t,t[1:])]
                print('DEPTH',step,ms[0],st.mean(ms[2:]),flush=True)
                rec=[]
                dropped=[]
                def collect(batch):
                    dropped.append(batch.dropped)
                    for r in batch.records:
                        if r.runtime_id and r.chip_id==0:
                            rec.append([int(r.start_timestamp),int(r.end_timestamp),float(r.frequency),int(r.runtime_id),
                                next((k.split('/moe_block/')[1].split('/')[0] for k in r.kernel_sources if '/moe_block/' in k),'other')])
                handle=ttnn.device.RegisterProgramRealtimeProfilerCallback(collect)
                try:
                    pairs=[]
                    p0=clock()
                    ct.replay(sync=False)
                    deadline=p0+int(1.08*st.mean(ms[2:])*1e6)
                    while clock()<deadline:
                        pairs.append(tick(0))
                    ttnn.synchronize_device(mesh_device)
                    p1=clock()
                    time.sleep(.25)
                finally:
                    ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
                (out/f'ticks{step}.json').write_text(json.dumps(pairs))
                (out/f'step{step}.json').write_text(json.dumps(dict(t=t,counters=counters,p0=p0,p1=p1,rec=rec,dropped=sum(dropped),real=real)))
        finally:
            proc.terminate()
            proc.wait()
    finally:
        rt.release_trace()
