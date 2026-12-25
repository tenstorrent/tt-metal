import sys, itertools, ttnn, torch, os
D=os.path.dirname(os.path.abspath(__file__))
dev=ttnn.open_mesh_device(ttnn.MeshShape(1,1)) if len(sys.argv)<2 else None
g=dev.compute_with_storage_grid_size(); print("grid",g)
core=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(2,2),ttnn.CoreCoord(2,2))])
buf=ttnn.from_torch(torch.zeros(1,1,1,16,dtype=torch.int32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=dev,
  memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED,ttnn.BufferType.L1,ttnn.ShardSpec(core,(1,16),ttnn.ShardOrientation.ROW_MAJOR)))
F={'bfp8':ttnn.bfloat8_b,'bfp4':ttnn.bfloat4_b,'bf16':ttnn.bfloat16}
def run(U,w,fid,custom,KT,CT,fp32,REP=16):
    t0=ttnn.Tile((U,32)); t1=ttnn.Tile((32,32)); od=ttnn.float32 if fp32 else ttnn.bfloat16
    cb=lambda i,dt,t,n: ttnn.CBDescriptor(total_size=t.get_tile_size(dt)*n,core_ranges=core,format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i,data_format=dt,page_size=t.get_tile_size(dt),tile=ttnn.TileDescriptor(t))])
    cc=ttnn.ComputeConfigDescriptor(math_fidelity=fid,math_approx_mode=False,fp32_dest_acc_en=fp32)
    k=ttnn.KernelDescriptor(kernel_source=D+"/mm_c.cpp",source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,core_ranges=core,compile_time_args=[KT,CT,REP],
       runtime_args=[(ttnn.CoreCoord(2,2),[buf.buffer_address()])],defines=[("CUSTOM","1")] if custom else [],config=cc)
    ttnn.generic_op([buf,buf],ttnn.ProgramDescriptor(kernels=[k],semaphores=[],cbs=[cb(0,ttnn.bfloat16,t0,KT),cb(1,F[w],t1,KT*CT),cb(2,od,t0,CT)]))
    c=int(ttnn.to_torch(buf).flatten()[0]); return c/(REP*KT*CT)
LF,H2,H4=ttnn.MathFidelity.LoFi,ttnn.MathFidelity.HiFi2,ttnn.MathFidelity.HiFi4
for U,w,fid,cu,KT,CT,fp in [(1,'bfp4',LF,1,48,3,1),(1,'bfp4',LF,1,48,1,1),(1,'bfp8',LF,1,32,4,1),(1,'bfp8',LF,0,32,4,1),(1,'bfp8',H2,0,32,4,1),(1,'bfp4',LF,0,48,3,1),(1,'bfp4',H2,0,48,3,1),
   (1,'bfp8',H4,0,32,4,1),(1,'bf16',H4,0,16,4,1),(1,'bfp8',H2,0,32,2,1),(1,'bfp8',H2,0,32,8,0),(4,'bfp8',H2,0,32,4,1),(8,'bfp8',H2,0,32,4,1),(16,'bfp4',LF,0,48,3,1),(16,'bfp8',H2,0,32,4,1),(16,'bfp8',LF,0,32,4,1),(32,'bfp8',H2,0,32,4,1)]:
    try: print(f"U={U:2d} {w} {str(fid).split('.')[-1]} custom={cu} KT={KT} CT={CT} fp32={fp}: {run(U,w,fid,cu,KT,CT,bool(fp)):.1f} cycles/in1 tile",flush=True)
    except Exception as e: print(U,w,fid,cu,"FAIL",str(e)[:300],flush=True)
ttnn.close_mesh_device(dev)
