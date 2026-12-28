"""One 64 x 17 tile block of the tied output matrix per worker core."""
from pathlib import Path
import torch
import torch.nn.functional as F
import ttnn as t

class PairHead:
    def __init__(self,mesh,weight):
        self.m=mesh
        assert tuple(mesh.device.shape)==(1,2) and weight.shape==(128256,2048)
        grid=mesh.device.compute_with_storage_grid_size()
        self.nx=grid.x
        self.n=grid.x*grid.y
        print('grid',grid,'before',mesh.memory())
        assert self.n>=119
        self.cores=t.CoreRangeSet([t.CoreRange(t.CoreCoord(0,0),t.CoreCoord(grid.x-1,grid.y-1))])
        shard=t.ShardSpec(self.cores,(2048,544),t.ShardOrientation.ROW_MAJOR)
        config=t.MemoryConfig(t.TensorMemoryLayout.WIDTH_SHARDED,t.BufferType.L1,shard)
        w=F.pad(weight.T,(0,256)).reshape(2048,2,64256)
        w=F.pad(w,(0,self.n*544-64256)).reshape(2048,-1).float()
        self.w=t.from_torch(w,device=mesh.device,dtype=t.bfloat8_b,layout=t.TILE_LAYOUT,
            mesh_mapper=t.shard_tensor_to_mesh_mapper(mesh.device,1),memory_config=config)
        assert self.w.memory_config().buffer_type==t.BufferType.L1
        self.out=mesh.upload(torch.zeros(32,64256,dtype=torch.bfloat16))
        print('weights',mesh.memory())

    def project_device(self,x):
        def cb(idx,count):
            fmt=t.CBFormatDescriptor(buffer_index=idx,data_format=t.bfloat16,page_size=2048)
            return t.CBDescriptor(total_size=2048*count,core_ranges=self.cores,format_descriptors=[fmt])
        def dm(file,buf,proc,noc):
            args=t.RuntimeArgs()
            for i in range(self.n):
                args[i%self.nx][i//self.nx]=[buf.buffer_address(),i*17]
            return t.KernelDescriptor(kernel_source=str(Path(__file__).with_name(file)),core_ranges=self.cores,
                compile_time_args=t.TensorAccessorArgs(buf).get_compile_time_args(), runtime_args=args,
                config=t.DataMovementConfigDescriptor(processor=proc,noc=noc))
        read=dm('proj_read.cpp',x,t.DataMovementProcessor.RISCV_1,t.NOC.NOC_1)
        write=dm('proj_write.cpp',self.out,t.DataMovementProcessor.RISCV_0,t.NOC.NOC_0)
        math=t.KernelDescriptor(kernel_source=str(Path(__file__).with_name('proj_math.cpp')),core_ranges=self.cores,
            config=t.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_fidelity=t.MathFidelity.HiFi2,dst_full_sync_en=True))
        program=t.ProgramDescriptor(kernels=[read,write,math],semaphores=[],
            cbs=[cb(0,64),t.cb_descriptor_from_sharded_tensor(1,self.w),cb(16,4)])
        t.generic_op([x,self.w,self.out],program)
        return self.out

    def lookup(self,ids):
        if ids.shape!=(32,) or ids.dtype!=torch.int64 or not ((ids>=0)&(ids<128256)).all():
            raise ValueError('Expected 32 in-vocabulary token IDs')
        local=ids%64256
        owners=ids//64256
        pairs=torch.stack([torch.where(owners==i,local,-1) for i in range(2)])
        inputs=t.from_torch(pairs.to(torch.uint32),device=self.m.device,dtype=t.uint32,layout=t.ROW_MAJOR_LAYOUT,
                            mesh_mapper=t.shard_tensor_to_mesh_mapper(self.m.device,0))
        result=t.from_torch(torch.zeros((32,2048),dtype=torch.bfloat16),device=self.m.device,dtype=t.bfloat16,
                            layout=t.ROW_MAJOR_LAYOUT,mesh_mapper=self.m.repeat)
        rt=t.RuntimeArgs()
        for i in range(self.n):
            rt[i%self.nx][i//self.nx]=[inputs.buffer_address(),result.buffer_address(),i]
        cb=t.CBDescriptor(total_size=4224,core_ranges=self.cores,
            format_descriptors=[t.CBFormatDescriptor(buffer_index=0,data_format=t.uint32,page_size=4224)])
        desc=t.KernelDescriptor(kernel_source=str(Path(__file__).with_name('lookup.cpp')),core_ranges=self.cores,
            compile_time_args=[v for x in (inputs,result) for v in t.TensorAccessorArgs(x).get_compile_time_args()],
            runtime_args=rt,config=t.DataMovementConfigDescriptor(processor=t.DataMovementProcessor.RISCV_0,noc=t.NOC.NOC_0))
        program=t.ProgramDescriptor(kernels=[desc],semaphores=[],cbs=[cb,t.cb_descriptor_from_sharded_tensor(1,self.w)])
        t.generic_op([inputs,self.w,result],program)
        rows=t.to_torch(result,mesh_composer=self.m.join).reshape(32,2,2048)
        return rows[torch.arange(32),owners]
