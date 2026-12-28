"""Full-vocabulary hierarchical draws from row-major 2×2 mesh partitions."""

from pathlib import Path

import torch
import ttnn

VOCAB = 128256


def exp_table(temperature):
    magnitude = torch.arange(0x3000, 0x4800, dtype=torch.int16).view(torch.bfloat16).double()
    log2 = torch.cat((magnitude, -magnitude)) / temperature / torch.log(torch.tensor(2., dtype=torch.double))
    exponent = log2.floor()
    code = (exponent + 512) * (1 << 22) + ((log2 - exponent).exp2() - 1).mul(1 << 22).floor()
    return torch.where((exponent >= -511) & (exponent < 512), code, 0).to(torch.uint32).reshape(24, 512)


def coins(generator):
    # Block selection is global. Each shard draws independent within-block candidates.
    uniform = torch.randint(0, 1 << 32, (4, 4, 32), generator=generator)
    block = torch.randint(0, 1 << 32, (8, 32), generator=generator)
    return torch.cat((uniform, block.expand(4, -1, -1)), dim=1).to(torch.uint32).reshape(48, 32)


def kernel(mesh, source, tensors, scratch_bytes, extra=(), cores=64, split=None):
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x * grid.y >= cores >= 64
    workers = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(cores)]
    ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])
    ct, rt, rt1 = [], ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for t in tensors:
        ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    addresses = [t.buffer_address() for t in tensors]
    for k, worker in enumerate(workers):
        rt[worker.x][worker.y] = addresses + [k, *(split(0) if split else extra)]
        if split: rt1[worker.x][worker.y] = addresses + [k, *split(1)]
    dm = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_name(source)), core_ranges=ranges,
        compile_time_args=ct, runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    cb = ttnn.CBDescriptor(
        total_size=scratch_bytes, core_ranges=ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch_bytes)],
    )
    if split is None:
        return ttnn.ProgramDescriptor(kernels=[dm], semaphores=[], cbs=[cb])
    dm1 = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_name(source)), core_ranges=ranges,
        compile_time_args=ct, runtime_args=rt1,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
    )
    cb1 = ttnn.CBDescriptor(
        total_size=scratch_bytes, core_ranges=ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=scratch_bytes)],
    )
    return ttnn.ProgramDescriptor(kernels=[dm, dm1], semaphores=[], cbs=[cb, cb1])


class MeshSampler:
    def __init__(self, mesh, temperature=0.6):
        if tuple(mesh.shape) != (2, 2) or temperature != 0.6:
            raise ValueError('Expected a 2×2 Galaxy and temperature 0.6')
        self.mesh = mesh
        self.repeat = ttnn.replicate_tensor_to_mesh_mapper(mesh)
        self.shard = ttnn.shard_tensor_to_mesh_mapper(mesh, 0)
        self.table = self.upload(exp_table(temperature))
        self.draws = self.upload(torch.zeros(48, 32, dtype=torch.uint32), split=True)
        self.local = self.upload(torch.zeros(512, 128, dtype=torch.uint32))
        self.result = self.upload(torch.zeros(4, 64, dtype=torch.uint32))
        self.result0 = ttnn.get_device_tensors(self.result)[0]

    def host(self, t, split):
        return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=self.shard if split else self.repeat)

    def upload(self, t, split=False):
        return ttnn.to_device(self.host(t, split), self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def sample_block(self, y, draw_words):
        ttnn.copy_host_to_device_tensor(self.host(draw_words, True), self.draws)
        tensors = [y, self.table, self.draws, self.local]
        ttnn.generic_op(tensors, kernel(self.mesh, 'blocks4.cpp', tensors, 68 * 1024))
        # Gather across columns first so block number i corresponds to vocabulary IDs 256*i..256*i+255.
        summaries = self.local
        for axis in (1, 0):
            summaries = ttnn.all_gather(summaries, dim=0, cluster_axis=axis,
                                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert tuple(summaries.shape) == (2048, 128)
        tensors = [summaries, self.draws, self.result]
        ttnn.generic_op(tensors, kernel(self.mesh, 'mesh_finish.cpp', tensors, 32 * 1024))
        return ttnn.to_torch(self.result0).reshape(4, 32, 2).transpose(0, 1).clone()

    def __call__(self, logits, rows, generator):
        if not (0 < rows <= logits.shape[0] and tuple(logits.shape) == ((rows + 31) // 32 * 32, 32768)):
            raise ValueError('Expected [rows rounded to 32,32768] per chip')
        if logits.dtype != ttnn.bfloat16 or logits.layout != ttnn.TILE_LAYOUT or logits.is_sharded():
            raise ValueError('Expected interleaved tiled BF16 logits')
        samples = []
        for offset in range(0, rows, 32):
            y = logits if logits.shape[0] == 32 else ttnn.slice(logits, [offset, 0], [offset + 32, 32768])
            samples.append(self.sample_block(y, coins(generator)))
        pairs = torch.cat(samples, dim=0)[:rows]
        actions = pairs[..., 0].long()
        if (actions >= VOCAB).any():
            raise FloatingPointError('Nonfinite logits or exponent outside sampler range')
        return actions, pairs[..., 1].float() * (-1 / (1 << 22))
