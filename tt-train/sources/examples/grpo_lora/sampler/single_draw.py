"""Each active KV slot needs one vocabulary draw per decode iteration."""
import torch
import ttnn

from sample4 import MeshSampler, VOCAB, coins, exp_table, kernel


TRAIN, HELDOUT = 1.0, 0.6     # held-out keeps the temperature of the earlier runs


class SingleDraw(MeshSampler):
    def __init__(self, mesh, temperature=TRAIN):
        if tuple(mesh.shape) != (1, 2):
            raise ValueError("Expected a 1 by 2 mesh")
        self.mesh = mesh
        self.repeat = ttnn.replicate_tensor_to_mesh_mapper(mesh)
        self.shard = ttnn.shard_tensor_to_mesh_mapper(mesh, 0)
        self.tables = {t: self.upload(exp_table(t)) for t in (TRAIN, HELDOUT)}
        self.use(temperature)
        self.draws = self.upload(torch.zeros(24, 32, dtype=torch.uint32), split=True)
        self.local = self.upload(torch.zeros(251, 128, dtype=torch.uint32))
        self.result = self.upload(torch.zeros(1, 64, dtype=torch.uint32))
        self.result0 = ttnn.get_device_tensors(self.result)[0]

    def use(self, temperature):
        self.temperature, self.table = temperature, self.tables[temperature]

    def prepare(self, rows, generator):
        # Preserve draw zero and the generator state. Word 32 on each chip is unused by draw zero.
        words = coins(generator)
        words.view(4, 12, 32)[:, 1, 0] = rows
        ttnn.copy_host_to_device_tensor(self.host(words, True), self.draws)

    def finish(self, summaries, rows):
        tensors = [summaries, self.draws, self.result]
        ttnn.generic_op(tensors, kernel(self.mesh, 'finish_one.cpp', tensors, 32 * 1024))

    def __call__(self, logits, rows, generator):
        if not 0 < rows <= 32 or tuple(logits.shape) != (32, 64256):
            raise ValueError("Expected 1–32 rows with 64256 logits per chip")
        if logits.dtype != ttnn.bfloat16 or logits.layout != ttnn.TILE_LAYOUT or logits.is_sharded():
            raise ValueError("Expected interleaved tiled BF16 logits")
        self.prepare(rows, generator)
        tensors = [logits, self.table, self.draws, self.local]
        grid = self.mesh.compute_with_storage_grid_size()
        cores, two = getattr(self, 'scan', (grid.x * grid.y, True))
        # Processor p takes every other run of eight rows; buffer p is its scratch space.
        split = (lambda p: (rows, cores, 8 * p, 16, p)) if two else (lambda p: (rows if p == 0 else 0, cores, 0, 8, p))
        ttnn.generic_op(tensors, kernel(self.mesh, 'blocks_one.cpp', tensors, 68 * 1024, cores=cores, split=split))
        summaries = self.local
        for axis in (1,):
            summaries = ttnn.all_gather(summaries, dim=0, cluster_axis=axis,
                                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert tuple(summaries.shape) == (502, 128)
        self.finish(summaries, rows)
        pairs = ttnn.to_torch(self.result0).reshape(32, 1, 2)[:rows]
        actions = pairs[..., 0].long()
        if (actions >= VOCAB).any():
            raise FloatingPointError("Invalid sampled token")
        return actions, pairs[..., 1].float() * (-1 / (1 << 22))
