"""Block tables built by vLLM 0.32's own KV managers (BlockPool + SlidingWindowManager / FullAttentionManager), the way
the scheduler drives them for chunked prefill: before each chunk remove_skipped_blocks(num_computed) then
allocate_new_blocks(num_computed + chunk). Groups as vLLM forms them for gemma-4 (HMA on): 5 sliding (block 64,
window 1024) + 1 full (block 256), one shared pool, block 0 = null block."""
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec


class VllmBlockSim:
    def __init__(self, num_blocks, window=1024):
        self.pool = BlockPool(num_blocks, enable_caching=False, hash_block_size=64)
        sw = SlidingWindowSpec(
            block_size=64, num_kv_heads=8, head_size=256, dtype=torch.bfloat16, sliding_window=window
        )
        fa = FullAttentionSpec(block_size=256, num_kv_heads=1, head_size=512, dtype=torch.bfloat16)
        kw = dict(block_pool=self.pool, enable_caching=False, scheduler_block_size=256)
        self.mgrs = [SlidingWindowManager(sw, kv_cache_group_id=g, **kw) for g in range(5)]
        self.mgrs.append(FullAttentionManager(fa, kv_cache_group_id=5, **kw))

    def step(self, rid, num_computed, num_new):
        """Scheduler step for a chunk [num_computed, num_computed+num_new). Returns per-group block-id rows."""
        for m in self.mgrs:
            m.remove_skipped_blocks(rid, num_computed)
            m.allocate_new_blocks(rid, num_computed + num_new, num_computed + num_new)
        return [[b.block_id for b in m.req_to_blocks[rid]] for m in self.mgrs]

    def free(self, rid):
        for m in self.mgrs:
            m.free(rid)

    @staticmethod
    def per_layer_tables(rows_per_group, width, layer_groups):
        """rows_per_group: list over batch rows of per-group lists -> list of 48 [B, width] int32 tables."""
        B = len(rows_per_group)
        g_tabs = []
        for g in range(6):
            t = torch.zeros(B, width, dtype=torch.int32)
            for r in range(B):
                ids = rows_per_group[r][g][:width]
                t[r, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
            g_tabs.append(t)
        return [g_tabs[g] for g, _ in layer_groups]


if __name__ == "__main__":
    sim = VllmBlockSim(400)
    for c0, n in [(0, 2048), (2048, 2048), (4096, 1000)]:
        rows = sim.step("r", c0, n)
        print(c0, n, "sliding g0:", rows[0][:40], "len", len(rows[0]), "| global:", rows[5])
