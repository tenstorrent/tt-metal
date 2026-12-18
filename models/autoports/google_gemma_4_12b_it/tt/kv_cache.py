"""Paged KV cache for gemma-4-12B-it on p300 (TP=2), laid out for vLLM hybrid KV groups.

vLLM (HMA on) builds 6 KV groups from the 48 layers: 5 sliding groups of 8 layers (block 64 tokens, sliding layer k
in group k % 5) and 1 global group of the 8 global layers (block 256 tokens, so every group's page is the same byte size). Group g's j-th layer gets
vLLM's tensor_idx j; the block ids of different groups are disjoint (one shared pool of N blocks; block 0 is the null
block). Physical layout per device (both chips hold the same shapes):

  sliding: for each tensor_idx t in 0..7 ONE K and ONE V tensor [N, 4, 64, 256] bfloat8_b, shared by the 5 sliding
           layers with that tensor_idx (they address disjoint block ids). Chip c holds kv heads [4c, 4c+4).
  global:  each global layer has its own K and V [N, 1, 256, 512] bfloat8_b (single kv head, same content on both
           chips). V = RMSNorm-without-weight(k_proj x); K = rope(k_norm(k_proj x)).

Page tables (vLLM 0.32, see doc/PREFILL.md "Sliding page tables"): one row per request, column = ABSOLUTE block index
(pos // block_size) for every group; sliding groups replace blocks that fell out of the window by the null block 0.
"""
from dataclasses import dataclass

import torch

import ttnn

from .model_config import Gemma4Config

SLIDING_BLOCK = 64
GLOBAL_BLOCK = 256


def vllm_layer_groups(cfg: Gemma4Config = None):
    """(group_id, tensor_idx) per layer as vLLM 0.32's _get_kv_cache_groups_uniform_page_size forms them: layers of
    one spec in model order, split into groups of 8 by STRIDE (group i = layers[i::num_groups]); groups 0..4
    sliding, group 5 global; the j-th layer of every group has tensor_idx j (the plugin's shared-buffer index)."""
    cfg = cfg or Gemma4Config()
    out = [None] * cfg.n_layers
    sl = [i for i in range(cfg.n_layers) if not cfg.is_global(i)]
    gl = [i for i in range(cfg.n_layers) if cfg.is_global(i)]
    ng = len(sl) // len(gl)
    for k, i in enumerate(sl):
        out[i] = (k % ng, k // ng)
    for j, i in enumerate(gl):
        out[i] = (ng, j)
    return out


@dataclass
class LayerCache:
    k: ttnn.Tensor
    v: ttnn.Tensor
    block_size: int
    group: int
    tensor_idx: int


class KVCache:
    """allocate(mesh, N) -> KVCache. cache.layer(i) -> LayerCache(k, v, block_size, group, tensor_idx)."""

    def __init__(self, mesh, num_blocks, cfg: Gemma4Config = None, dtype=ttnn.bfloat8_b, layer_tensor_idx=None):
        self.cfg = cfg or Gemma4Config()
        self.mesh = mesh
        self.num_blocks = num_blocks
        self.dtype = dtype
        groups = vllm_layer_groups(self.cfg)
        if layer_tensor_idx is not None:  # from the plugin's per_layer_specs; must agree with the grouping above
            for i, t in enumerate(layer_tensor_idx):
                assert groups[i][1] == t, f"layer {i}: plugin tensor_idx {t} != expected {groups[i][1]}"
        self.groups = groups
        kvh = self.cfg.s_kv_heads // self.cfg.tp
        mk = lambda shape: ttnn.zeros(
            shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        s_shape = (num_blocks, kvh, SLIDING_BLOCK, self.cfg.s_head_dim)
        g_shape = (num_blocks, 1, GLOBAL_BLOCK, self.cfg.g_head_dim)
        self.sliding_k = [mk(s_shape) for _ in range(8)]
        self.sliding_v = [mk(s_shape) for _ in range(8)]
        n_glob = sum(self.cfg.is_global(i) for i in range(self.cfg.n_layers))
        self.global_k = [mk(g_shape) for _ in range(n_glob)]
        self.global_v = [mk(g_shape) for _ in range(n_glob)]

    def layer(self, i) -> LayerCache:
        g, t = self.groups[i]
        if self.cfg.is_global(i):
            return LayerCache(self.global_k[t], self.global_v[t], GLOBAL_BLOCK, g, t)
        return LayerCache(self.sliding_k[t], self.sliding_v[t], SLIDING_BLOCK, g, t)

    def bytes_per_device(self):
        return self.num_blocks * self.bytes_per_block_per_device(self.cfg, self.dtype)

    @staticmethod
    def bytes_per_block_per_device(cfg: Gemma4Config = None, dtype=ttnn.bfloat8_b):
        cfg = cfg or Gemma4Config()
        b = {ttnn.bfloat8_b: 1088 / 1024, ttnn.bfloat16: 2.0}[dtype]
        s = 8 * 2 * (cfg.s_kv_heads // cfg.tp) * SLIDING_BLOCK * cfg.s_head_dim
        g = 8 * 2 * 1 * GLOBAL_BLOCK * cfg.g_head_dim
        return (s + g) * b

    def deallocate(self):
        for t in self.sliding_k + self.sliding_v + self.global_k + self.global_v:
            ttnn.deallocate(t)


def allocate(mesh, num_blocks, cfg: Gemma4Config = None, dtype=ttnn.bfloat8_b, layer_tensor_idx=None) -> KVCache:
    return KVCache(mesh, num_blocks, cfg, dtype, layer_tensor_idx)


def allocate_from_plugin_specs(mesh, per_layer_specs, cfg: Gemma4Config = None) -> KVCache:
    """per_layer_specs: the plugin's [(shape, dtype, tensor_idx)] per layer (shape[0] = N blocks of the shared pool)."""
    n = per_layer_specs[0][0][0]
    assert all(s[0][0] == n for s in per_layer_specs)
    return KVCache(mesh, n, cfg, layer_tensor_idx=[s[2] for s in per_layer_specs])


def layer_to_cache(cache: KVCache, i):
    """(k_tensor, v_tensor, block_size) of layer i."""
    lc = cache.layer(i)
    return lc.k, lc.v, lc.block_size


def host_read_block_rows(cache_tensor, mesh, block_ids, chip=0):
    """Debug helper: gather blocks [len, nkv, bs, hd] (fp32) from one chip."""
    t = ttnn.to_torch(cache_tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
    n = t.shape[0] // 2
    t = t[chip * n : (chip + 1) * n]
    return t[torch.as_tensor(block_ids)]
