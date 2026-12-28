import types
import torch, ttnn
from models.experimental.glm53.reference.checkpoint import shard_headers
from models.experimental.glm53.tests.helpers import PP_CACHE, SNAPSHOT, fill_random_caches
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tt.common import TL, TPContext, WeightLoader
import models.experimental.glm53.tt.decode.attention as A
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.weights import LayerSource

REC = []


class Proxy:
    def __init__(self, m, path=""):
        self.m, self.path = m, path

    def __getattr__(self, n):
        a = getattr(self.m, n)
        if n == "deallocate":
            return lambda *x, **k: None
        if isinstance(a, types.ModuleType) or n in ("experimental", "deepseek", "mla"):
            return Proxy(a, n)
        if not callable(a) or isinstance(a, type) or n[0].isupper():
            return a

        def f(*x, **k):
            r = a(*x, **k)
            REC.append((n, a, x, k))
            return r

        return f


def test_zones(column):
    T = 2
    ctx = TPContext(column)
    cfg = Glm53Config.from_json(SNAPSHOT)
    hd = shard_headers(SNAPSHOT)
    dev = ctx.device
    mk = lambda i, **k: A.GLM53MLADecode(
        ctx, cfg, LayerSource(i, SNAPSHOT, hd), WeightLoader(ctx, PP_CACHE, f"L{i}"), max_seq=8192, verify=T, **k
    )
    full = mk(2)
    shared = mk(3, indexer_source=full)
    for l in (full, shared):
        fill_random_caches(l, ctx)
    shared.init_prefetch()  # slots hold zeros: timing only
    torch.manual_seed(0)
    up = lambda mem: ttnn.from_torch(
        torch.randn(1, 1, T, cfg.hidden_size),
        dtype=ttnn.bfloat16,
        layout=TL,
        tile=ttnn.Tile([T, 32]),
        device=dev,
        memory_config=mem,
        mesh_mapper=ctx.replicate(),
    )
    xs = {"dram": up(ttnn.DRAM_MEMORY_CONFIG)}

    def timed(tag, call):
        try:
            print(f"PROF {tag}: {traced_us(dev, call):.1f}", flush=True)
        except Exception as e:
            print(f"PROF {tag}: FAILED {str(e)[:300]!r}", flush=True)

    step = A.VerifyStep.make(ctx, cfg, 1024)
    x = xs["dram"]
    full.forward_verify(x, step)
    for _ in range(3):
        ttnn.deallocate(shared.forward_verify(x, step))
        ttnn.synchronize_device(dev)
    ttnn.ReadDeviceProfiler(dev)
