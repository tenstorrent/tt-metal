import os
import torch, ttnn
from models.experimental.glm53.reference.checkpoint import shard_headers
from models.experimental.glm53.tests.helpers import PP_CACHE, SNAPSHOT, fill_random_caches
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tt.common import TL, TPContext, WeightLoader
import models.experimental.glm53.tt.decode.attention as A
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.weights import LayerSource


def test_ref(column):
    ctx = TPContext(column)
    cfg = Glm53Config.from_json(SNAPSHOT)
    hd = shard_headers(SNAPSHOT)
    dev = ctx.device
    A.VERIFY_S_BLOCKS = int(os.environ.get("SB", "8"))
    T = int(os.environ.get("VT", "2"))
    mk = lambda i, **k: A.GLM53MLADecode(
        ctx, cfg, LayerSource(i, SNAPSHOT, hd), WeightLoader(ctx, PP_CACHE, f"L{i}"), max_seq=8192, verify=T, **k
    )
    full = mk(2)
    shared = mk(3, indexer_source=full)
    torch.manual_seed(0)
    for l in (full, shared):
        fill_random_caches(l, ctx)
    torch.manual_seed(1)
    host = lambda t: torch.stack([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)])
    out = {}
    for pos in (0, 37, 1024, 3001, 8000):
        x = ttnn.from_torch(
            torch.randn(1, 1, T, cfg.hidden_size),
            dtype=ttnn.bfloat16,
            layout=TL,
            tile=ttnn.Tile([T, 32]),
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ctx.replicate(),
        )
        step = A.VerifyStep.make(ctx, cfg, pos)
        out[pos, "full"] = host(full.forward_verify(x, step))
        out[pos, "shared"] = host(shared.forward_verify(x, step))
    ref = f"/tmp/ref_T{T}.pt"
    if os.environ.get("SAVE"):
        torch.save(out, ref)
    want = torch.load(ref)
    for k, w in want.items():
        g = out[k]
        assert w.isfinite().all() and w.abs().max() > 0, "the reference output is empty"
        print(
            f"PROF check {k}: equal {torch.equal(g, w)}, rel {((g - w).norm() / w.norm()).item():.5f}, "
            f"chips agree {all(torch.equal(g[0], c) for c in g)}",
            flush=True,
        )
    step = A.VerifyStep.make(ctx, cfg, 1024)
    if T <= 2:
        shared.init_prefetch()  # the slots hold zeros: timing only
    for l, n in ((full, "own indexer"), (shared, "shared")):
        for pos in (1024, 8000):
            step = A.VerifyStep.make(ctx, cfg, pos)
            full.forward_verify(x, step)
            print(
                f"PROF {n} pos={pos}: {traced_us(dev, lambda: ttnn.deallocate(l.forward_verify(x, step))):.1f} us",
                flush=True,
            )
