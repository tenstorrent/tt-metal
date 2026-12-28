import types
import torch, ttnn
from models.experimental.glm53.reference.checkpoint import shard_headers
from models.experimental.glm53.tests.helpers import PP_CACHE, SNAPSHOT, fill_random_caches
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tt.common import TL, TPContext, WeightLoader
import models.experimental.glm53.tt.common as C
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


def test_prof(column):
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

    host = lambda t: torch.stack([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)])
    x = xs["dram"]
    slots = shared.l1_uv, shared.l1_o
    shared.l1_uv = shared.l1_o = None
    shared.prefetched = False  # correctness against the old path, with the real (DRAM) weights
    for pos in ():
        step = A.VerifyStep.make(ctx, cfg, pos)
        full.forward_verify(x, step)
        A.MQA_PICKS, A.VERIFY_S_BLOCKS, A.ALL_REDUCE_LINKS, A.ALL_REDUCE_PACKET = False, 8, 1, None
        want = host(shared.forward_verify(x, step))
        A.ALL_REDUCE_LINKS, A.ALL_REDUCE_PACKET = 4, 2048
        ar = host(shared.forward_verify(x, step))
        A.MQA_PICKS = True
        picks = host(shared.forward_verify(x, step))
        A.VERIFY_S_BLOCKS = 0
        wide = host(shared.forward_verify(x, step))
        assert want.isfinite().all() and want.abs().max() > 0, "the reference output is empty"
        rel = lambda y: ((y - want).norm() / want.norm()).item()
        print(
            f"PROF check pos={pos}: all-reduce equal {torch.equal(ar, want)}, picks equal {torch.equal(picks, want)}, "
            f"picks rel {rel(picks):.5f}, all-reduce rel {rel(ar):.5f}, 32 S-blocks rel {rel(wide):.5f}, |want| {want.norm():.3f}, chips agree {all(torch.equal(wide[0], w) for w in wide)}",
            flush=True,
        )
    shared.prefetched = True
    shared.l1_uv, shared.l1_o = slots
    for pos in (1024, 8000):
        step = A.VerifyStep.make(ctx, cfg, pos)
        full.forward_verify(x, step)
        timed(f"pos={pos} TOTAL", lambda: ttnn.deallocate(shared.forward_verify(x, step)))
        REC.clear()
        A.ttnn, C.ttnn = Proxy(ttnn), Proxy(ttnn)
        try:
            shared.forward_verify(x, step)
        finally:
            A.ttnn = C.ttnn = ttnn
        rec = list(REC)
        for n0 in range(len(rec)):  # cumulative: ops 0..n0 in one trace

            def run(m=n0):
                for n, a, ar_, k in rec[: m + 1]:
                    a(*ar_, **k)

            timed(f"pos={pos} first {n0 + 1} ops (.. {rec[n0][0]})", run)
        for n, a, ar_, k in rec:
            timed(f"pos={pos} op {n}", lambda: a(*ar_, **k))
            if n == "flash_mqa_decode":
                for sb in (8, 10, 12, 14, 16):
                    timed(f"  mqa pos={pos} s_blocks={sb}", lambda: a(*ar_, **{**k, "num_s_blocks": sb}))
        REC.clear()
