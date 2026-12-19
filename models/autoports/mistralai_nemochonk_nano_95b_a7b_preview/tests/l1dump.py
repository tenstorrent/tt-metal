"""Who holds L1 in the decode reservation after the served prefill warm-up (compile_all2: static CBs of the fused MQA
decode clash with an L1 buffer at 1349376 on cores 0-0..8-0 at the first decode warm-up).

The generator in the server's order and sizes (serve.sh: batch 16, 1M context, 9232 blocks of 128, 8192-token chunks,
trace region 256 MB, L1_SMALL 24 KB, prefix-cache snapshot pool): allocate_caches + PrefixCache, then L1 dump,
warm_prefill, L1 dump, prepare_traces (L1 dump again on failure).

Each dump prints: every live Python ttnn tensor in L1 (address, bytes per shard, shard grid, shape, dtype) with the
attribute path of its owner (gc referrers), global semaphores (address, cores), the allocator's L1 view, and, when
the device is opened with TT_METAL_ALLOCATOR_MODE_HYBRID=1, the occupied L1 ranges of cores 0-0..8-0 on chip 0;
ttnn.dump_device_memory_state writes the allocator's block list (prefix l1dump_<stage>_).
Every L1 tensor and global semaphore created through ttnn (ops, from_torch, allocate_tensor_on_device) is traced
with its model call site (L1TR lines for addresses near the clash, with live / freed state where Python can tell):
the Python gc scan cannot see nanobind tensors (l1dump: 0 live L1 tensors while the allocator held 190 KB per bank).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.l1dump"""
import gc
import os
import time
import traceback

import ttnn

from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator

SPOT = 1349376  # the clashing L1 buffer of compile_all2


def _owner(obj, depth=0, seen=None):
    """A short owner path: class.attr / dict key chain through gc referrers (2 levels)."""
    seen = seen if seen is not None else set()
    out = []
    for r in gc.get_referrers(obj):
        if id(r) in seen or r is seen:
            continue
        seen.add(id(r))
        if isinstance(r, dict):
            keys = [k for k, v in r.items() if v is obj]
            for r2 in gc.get_referrers(r):
                if getattr(r2, "__dict__", None) is r:
                    out.append(f"{type(r2).__module__}.{type(r2).__name__}.{keys[0] if keys else '?'}")
                    break
            else:
                mod = [m for m in gc.get_referrers(r) if type(m).__name__ == "module"]
                if mod:
                    out.append(f"module {mod[0].__name__}.{keys[0] if keys else '?'}")
                elif keys:
                    out.append(f"dict[{keys[0]!r}]" + ("" if depth else f" <- {_owner(r, 1, seen)}"))
        elif isinstance(r, (list, tuple)) and depth == 0:
            out.append(f"{type(r).__name__}[{len(r)}] <- {_owner(r, 1, seen)}")
        if len(out) >= 3:
            break
    return "; ".join(out) or "?"


def _grid(mc):
    try:
        ss = mc.shard_spec
        return str(ss.grid) if ss is not None else "interleaved"
    except Exception:  # noqa: BLE001
        return "?"


def dump(mesh, stage):
    ttnn.synchronize_device(mesh)
    gc.collect()
    rows = []
    for o in gc.get_objects():
        if not isinstance(o, ttnn.Tensor):
            continue
        try:
            if not o.is_allocated() or o.storage_type() != ttnn.StorageType.DEVICE:
                continue
            mc = o.memory_config()
            if mc.buffer_type != ttnn.BufferType.L1:
                continue
            rows.append((o.buffer_address(), o, mc))
        except Exception:  # noqa: BLE001
            continue
    print(f"L1DUMP {stage}: {len(rows)} live L1 tensors", flush=True)
    for addr, o, mc in sorted(rows, key=lambda r: -r[0]):
        try:
            nb = o.buffer().aligned_size_per_bank() if hasattr(o, "buffer") else -1
        except Exception:  # noqa: BLE001
            nb = -1
        mark = " <== SPOT" if addr == SPOT else ""
        print(f"L1T {stage} addr {addr} bytes/bank {nb} {mc.memory_layout} grid {_grid(mc)} shape {list(o.shape)} "
              f"{o.dtype} owner {_owner(o)}{mark}", flush=True)
    sems = [o for o in gc.get_objects() if type(o).__name__ == "GlobalSemaphore"]
    for s in sems:
        try:
            print(f"L1SEM {stage} addr {int(ttnn.get_global_semaphore_address(s))} owner {_owner(s)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"L1SEM {stage} ? {e}", flush=True)
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
    print(f"L1VIEW {stage} " + " ".join(f"{k} {getattr(v, k)}" for k in dir(v) if not k.startswith("_")
                                         and not callable(getattr(v, k))), flush=True)
    if os.environ.get("TT_METAL_ALLOCATOR_MODE_HYBRID") == "1":
        for x in range(9):
            try:
                rng = ttnn.experimental_get_l1_occupied_ranges(mesh, ttnn.MeshCoordinate(0, 0), ttnn.CoreCoord(x, 0))
                print(f"L1RANGES {stage} core {x}-0 {rng}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"L1RANGES {stage} core {x}-0 unavailable: {e}", flush=True)
                break
    try:
        ttnn.dump_device_memory_state(mesh, f"l1dump_{stage}_")
        print(f"L1STATE {stage} written (prefix l1dump_{stage}_, ttnn report dir)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"L1STATE {stage} failed: {e}", flush=True)


TRACE = []  # (seq, stage, kind, addr, grid, shape, dtype, site, weakref or None)
STAGE = ["init"]
LO, HI = 1300000, 1440000  # report window around the clash (absolute L1 addresses)


def _site_stack():
    import traceback

    fr = [f for f in traceback.extract_stack()[:-3] if "mistralai_nemochonk" in f.filename
          and not f.filename.endswith("tests/l1dump.py")]
    return " < ".join(f"{f.filename.split('preview/')[-1]}:{f.lineno}" for f in fr[-1:-4:-1]) or "?"


def _note(kind, t):
    import weakref

    try:
        if not isinstance(t, ttnn.Tensor) or t.storage_type() != ttnn.StorageType.DEVICE:
            return
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.L1:
            return
        addr = t.buffer_address()
    except Exception:  # noqa: BLE001
        return
    try:
        ref = weakref.ref(t)
    except TypeError:
        ref = None
    TRACE.append((len(TRACE), STAGE[0], kind, addr, _grid(mc), list(t.shape), str(t.dtype), _site_stack(), ref))


def install_trace():
    """Log every L1 tensor created through ttnn ops, from_torch, allocate_tensor_on_device, and every global semaphore
    (address, grid, model call site), so the buffer at the clash address can be named even when Python does not
    track the tensor objects."""
    from ttnn.decorators import FastOperation

    orig_call = FastOperation.__call__

    def call(self, *a, **k):
        r = orig_call(self, *a, **k)
        for t in (r if isinstance(r, (list, tuple)) else [r]):
            _note(self.python_fully_qualified_name, t)
        return r

    FastOperation.__call__ = call
    for name in ("from_torch", "allocate_tensor_on_device", "as_tensor"):
        f = getattr(ttnn, name)

        def wrap(*a, _f=f, _n=name, **k):
            r = _f(*a, **k)
            _note(_n, r)
            return r

        setattr(ttnn, name, wrap)
    cgs = ttnn.create_global_semaphore

    def sem(*a, **k):
        r = cgs(*a, **k)
        try:
            TRACE.append((len(TRACE), STAGE[0], "global_semaphore", int(ttnn.get_global_semaphore_address(r)),
                          str(a[1]) if len(a) > 1 else "?", [], "", _site_stack(), None))
        except Exception:  # noqa: BLE001
            pass
        return r

    ttnn.create_global_semaphore = sem


def report_trace(tag):
    def alive(ref):
        if ref is None:
            return "?"
        t = ref()
        if t is None:
            return "gone"
        try:
            return "live" if t.is_allocated() else "freed"
        except Exception:  # noqa: BLE001
            return "?"

    hits = [e for e in TRACE if LO <= e[3] < HI]
    print(f"L1TRACE {tag}: {len(TRACE)} L1 allocations traced, {len(hits)} at addresses in [{LO}, {HI})", flush=True)
    for e in hits[-60:]:
        mark = " <== SPOT" if e[3] == SPOT else ""
        print(f"L1TR {tag} #{e[0]} stage {e[1]} {e[2]} addr {e[3]} grid {e[4]} shape {e[5]} {e[6]} {alive(e[8])} "
              f"@ {e[7]}{mark}", flush=True)


def main():
    install_trace()
    mesh = open_mesh(trace_region_size=int(os.environ.get("TRACE_REGION", 268435456)),
                     l1_small_size=int(os.environ.get("L1_SMALL", 24576)))
    try:
        with heartbeat("l1dump"):
            print(f"RES L1 allocator base {ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1)}", flush=True)
            STAGE[0] = "generator_init"
            g = NemoGenerator(mesh, max_batch=int(os.environ.get("MAX_NUM_SEQS", 16)),
                              max_seq_len=int(os.environ.get("MAX_MODEL_LEN", 1048576)), block_size=128)
            nblk = int(os.environ.get("NUM_BLOCKS", 9232))
            report_trace("after_init")
            STAGE[0] = "allocate_caches"
            g.allocate_caches(nblk)
            if os.environ.get("NEMOCHONK_PREFIX_CACHING", "1") == "1":
                from ..tt.prefix import PrefixCache

                pc = PrefixCache(g, 128, int(os.environ.get("NEMOCHONK_SNAPSHOTS", "64")))
                print(f"RES prefix snapshot pool {pc.snaps.capacity}", flush=True)
            dump(mesh, "after_caches")
            report_trace("after_caches")
            STAGE[0] = "warm_prefill"
            t = time.perf_counter()
            done = g.warm_prefill(int(os.environ.get("MAX_BATCHED_TOKENS", 8192)), nblk)
            print(f"RES warm_prefill {time.perf_counter() - t:.1f} s {done}", flush=True)
            dump(mesh, "after_warm_prefill")
            report_trace("after_warm_prefill")
            STAGE[0] = "prepare_traces"
            try:
                g.prepare_traces()
                print("RES prepare_traces after the prefill warm-up: PASS", flush=True)
                dump(mesh, "after_traces")
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                print("RES prepare_traces after the prefill warm-up: FAIL", flush=True)
                dump(mesh, "at_throw")
                report_trace("at_throw")
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
