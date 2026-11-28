"""t913 device driver (blx04, one python process per step of run913.sh).

test_t913_sweep: times the VAE decoder's 1824-row matmuls one op at a time under candidate blockings. Each candidate
  is registered in the table `get_matmul_config` reads (the path the decoder takes), run once (program build), then
  REPS calls are captured as a trace and replayed RUNS times; ms a call = replay wall / REPS. Its output on device 0
  is compared with the default blocking's. Resumes from sweep.jsonl (a candidate started twice without a result is
  skipped as hung).
test_t913_arm: one arm (T913_ARM, T913_STITCH; the matmul switch is an env var run913.sh sets) decodes the saved
  latents at 10 s (14 chunks) and 6 s (9 chunks): untimed decodes first, then 3 timed. Every decode's planes are
  hashed; the last is compared with the reference arm's saved planes (np.array_equal, max abs difference).
"""

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn
from models.tt_dit.layers import linear as lin_mod
from models.tt_dit.models.vae.minimax_h3 import decoder_minimax_h3 as dec_mod
from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae, MiniMaxH3VaeConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.minimax_h3.common import weights_subdir
from models.tt_dit.tests.models.minimax_h3.test_performance_vae_minimax_h3 import (
    DECODE_STAGE_LATENT_HW,
    MESH_4X8_RING,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    _decode_stage_state,
)
from models.tt_dit.utils import matmul as mm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fasth3_ab import host_state  # noqa: E402

OUT = Path(os.environ.get("T913_OUT", "."))
DEADLINE = float(os.environ.get("T913_DEADLINE", "0")) or time.time() + 500
LAT = Path(os.environ.get("T913_LAT", "/home/smarton/fasth3/data/t792/lat"))
COMMIT = os.environ.get("T913_COMMIT", "")
REPS, RUNS = 20, 5

MESH_TRACE = [
    pytest.param(
        (4, 8),
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
            "require_exact_physical_num_devices": True,
            "l1_small_size": 65536,
            "trace_region_size": 32 << 20,
        },
        id="4x8ring",
    )
]

# (M, K, N) of each op and its (M_block, K_block, N_block) candidates, likeliest first. Per core on the 11x10 grid:
# 6 M tiles; N tiles 48 (ff1, swiglu pairs), 18 (qkv), 6 (ff2, to_out), 9 (proj_out); K tiles 64 (256 for ff2).
# Every block divides its per-core range and fits the 1400 KB L1 estimate of sweep_mm_block_sizes.py.
CAND = {
    "ff1": ((1824, 2048, 16384), [(6, 16, 8), (6, 32, 2), (6, 8, 16), (6, 4, 24), (3, 32, 6), (3, 16, 12), (3, 64, 2), (2, 32, 8), (3, 8, 24)]),
    "qkv": ((1824, 2048, 6144), [(6, 16, 6), (6, 32, 3), (6, 8, 9), (6, 4, 18), (3, 32, 6), (3, 64, 2), (3, 16, 9), (2, 64, 3)]),
    "ff2": ((1824, 8192, 2048), [(6, 32, 3), (6, 16, 6), (3, 64, 2), (3, 32, 6), (2, 64, 3), (1, 128, 1)]),
    "to_out": ((1824, 2048, 2048), [(6, 32, 3), (6, 16, 6), (3, 64, 2), (3, 32, 6), (2, 64, 3)]),
    "proj_out": ((1824, 2048, 3072), [(6, 32, 3), (6, 8, 9)]),
}
ORDER = [("ff1", 1), ("qkv", 1), ("ff2", 1), ("to_out", 1), ("ff1", 2), ("qkv", 2), ("ff2", 2), ("to_out", 2), ("proj_out", 1)]


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: the fixtures close the mesh


def _subblocks(m, n):
    """(h, w) with h | m, w | n and at most 4 tiles in the dest registers, largest area first, (2, 2) first of all."""
    out = [(h, w) for h in (1, 2, 3, 4) for w in (1, 2, 3, 4) if h * w <= 4 and m % h == 0 and n % w == 0]
    return sorted(out, key=lambda s: (s != (2, 2), -s[0] * s[1], s))


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _build_vae(mesh_device, **kw):
    weights_dir = weights_subdir("vae")
    config = MiniMaxH3VaeConfig.from_pretrained(weights_dir)
    vae = MiniMaxH3Vae(
        config,
        task="t2va",
        mesh_device=mesh_device,
        ccl_manager=CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Ring),
        dtype=ttnn.bfloat16,
        device_stitch=True,
        pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
        **kw,
    )
    vae.load_state(_decode_stage_state(weights_dir))
    return config, vae


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_TRACE, indirect=["mesh_device", "device_params"])
def test_t913_sweep(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    log = OUT / "sweep.jsonl"
    recs = [json.loads(line) for line in open(log)] if log.exists() else []
    done = {(r["op"], tuple(r["blk"]), tuple(r["sub"])) for r in recs if "ms" in r or "err" in r}
    starts = [(r["op"], tuple(r["blk"]), tuple(r["sub"])) for r in recs if "start" in r]

    config, vae = _build_vae(mesh_device)
    dec = vae.decoder
    vae._ensure_loaded(dec, vae._decoder_subfolder())
    grid = mm.get_matmul_core_grid(mesh_device)
    assert (grid.x, grid.y) == (11, 10), grid

    seen = []
    orig = mm.get_matmul_config

    def recording(M, K, N, *a, **k):
        seen.append((M, K, N))
        return orig(M, K, N, *a, **k)

    dec_mod.get_matmul_config = lin_mod.get_matmul_config = recording

    # Real activations: one latent tile of a saved clip through proj_in and two blocks.
    lat = torch.load(LAT / "c14_s0.pt", map_location="cpu").float()
    frames, height, width = dec.latent_shape
    tile = lat[0, : dec.in_channels, :frames, :height, :width].permute(1, 2, 3, 0).reshape(1, dec.num_patches, -1)
    tokens = ttnn.from_torch(tile, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    hidden = ttnn.concat([dec.proj_in(tokens), dec.suffix.data], dim=1)
    valid = dec.num_patches + dec.num_suffix_tokens
    for block in dec.transformer_blocks[:2]:
        hidden = block(hidden, dec.rope_cos.data, dec.rope_sin.data, valid_len=valid)
    blk = dec.transformer_blocks[2]
    x1, x2, xo = blk.norm1(hidden), blk.norm2(hidden), dec.norm_out(hidden)
    f1 = blk.ff1(x2)
    ops = {
        "ff1": lambda: blk.ff1(x2),
        "qkv": lambda: blk.attn.to_qkv(x1),
        "ff2": lambda: dec_mod._proj_add_residual(blk.ff2, f1, hidden, blk._ones_gate, mesh_device),
        "to_out": lambda: dec_mod._proj_add_residual(blk.attn.to_out, x1, hidden, blk.attn._ones_gate, mesh_device),
        "proj_out": lambda: dec.proj_out(xo),
    }
    traced = [True]

    def measure(fn):
        out = fn()  # builds the program: a blocking that does not fit raises here
        ttnn.synchronize_device(mesh_device)
        host = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
        ttnn.deallocate(out)
        ms = []
        if traced[0]:
            try:
                tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
                for _ in range(REPS):
                    ttnn.deallocate(fn())
                ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
                for _ in range(RUNS):
                    t = time.perf_counter()
                    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh_device)
                    ms.append((time.perf_counter() - t) / REPS * 1e3)
                ttnn.release_trace(mesh_device, tid)
                return host, ms, True
            except RuntimeError as e:
                print(f"[t913] trace failed, timing untraced from here: {str(e)[:300]}", flush=True)
                traced[0] = False
                ms = []
        for _ in range(RUNS):
            t = time.perf_counter()
            outs = [fn() for _ in range(REPS)]
            ttnn.synchronize_device(mesh_device)
            ms.append((time.perf_counter() - t) / REPS * 1e3)
            for o in outs:
                ttnn.deallocate(o)
        return host, ms, False

    base = {}

    def run(op, blk3, sub, stage):
        key = CAND[op][0]
        name = (op, tuple(blk3), tuple(sub))
        if blk3 == (0, 0, 0):
            mm.grid_11_10_configs.pop(key, None)
        else:
            mm.register_matmul_configs({"11x10": {key: (*blk3, tuple(sub))}})
        rec = {"op": op, "blk": list(blk3), "sub": list(sub), "stage": stage, "commit": COMMIT, **host_state()}
        _append(log, {"start": 1, "op": op, "blk": list(blk3), "sub": list(sub)})
        t0 = time.time()
        try:
            seen.clear()
            host, ms, was_traced = measure(ops[op])
            assert seen and set(seen) == {key}, f"{op} looked up {set(seen)}, not {key}"
            if blk3 == (0, 0, 0):
                base.setdefault(op, host)
            ref = base[op]
            rec.update(
                ms=[round(v, 4) for v in ms],
                traced=was_traced,
                identical=bool(torch.equal(host, ref)),
                maxdiff=float((host - ref).abs().max()),
                sha=hashlib.sha1(host.numpy().tobytes()).hexdigest()[:16],
            )
        except KeyboardInterrupt:
            raise
        except Exception as e:  # L1 overflow and the like: the candidate is out
            rec["err"] = f"{type(e).__name__}: {str(e)[:400]}"
        finally:
            mm.grid_11_10_configs.pop(key, None)
        rec["took_s"] = round(time.time() - t0, 1)
        _append(log, rec)
        recs.append(rec)
        done.add(name)
        print(f"[t913] {json.dumps(rec)}", flush=True)

    def out_of_time():
        return time.time() > DEADLINE - 30

    for op, stage in ORDER:
        if (OUT / f"sweep.{op}.{stage}.ok").exists():
            continue
        if out_of_time():
            return
        run(op, (0, 0, 0), (2, 2), stage)  # the default 8x8x8; also this process's reference output
        if "err" in recs[-1]:
            raise AssertionError(f"default blocking failed for {op}: {recs[-1]['err']}")
        if stage == 1:
            todo = [(b, _subblocks(b[0], b[2])[0]) for b in CAND[op][1]]
        else:
            # the other subblocks of the fastest identical stage-1 blocking
            ok = [r for r in recs if r["op"] == op and r.get("identical") and r["stage"] == 1 and r["blk"] != [0, 0, 0]]
            if not ok:
                continue
            best = min(ok, key=lambda r: sorted(r["ms"])[len(r["ms"]) // 2])
            b = tuple(best["blk"])
            todo = [(b, s) for s in _subblocks(b[0], b[2]) if list(s) != best["sub"] and s[0] * s[1] >= 2]
        for b, s in todo:
            name = (op, b, s)
            if name in done:
                continue
            if starts.count(name) >= 2:
                _append(log, {"op": op, "blk": list(b), "sub": list(s), "stage": stage, "err": "started twice, no result"})
                done.add(name)
                continue
            if out_of_time():
                return
            run(op, b, s, stage)
        if out_of_time():
            return
        run(op, (0, 0, 0), (2, 2), stage)  # the default again: drift over the block
        (OUT / f"sweep.{op}.{stage}.ok").touch()
    (OUT / "sweep.done").touch()


def _latents(config, chunks):
    """10 s: the saved c14_s0. 6 s: its first 9 chunks' frames, saved once so every arm decodes the same file."""
    if chunks == 14:
        return torch.load(LAT / "c14_s0.pt", map_location="cpu").float()
    cut = OUT.parent / "lat" / f"c{chunks}_s0cut.pt"
    if not cut.exists():
        frames = config.tokens_chunk_size * (chunks + 1) - config.token_drop
        cut.parent.mkdir(parents=True, exist_ok=True)
        tmp = cut.with_suffix(f".{os.getpid()}.tmp")
        torch.save(torch.load(LAT / "c14_s0.pt", map_location="cpu")[:, :, :frames].clone(), tmp)
        os.replace(tmp, cut)
    return torch.load(cut, map_location="cpu").float()


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_RING, indirect=["mesh_device", "device_params"])
def test_t913_arm(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    arm, stitch, ref_arm = os.environ["T913_ARM"], os.environ.get("T913_STITCH", "strips"), os.environ["T913_REF"]
    config, vae = _build_vae(mesh_device, stitch_exchange=stitch)
    vae.log_profile = True
    grid = mm.get_matmul_core_grid(mesh_device)
    blocking = {
        op: (c.M_block_size, c.K_block_size, c.N_block_size, c.subblock_h, c.subblock_w)
        for op, (key, _) in CAND.items()
        for c in [mm.get_matmul_config(*key, grid)]
    }
    for chunks, warm in ((14, 2), (9, 1)):
        mark = OUT / f"done.{arm}.c{chunks}"
        if mark.exists():
            continue
        if time.time() > DEADLINE - (100 if chunks == 14 else 40):
            return
        latents = _latents(config, chunks)
        rows, planes = [], None
        for i in range(warm + 3):
            del planes
            vae.reserve_decode_output(*latents.shape[2:])
            time.sleep(2.0)
            state = host_state()
            started = time.perf_counter()
            planes = vae.decode(latents, output_type="yuv420")
            wall = time.perf_counter() - started
            profile = {k: round(v, 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))}
            rows.append(
                {
                    "arm": arm,
                    "stitch": stitch,
                    "chunks": chunks,
                    "i": i,
                    "timed": i >= warm,
                    "wall": round(wall, 4),
                    "profile": profile,
                    "sha": hashlib.sha1(np.ascontiguousarray(planes).data).hexdigest()[:16],
                    "shape": list(planes.shape),
                    "blocking": blocking,
                    "commit": COMMIT,
                    **state,
                }
            )
            print(f"[t913] {json.dumps(rows[-1])}", flush=True)
        # Compare and save after the timed decodes: a 376 MB write between them slows the next one's host part.
        ref = OUT / "planes" / f"{ref_arm}.c{chunks}.npy"
        if arm == ref_arm:
            ref.parent.mkdir(parents=True, exist_ok=True)
            with open(ref.with_suffix(".tmp"), "wb") as f:
                np.save(f, planes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(ref.with_suffix(".tmp"), ref)
            same = {"identical": True, "maxdiff": 0, "ref": "self"}
        elif ref.exists():
            want = np.load(ref)
            same = {"identical": bool(np.array_equal(planes, want)), "ref": ref_arm, "maxdiff": -1}
            if planes.shape == want.shape:
                # samples at each abs difference (index = difference): max, share and PSNR follow from it
                hist = np.bincount(np.abs(planes.astype(np.int16) - want).ravel())
                same.update(maxdiff=len(hist) - 1, diffhist=hist.tolist())
        else:
            same = {"identical": None, "ref": "missing"}
        for row in rows:
            _append(OUT / "arms.jsonl", {**row, **(same if row is rows[-1] else {})})
        print(f"[t913] {arm} c{chunks}: {same}, shas {sorted({r['sha'] for r in rows})}", flush=True)
        mark.touch()
