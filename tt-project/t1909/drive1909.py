"""drive1909.py: task 1909: the candidate that runs `pre_block.proj` of the H3 audio encoder with one explicit matmul
configuration at every row count, on a device. Encoder only, one process, F=1 (the time split off: what serving runs
since c1386094baad), on serving's device parameters (ring, the fabric's default 4352 B payload, l1_small 32768, a
640 MiB trace region). From task 1902's drive1902.py (the header and the provenance row are its).

Per case (a saved input of task 1892's jobs) four encodes: the fixed shape (arm A) and the voice's own length (arm B),
each "before" (the block's configuration set to None: `Linear` picks the program, the code path of the base commit)
and "after" (the block's configuration, as committed). At the projection each records the op that ran, its
configuration, the padded and logical input shape and whether the call added a program to the device's cache (the
only program identity Python can read). Rows: A against B after and before at the projection, the posterior mean and
log-variance, per channel, over the voice's own rows; after against before per arm; each arm against the bytes task
1892 saved (made on the tree's test row: 8192 B payload, l1_small 65536, no trace region).
A case that is finished is not run again when the job is sent again after a stop (rows are kept in loc.jsonl).
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
import torch

T_IMPORT = time.time()
WANT_ENV = {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0", "MINIMAX_H3_AUDIO_T_SHARD": "0"}
_bad = {k: os.environ.get(k) for k, v in WANT_ENV.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1909 refused: not this job's env: {_bad}")

ROOT = Path(os.environ["T1809_ROOT"])
IN = {"edge": Path(os.environ["T1909_IN_EDGE"]), "par": Path(os.environ["T1909_IN_PAR"])}
MODEL = Path(os.environ["MINIMAX_H3_MODEL_PATH"])
STOP = []


def sha_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def sha_tensor(t):  # sha256 of the raw bytes (C order, native little endian); dtype and shape stand beside it
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def dir_digest(folder):  # sha256 over the sorted lines "<sha256>  <size>  <relative path>"
    lines, size, newest, other = [], 0, 0, []
    for p in sorted(q for q in Path(folder).rglob("*") if q.is_file()):
        st = p.stat()
        rel = p.relative_to(folder).as_posix()
        lines.append(f"{sha_file(p)}  {st.st_size}  {rel}")
        size += st.st_size
        newest = max(newest, int(st.st_mtime))
        if p.suffix.lower() in (".json", ".txt", ".yaml", ".yml", ".meta", ".md"):
            other.append({"file": rel, "head": p.read_text(errors="replace")[:2000]})
    text = "\n".join(lines) + "\n"
    return {"folder": str(folder), "digest": hashlib.sha256(text.encode()).hexdigest(), "files": len(lines),
            "bytes": size, "newest_mtime": newest, "source_recorded": other or None}, text


def native_libs():  # the shared objects of ttnn and tt-metal this process has mapped
    seen = {}
    for line in open("/proc/self/maps"):
        path = line.split(None, 5)[-1].strip() if line.count("/") else ""
        name = os.path.basename(path)
        if not path.startswith("/") or ".so" not in name or path in seen:
            continue
        if any(s in name for s in ("ttnn", "tt_metal", "tt_stl", "tt-umd", "libdevice", "tracy")):
            seen[path] = None
    out = []
    for path in sorted(seen):
        try:
            out.append({"name": os.path.basename(path), "path": path, "real": os.path.realpath(path),
                        "bytes": os.path.getsize(path), "sha256": sha_file(path)})
        except OSError as exc:
            out.append({"name": os.path.basename(path), "path": path, "error": repr(exc)[:120]})
    return out


def put(row):
    with open(ROOT / "loc.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print("LOC", json.dumps(row)[:1200], flush=True)


def version(name):
    try:
        return importlib.metadata.version(name)
    except Exception as exc:  # noqa: BLE001
        return f"? {exc!r}"[:80]


# --- the provenance row: everything below is read before the device opens
ROOT.mkdir(parents=True, exist_ok=True)
_vae = MODEL / "audio_vae"
_cache_root = Path(os.environ["TT_DIT_CACHE_DIR"]) / "minimax-h3"
_cache_dirs = sorted(p for p in _cache_root.glob("audio_encoder*") if p.is_dir())
_cache = []
for _p in _cache_dirs:
    _row, _text = dir_digest(_p)
    (ROOT / f"cache-{_p.name}.before.sha256").write_text(_text)
    _cache.append(_row)
PROV = {
    "kind": "prov", "at": "before the device opens", "unix": round(T_IMPORT, 1), 
    "job": os.environ.get("T1809_JOB"), "tree": os.environ.get("T1809_SHA"),
    "weights": {"config.json": {"path": str(_vae / "config.json"), "real": os.path.realpath(_vae / "config.json"),
                                "sha256": sha_file(_vae / "config.json")},
                "safetensors": {"path": str(_vae / "diffusion_pytorch_model.safetensors"),
                                "real": os.path.realpath(_vae / "diffusion_pytorch_model.safetensors"),
                                "bytes": (_vae / "diffusion_pytorch_model.safetensors").stat().st_size,
                                "sha256": sha_file(_vae / "diffusion_pytorch_model.safetensors")}},
    "device_cache": _cache,
    "device_cache_source_note": "source_recorded lists the text files a cache folder holds; none means the folder "
                                "records no source weights, only its key in the folder name",
    "input": {k: {"path": str(p), "sha256": sha_file(p)} for k, p in IN.items()},
    "driver": {"path": str(Path(__file__).resolve()), "sha256": sha_file(__file__)},
    "base_driver": {"path": os.environ["T1870_BASE"], "sha256": sha_file(os.environ["T1870_BASE"])},
    "interpreter": {"executable": sys.executable, "real": os.path.realpath(sys.executable),
                    "sha256": sha_file(os.path.realpath(sys.executable)), "version": sys.version.split()[0]},
    "argv": sys.argv,
    "versions": {n: version(n) for n in ("torch", "numpy", "safetensors", "pytest")},
    "env": {k: os.environ.get(k) for k in ("TT_METAL_HOME", "TT_METAL_KERNEL_PATH", "PYTHONPATH", "LD_LIBRARY_PATH",
                                           "TT_METAL_CACHE", "TT_DIT_CACHE_DIR", "MINIMAX_H3_MODEL_PATH",
                                           "MINIMAX_H3_AUDIO_T_SHARD", "MINIMAX_H3_FLASH_PATH",
                                           "MINIMAX_H3_DYNAMIC_LENGTH", "T1909_SUMS")},
}
_commit = Path(os.environ.get("TT_METAL_KERNEL_PATH", "")) / "COMMIT"
PROV["tree_commit_file"] = _commit.read_text().strip() if _commit.is_file() else None
_sums = os.environ.get("T1909_SUMS")
PROV["tree_sums"] = {"path": _sums, "sha256": sha_file(_sums)} if _sums and os.path.isfile(_sums) else None

_spec = importlib.util.spec_from_file_location("drive1808_base", os.environ["T1870_BASE"])
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)  # its own asserts raise here, before the device opens
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttnn  # noqa: E402

from models.tt_dit.layers import audio_ops  # noqa: E402
from models.tt_dit.models.audio_vae.minimax_h3 import encoder_minimax_h3_audio as enc_mod  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import references  # noqa: E402

HOP = references.MINIMAX_H3_AUDIO_HOP
PAD_HOPS = references.MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS
PAD = PAD_HOPS * HOP
DEADLINE = float(os.environ.get("T1809_DEADLINE", "0") or 0)

PROV["modules"] = {
    name: {"file": m.__file__, "real": os.path.realpath(m.__file__), "sha256": sha_file(m.__file__)}
    for name, m in (("encoder", enc_mod), ("audio_ops", audio_ops), ("references", references), ("ttnn", ttnn),
                    ("flash_pipeline", d.pf))}
PROV["native_libs"] = native_libs()
PROV["prov_s"] = round(time.time() - T_IMPORT, 1)
put(PROV)


def loaded_modules():  # every loaded python file of the tree and of ttnn, as one digest and a list on disk
    lines = []
    for name, m in sorted(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and (name.startswith(("models.", "ttnn", "tracy", "conftest")) or name == "models") and os.path.isfile(f):
            lines.append(f"{sha_file(f)}  {os.path.realpath(f)}")
    text = "\n".join(lines) + "\n"
    (ROOT / "loaded-modules.sha256").write_text(text)
    return {"files": len(lines), "digest": hashlib.sha256(text.encode()).hexdigest(), "list": "loaded-modules.sha256"}




from models.tt_dit.utils.test import ring_params  # noqa: E402

CASES = [  # name in the saved file, file, samples, role
    ("randn60800", "edge", 60800, "parity"),
    ("randn60801", "edge", 60801, "parity"),
    ("randn800", "par", 800, "short control (1 hop; passed before)"),
    ("voice.wav", "par", 204000, "real voice control"),
    ("randn60000", "edge", 60000, "short control (75 hops; passed before)"),
]
SERVING = {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}


def cmp(a, b, td):  # equality over the rows both have on the time dim
    n = min(a.shape[td], b.shape[td])
    a, b = a.narrow(td, 0, n), b.narrow(td, 0, n)
    if a.shape != b.shape:
        return {"equal": False, "shapes": [list(a.shape), list(b.shape)]}
    ne = a != b
    row = {"equal": not bool(ne.any()), "rows": int(n), "values": int(ne.numel())}
    if not row["equal"]:
        bad = ne.movedim(td, 0).reshape(n, -1).any(dim=1).nonzero().flatten().tolist()
        row.update(values_differing=int(ne.sum()), max_abs=float((a.double() - b.double()).abs().max()),
                   rows_differing=bad[:24], nan=int(torch.isnan(a).sum() + torch.isnan(b).sum()))
    return row


def describe(config):  # a matmul configuration as plain values
    if config is None:
        return None
    out = {"type": type(config).__name__}
    for k in ("M_block_size", "K_block_size", "N_block_size", "subblock_h", "subblock_w", "in0_block_w",
              "out_subblock_h", "out_subblock_w", "per_core_M", "per_core_N", "out_block_h", "out_block_w",
              "fuse_batch", "mcast_in0"):
        if hasattr(config, k):
            out[k] = int(getattr(config, k))
    grid = getattr(config, "compute_with_storage_grid_size", None)
    if grid is not None:
        out["grid"] = [int(grid.x), int(grid.y)]
    out["repr"] = repr(config)[:300]
    return out


@pytest.mark.parametrize(("mesh_device", "device_params"), [pytest.param((4, 8), SERVING, id="4x8_serving")],
                         indirect=["mesh_device", "device_params"])
def test_t1909proj(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: STOP.append(1))
    torch.set_num_threads(16)
    saved = {k: torch.load(p, map_location="cpu") for k, p in IN.items()}
    log = ROOT / "loc.jsonl"
    done = {json.loads(line).get("case") for line in log.read_text().splitlines() if '"kind": "case_done"' in line}

    t0 = time.time()
    pipeline = d.pf.MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=d.weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
        dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=d.FLASH)
    enc = pipeline._prepare_audio_encoder()
    pc = enc.encoder.parallel_config
    factor = pc.factor if pc is not None else 1
    entries = mesh_device.num_program_cache_entries
    block = enc.pre_block
    committed = block.proj_matmul_config
    split = enc.stereo_split_axis is not None and not ttnn.using_distributed_env()
    stride = tuple(mesh_device.shape)[1] if enc.stereo_split_axis == 0 else 1
    put({"kind": "load", "sha": os.environ.get("T1809_SHA"), "job": os.environ.get("T1809_JOB"), "t_factor": factor,
         "audio_t_shard": bool(pipeline.audio_t_shard), "pad_samples": enc.pad_samples, "split_mode": enc.split_mode,
         "pipeline": type(pipeline).__name__, "encoder_is_hashed_module": sys.modules[type(enc).__module__] is enc_mod,
         "dtype": str(getattr(enc, "dtype", None)), "stereo_split_axis": enc.stereo_split_axis,
         "distributed_env": bool(ttnn.using_distributed_env()), "mesh": list(tuple(mesh_device.shape)),
         "device_params": {k: str(v) for k, v in SERVING.items()},
         "device_params_note": "serving's: ring, no router config (the fabric's default payload, 4352 B), "
                               "l1_small 32768, trace region 640 MiB",
         "core_grid": [int(mesh_device.compute_with_storage_grid_size().x),
                       int(mesh_device.compute_with_storage_grid_size().y)],
         "committed_config": describe(committed), "proj_weight_padded": list(block.proj.weight.data.padded_shape),
         "load_s": round(time.time() - t0, 1), "programs": entries(), "loaded_modules": loaded_modules(),
         "native_libs_after_load": native_libs(), "cases_done_before": sorted(done)})
    assert enc.pad_samples == PAD and factor == 1 and sys.modules[type(enc).__module__] is enc_mod
    assert isinstance(committed, ttnn.MinimalMatmulConfig)

    def left():
        return (DEADLINE - time.time()) if DEADLINE else 9999.0

    def encode(x, hops, pad, config):  # one encode; the projection is read per channel, its op and program recorded
        seen, out = [], {}
        real = {"linear": ttnn.linear, "minimal_matmul": ttnn.experimental.minimal_matmul}
        orig = block.proj.forward

        def op(name):
            def run(*a, **k):
                t = k.get("input_tensor", a[0] if a else None)
                c0 = entries()
                res = real[name](*a, **k)
                seen.append({"op": name, "padded_in": [int(v) for v in t.padded_shape],
                             "logical_in": [int(v) for v in t.shape], "dtype": str(t.dtype).split(".")[-1],
                             "config": describe(k.get("config", k.get("program_config"))),
                             "new_programs": entries() - c0})
                return res
            return run

        def proj(*a, **k):
            ttnn.linear, ttnn.experimental.minimal_matmul = op("linear"), op("minimal_matmul")
            try:
                res = orig(*a, **k)
            finally:
                ttnn.linear, ttnn.experimental.minimal_matmul = real["linear"], real["minimal_matmul"]
            shards = ttnn.get_device_tensors(res)
            local = None if split else ttnn.to_torch(shards[0]).float()
            for ch in (0, 1):
                full = ttnn.to_torch(shards[ch * stride]).float() if split else local[ch:ch + 1]
                out[ch] = full[:, :hops].clone()
            out["shape"] = [int(v) for v in res.shape]
            return res

        block.proj_matmul_config = config
        enc.pad_samples = pad
        object.__setattr__(block.proj, "forward", proj)
        try:
            t1, c0 = time.time(), entries()
            mean, logs = enc(x)
            return {"mean": mean.float().clone(), "logs": logs.float().clone(), "proj": out, "ops": seen,
                    "encode_s": round(time.time() - t1, 3), "new_programs": entries() - c0}
        finally:
            block.proj.__dict__.pop("forward", None)
            enc.pad_samples = PAD
            block.proj_matmul_config = committed

    def pair(a, b):  # the projection, mean and log-variance of two encodes, per channel
        row = {}
        for ch in (0, 1):
            row[f"proj_ch{ch}"] = cmp(a["proj"][ch], b["proj"][ch], 1)
            row[f"mean_ch{ch}"] = cmp(a["mean"][ch:ch + 1], b["mean"][ch:ch + 1], 2)
            row[f"logs_ch{ch}"] = cmp(a["logs"][ch:ch + 1], b["logs"][ch:ch + 1], 2)
        row["all_equal"] = all(v["equal"] for v in row.values())
        return row

    def against(run, mean, logs):  # one encode against saved bytes (mean and log-variance only: no saved projection)
        row = {}
        for ch in (0, 1):
            row[f"mean_ch{ch}"] = cmp(run["mean"][ch:ch + 1], mean[ch:ch + 1].float(), 2)
            row[f"logs_ch{ch}"] = cmp(run["logs"][ch:ch + 1], logs[ch:ch + 1].float(), 2)
        row["all_equal"] = all(v["equal"] for v in row.values())
        return row

    need = 60.0
    try:
        for name, src, samples, role in CASES:
            if name in done:
                continue
            if STOP or left() < need:
                put({"kind": "note", "case": name, "skipped": "stop" if STOP else f"{left():.0f} s to the deadline"})
                STOP.append(1)
                break
            t1 = time.time()
            k = saved[src][name]
            x = k["x"]
            hops = x.shape[-1] // HOP
            assert x.shape[-1] % HOP == 0 and hops == -(-samples // HOP), (name, tuple(x.shape))
            put({"kind": "input", "case": name, "role": role, "samples": samples, "shape": list(x.shape),
                 "own_hops": hops, "sha256": sha_tensor(x), "file": str(IN[src]),
                 "saved": {n: sha_tensor(k[n].float()) for n in ("a_mean", "a_logs", "b_mean", "b_logs")}})
            runs = {}
            for tag, pad, config in (("A_before", PAD, None), ("B_before", 0, None),
                                     ("A_after", PAD, committed), ("B_after", 0, committed)):
                r = runs[tag] = encode(x, hops, pad, config)
                put({"kind": "run", "case": name, "run": tag, "arm": tag[0], "when": tag[2:], "encode_s": r["encode_s"],
                     "new_programs": r["new_programs"], "proj_ops": r["ops"], "proj_out": r["proj"]["shape"],
                     "proj_sha256": [sha_tensor(r["proj"][0]), sha_tensor(r["proj"][1])],
                     "mean_shape": list(r["mean"].shape), "mean_sha256": sha_tensor(r["mean"]),
                     "logs_sha256": sha_tensor(r["logs"])})
            put({"kind": "ab", "case": name, "when": "after", **pair(runs["A_after"], runs["B_after"])})
            put({"kind": "ab", "case": name, "when": "before", **pair(runs["A_before"], runs["B_before"])})
            put({"kind": "own", "case": name, "arm": "A", "what": "after against before",
                 **pair(runs["A_after"], runs["A_before"])})
            put({"kind": "own", "case": name, "arm": "B", "what": "after against before",
                 **pair(runs["B_after"], runs["B_before"])})
            for tag in runs:
                arm = tag[0].lower()
                put({"kind": "saved", "case": name, "run": tag, "against": f"task 1892's {arm}_mean and {arm}_logs",
                     **against(runs[tag], k[f"{arm}_mean"], k[f"{arm}_logs"])})
            put({"kind": "saved", "case": name, "run": "B_after", "against": "task 1892's a_mean and a_logs",
                 **against(runs["B_after"], k["a_mean"], k["a_logs"])})
            torch.save({t: {"proj": [r["proj"][0], r["proj"][1]], "mean": r["mean"], "logs": r["logs"]}
                        for t, r in runs.items()}, ROOT / f"{name}.pt")
            need = max(need, 1.5 * (time.time() - t1))
            put({"kind": "case_done", "case": name, "case_s": round(time.time() - t1, 1), "left_s": round(left())})
    except Exception as exc:  # noqa: BLE001
        put({"kind": "error", "where": "encodes", "error": repr(exc)[:600]})
        (ROOT / "failed").write_text(repr(exc)[:600] + "\n")
        raise
    end = []
    for p in _cache_dirs:
        row, text = dir_digest(p)
        (ROOT / f"cache-{p.name}.after.sha256").write_text(text)
        end.append(row)
    put({"kind": "prov_end", "device_cache": end,
         "device_cache_unchanged": [r["digest"] for r in end] == [r["digest"] for r in _cache],
         "native_libs": native_libs(), "programs": entries(), "wall_s": round(time.time() - T_IMPORT, 1)})
    if STOP:
        (ROOT / "stopped").write_text("stopped before every case was done\n")
        pytest.exit("T1909 stops on time", returncode=7)
    (ROOT / "done").write_text("proj\n")
