# Task 1902: where in the device voice encoder the fixed shape (604 hops) first differs from the encode at own length,
# for the saved 60800-sample case (randn60800) with the encoder on one chip per stereo channel
# (MINIMAX_H3_AUDIO_T_SHARD=0). Diagnosis only: encoder only, no decode, no change of the tree.
#
# The module's own forward runs unchanged. Taps read each layer's output from the device right after the op:
#   - the module's `_zero_tail` (the tail mask) and `_snake_row_major` are wrapped: post-mask values and Snake outputs;
#   - an instance `forward` wrapper on each conv, residual unit (its output is the residual sum), encoder block,
#     strided conv (the downsample, before its mask), the parts of pre_block, mean_proj and logs_proj;
#   - `ttnn.transformer.scaled_dot_product_attention` is wrapped: q, k, v and the attention output.
# Arm A is the fixed shape (pad_samples = 604 hops), arm B the own length (pad_samples = 0). Of arm A's long tensors
# only the own-length rows and K more are kept; the tail's max and its count of non-zero rows are in the row.
#
# Rows go to <root>/loc.jsonl: prov (written before the device opens), load, plain (the unhooked encodes against the
# saved bytes of task 1892), cap (one per tap), cmp (A against B per tap and stereo channel), first, tensor (file and
# sha256 per saved tensor), prov_end. Tensors go to <root>/t/<arm>/.
# Env: as tt-project/t1886/drive1886par.py, plus T1902_IN (the saved case) and MINIMAX_H3_AUDIO_T_SHARD=0.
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
    raise RuntimeError(f"T1902 refused: not this job's env: {_bad}")

N = 60800
CASE = f"randn{N}"
K = 64  # rows kept past the own length in arm A
CUT = 4_000_000  # arm A tensors with more values than this are cut to own + K rows
ROOT = Path(os.environ["T1809_ROOT"])
IN_PT = Path(os.environ["T1902_IN"])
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
(ROOT / "loc.jsonl").unlink(missing_ok=True)
_vae = MODEL / "audio_vae"
_cache_root = Path(os.environ["TT_DIT_CACHE_DIR"]) / "minimax-h3"
_cache_dirs = sorted(p for p in _cache_root.glob("audio_encoder*") if p.is_dir())
_cache = []
for _p in _cache_dirs:
    _row, _text = dir_digest(_p)
    (ROOT / f"cache-{_p.name}.before.sha256").write_text(_text)
    _cache.append(_row)
PROV = {
    "kind": "prov", "at": "before the device opens", "unix": round(T_IMPORT, 1), "case": CASE,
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
    "input": {"path": str(IN_PT), "sha256": sha_file(IN_PT)},
    "driver": {"path": str(Path(__file__).resolve()), "sha256": sha_file(__file__)},
    "base_driver": {"path": os.environ["T1870_BASE"], "sha256": sha_file(os.environ["T1870_BASE"])},
    "interpreter": {"executable": sys.executable, "real": os.path.realpath(sys.executable),
                    "sha256": sha_file(os.path.realpath(sys.executable)), "version": sys.version.split()[0]},
    "argv": sys.argv,
    "versions": {n: version(n) for n in ("torch", "numpy", "safetensors", "pytest")},
    "env": {k: os.environ.get(k) for k in ("TT_METAL_HOME", "TT_METAL_KERNEL_PATH", "PYTHONPATH", "LD_LIBRARY_PATH",
                                           "TT_METAL_CACHE", "TT_DIT_CACHE_DIR", "MINIMAX_H3_MODEL_PATH",
                                           "MINIMAX_H3_AUDIO_T_SHARD", "MINIMAX_H3_FLASH_PATH",
                                           "MINIMAX_H3_DYNAMIC_LENGTH", "T1902_SUMS")},
}
_commit = Path(os.environ.get("TT_METAL_KERNEL_PATH", "")) / "COMMIT"
PROV["tree_commit_file"] = _commit.read_text().strip() if _commit.is_file() else None
_sums = os.environ.get("T1902_SUMS")
PROV["tree_sums"] = {"path": _sums, "sha256": sha_file(_sums)} if _sums and os.path.isfile(_sums) else None

_spec = importlib.util.spec_from_file_location("drive1808_base", os.environ["T1870_BASE"])
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)  # its own asserts raise here, before the device opens
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttnn  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from models.tt_dit.layers import audio_ops  # noqa: E402
from models.tt_dit.models.audio_vae.minimax_h3 import encoder_minimax_h3_audio as enc_mod  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import references  # noqa: E402

HOP = references.MINIMAX_H3_AUDIO_HOP
PAD_HOPS = references.MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS
PAD = PAD_HOPS * HOP
OWN_HOPS = N // HOP
DEADLINE = float(os.environ.get("T1809_DEADLINE", "0") or 0)

PROV["modules"] = {
    name: {"file": m.__file__, "real": os.path.realpath(m.__file__), "sha256": sha_file(m.__file__)}
    for name, m in (("encoder", enc_mod), ("audio_ops", audio_ops), ("references", references), ("ttnn", ttnn),
                    ("flash_pipeline", d.pf))}
_authors = Path(__file__).resolve().parent / "vae_audio_mod.py"
PROV["authors_module"] = {"file": str(_authors), "sha256": sha_file(_authors)} if _authors.is_file() else None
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


def lineage(cache_dir, state):  # best effort: the cache's bias tensors against the source weights, bit for bit
    row = {"kind": "lineage", "cache": str(cache_dir), "what": "cache *.bias.tensorbin against the safetensors key of "
           "the same name (or the one key that ends with it); padding past the source length must be zero"}
    equal, differ, unmatched, errors, examples = 0, 0, 0, 0, []
    for p in sorted(Path(cache_dir).rglob("*.bias.tensorbin")):
        stem = p.name[: -len(".tensorbin")]
        keys = [k for k in state if k == stem or k.endswith("." + stem)]
        if len(keys) != 1:
            unmatched += 1
            continue
        try:
            t = ttnn.load_tensor(str(p))
            try:
                shards = ttnn.get_device_tensors(t)
            except Exception:  # noqa: BLE001
                shards = [t]
            v = ttnn.to_torch(shards[0]).float().flatten()
            ref = state[keys[0]].float().flatten()
            ok = len(v) >= len(ref) and bool(torch.equal(v[: len(ref)], ref)) and not bool(v[len(ref):].any())
            equal, differ = equal + ok, differ + (not ok)
            if not ok and len(examples) < 4:
                examples.append({"file": p.name, "key": keys[0], "cache_len": len(v), "source_len": len(ref),
                                 "max_abs": float((v[: len(ref)] - ref).abs().max()) if len(v) >= len(ref) else None})
        except Exception as exc:  # noqa: BLE001
            errors += 1
            if len(examples) < 4:
                examples.append({"file": p.name, "error": repr(exc)[:160]})
    row.update(bias_files_equal=equal, differing=differ, no_single_source_key=unmatched, errors=errors, examples=examples)
    return row


class Tap:
    def __init__(self, enc, mesh_device, arm, soft_s, hard_s):
        self.enc, self.arm, self.soft_s, self.hard_s = enc, arm, soft_s, hard_s
        self.split = enc.stereo_split_axis is not None and not ttnn.using_distributed_env()
        self.stride = tuple(mesh_device.shape)[1] if enc.stereo_split_axis == 0 else 1
        self.store, self.order, self.rows, self.undo = {}, [], [], []
        self.read_s, self.skip0, self.skip_inner, self.last = 0.0, False, False, "input"

    def cap(self, name, tensor, inner=False, mask=False, extra=None):
        if not mask:
            self.last = name
        if STOP or (inner and self.skip_inner):
            self.rows.append({"kind": "cap", "arm": self.arm, "name": name,
                              "skipped": "stop" if STOP else "inner tap, over the time guard"})
            return
        t0 = time.time()
        rec = {"kind": "cap", "arm": self.arm, "i": len(self.order), "name": name}
        try:
            shards = ttnn.get_device_tensors(tensor)
            rec.update(shape=[int(v) for v in tensor.shape], dtype=str(tensor.dtype).split(".")[-1],
                       layout=str(tensor.layout).split(".")[-1], shards=len(shards), **(extra or {}))
            kept, local = {}, None
            for ch in (1,) if self.skip0 else (1, 0):
                if self.split:
                    full = ttnn.to_torch(shards[ch * self.stride]).float()
                else:
                    local = ttnn.to_torch(shards[0]).float() if local is None else local
                    full = local[ch:ch + 1]
                if self.arm == "A" and full.dim() == 3 and full.shape[1] >= PAD_HOPS and full.shape[1] % PAD_HOPS == 0:
                    own = full.shape[1] * OWN_HOPS // PAD_HOPS
                    tail = full[:, own:]
                    rec["own_rows"] = own
                    rec[f"ch{ch}_tail"] = {"rows": int(tail.shape[1]), "max_abs": float(tail.abs().max()),
                                           "rows_nonzero": int((tail != 0).any(dim=-1).sum())}
                    if full.numel() > CUT:
                        full = full[:, :own + K]
                kept[ch] = full.clone()
            rec["kept"] = list(kept[1].shape)
            self.store[name] = kept
            self.order.append(name)
        except Exception as exc:  # noqa: BLE001 (a tap that cannot read must not stop the encode)
            rec["error"] = repr(exc)[:300]
        self.read_s += time.time() - t0
        rec["read_s"] = round(time.time() - t0, 3)
        if self.read_s > self.soft_s and not self.skip0:
            self.skip0 = True
            rec["note"] = f"over {self.soft_s:.0f} s of reads: stereo channel 0 is not read from here on"
        if self.read_s > self.hard_s and not self.skip_inner:
            self.skip_inner = True
            rec["note2"] = f"over {self.hard_s:.0f} s of reads: the taps inside residual units are not read from here on"
        self.rows.append(rec)

    def hook(self, inst, name, inner=False, also_input=None):
        orig = inst.forward

        def wrapper(*a, **k):
            if also_input:
                self.cap(also_input, a[0])
            out = orig(*a, **k)
            self.cap(name, out, inner=inner)
            return out

        object.__setattr__(inst, "forward", wrapper)
        self.undo.append(lambda: inst.__dict__.pop("forward", None))

    def install(self):
        enc, notes, snakes = self.enc, [], {}
        blocks = list(enc.encoder.block)
        self.hook(blocks[0], "c0")
        for bi, blk in enumerate(blocks[1:-2], start=1):
            parts = list(blk.block)
            for ri, unit in enumerate(parts[:3]):
                u = list(unit.block)
                snakes[id(u[0])] = (f"b{bi}.r{ri}.snake0", True)
                self.hook(u[1], f"b{bi}.r{ri}.dconv", inner=True)
                snakes[id(u[2])] = (f"b{bi}.r{ri}.snake1", True)
                self.hook(u[3], f"b{bi}.r{ri}.conv1", inner=True)
                self.hook(unit, f"b{bi}.r{ri}.sum")
            snakes[id(parts[3])] = (f"b{bi}.snake", False)
            self.hook(parts[4], f"b{bi}.down")
            self.hook(blk, f"b{bi}.out")
        snakes[id(blocks[-2])] = ("t.snake", False)
        self.hook(blocks[-1], "t.conv")
        pre = enc.pre_block
        self.hook(pre.norm1, "p.norm1")
        self.hook(pre.attn.qkv, "p.attn.qkv")
        self.hook(pre.attn.proj, "p.attn.proj", also_input="p.attn.pooled")
        self.hook(pre.attn, "p.attn")
        self.hook(pre.norm3, "p.norm3")
        self.hook(pre.proj, "p.proj")
        self.hook(pre.norm2, "p.norm2", also_input="p.hidden")
        self.hook(pre.mlp.norm, "p.mlp.norm")
        self.hook(pre.mlp.w0, "p.mlp.w0")
        self.hook(pre.mlp.w1, "p.mlp.w1")
        self.hook(pre.mlp.w2, "p.mlp.w2")
        self.hook(pre, "p.out")
        self.hook(enc.mean_proj, "mean")
        self.hook(enc.logs_proj, "logs")

        zero0, snake0 = enc_mod._zero_tail, enc_mod._snake_row_major

        def zero_tail(*a, **k):
            out = zero0(*a, **k)
            rows = a[1] if len(a) > 1 else k.get("tail_rows")
            if rows and rows > 0:
                self.cap(f"{self.last}:masked", out, mask=True, extra={"tail_rows": int(rows), "pre_mask": self.last})
            return out

        def snake_row_major(snake, x):
            out = snake0(snake, x)
            name, inner = snakes.get(id(snake), (f"snake?{len(self.order)}", True))
            self.cap(name, out, inner=inner)
            return out

        enc_mod._zero_tail, enc_mod._snake_row_major = zero_tail, snake_row_major
        self.undo.append(lambda: (setattr(enc_mod, "_zero_tail", zero0), setattr(enc_mod, "_snake_row_major", snake0)))
        try:
            sdpa0 = ttnn.transformer.scaled_dot_product_attention

            def sdpa(q, k_, v, *a, **k):
                for nm, t in (("p.attn.q", q), ("p.attn.k", k_), ("p.attn.v", v)):
                    self.cap(nm, t)
                out = sdpa0(q, k_, v, *a, **k)
                self.cap("p.attn.sdpa", out, extra={"sdpa_kwargs": {kk: repr(vv)[:40] for kk, vv in k.items()}})
                return out

            ttnn.transformer.scaled_dot_product_attention = sdpa
            self.undo.append(lambda: setattr(ttnn.transformer, "scaled_dot_product_attention", sdpa0))
        except Exception as exc:  # noqa: BLE001
            notes.append(f"the attention op is not tapped: {exc!r}"[:200])
        return notes

    def remove(self):
        for fn in reversed(self.undo):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                print("LOC undo", repr(exc)[:200], flush=True)
        self.undo = []


def compare(a, b):  # a: arm A (own rows first, maybe more), b: arm B at own length
    td = 1 if b.dim() == 3 else 2
    n = b.shape[td]
    if a.dim() != b.dim() or a.shape[td] < n:
        return {"shapes": [list(a.shape), list(b.shape)]}
    own = a.narrow(td, 0, n)
    if own.shape != b.shape:
        return {"shapes": [list(a.shape), list(b.shape)]}
    row = {"equal": bool(torch.equal(own, b)), "rows": int(n)}
    if not row["equal"]:
        ne = own != b
        bad = ne.movedim(td, 0).reshape(n, -1).any(dim=1).nonzero().flatten().tolist()
        diff = (own.double() - b.double()).abs()
        row.update(max_abs=float(diff.max()), ref_max_abs=float(b.abs().max()), rows_differing=len(bad),
                   first_rows=bad[:24], last_row=bad[-1], values_differing=int(ne.sum()), values=int(ne.numel()),
                   nan=int(torch.isnan(own).sum() + torch.isnan(b).sum()))
    return row


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1902loc(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: STOP.append(1))
    torch.set_num_threads(16)
    saved = torch.load(IN_PT, map_location="cpu")
    wave = torch.randn(2, N, generator=torch.Generator().manual_seed(1886 + N)) * 0.1
    x = wave[:, None].contiguous()
    same_x = bool(torch.equal(saved["x"], x))
    put({"kind": "input", "case": CASE, "samples": N, "shape": list(x.shape), "sha256": sha_tensor(x),
         "saved_sha256": sha_tensor(saved["x"]), "equal_to_saved": same_x,
         "saved": {k: {"shape": list(saved[k].shape), "sha256": sha_tensor(saved[k].float())}
                   for k in ("a_mean", "a_logs", "b_mean", "b_logs") if k in saved}})
    assert same_x, "the saved input is not the generator's"
    x = saved["x"]

    t0 = time.time()
    pipeline = d.pf.MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=d.weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
        dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=d.FLASH)
    enc = pipeline._prepare_audio_encoder()
    trunk = enc.encoder
    pc = trunk.parallel_config
    factor = pc.factor if pc is not None else 1
    entries = mesh_device.num_program_cache_entries
    put({"kind": "load", "sha": os.environ.get("T1809_SHA"), "job": os.environ.get("T1809_JOB"), "t_factor": factor,
         "audio_t_shard": bool(pipeline.audio_t_shard), "pad_samples": enc.pad_samples, "split_mode": enc.split_mode,
         "pad_policy": pipeline._reference_audio_pad_to_max_duration, "pipeline": type(pipeline).__name__,
         "encoder": type(enc).__module__, "encoder_is_hashed_module": sys.modules[type(enc).__module__] is enc_mod,
         "dtype": str(getattr(enc, "dtype", None)), "stereo_split_axis": enc.stereo_split_axis,
         "distributed_env": bool(ttnn.using_distributed_env()), "mesh": list(tuple(mesh_device.shape)),
         "trunk_layers": [type(m).__name__ for m in trunk.block], "load_s": round(time.time() - t0, 1),
         "programs": entries(), "loaded_modules": loaded_modules(), "native_libs_after_load": native_libs()})
    assert enc.pad_samples == PAD and factor == 1 and sys.modules[type(enc).__module__] is enc_mod

    def encode(pad):
        enc.pad_samples = pad
        try:
            t1, c0 = time.time(), entries()
            mean, logs = enc(x)
            return mean.float().clone(), logs.float().clone(), round(time.time() - t1, 3), entries() - c0
        finally:
            enc.pad_samples = PAD

    def left():
        return (DEADLINE - time.time()) if DEADLINE else 9999.0

    out = {}

    def plain(tag, pad, ref_mean, ref_logs, against):
        mean, logs, secs, new = encode(pad)
        out[tag] = (mean, logs)
        put({"kind": "plain", "run": tag, "arm": "A" if pad else "B", "encode_s": secs, "new_programs": new,
             "shape": list(mean.shape), "mean_sha256": sha_tensor(mean), "logs_sha256": sha_tensor(logs),
             "against": against, "ref_shape": list(ref_mean.shape),
             "mean_equal": bool(torch.equal(mean, ref_mean.float())),
             "logs_equal": bool(torch.equal(logs, ref_logs.float())),
             "mean_max_abs": float((mean - ref_mean.float()).abs().max()) if mean.shape == ref_mean.shape else None,
             "logs_max_abs": float((logs - ref_logs.float()).abs().max()) if logs.shape == ref_logs.shape else None,
             "left_s": round(left())})

    def hooked(arm, pad, soft_s, hard_s):
        tap = Tap(enc, mesh_device, arm, soft_s, hard_s)
        notes = tap.install()
        try:
            mean, logs, secs, new = encode(pad)
        finally:
            tap.remove()
            for row in tap.rows:
                put(row)
        ref = out["A1" if arm == "A" else "B1"]
        put({"kind": "hooked", "arm": arm, "encode_s": secs, "read_s": round(tap.read_s, 1), "new_programs": new,
             "taps": len(tap.order), "notes": notes, "channel0_dropped": tap.skip0, "inner_dropped": tap.skip_inner,
             "mean_sha256": sha_tensor(mean), "logs_sha256": sha_tensor(logs),
             "mean_equal_to_plain": bool(torch.equal(mean, ref[0])), "logs_equal_to_plain": bool(torch.equal(logs, ref[1])),
             "left_s": round(left())})
        out["h" + arm] = (mean, logs)
        return tap

    def save(tap):
        folder = ROOT / "t" / tap.arm
        folder.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(tap.order):
            file = folder / f"{i:03d}-{name.replace(':', '+')}.pt"
            torch.save({f"ch{ch}": t for ch, t in tap.store[name].items()}, str(file) + ".tmp")
            os.replace(str(file) + ".tmp", file)
            put({"kind": "tensor", "arm": tap.arm, "i": i, "name": name, "file": str(file.relative_to(ROOT)),
                 "file_sha256": sha_file(file), "dtype": "float32",
                 **{f"ch{ch}": {"shape": list(t.shape), "sha256": sha_tensor(t)} for ch, t in tap.store[name].items()}})

    taps = {}
    try:
        plain("A1", PAD, saved["a_mean"], saved["a_logs"], "task 1892's saved fixed-shape encode (edge0a)")
        plain("B1", 0, saved["b_mean"], saved["b_logs"], "task 1892's saved own-length encode (edge0a)")
        a, b = out["A1"], out["B1"]
        ne = (a[0] != b[0]) | (a[1] != b[1])
        put({"kind": "ab", "equal": not bool(ne.any()),
             "channels_differing": sorted({int(v) for v in ne.nonzero()[:, 0].tolist()}),
             "time_rows_differing": sorted({int(v) for v in ne.nonzero()[:, 2].tolist()}),
             "mean_max_abs": float((a[0] - b[0]).abs().max()), "logs_max_abs": float((a[1] - b[1]).abs().max())})
        if not STOP:
            taps["B"] = hooked("B", 0, 9999.0, 9999.0)
        if not STOP and left() > 150:
            avail = min(left() - 70, 400.0)
            taps["A"] = hooked("A", PAD, 0.55 * avail, 0.8 * avail)
        elif not STOP:
            put({"kind": "note", "hooked_A": f"skipped: {left():.0f} s to the deadline"})
        if not STOP and left() > 25:
            plain("A2", PAD, a[0], a[1], "this job's first fixed-shape encode")
            plain("B2", 0, b[0], b[1], "this job's first own-length encode")
    except Exception as exc:  # noqa: BLE001
        put({"kind": "error", "where": "encodes", "error": repr(exc)[:600]})
        (ROOT / "failed").write_text(repr(exc)[:600] + "\n")
        raise
    finally:
        for tap in taps.values():
            tap.remove()

    # --- A against B, tap by tap in the order arm A ran them
    first = {0: None, 1: None}
    differing = {0: [], 1: []}
    last_equal = {0: None, 1: None}
    if "A" in taps and "B" in taps:
        ta, tb = taps["A"], taps["B"]
        for i, name in enumerate(ta.order):
            base = name.split(":")[0]
            row = {"kind": "cmp", "i": i, "name": name, "against_b": base if base in tb.store else None}
            if base not in tb.store:
                put(row)
                continue
            for ch in (1, 0):
                if ch not in ta.store[name] or ch not in tb.store[base]:
                    continue
                c = compare(ta.store[name][ch], tb.store[base][ch])
                row[f"ch{ch}"] = c
                if c.get("equal") is False or "shapes" in c:
                    differing[ch].append(name)
                    first[ch] = first[ch] or name
                elif first[ch] is None:
                    last_equal[ch] = name
                if name.endswith(":masked") and base in ta.store and ch in ta.store[base]:
                    pre, post = ta.store[base][ch], ta.store[name][ch]
                    own = tb.store[base][ch].shape[1]
                    row[f"ch{ch}_mask_keeps_own_rows"] = bool(torch.equal(pre[:, :own], post[:, :own]))
            put(row)
        put({"kind": "first", "case": CASE, "taps_a": len(ta.order), "taps_b": len(tb.order),
             "only_in_b": [n for n in tb.order if n not in ta.store][:20],
             "ch1_first_differing": first[1], "ch1_last_equal_before": last_equal[1], "ch1_differing": differing[1],
             "ch0_first_differing": first[0], "ch0_last_equal_before": last_equal[0], "ch0_differing": differing[0],
             "order": ta.order})
    for tap in taps.values():
        if STOP:
            break
        save(tap)
    if not STOP and left() > 20:
        try:
            state = load_file(str(_vae / "diffusion_pytorch_model.safetensors"))
            for p in _cache_dirs:
                put(lineage(p, state))
            del state
        except Exception as exc:  # noqa: BLE001
            put({"kind": "lineage", "error": repr(exc)[:300]})
    end = []
    for p in _cache_dirs:
        row, text = dir_digest(p)
        (ROOT / f"cache-{p.name}.after.sha256").write_text(text)
        end.append(row)
    put({"kind": "prov_end", "device_cache": end,
         "device_cache_unchanged": [r["digest"] for r in end] == [r["digest"] for r in _cache],
         "native_libs": native_libs(), "programs": entries(), "wall_s": round(time.time() - T_IMPORT, 1)})
    if STOP:
        (ROOT / "stopped").write_text("SIGTERM\n")
        pytest.exit("T1902 stops on SIGTERM", returncode=7)
    (ROOT / "done").write_text("loc\n")
