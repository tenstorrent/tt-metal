"""t1908: one clip per process in a named set-up, with block 0's first norm of forward 0 dumped on every chip.

Set-ups (T1908_SETUP): `lazy` loads the transformer and renders; `first` warms the audio decode and captures
its traces before the first forward (as a serving load that skips its warm renders); `tabfirst` allocates the
AdaLN tables before that capture (the fix direction). The dump: the norm's input, weight, bias, tile map and
output on all chips, the AdaLN chain before it (time embedding, projection, tables, gathers), the program cache
count around the call. Requests (T1908_REQ): `voice` (voice + first + last), `fl` (first + last), `text`.
"""

import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.pipelines.minimax_h3.references import pad_waveform_to_max_duration, prepare_references
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1908_ROOT"])
IN = Path(os.environ["T1908_IN"])
LORA = os.environ["T1908_LORA"]
ARM = os.environ["T1908_ARM"]
SETUP = os.environ.get("T1908_SETUP", "lazy")
REQ = os.environ.get("T1908_REQ", "voice")
MODEL = os.environ.get("T1908_MODEL", "lx")  # lx: Turbo pipeline + adapter | flash
# voice: task ref2va, voice + first + last as references. fl, text: task t2va as served (image= / last_image=, or none).
# a44: task 1524's arm lxr-fl (ref2va, first + last anchors, seed 44, noise by name), the request of task 1542's
# float32 CPU run with the authors' code; the rows handed to the two decodes are saved.
TASK = os.environ.get("T1908_TASK") or ("ref2va" if REQ in ("voice", "a44") else "t2va")
FLASH = os.environ.get("T1908_FLASH")
TRACE = os.environ.get("T1908_TRACE", "0") == "1"  # trace_denoise=True (serving leaves it off on the 4x8)
DUMP = os.environ.get("T1908_DUMP", "1") == "1" and not TRACE  # no tensor reads inside a trace capture
BIG = os.environ.get("T1908_BIG", "1") == "1"  # the norm's full input and output on every chip
FRAMES, H, W = int(os.environ.get("T1908_FRAMES") or 243), 768, 1344
OUT = ROOT / ARM


def _append(row):
    row = {
        "arm": ARM,
        "setup": SETUP,
        "req": REQ,
        "model": MODEL,
        "task": TASK,
        "trace": TRACE,
        "mesh": os.environ.get("T1908_MESH", "tree"),
        **row,
    }
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1908 ROW " + json.dumps(row)[:600])


def _attrs(x):
    out = {}
    for name, get in (
        ("shape", lambda: [int(d) for d in x.shape]),
        ("dtype", lambda: str(x.dtype).split(".")[-1]),
        ("layout", lambda: str(x.layout).split(".")[-1]),
        ("storage", lambda: str(x.storage_type()).split(".")[-1]),
        ("mem", lambda: str(x.memory_config())[:160]),
        ("addr", lambda: int(x.buffer_address())),
    ):
        try:
            out[name] = get()
        except Exception as exc:  # noqa: BLE001
            out[name] = f"unread:{type(exc).__name__}"
    return out


class _Rec:
    """Per-chip dumps: <name>.npy holds [chips, ...] (bf16 as its int16 bits), points.jsonl one row a dump."""

    def __init__(self, dev):
        self.dev, self.n, self.done, self.spent = dev, 0, False, 0.0
        OUT.mkdir(parents=True, exist_ok=True)

    def pc(self):
        try:
            return int(self.dev.num_program_cache_entries())
        except Exception:  # noqa: BLE001
            return None

    def put(self, name, x, save=True):
        t0 = time.perf_counter()
        row = {"i": self.n, "at": name, "pc": self.pc()}
        self.n += 1
        try:
            if isinstance(x, ttnn.Tensor):
                row.update(_attrs(x))
                parts = [ttnn.to_torch(p).detach().cpu().contiguous() for p in ttnn.get_device_tensors(x)]
            elif x is None:
                row["none"] = True
                parts = []
            else:
                parts = [torch.as_tensor(x).detach().cpu().contiguous()]
                row.update(shape=list(parts[0].shape), dtype=str(parts[0].dtype), host=True)
            raws = [t.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else t.numpy() for t in parts]
            row["tdtype"] = str(parts[0].dtype) if parts else None
            row["dev"] = [hashlib.blake2b(np.ascontiguousarray(r), digest_size=4).hexdigest() for r in raws]
            row["ndev"] = len(raws)
            if save and raws:
                np.save(OUT / f"{name}.npy", np.stack(raws))
        except Exception as exc:  # noqa: BLE001 (a point that cannot be read is named; the clip goes on)
            row["unread"] = f"{type(exc).__name__}:{str(exc)[:160]}"
        row["s"] = round(time.perf_counter() - t0, 3)
        self.spent += row["s"]
        with open(OUT / "points.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


def _hooks(pipeline, transformer):
    rec = _Rec(pipeline.mesh_device)
    block = transformer.transformer_blocks[0]
    put = object.__setattr__
    count = {"g": 0, "p": 0, "m": 0, "t": 0}

    inner_te = transformer.time_embedding

    def time_embedding(timestep, *a, **k):
        out = inner_te(timestep, *a, **k)
        if not rec.done and count["t"] < 8:
            k_ = count["t"]
            count["t"] += 1
            rec.put(f"te{k_}.timestep", timestep)
            rec.put(f"te{k_}.temb", out)
        return out

    put(transformer, "time_embedding", time_embedding)

    inner_p = block._compute_adaln_projection

    def proj(temb, *a, **k):
        out = inner_p(temb, *a, **k)
        if not rec.done and count["p"] < 8:
            k_ = count["p"]
            count["p"] += 1
            rec.put(f"proj{k_}.temb", temb)
            rec.put(f"proj{k_}.out", out)
        return out

    put(block, "_compute_adaln_projection", proj)

    inner_m = block._modulation_tables

    def mod(projected, *a, **k):
        out = inner_m(projected, *a, **k)
        if not rec.done and count["m"] < 8:
            k_ = count["m"]
            count["m"] += 1
            for j, table in enumerate(out):
                rec.put(f"mod{k_}.table{j}", table)
        return out

    put(block, "_modulation_tables", mod)

    inner_g = block._gather_rows

    def gather(table, selector, *a, **k):
        if not rec.done and count["g"] < 64:
            k_ = count["g"]
            count["g"] += 1
            rec.put(f"g{k_:02d}.table", table)
            rec.put(f"g{k_:02d}.selector", selector)
            out = inner_g(table, selector, *a, **k)
            rec.put(f"g{k_:02d}.out", out)
            return out
        return inner_g(table, selector, *a, **k)

    put(block, "_gather_rows", gather)

    inner_n = block.norm1.forward

    def norm1(x, *a, **k):
        if rec.done:
            return inner_n(x, *a, **k)
        rec.put("n1.in", x, save=BIG)
        rec.put("n1.weight", k.get("dynamic_weight"))
        rec.put("n1.bias", k.get("dynamic_bias"))
        rec.put("n1.tile_map", k.get("dynamic_tile_row_map"))
        try:
            rec.put("n1.static_weight", block.norm1.weight.data)
        except Exception:  # noqa: BLE001
            pass
        pc0 = rec.pc()
        out = inner_n(x, *a, **k)
        pc1 = rec.pc()
        rec.put("n1.out", out, save=BIG)
        rec.put("n1.in_after", x, save=False)
        rec.done = True
        _append(
            {
                "kind": "norm1",
                "pc_before": pc0,
                "pc_after": pc1,
                "args": len(a),
                "kwargs": {
                    key: (val if isinstance(val, (bool, int, float, str, type(None))) else type(val).__name__)
                    for key, val in k.items()
                },
                "eps": getattr(block.norm1, "norm_eps", None),
                "mesh_axis": getattr(block.norm1, "mesh_axis", None),
                "fold": getattr(block, "_fold_norm_weight", None),
                "dynamic_length": getattr(block, "dynamic_length", None),
                "gathers": count["g"],
                "projections": count["p"],
                "read_s": round(rec.spent, 1),
            }
        )
        return out

    put(block.norm1, "forward", norm1)
    return rec


def _refs():
    src = IN / "a44" if REQ == "a44" else IN
    first = Image.open(src / "first.jpg").convert("RGB")
    last = Image.open(src / "last.jpg").convert("RGB")
    refs = []
    if REQ in ("voice", "fl", "a44"):
        refs += [MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last")]
    if REQ == "voice":
        wave, rate = decode_reference_audio(str(IN / "male0.wav"))
        refs.append(MiniMaxH3Reference(audio=wave, sample_rate=rate))
    return refs


def _t1931_rec(name, x, seen):
    """t1931: one row per host tensor (sha16 of its float32 bytes, shape, mean, max abs) and the tensor as npy."""
    if isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _t1931_rec(f"{name}.{i}", v, seen)
        return
    if isinstance(x, torch.Tensor):
        a = x.detach().to(torch.float32).cpu().contiguous().numpy()
    elif isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x, dtype=np.float32)
    else:
        return
    n = seen[name] = seen.get(name, 0) + 1
    key = name if n == 1 else f"{name}#{n}"
    row = {"kind": "t1931", "name": key, "shape": list(a.shape), "sha": _sha(a)}
    if a.size:
        row.update(mean=float(a.mean()), absmax=float(np.abs(a).max()))
    if os.environ.get("T1931_SAVE") == "1" and a.nbytes <= 64 << 20:
        np.save(ROOT / f"t-{ARM}-{key}.npy", a)
    _append(row)


def _t1931_wrap(owner, attr, tag, seen):
    fn = getattr(owner, attr)

    def wrapped(*args, **kwargs):
        _t1931_rec(f"{tag}.in", list(args) + [kwargs[k] for k in sorted(kwargs)], seen)
        if tag == "enc" and kwargs.get("encode_audio") is not None:
            inner = kwargs["encode_audio"]

            def encode_audio(waveform):
                _t1931_rec("enc.audio.in", waveform, seen)
                rows = inner(waveform)
                _t1931_rec("enc.audio.out", rows, seen)
                return rows

            kwargs["encode_audio"] = encode_audio
        out = fn(*args, **kwargs)
        _t1931_rec(f"{tag}.out", list(out) if isinstance(out, (list, tuple)) else [out], seen)
        return out

    setattr(owner, attr, wrapped)


def _t1931_hooks(pipeline):
    """t1931 job two: host tensors at the stage borders of a two-pass job (no device read, no change of a value)."""
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

    seen = {}
    _t1931_wrap(pm, "encode_references", "enc", seen)
    _t1931_wrap(pm, "lowres_handoff_rows", "handoff", seen)
    for attr, tag in (
        ("_learned_upscale", "upscale"),
        ("_denoise_lowres", "lowres"),
        ("_denoise", "main"),
        ("_denoise_refine", "refine"),
        ("_decode_video", "decv"),
        ("_decode_audio", "deca"),
    ):
        if hasattr(pipeline, attr):
            _t1931_wrap(pipeline, attr, tag, seen)


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def _proj32():
    """Fix prototype (T1908_PROJ32=1): the prepared rows are projected 32 at a time, the table write's row count, so
    `_linear` takes ttnn.linear's 1D matmul for them as it does for the resident tables, and the parts are joined."""
    from models.tt_dit.models.transformers.minimax_h3.transformer_block_minimax_h3 import MiniMaxH3TransformerBlock

    inner = MiniMaxH3TransformerBlock._compute_adaln_projection
    seen = {"n": 0}

    def proj(self, temb):
        rows = int(temb.shape[2])
        if rows <= 32:
            return inner(self, temb)
        parts = []
        for r in range(0, rows, 32):
            part = ttnn.slice(temb, [0, 0, r, 0], [1, 1, min(r + 32, rows), int(temb.shape[3])])
            parts.append(inner(self, part))
            ttnn.deallocate(part)
        out = ttnn.concat(parts, dim=2)
        for part in parts:
            ttnn.deallocate(part)
        if seen["n"] == 0:
            _append({"kind": "proj32", "rows": rows, "calls": len(parts), "out": [int(d) for d in out.shape]})
        seen["n"] += 1
        return out

    MiniMaxH3TransformerBlock._compute_adaln_projection = proj


def _keep_weights():
    """a44: the AdaLN projection's weight and bias of the first block that loads them (block 0 if blocks load in
    order; the float64 check against the dumped rows tells), as loaded, before the reorder for the mesh."""
    from models.tt_dit.models.transformers.minimax_h3 import transformer_block_minimax_h3 as tb

    cls = next(v for k, v in vars(tb).items() if isinstance(v, type) and "_prepare_torch_state" in vars(v))
    prep0 = cls._prepare_torch_state

    def prep(self, state):
        path = ROOT / "adaln-w.pt"
        try:
            if not path.exists() and not getattr(cls, "_t1908_kept", False) and "adaln_proj.linear.weight" in state:
                cls._t1908_kept = True
                w = state["adaln_proj.linear.weight"].detach().float().clone()
                b = state["adaln_proj.linear.bias"].detach().float().clone()
                torch.save({"weight": w, "bias": b}, path)
                _append({"kind": "weights", "weight": list(w.shape), "bias": list(b.shape), "cls": cls.__name__})
        except Exception as e:
            _append({"kind": "weights-failed", "error": repr(e)[:300]})
        return prep0(self, state)

    cls._prepare_torch_state = prep


def _a44(pipeline):
    """Task 1524's noise (drive_t1524.py same_noise: video and audio as seed 44 draws them with no condition ahead, each
    anchor's condition noise from its own seed) and the rows handed to the video and audio decodes, saved."""
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

    seeds = {"first": 44 + 1000003, "last": 44 + 2000003}
    draw0, decv0, deca0 = pm.draw_request_latents, pipeline._decode_video, pipeline._decode_audio

    def tsha(x):
        return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]

    def draw(generator, **kw):
        _, video, audio = draw0(torch.Generator().manual_seed(44), **{**kw, "condition_latent_shapes": ()})
        shapes = tuple(kw.get("condition_latent_shapes") or ())
        if len(shapes) != 2:
            raise RuntimeError(f"a44 expects two anchors, the pipeline asked noise for {shapes}")
        parts = [
            pm.keyframe_condition_noise(
                (s,), kw["latent_channels"], kw["patch_size"], generator=torch.Generator().manual_seed(seeds[n])
            )
            for n, s in zip(("first", "last"), shapes)
        ]
        cond = torch.cat(parts)
        _append(
            {
                "kind": "draw",
                "video_sha": tsha(video),
                "audio_sha": tsha(audio),
                "condition_sha": tsha(cond),
                "video_rows": list(video.shape),
                "condition_rows": list(cond.shape),
                "condition_shapes": [list(s) for s in shapes],
            }
        )
        return cond, video, audio

    def keep(what, rows, extra):
        try:
            host = rows if isinstance(rows, torch.Tensor) else pm.local_device_to_torch(rows)
            host = host.detach().float().cpu().clone()
            torch.save({"rows": host, **extra}, ROOT / f"rows-{what}-{ARM}.pt")
            _append({"kind": "rows", "what": what, "shape": list(host.shape), "sha": tsha(host), **extra})
        except Exception as e:  # the clip still counts
            _append({"kind": "rows-failed", "what": what, "error": repr(e)[:300]})

    def decode_video(vae, rows, nlf, lh, lw, cond, *a, **k):
        keep("video", rows, {"num_latent_frames": int(nlf), "lh": int(lh), "lw": int(lw), "condition_rows": int(cond)})
        return decv0(vae, rows, nlf, lh, lw, cond, *a, **k)

    def decode_audio(decoder, rows, n, cond=0, *a, **k):
        keep("audio", rows, {"num_audio_latents": int(n), "condition_rows": int(cond)})
        return deca0(decoder, rows, n, cond, *a, **k)

    pm.draw_request_latents = draw
    pipeline._decode_video, pipeline._decode_audio = decode_video, decode_audio


def _encode_tries(pipeline, refs):
    """The new-voice encode after the clip, timed as task 1891's job 362 timed it: the encoder call alone, on a wave
    the clip did not use (three other voices, then the same three at another level)."""
    tries = int(os.environ.get("T1926_TRIES") or 6)
    if REQ != "voice" or tries <= 0:
        return
    qsh = os.environ.get("QUIET_SH")  # a timing job (send.sh with BROKER_BOX_QUIET=1): the gate once a job, then marks

    def quiet(*words):
        if qsh:
            subprocess.run(["bash", qsh, *words], check=False, timeout=200)

    marks = Path(os.environ.get("QUIET_DIR") or ".") / "state" / f"{os.environ.get('QUIET_TAG')}.marks"
    if not (marks.exists() and any(line.startswith("start ") for line in marks.read_text().splitlines())):
        quiet("gate")
    quiet("mark", "start")
    for i in range(tries):
        voice = ("female0", "female6", "male1")[i % 3]
        wave_, rate = decode_reference_audio(str(IN / f"{voice}.wav"))
        wave_ = wave_ * (1.0 - 0.003 * (i // 3))
        prepared, _ = prepare_references(
            [*refs[:2], MiniMaxH3Reference(audio=wave_, sample_rate=rate)],
            FRAMES,
            pipeline.audio_sampling_rate,
            reference_resize_mode="match",
            target_height=H,
            target_width=W,
        )
        wave = next(p.waveform for p in prepared if getattr(p, "waveform", None) is not None)
        wave = pad_waveform_to_max_duration(wave)[:, None]
        t = time.perf_counter()
        enc = pipeline._prepare_audio_encoder()
        load_s = time.perf_counter() - t
        t = time.perf_counter()
        with pipeline.vae_ccl_manager.transient_ping_pong_buffers(), pipeline._audio_ccl_transient():
            lat = enc(wave)[0].float().cpu()
        encode_s = time.perf_counter() - t
        _append(
            {
                "kind": "try",
                "i": i,
                "voice": voice,
                "load_s": round(load_s, 3),
                "encode_s": round(encode_s, 3),
                "lat_sha": _sha(lat.numpy()),
                "encoder_t_sharded": pipeline._audio_encoder_t_sharded,
            }
        )
    quiet("mark", "end")


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if REQ == "a44":
        _keep_weights()
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task=TASK,
        vae_output_type="yuv420",
        warmup=False,
        dit_fsdp=False,
        **({"trace_denoise": True} if TRACE else {}),
    )
    if MODEL == "flash":
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf

        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(flash_path=FLASH, **common)
        steps = pf.FLASH_DEFAULT_FORWARDS + 1
    elif MODEL == "eros":  # as served: the weights file and its load keys come from the job's environment
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme

        common.pop("dit_fsdp")
        common["weights_dir"] = weights_dir("transformer", "text_encoder", "vae", "audio_vae")
        pipeline = pme.MiniMaxH3Pipeline.create_pipeline(**common)
        steps = int(os.environ.get("T1908_STEPS") or 9)
    else:
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(lora_path=LORA, lora_strength=1.0, **common)
        steps = int(os.environ.get("T1908_STEPS") or 5)
    transformer = pipeline._prepare_transformer()
    calls = {}
    if MODEL == "eros":  # which projection path each set-up takes, counted without a tensor read
        for name in ("prepare_modulation", "write_adaln_tables"):
            try:
                fn = getattr(transformer, name)

                def counted(*a, _fn=fn, _name=name, **k):
                    calls[_name] = calls.get(_name, 0) + 1
                    return _fn(*a, **k)

                setattr(transformer, name, counted)
            except Exception as exc:
                calls[name] = repr(exc)[:120]
    if os.environ.get("T1908_PROJ32") == "1":
        _proj32()
    rec = None
    if DUMP:
        try:
            rec = _hooks(pipeline, transformer)
        except Exception as exc:  # a model without these methods still gives its clip hashes
            _append({"kind": "hooks_failed", "error": repr(exc)[:300]})
    _append(
        {
            "kind": "pipeline",
            "trace_audio": pipeline.trace_audio,
            "trace_denoise": pipeline.trace_denoise,
            "adaln_precompute": getattr(pipeline, "_adaln_precompute", None),
            "adaln_curve": getattr(transformer, "adaln_curve", None),
            "key": os.environ.get("MINIMAX_H3_ADALN_PRECOMPUTE"),
            "audio_t_shard": bool(pipeline.audio_t_shard),
            "shard_key": os.environ.get("MINIMAX_H3_AUDIO_T_SHARD"),
            "load_s": round(time.perf_counter() - t0, 1),
        }
    )
    if SETUP == "tabfirst":  # the tables exist before any trace is captured (what _adaln_segment does lazily)
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

        capacity = pm.adaln_capacity_rows()
        transformer.allocate_adaln_tables(capacity)
        pipeline._adaln_plan = pm.AdalnRowPlan(capacity, pipeline.adaln_slot_roles)
        pipeline._adaln_plan_owner = transformer
        _append({"kind": "tabfirst", "capacity": int(capacity)})
    if SETUP in ("first", "tabfirst") and pipeline.trace_audio:
        trace_audio = pipeline.trace_audio
        pipeline._warming_audio_trace = True
        pipeline.trace_audio = False
        try:
            pipeline._warm_audio_decode()
            pipeline._capture_audio(True)
        finally:
            pipeline.trace_audio = trace_audio
            pipeline._warming_audio_trace = False
        _append({"kind": "traces", "at_s": round(time.perf_counter() - t0, 1)})
    prompt = (IN / "prompt.txt").read_text().strip()
    refs = _refs()
    t1 = time.perf_counter()
    if TASK == "ref2va":
        kwargs = {"references": refs} if refs else {}
    elif REQ == "fl":
        kwargs = {"image": refs[0].image, "last_image": refs[1].image}
    else:
        kwargs = {}
    seed = 42
    if REQ == "a44":
        seed = 44
        prompt = (IN / "a44" / "prompt.txt").read_text().split("Generated video:", 1)[-1].strip()
        _a44(pipeline)
    # the per-request keys, set where the serving worker sets them: right before the clip
    reqenv = dict(kv.split("=", 1) for kv in (os.environ.get("T1908_REQENV") or "").split(",") if kv)
    os.environ.update(reqenv)
    _t1931_hooks(pipeline)
    result = pipeline(prompt, seed=seed, num_inference_steps=steps, num_frames=FRAMES, height=H, width=W, **kwargs)
    frames = np.asarray(result.video)
    sound = np.asarray(result.audio.float().cpu() if torch.is_tensor(result.audio) else result.audio)
    np.save(ROOT / f"frames-{ARM}.npy", frames)
    np.save(ROOT / f"sound-{ARM}.npy", sound)
    _append(
        {
            "kind": "clip",
            "wall_s": round(time.perf_counter() - t1, 1),
            "frames": list(frames.shape),
            "sha": _sha(frames),
            "sound": list(sound.shape),
            "sound_sha": _sha(sound),
            "adaln_precompute_end": getattr(pipeline, "_adaln_precompute", None),
            "steps": steps,
            "reqenv": reqenv,
            "calls": calls,
            "pc_end": rec.pc() if rec else None,
            "read_s": round(rec.spent, 1) if rec else None,
            "encoder_t_sharded": pipeline._audio_encoder_t_sharded,
        }
    )
    _encode_tries(pipeline, refs)
    (ROOT / f"done-{ARM}").touch()


_MESHES = GALAXY_MESHES[:1]
if os.environ.get("T1908_MESH") == "serving":
    # The serving worker's device parameters as the spec names them: ring, the fabric's default 4352 B payload,
    # l1_small_size 32768, a 640 MiB trace region (the tree's row: 8192 B, 65536).
    from models.tt_dit.utils.test import ring_params

    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]


class WarmStop(BaseException):
    """The arm's own time limit (T1908_SELFSTOP, an epoch second). The tracer ends and releases an open capture on it."""


T_START = time.time()


def _arm_self_stop():
    at = float(os.environ.get("T1908_SELFSTOP") or 0)
    if not at:
        return

    def _raise(*_):
        raise WarmStop

    signal.signal(signal.SIGALRM, _raise)
    signal.alarm(max(1, int(at - time.time())))


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1908(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _arm_self_stop()
    try:
        try:
            _run(mesh_device)
        finally:
            signal.alarm(0)
    except WarmStop:
        # the job's own limit: the fixture closes the device and the arm ends with rc 0 (a job that runs into the
        # broker's limit is killed and the box is reset); what was compiled so far stays in the kernel cache
        _append({"kind": "warm_stop", "after_s": round(time.time() - T_START, 1)})
        logger.info("T1908 ROW warm_stop " + json.dumps({"after_s": round(time.time() - T_START, 1)}))
        (ROOT / f"warmstop-{ARM}").touch()
        (ROOT / f"done-{ARM}").touch()
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1908 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / f"failed-{ARM}").touch()
        raise
