"""hostcheck1306.py: drive_t1306.py's own test_t1306 -> render -> forward 1 on the host, no device opened.
Run: bash hostcheck1306.sh [driver]. The device calls are stand-ins (pipeline, transformer with 50 blocks, pm, ttnn);
the driver's code is the real one: the switch check, the load record, Stages5 (arm cpu-both with task 1305's CPU files),
class Blocks, render's wrappers (build, draw, dense_step, pack, decode, on_event), its finally and the clip's record.
selftest1306.py covers class Blocks alone; jobs 650 and 651 ended in render's pack wrapper, which only this runs."""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

NS = types.SimpleNamespace
tmp = Path(tempfile.mkdtemp(prefix="hostcheck1306-", dir=os.environ["TMPDIR"]))
os.environ.update(T1306_ROOT=str(tmp / "root"), T1306_DEADLINE=str(time.time() + 530), T1306_BLOCKS=str(tmp / "blocks"), T1306_JOB="990")
spec = importlib.util.spec_from_file_location("drive_t1306", sys.argv[1])
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
real = d.ttnn
assert d.PLAN == ["cpu-both"] or tuple(d.PLAN) == ("cpu-both",), d.PLAN
assert not d.OPT and d.MAIN and d.BLOCKS_DIR == tmp / "blocks" and d.JOB == "990", (d.OPT, d.MAIN, d.BLOCKS_DIR, d.JOB)
NTP, NSP, N, W = 4, 8, 16, 1344  # 128 rows of 5376 channels in 4 x 8 parts
CPU = Path(os.environ["T1306_CPU_DIR"])
cpu_prompt = np.load(CPU / "cpu-prompt.npy", mmap_mode="r", allow_pickle=False)
cpu_enc = np.load(CPU / "cpu-enc.npy", mmap_mode="r", allow_pickle=False)
N_TEXT, C_TEXT = int(cpu_prompt.shape[0]), int(cpu_prompt.shape[1])
REF_ROWS, VID_ROWS, AUD_ROWS = 6, 16, 4
CALLS = []


class Fake:
    def __init__(self, parts, dtype):
        self.parts, self.dtype = parts, dtype

    def tensor_topology(self):
        return NS(mesh_coords=lambda: list(self.parts))


def shard(full, dtype=None):  # [NSP*N, NTP*W] -> device parts, TP on mesh axis 0, SP on mesh axis 1
    return Fake({(tp, sp): full[sp * N:(sp + 1) * N, tp * W:(tp + 1) * W].reshape(1, 1, N, W).clone() for tp in range(NTP) for sp in range(NSP)}, dtype or real.bfloat16)


g = torch.Generator().manual_seed(1)
E = torch.randn(NSP * N, NTP * W, generator=g).to(torch.bfloat16)
OUT = {}


class Carry(NamedTuple):  # as the tree's H3Carry: the block stack's arguments in stack_args
    stack_args: tuple
    rest: object = None


class Block:  # called as the tree's block_stack calls a block
    def forward(self, hidden, logical_n, *, temb, adaln_indices, rope_cos, rope_sin, **kw):
        k = self.k
        OUT[(self.owner.run, k)] = full = (E.float() * (k + 2) + self.owner.run).to(torch.bfloat16)
        return shard(full)

    def __call__(self, *a, **kw):
        return self.forward(*a, **kw)


class Tr:
    def __init__(self):
        self.transformer_blocks, self.run = [], 0
        self.temb = torch.randn(1, 1, 4, 2688)
        self.cos = torch.randn(1, 1, NSP * N, 128)
        self.idx = torch.arange(NSP * N).reshape(1, 1, 1, -1)
        for k in range(50):
            b = Block()
            b.k, b.owner = k, self
            self.transformer_blocks.append(b)

    def prologue(self, *, hidden, timestep, **kw):
        rep = lambda t: Fake({(tp, sp): t.clone() for tp in range(NTP) for sp in range(NSP)}, real.float32)
        sp_only = lambda t, dim: Fake({(tp, sp): t.narrow(dim, sp * N, N).clone() for tp in range(NTP) for sp in range(NSP)}, real.float32)
        return shard(E), Carry((rep(torch.tensor([[[[NSP * N - 3]]]])), rep(self.temb), sp_only(self.idx, 3), sp_only(self.cos, 2), sp_only(-self.cos, 2)))

    def block_stack(self, hidden, carry):
        logical_n, temb, adaln, cos, sin = carry.stack_args
        for b in self.transformer_blocks:
            hidden = b(hidden, logical_n, temb=temb, adaln_indices=adaln, rope_cos=cos, rope_sin=sin)
        return hidden

    def forward(self, *, traced=False, **inputs):
        self.run += 1
        hidden, carry = self.prologue(**inputs)
        return self.block_stack(hidden, carry)

    def __call__(self, *a, **kw):
        return self.forward(*a, **kw)


EARLY = {}


class DenoiseStep:
    pass


class SectionStart:
    def __init__(self, name):
        self.name = name


class SectionEnd(SectionStart):
    pass


class Ref:  # MiniMaxH3Reference's fields the driver reads
    def __init__(self, image=None, anchor=None):
        self.image, self.anchor, self.num_video_rows, self.latent_height, self.latent_width = image, anchor, REF_ROWS, 2, 3


class Pipe:
    tp_axis, sp_axis, adaln_slot_roles = 0, 1, ("video", "audio", "condition_video", "condition_audio")
    transformer_file, task, trace_denoise, dynamic_length = None, "ref2va", False, False

    def __init__(self, **kw):
        self.kw, self.mesh_device, self.before = kw, kw["mesh_device"], []
        self.video_shift, self.audio_shift, self.lora_strength = kw["video_shift"], kw["audio_shift"], kw["lora_strength"]
        self._transformer, self._vae = Tr(), NS(dtype="stand-in", last_decode_profile=None)
        self._tt_timestep = NS(value=torch.tensor([1.0]))
        self._tt_video, self._tt_audio = NS(value=torch.zeros(1, 1, VID_ROWS, 8)), NS(value=torch.zeros(1, 1, AUD_ROWS, 8))
        self._tt_cond_video, self._tt_cond_audio = NS(value=torch.zeros(1, 1, 2 * REF_ROWS, 8)), NS(value=torch.zeros(1, 1, 1, 8))

    def _before_step(self, transformer, step):
        assert transformer is self._transformer
        self.before.append(step)

    def _lowres_weights(self):
        return d.DIGEST + "0" * 52

    def _dit_weight_mode(self):
        return "stand-in"

    def _requested_sol_schedule(self):
        return None

    def _sol_preset(self):
        return None

    def _step_cache_serves(self):
        return False

    def _build_schedulers(self, n):
        CALLS.append("build")
        return NS(sigmas=torch.tensor(list(d._sigmas(self.video_shift, n))[:n])), NS(sigmas=torch.tensor(list(d._sigmas(self.audio_shift, n))[:n]))

    def _is_sol_dense_step(self, step, first_stage=False, **kw):
        return True

    def _decode_video(self, vae, rows, *a, **kw):
        CALLS.append("decode")
        return None

    def _build_ref2va_presentation(self, *a, **kw):
        return None

    def _prepare_vision_tower(self, *a, **kw):
        return None

    def _prepare_text_encoder(self, *a, **kw):
        return None

    def encode_prompt(self, *a, **kw):
        CALLS.append("encode_prompt")
        return torch.ones(1, 1, N_TEXT + 5, C_TEXT, dtype=torch.bfloat16), torch.arange(N_TEXT) % 3

    def _denoise_and_decode(self, *, layout, video_rows, audio_rows, prompt_embeds, on_event, **kw):
        CALLS.append("denoise")
        on_event(SectionStart("denoising"))
        for i in range(d.FORWARDS):
            self._is_sol_dense_step(i, False)
            self._before_step(self._transformer, i)
            self._transformer(hidden=video_rows, timestep=self._tt_timestep)
            on_event(DenoiseStep())
            if i == 0:  # forward 1's stage files are on disk before forward 2 starts
                EARLY.update({f.name: f.read_bytes() for f in Path(os.environ["T1306_ROOT"]).glob("*.st-fwd1-*.npy")})
        on_event(SectionEnd("denoising"))
        self._decode_video(self._vae, torch.zeros(VID_ROWS, 8), 4, 2, 2, layout.num_condition_video_rows)

    def __call__(self, prompt, *, seed, on_event, num_inference_steps, num_frames, height, width, references):
        assert (seed, num_inference_steps, num_frames, height, width) == (44, 5, 158, 768, 1344), (seed, num_inference_steps, num_frames, height, width)
        assert len(references) == 2 and all(r.anchor is None for r in references), references
        embeds, tags = self.encode_prompt(prompt)
        d.pm.encode_references(references)
        layout = d.pm.build_ref2va_packed_sequence(tags, references)
        self._build_schedulers(num_inference_steps)
        _, video, audio = d.pm.draw_request_latents(torch.Generator().manual_seed(seed), condition_latent_shapes=((1, 2, 3), (1, 2, 3)), latent_channels=8, patch_size=1)
        self._denoise_and_decode(layout=layout, video_rows=video, audio_rows=audio, prompt_embeds=embeds, on_event=on_event)
        raw = d._raw("cpu-both")
        return NS(video=np.full(raw, 100, dtype=np.uint8), audio=[torch.zeros(1, 64)], sampling_rate=44100, fps=24.0)


def pack(text_token_tags, references, *a, **kw):
    CALLS.append("pack")
    n = int(text_token_tags.shape[0])
    total = n + len(references) * REF_ROWS + VID_ROWS + AUD_ROWS
    video = torch.arange(n, n + len(references) * REF_ROWS + VID_ROWS)
    return NS(sequence_length=total, num_condition_video_rows=len(references) * REF_ROWS, num_condition_audio_rows=0,
              position_ids=torch.arange(total * 3, dtype=torch.float32).reshape(total, 3), token_tags=torch.arange(total) % 3,
              video_indices=video, audio_indices=torch.arange(total - AUD_ROWS, total), text_indices=torch.arange(n))


def draw(generator, **kw):
    CALLS.append("draw")
    return torch.randn(2 * REF_ROWS, 8, generator=generator), torch.randn(VID_ROWS, 8, generator=generator), torch.randn(AUD_ROWS, 8, generator=generator)


def encref(*a, **kw):
    CALLS.append("encode_references")
    return torch.zeros(tuple(cpu_enc.shape), dtype=torch.bfloat16), torch.zeros(1, 8)


made = []


def create_pipeline(**kw):
    assert kw["task"] == "ref2va" and kw["warmup"] is False and kw["lora_strength"] == 1.0 and kw["lora_path"] == d.ADAPTER, kw
    made.append(Pipe(**kw))
    return made[-1]


d.ttnn = NS(bfloat16=real.bfloat16, float32=real.float32, get_device_tensors=lambda x: list(x.parts.values()), to_torch=lambda t: t, deallocate=lambda x: None)
d.pm = NS(cache=NS(load_model=lambda *a, **k: None), draw_request_latents=draw, build_ref2va_packed_sequence=pack, encode_references=encref,
          local_device_to_torch=lambda v: v, bf16_tensor=lambda t, device=None: t.to(torch.bfloat16), MINIMAX_H3_MODALITY_NUM=3,
          MINIMAX_H3_KEYFRAME_NOISE_AUG=None, keyframe_condition_noise=None, pad_patches_for_sp=lambda *a, **k: None,
          mrope_position_ids=lambda *a, **k: None, vision_token_runs=lambda *a, **k: None)
d.MiniMaxH3TurboPipeline = NS(create_pipeline=create_pipeline)
d.MiniMaxH3Reference = Ref
d.weights_dir = lambda *a: "stand-in"
pm0 = dict(vars(d.pm))


def bits(t):
    return t.contiguous().view(torch.int16).numpy()


d.test_t1306("no device: a stand-in")  # the driver's own test body: raises on a failed clip

root, blocks = Path(os.environ["T1306_ROOT"]), Path(os.environ["T1306_BLOCKS"])
p = made[0]
assert len(made) == 1 and CALLS == ["encode_prompt", "encode_references", "pack", "build", "draw", "denoise", "decode"], CALLS
m = json.loads((blocks / "meta-job990.json").read_text())
assert m["errors"] == [] and m["forward_1_seen"] and m["prologue_call_of_forward_1"] == 1 and m["prologue_calls"] == 4, m
assert m["prologue_calls_before_step_1"] == 1 and m["blocks"] == 50 and m["kept"] == list(range(50)) and m["not_kept"] == [], m
assert m["patched"] == ["Block.forward", "Tr.prologue"] and m["hidden"]["tp_fractured"] and m["hidden"]["saved_as"].startswith("bf16"), m
assert np.array_equal(np.load(blocks / "E.npy"), bits(E))
for k in range(50):  # forward 1's outputs (run 1), never a later forward's
    a = np.load(blocks / f"B{k:02d}.npy")
    assert a.dtype == np.int16 and a.shape == (NSP * N, NTP * W) and np.array_equal(a, bits(OUT[(1, k)])), k
    assert not np.array_equal(a, bits(OUT[(2, k)])), k
tr = p._transformer
assert np.array_equal(np.load(blocks / "T.npy"), tr.temb.numpy()) and np.array_equal(np.load(blocks / "rope_cos.npy"), tr.cos.numpy())
assert np.array_equal(np.load(blocks / "rope_sin.npy"), -tr.cos.numpy()) and np.array_equal(np.load(blocks / "adaln_idx.npy"), np.arange(NSP * N))
assert np.load(blocks / "logical_n.npy").tolist() == [NSP * N - 3] and np.load(blocks / "timestep.npy").tolist() == [1.0]
names = sorted(f.name for f in blocks.iterdir())
want = sorted(["E.npy", "T.npy", "T-last-device.npy", "rope_cos.npy", "rope_sin.npy", "adaln_idx.npy", "logical_n.npy", "timestep.npy", "meta-job990.json",
               *[f"layout-{k}.npy" for k in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")], *[f"B{k:02d}.npy" for k in range(50)]])
assert names == want, sorted(set(names) ^ set(want))
assert m["layout"]["text_tokens"] == N_TEXT and np.load(blocks / "layout-position_ids.npy").shape[1] == 3
# the request ran whole, the hooks are off again
assert p.before == [0, 1, 2, 3], p.before
assert not [k for k in ("_before_step", "_denoise_and_decode", "encode_prompt", "_resolve_explicit_canvas") if k in vars(p)], sorted(vars(p))
assert Block.forward.__qualname__ == "Block.forward" and Tr.prologue.__qualname__ == "Tr.prologue", "class patches left"
left = {k for k, v in vars(d.pm).items() if k != "cache" and v is not pm0[k]}
assert not left, f"pm functions not put back: {left}"
recs = [json.loads(x) for x in (root / "renders.jsonl").read_text().splitlines()]
assert len(recs) == 1 and "error" not in recs[0] and recs[0]["blocks"]["kept"] == list(range(50)) and recs[0]["name"] == "pin-cpu-both-s44", recs[0].get("error")
r = recs[0]
assert "packed_error" not in r and r["packed"]["text_tokens"] == N_TEXT and len(r["packed"]["pictures"]) == 2, r.get("packed_error")
assert r["pattern_ran"] == "dddd" and len(r["step_s"]) == 4 and r["forwards"] == 4 and r["frames"] == 158 and r["size"] == "1344x768", r["pattern_ran"]
assert all(w.startswith("noise ") for w in r["warnings"]), r["warnings"]  # stand-in noise is not job 411's; nothing else may warn
st = r.get("stages")
assert (root / "done").read_text().strip() == "990" and not (root / "stopped").exists()
raw = d._raw("cpu-both")
assert (root / "pin-cpu-both-s44.yuv").stat().st_size == int(np.prod(raw)) == 244629504 and (root / "pin-cpu-both-s44.json").exists()
assert (root / "pin-cpu-both-s44.rows.npy").exists() and (root / "pin-cpu-both-s44.aud.npy").exists()
swap = json.loads((root / "pin-cpu-both-s44.json").read_text())
assert not list(blocks.glob(".*tmp")) and not list(root.glob("*.tmp")), "a temp file is left"
stage_files = sorted(f.name for f in root.glob("pin-cpu-both-s44.st-*.npy"))
assert "pin-cpu-both-s44.st-fwd1-video.npy" in stage_files, stage_files  # the file the bit-equal check against job 643 reads
assert sorted(EARLY) == ["pin-cpu-both-s44.st-fwd1-audio.npy", "pin-cpu-both-s44.st-fwd1-video.npy"], sorted(EARLY)
assert all((root / n).read_bytes() == b for n, b in EARLY.items()), "the early stage files differ from the final ones"

# a second run in the same folders: the clip is kept, nothing renders, nothing is read again
CALLS.clear()
d.test_t1306("no device: a stand-in")
assert CALLS == [] and len(made) == 1, CALLS

# not a gate: the read idiom of Blocks._hidden on a real ttnn host tensor (one part, no device)
try:
    d.ttnn = real
    x = real.from_torch(E.reshape(1, 1, NSP * N, NTP * W), dtype=real.bfloat16)
    coords = [tuple(c) for c in x.tensor_topology().mesh_coords()]
    h = real.to_torch(real.get_device_tensors(x)[0])
    same = bool(np.array_equal(bits(h.reshape(NSP * N, NTP * W).to(torch.bfloat16)), bits(E)))
    extra = f"real ttnn host tensor: coords {coords}, to_torch dtype {h.dtype}, bits equal {same}, dtype is bfloat16 {x.dtype == real.bfloat16}"
except Exception as e:
    extra = f"real ttnn host tensor: not run ({type(e).__name__}: {str(e)[:120]})"
print("HOSTCHECK1306 ok: test_t1306 -> render -> forward 1 over 50 stand-in blocks;", len(names), "files in the blocks folder;",
      "stage files", len(stage_files), "; warnings", [w[:40] for w in r["warnings"]], ";", extra)
shutil.rmtree(tmp)
