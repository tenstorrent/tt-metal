"""Task 1305: the edits that turn the copy of t1292/drive_t1292.py into drive_t1305.py (run once; kept as the record).

Three arms on job 574's clip (base H3 + LightX2V reference adapter, ex4, seed 44, 158 frames, set like tt-metal main):
twin (job 574 again, with the picture-conditioning stages saved), cpu-text (the CPU's 2288 text conditioning rows put in
place of the device's) and cpu-both (those rows and the CPU's clean picture latents). Usage: patch1305.py <driver>
"""
import sys
from pathlib import Path

f = Path(sys.argv[1])
s = f.read_text()


def sub(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


sub("import torch\nfrom loguru import logger\n", "import torch\nimport ttnn\nfrom loguru import logger\n")
sub('OPT = [x for x in os.environ.get("T1305_OPT", "").split(",") if x]  # rendered only if time is left\n',
    'OPT = [x for x in os.environ.get("T1305_OPT", "").split(",") if x]  # rendered only if time is left\n'
    'CPU_DIR = Path(os.environ.get("T1305_CPU_DIR", ""))  # task 1305: the CPU reference\'s rows and picture latents as .npy\n')
sub('    "sp-d": ("ex4s", "both", True), "fp-d": ("ex4", "both", True),\n',
    '    "sp-d": ("ex4s", "both", True), "fp-d": ("ex4", "both", True),\n'
    '    "twin": ("ex4", "both", True), "cpu-text": ("ex4", "both", True), "cpu-both": ("ex4", "both", True),  # task 1305\n')
sub('PLAIN_ONLY = ("p-d", "p-s", "sp-d", "fp-d", "s6-d", "hp-d", "ap-d", "mp-d", "bm-d", "bl-e", "ap-e", "bm-e")',
    'PLAIN_ONLY = ("p-d", "p-s", "sp-d", "fp-d", "s6-d", "hp-d", "ap-d", "mp-d", "bm-d", "bl-e", "ap-e", "bm-e",\n'
    '              "twin", "cpu-text", "cpu-both")')
sub('        stages = Stages(pipeline) if token == "fp-d" else None  # task 1288 part B: the twin\'s stage saves\n',
    '        stages = Stages5(pipeline, token) if token in ARMS5 else (Stages(pipeline) if token == "fp-d" else None)\n')

NEW = '''ARMS5 = ("twin", "cpu-text", "cpu-both")  # task 1305


def _hc(x):  # a host copy that keeps integer types (ids, tags, grids); floats as float32
    if x is None:
        return None
    t = x.detach().cpu() if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))
    return np.array(t.float().numpy() if t.is_floating_point() else t.long().numpy(), copy=True)


def _sp_rows(x, sp_axis):  # an SP-sharded device tensor as host rows: one shard per SP position, in order
    parts = {}
    for coord, t in zip(x.tensor_topology().mesh_coords(), ttnn.get_device_tensors(x), strict=True):
        k = tuple(coord)[sp_axis]
        if k not in parts:
            parts[k] = ttnn.to_torch(t)
    return torch.cat([parts[k] for k in sorted(parts)], dim=-2)


class Stages5(Stages):  # task 1305: arm twin saves each picture-conditioning stage; the cpu arms take the CPU's inputs
    KEYS2 = ("_build_ref2va_presentation", "encode_prompt", "_prepare_vision_tower", "_prepare_text_encoder")

    def __init__(self, pipeline, arm):
        super().__init__(pipeline)
        self.arm, self.swap, self.wrapped = arm, {}, []
        self.inst2 = {k: pipeline.__dict__[k] for k in self.KEYS2 if k in pipeline.__dict__}
        self.pres0, self.ep0 = pipeline._build_ref2va_presentation, pipeline.encode_prompt
        self.pvt0, self.pte0 = pipeline._prepare_vision_tower, pipeline._prepare_text_encoder
        self.pad0, self.mrope0, self.runs0 = pm.pad_patches_for_sp, pm.mrope_position_ids, pm.vision_token_runs

    def real(self, x):  # the rows of the presentation itself: the device pads it to a ladder rung
        n = len(self.st["pres-tags"]) if "pres-tags" in self.st else None
        x = x.reshape(-1, x.shape[-1])
        return x if n is None else x[:n]

    def install(self):
        super().install()
        arm = self.arm

        def ep(*a, **kw):  # the encode's own return; on the cpu arms the CPU's rows go in place of the device's
            out, tags = self.ep0(*a, **kw)
            self.keep("tags", lambda: _hc(tags))
            if arm == "twin":
                return out, tags
            # a failure from here on is raised: the clip fails and is recorded, never kept under the arm's name
            own = pm.local_device_to_torch(out).float()
            self.keep("prompt-own", lambda: _np(own))
            cpu = torch.from_numpy(np.load(CPU_DIR / "cpu-prompt.npy", allow_pickle=False))
            cpu_tags = torch.from_numpy(np.load(CPU_DIR / "cpu-tags.npy", allow_pickle=False))
            n, host = int(cpu.shape[0]), own.clone().reshape(-1, own.shape[-1])
            if int(tags.shape[0]) != n or host.shape[0] < n or host.shape[1] != cpu.shape[1]:
                raise RuntimeError(f"T1305 the CPU rows {tuple(cpu.shape)} do not fit: device tags {tuple(tags.shape)}, rows {tuple(own.shape)}")
            same = bool(torch.equal(tags.detach().cpu().long(), cpu_tags.long()))
            host[:n] = cpu.to(host.dtype)  # the padding rows past the presentation stay the device's own
            new = pm.bf16_tensor(host.reshape(tuple(out.shape)), device=self.p.mesh_device)
            ttnn.deallocate(out)
            self.swap["prompt"] = {"rows": n, "of": int(host.shape[0]), "shape": [int(v) for v in new.shape], "tags_equal": same}
            return new, (tags if same else cpu_tags.to(tags.dtype))

        self.p.encode_prompt = ep
        if arm == "cpu-both":
            inner = pm.encode_references  # the base wrapper: it still saves the device's own clean encode

            def enc2(*a, **kw):  # the CPU's clean picture latents in place of the device's
                out = inner(*a, **kw)
                cpu = torch.from_numpy(np.load(CPU_DIR / "cpu-enc.npy", allow_pickle=False))
                if not isinstance(out[0], torch.Tensor) or tuple(cpu.shape) != tuple(out[0].shape):
                    raise RuntimeError(f"T1305 the CPU picture latents {tuple(cpu.shape)} do not fit the device's {type(out[0]).__name__}")
                self.swap["enc"] = {"shape": [int(v) for v in cpu.shape], "dtype": str(out[0].dtype)}
                return (cpu.to(out[0].dtype), *out[1:])

            pm.encode_references = enc2
        if arm != "twin":
            return

        def pres(*a, **kw):  # token ids, tags, type ids, the pixels entering the tower and their grid
            out = self.pres0(*a, **kw)
            for k, x in zip(("pres-input-ids", "pres-tags", "pres-type-ids", "pixels", "grid-thw"), out):
                self.keep(k, lambda x=x: _hc(x))
            return out

        def pad(*a, **kw):  # patches, position embeds, rope and window bounds as they go to the tower (padded for SP)
            out = self.pad0(*a, **kw)
            self.keep("pad-patches", lambda: _hc(out[0]))
            self.keep("tower-pos", lambda: _hc(out[1]))
            self.keep("tower-pos-in", lambda: _hc(a[1]))
            self.keep("tower-rope-cos", lambda: _hc(out[2][0]))
            self.keep("tower-rope-sin", lambda: _hc(out[2][1]))
            self.keep("tower-cu", lambda: np.asarray([int(v) for v in out[3]], dtype=np.int64))
            self.keep("tower-cu-in", lambda: np.asarray([int(v) for v in a[3]], dtype=np.int64))
            self.keep("tower-logical", lambda: np.asarray([int(out[4]), int(kw.get("sp_factor") or 0), int(kw.get("pad_to") or 0)], dtype=np.int64))
            return out

        def mrope(*a, **kw):  # the decoder's position ids
            out = self.mrope0(*a, **kw)
            self.keep("pos-ids", lambda: _hc(out))
            return out

        def runs(*a, **kw):  # where the picture rows sit in the presentation: (start, length) per run
            out = self.runs0(*a, **kw)
            self.keep("runs", lambda: np.asarray([[int(v) for v in r] for r in out], dtype=np.int64))
            return out

        def pvt(*a, **kw):
            tower = self.pvt0(*a, **kw)
            if "forward" not in tower.__dict__:
                f0 = tower.forward

                def fwd(*fa, **fk):  # the tower's merged tokens and its three deepstack features (every device holds all tokens)
                    merged, deep = f0(*fa, **fk)
                    self.keep("tower-merged", lambda: _np(pm.local_device_to_torch(merged)))
                    for i, d in enumerate(deep):
                        self.keep(f"tower-deep{i}", lambda d=d: _np(pm.local_device_to_torch(d)))
                    return merged, deep

                tower.__dict__["forward"] = fwd
                self.wrapped.append((tower, "forward"))
            return tower

        def pte(*a, **kw):
            enc = self.pte0(*a, **kw)
            if "merge_vision" not in enc.__dict__:
                m0 = enc.merge_vision

                def mv(*ma, **mk):  # the decoder's input rows with the tower's tokens in place, and the rows added after layers 0 to 2
                    merged, deep = m0(*ma, **mk)
                    self.keep("merge-out", lambda: self.real(_np(_sp_rows(merged, self.p.sp_axis))))
                    for i, d in enumerate(deep):
                        self.keep(f"merge-deep{i}", lambda d=d: self.real(_np(_sp_rows(d, self.p.sp_axis))))
                    return merged, deep

                enc.__dict__["merge_vision"] = mv
                self.wrapped.append((enc, "merge_vision"))
            return enc

        self.p._build_ref2va_presentation, self.p._prepare_vision_tower, self.p._prepare_text_encoder = pres, pvt, pte
        pm.pad_patches_for_sp, pm.mrope_position_ids, pm.vision_token_runs = pad, mrope, runs

    def restore(self):
        super().restore()
        pm.pad_patches_for_sp, pm.mrope_position_ids, pm.vision_token_runs = self.pad0, self.mrope0, self.runs0
        for obj, name in self.wrapped:
            obj.__dict__.pop(name, None)
        self.wrapped = []
        for k in self.KEYS2:
            self.p.__dict__.pop(k, None)
        self.p.__dict__.update(self.inst2)

    def write(self, root, name):
        info = super().write(root, name)
        info["arm"], info["swap"] = self.arm, dict(self.swap)
        return info


'''
sub("@pytest.mark.parametrize((\"mesh_device\", \"device_params\"), GALAXY_MESHES[:1]", NEW + "@pytest.mark.parametrize((\"mesh_device\", \"device_params\"), GALAXY_MESHES[:1]")
tmp = f.with_suffix(".py.tmp")
tmp.write_text(s)
tmp.replace(f)
print("patched", f, len(s.splitlines()), "lines")
