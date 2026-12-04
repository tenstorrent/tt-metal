"""make1288.py: task 1288's drivers and runners as scripted copies (each replacement must match exactly once).
  drive_t1288.py    from t1275/drive_t1275.py  (ltx-rt): clips ap-d (1344x768 x 124) and mp-d (1152x640 x 158) on job
                    477's load line; the twin's fp-d with the stage saves
  drive_main1288.py from t1257/drive_main1257.py (main, job 514's request) with the same stage saves
  run1288.sh        from t1275/run1275.sh: inputs read in place from data/t1275, outputs under data/t1288
  runm1288.sh       from t1257/runm1257.sh: inputs read in place from data/t1257, outputs under data/t1288
The stage saves (class Stages) are pure reads from the driver: no model-file line, nothing computed differently.
Run: python3 make1288.py (CPU, seconds)."""
from pathlib import Path

D = Path(__file__).resolve().parent
P = D.parent

STAGES = '''
_STAGES = []


def _np(x):  # a host copy as float32 (bf16 values are exact in float32); a real copy: _denoise writes into video_rows
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        parts = [v for v in (_np(v) for v in x) if v is not None]
        return np.concatenate([v.reshape(-1, v.shape[-1]) for v in parts]) if parts else None
    return np.array(x.detach().cpu().float().numpy(), dtype=np.float32, copy=True)


class Stages:  # task 1288 part B: reads at fixed points of one request; every wrapper calls the original unchanged
    KEYS = ("_denoise_and_decode", "_before_step")

    def __init__(self, pipeline):
        self.p, self.st, self.err, self.n = pipeline, {}, [], {}
        self.inst = {k: pipeline.__dict__[k] for k in self.KEYS if k in pipeline.__dict__}
        self.enc0, self.dd0, self.before0 = pm.encode_references, pipeline._denoise_and_decode, pipeline._before_step
        _STAGES.append(self)

    def keep(self, name, fn):
        try:
            x = fn()
            if x is not None and name not in self.st:
                self.st[name] = x
        except Exception as e:  # a failed read is recorded, never raised into the request
            self.err.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")

    def dev(self, name, attr, width, count):  # a device tensor read back the way _denoise's own final readback does
        def read():
            if not self.n.get(count) or not self.n.get(width):
                return None
            x = pm.local_device_to_torch(getattr(self.p, attr).value)
            return _np(x.reshape(-1, self.n[width])[: self.n[count]])

        self.keep(name, read)

    def noise(self, out):  # from the driver's draw wrapper: (condition noise, video rows, audio rows) of the first draw
        if "noise-video" not in self.st:
            for k, x in zip(("noise-condition", "noise-video", "noise-audio"), out):
                self.keep(k, lambda x=x: _np(x))

    def step(self, k):  # from the driver's on_event at DenoiseStep k: the latents on the device after forward k
        self.dev(f"fwd{k}-video", "_tt_video", "video_c", "v")
        self.dev(f"fwd{k}-audio", "_tt_audio", "audio_c", "a")

    def install(self):
        def enc(*a, **kw):  # the clean encode of the reference pictures
            out = self.enc0(*a, **kw)
            self.keep("enc-video", lambda: _np(out[0]))
            self.keep("enc-audio", lambda: _np(out[1]))
            return out

        def dd(*a, **kw):  # the host rows as they enter the denoise: condition rows first (after the noise-aug)
            def counts():
                lay, v, au = kw["layout"], kw["video_rows"], kw["audio_rows"]
                c, ca = int(lay.num_condition_video_rows), int(lay.num_condition_audio_rows)
                self.n.update(cond=c, cond_a=ca, v=int(v.shape[0]) - c, a=int(au.shape[0]) - ca)
                self.n.update(video_c=int(v.shape[-1]), audio_c=int(au.shape[-1]))

            self.keep("counts", counts)
            self.keep("in-video", lambda: _np(kw["video_rows"]))
            self.keep("in-audio", lambda: _np(kw["audio_rows"]))
            self.keep("prompt", lambda: _np(kw["prompt_embeds"]))
            return self.dd0(*a, **kw)

        def before(*a, **kw):  # ahead of forward 1: what sits on the device
            if (a[1] if len(a) > 1 else kw.get("step")) == 0:
                self.dev("dev0-cond-video", "_tt_cond_video", "video_c", "cond")
                self.dev("dev0-cond-audio", "_tt_cond_audio", "audio_c", "cond_a")
                self.dev("dev0-video", "_tt_video", "video_c", "v")
                self.dev("dev0-audio", "_tt_audio", "audio_c", "a")
            return self.before0(*a, **kw)

        pm.encode_references, self.p._denoise_and_decode, self.p._before_step = enc, dd, before

    def restore(self):
        pm.encode_references = self.enc0
        for k in self.KEYS:
            self.p.__dict__.pop(k, None)
        self.p.__dict__.update(self.inst)

    def write(self, root, name):
        info = {"counts": dict(self.n), "errors": list(self.err), "arrays": {}}
        for k, x in self.st.items():
            tmp = root / f"{name}.st-{k}.tmp.npy"
            np.save(tmp, x)
            os.replace(tmp, root / f"{name}.st-{k}.npy")
            info["arrays"][k] = {"shape": list(x.shape), "sha256": hashlib.sha256(x.tobytes()).hexdigest()[:16],
                                 "mean": float(x.mean()), "finite": bool(np.isfinite(x).all())}
        return info

'''


def patch(src, dst, pairs, every=()):
    s = (P / src).read_text()
    for a, b in every:
        assert a in s, (src, a)
        s = s.replace(a, b)
    for a, b in pairs:
        assert s.count(a) == 1, (src, a, s.count(a))
        s = s.replace(a, b)
    out = D / dst
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(s)
    tmp.chmod(0o755 if dst.endswith(".sh") else 0o644)
    tmp.replace(out)
    print(dst, len(s.splitlines()), "lines")


patch(
    "t1275/drive_t1275.py",
    "drive_t1288.py",
    [
        ('"""task 1288\'s driver: a scripted copy of t1227/drive_t1227.py (make1275.py lists each change). Below: 1227\'s text.',
         '"""task 1288\'s driver: a scripted copy of t1275/drive_t1275.py (make1288.py lists each change). Below: its text.'),
        ('    "s6-d": ("ex4", "both", True), "hp-d": ("ex4h", "both", True),\n}',
         '    "s6-d": ("ex4", "both", True), "hp-d": ("ex4h", "both", True),\n'
         "    # task 1288: ex4's own pictures as two plain references at the authors' workflow shape and at 1152x640 x 158\n"
         '    "ap-d": ("ex4", "both", True), "mp-d": ("ex4", "both", True),\n}'),
        ('PLAIN_ONLY = ("p-d", "p-s", "sp-d", "fp-d", "s6-d", "hp-d")', 'PLAIN_ONLY = ("p-d", "p-s", "sp-d", "fp-d", "s6-d", "hp-d", "ap-d", "mp-d")'),
        ('"sp-d": (448, 256, 124), "hp-d": (896, 512, 158)}', '"sp-d": (448, 256, 124), "hp-d": (896, 512, 158), "ap-d": (1344, 768, 124), "mp-d": (1152, 640, 158)}'),
        ("\n@pytest.mark.parametrize", STAGES + "\n@pytest.mark.parametrize"),
        ("        req, held, steps, marks, lines = {}, {}, [], {}, []\n",
         "        req, held, steps, marks, lines = {}, {}, [], {}, []\n"
         '        stages = Stages(pipeline) if token == "fp-d" else None  # task 1288 part B: the twin\'s stage saves\n'),
        ("            out = draw0(generator, **kw)\n", "            out = draw0(generator, **kw)\n            if stages:\n                stages.noise(out)\n"),
        ("                steps.append(now)\n", "                steps.append(now)\n                if stages:\n                    stages.step(len(steps))\n"),
        ("        pm.build_ref2va_packed_sequence, pipeline._decode_video = pack, decode\n",
         "        pm.build_ref2va_packed_sequence, pipeline._decode_video = pack, decode\n        if stages:\n            stages.install()\n"),
        ("            pm.build_ref2va_packed_sequence, pipeline._decode_video = pack0, decode0\n",
         "            pm.build_ref2va_packed_sequence, pipeline._decode_video = pack0, decode0\n            if stages:\n                stages.restore()\n"),
        ('        rec["save_s"] = round(time.perf_counter() - end, 2)\n',
         '        if stages:\n            rec["stages"] = stages.write(ROOT, NAME)\n        rec["save_s"] = round(time.perf_counter() - end, 2)\n'),
    ],
    every=[("T1275", "T1288"), ("READY1275", "READY1288"), ("test_t1275", "test_t1288"), ("task 1275's driver", "task 1288's driver")],
)

patch(
    "t1257/drive_main1257.py",
    "drive_main1288.py",
    [
        ("\n@pytest.mark.parametrize", STAGES + "\n@pytest.mark.parametrize"),
        ("        def draw(*args, **kw):\n            out = draw0(*args, **kw)\n",
         "        stages = Stages(pipeline)  # task 1288 part B: the stage saves\n\n"
         "        def draw(*args, **kw):\n            out = draw0(*args, **kw)\n            stages.noise(out)\n"),
        ('            if type(ev).__name__ == "DenoiseStep":\n', '            if type(ev).__name__ == "DenoiseStep":\n                stages.step(int(ev.step))\n'),
        ("        pm.draw_request_latents = draw\n", "        pm.draw_request_latents = draw\n        stages.install()\n"),
        ('        _append("results.jsonl", rec)\n', '        rec["stages"] = stages.write(ROOT, NAME)\n        _append("results.jsonl", rec)\n'),
        ("        pm.draw_request_latents = draw0\n", "        pm.draw_request_latents = draw0\n        for s in _STAGES:\n            s.restore()\n"),
    ],
    every=[("T1257", "T1288"), ("test_t1257", "test_t1288m")],
)

Q = "/home/smarton/fasth3/data/t1288"
patch(
    "t1275/run1275.sh",
    "run1288.sh",
    [
        ("R=/home/smarton/fasth3/data/t1275; D=$P/t1275", f"R=/home/smarton/fasth3/data/t1275; Q={Q}; D=$P/t1288  # R: 1275's inputs, read in place; Q: this task's outputs"),
        ("lxa:s6-d | lxa:hp-d | twin:fp-d)", "lxa:ap-d | lxa:mp-d | twin:fp-d)"),
        ("TMPDIR=$R/tmp ", "TMPDIR=$Q/tmp "),
        ("O=$R/out/$LABEL\n", "O=$Q/out/$LABEL\n"),
        ("(cd $R/tmp && T1288_ROOT=$R/tmp/collect ", "(cd $Q/tmp && T1288_ROOT=$Q/tmp/collect "),
        ("hp-d) echo $((158 * 768 * 896)) ;;", "ap-d) echo $((124 * 1152 * 1344)) ;; mp-d) echo $((158 * 960 * 1152)) ;;"),
        ("mkdir -p $O/home $R/tmp;", "mkdir -p $O/home $Q/tmp;"),
        (">> $R/out/boxtime.txt' EXIT", ">> $Q/out/boxtime.txt' EXIT"),
        ("# run1275.sh <ltx-rt commit>", "# run1288.sh <ltx-rt commit>"),
        ("# One blx04 broker job of task #1275 on", "# One blx04 broker job of task #1288 on"),
        ("A scripted-by-hand copy of t1227/run1227.sh (job 477's runner). chain1275.sh submits it.",
         "A scripted copy of t1275/run1275.sh (make1288.py). chain1288.sh submits it."),
        ("Plan s6-d,hp-d:\n#       s6-d = job 477's request (ex4, both pictures plain, 1344x768 x 158) with this request's video shift at 6.0;\n"
         "#       hp-d = ex4's pictures at 896x512, 158 frames, shifts 12 / 3.",
         "Plan ap-d,mp-d:\n#       ap-d = ex4's two pictures plain at 1344x768 x 124 (the authors' workflow shape); mp-d = the same pictures\n"
         "#       at 1152x640 x 158 (resized by the pipeline's own 'match' rule); shifts 12 / 3 on both."),
        ("Plan fp-d = job 514's request.", "Plan fp-d = job 514's request, with the stage saves."),
    ],
    every=[("T1275", "T1288"), ("READY1275", "READY1288"), ("test_t1275", "test_t1288"), ("drive_t1275", "drive_t1288")],
)

patch(
    "t1257/runm1257.sh",
    "runm1288.sh",
    [
        ("R=/home/smarton/fasth3/data/t1257; D=", f"R=/home/smarton/fasth3/data/t1257; Q={Q}; D="),
        ("TMPDIR=$R/tmp ", "TMPDIR=$Q/tmp "),
        ("O=$R/out/main-fp-d\n", "O=$Q/out/main-fp-d\n"),
        ("(cd $R/tmp && T1288_ROOT=$R/tmp/collect-main ", "(cd $Q/tmp && T1288_ROOT=$Q/tmp/collect-main "),
        ("# t1257: main's arm, one clip, one model load.", "# task 1288: main's arm (job 514's request) with the stage saves, one clip, one model load. Copy of t1257/runm1257.sh."),
        ("trap 'rm -f $DRV' EXIT", "trap 'rm -f $DRV; echo \"$T1288_JOB main $(( $(date +%s) - START ))\" >> $Q/out/boxtime.txt' EXIT"),
    ],
    every=[("T1257", "T1288"), ("test_t1257", "test_t1288m"), ("drive_main1257", "drive_main1288")],
)
