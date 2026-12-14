# builds drive1876.py from the sed copy of tt-project/t1843/drive1843.py (1843 -> 1876); every replacement must hit once
import sys
p = sys.argv[1]
s = open(p).read()
n = [0]
def rep(old, new, count=1):
    c = s_holder[0].count(old)
    assert c == count, (c, count, old[:90])
    s_holder[0] = s_holder[0].replace(old, new)
    n[0] += 1
def cut(start, end, new):
    t = s_holder[0]
    i = t.index(start); j = t.index(end, i)
    assert t.count(start) == 1, start[:60]
    s_holder[0] = t[:i] + new + t[j:]
    n[0] += 1
s_holder = [s]

HEAD = '''# t1876 device driver (a copy of tt-project/t1843/drive1843.py, adapted): LightX2V v1.3 as served (ltx-rt tip), FORWARD 1
# ONLY: the hidden state after every one of the 50 transformer blocks and the points around them, read back from the mesh.
#   case: hedgehog ex4 start picture (image=, anchored first), seed 44, 107 frames, 1344x768, MiniMaxH3TurboPipeline with
#   the adapter minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16 (strength 1.0), task t2va, 4 forwards (num_inference_steps=5).
#   start noise: the three files of task 1825's CPU arms (noise-condition.pt, noise-video.pt, noise-audio.pt), fed through
#   the draw hook (patchified by the tree's own patchify_video_latents) and compared with our own draw of seed 44.
#   T1876_FEED_PROMPT=1: the authors' prompt rows (T1876_PROMPT_ROWS, a dict with encoder_hidden_states) in place of our
#   text encoder's. T1876_FEED_COND=1: the authors' condition rows (x[:, :1008] of T1876_REF/forward00.pt) in place of our
#   VAE encode of the picture. T1876_FEED_PACKED_DIR: the authors' block-0 input (token_refiner.pt, proj_in.pt,
#   audio_proj_in.pt of their recorder) in place of ours, right before block 0 (the fed arm).
# Nothing in the tree is edited: class-level wrappers set by this file. The denoise must be untraced (the 4x8 preset's
# trace_denoise is False; a traced forward is refused). The loop is stopped after forward 1: no forward 2, no decode.
# Files, under T1876_OUT: blocks-f1/ inputs.pt, temb.pt, context_embedder.pt, token_refiner.pt, proj_in.pt (target video
#   rows), audio_proj_in.pt, packed.pt (the blocks' input), block00..block49.pt, norm_out.pt, proj_out.pt,
#   audio_proj_out.pt, v.pt, va.pt, scalars.json; points.json; DONE-f1 or PARTIAL-f1.
# Packed points are [1, sequence length, C] in the DEVICE's row order: text | condition video (the start picture's rows)
# | audio | target video; padding rows are not saved. The ranges are in points.json (layout) and scalars.json (layout).
# Env: T1876_OUT, T1876_PROMPT_FILE, T1876_NOISE, T1876_REF, T1876_PICTURE, T1876_ADAPTER, T1876_DEADLINE,
#      T1876_STOP_FILE, T1876_SHA, T1876_BUILD, T1876_SLOTS (only these blocks: ends PARTIAL), T1876_REDO=1, T1876_MID.
# A job that ends early is sent again: a point whose file is there is skipped (the highest block on disk is read once
# more and compared: resume_check).
import glob
'''
t = s_holder[0]
i = t.index("import hashlib\n")
s_holder[0] = HEAD + t[i:]

rep("from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf\n",
    "from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt\n")
rep("from loguru import logger\n", "from loguru import logger\nfrom PIL import Image\n")

cut('MODE = os.environ.get("T1876_MODE", "both")\n', 'G = {"live": None', '''MODE = os.environ.get("T1876_MODE", "f1")
PROMPT_FILE = Path(os.environ["T1876_PROMPT_FILE"])
NOISE = Path(os.environ["T1876_NOISE"])
REF = Path(os.environ.get("T1876_REF") or "/nonexistent")
PICTURE = Path(os.environ["T1876_PICTURE"])
ADAPTER = Path(os.environ["T1876_ADAPTER"])
DEADLINE = float(os.environ.get("T1876_DEADLINE", "0") or 0)
STOP_FILE = Path(os.environ.get("T1876_STOP_FILE") or OUT / "stop")
REDO = os.environ.get("T1876_REDO") == "1"
_mid = os.environ.get("T1876_MID", "").strip()
MID = None if not _mid else "all" if _mid == "all" else {int(v) for v in _mid.split(",")}
_slots = os.environ.get("T1876_SLOTS", "").strip()
SLOTS = None if not _slots else {int(v) for v in _slots.split(",")}
B0STEPS = os.environ.get("T1876_B0STEPS") == "1"
WREAD = os.environ.get("T1876_WREAD") == "1"
SEED, FRAMES, W, H = 44, 107, 1344, 768
FORWARDS = 4
READ_MARGIN_S = 6.0  # no read starts this close to the deadline

# the served LightX2V load (the serving project's keys, as tt-project/t1839/job1839.sh arm served): its two off keys,
# strength and video shift; MINIMAX_H3_STEP_CACHE=0 is this job's own (the read-backs need the plain forward call)
FILE_KEYS = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0", "MINIMAX_H3_LORA_STRENGTH": "1.0",
             "MINIMAX_H3_VIDEO_SHIFT": "6.0", "MINIMAX_H3_STEP_CACHE": "0"}
ABSENT_KEYS = ("H3_SOL_DENSE_JOB", "H3_SOL_SPARSE_STEPS_JOB", "H3_SOL_SPARSE_STEPS", "H3_SOL_DENSE_STEPS_JOB",
               "H3_SOL_POOLED", "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_FLASH_STEPS_JOB", "MINIMAX_H3_SDPA_LOFI_FORWARDS",
               "MINIMAX_H3_SAMPLER", "MINIMAX_H3_AGMM_MODE", "H3_TRANSFORMER_FILE", "MINIMAX_H3_LORA_PATH",
               "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_DENSE_LAYERS")
ZERO_KEYS = ()
RECORD_KEYS = ("MINIMAX_H3_AGMM_TABLE_FLOOR", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED", "TT_VISIBLE_DEVICES",
               "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_AUDIO_SHIFT", "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM",
               "T1876_HIFI4", "T1876_APPROX", "T1876_FEED_PROMPT", "T1876_PROMPT_ROWS", "T1876_FEED_COND",
               "T1876_FEED_PACKED_DIR", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_QKV_MM_FIDELITY",
               "MINIMAX_H3_FF_UP_MM_FIDELITY")

if MODE != "f1":
    raise RuntimeError(f"T1876 refused: T1876_MODE is f1 (forward 1 only), not {MODE!r}")
if not ADAPTER.is_file():
    raise RuntimeError(f"T1876 refused: no adapter file {ADAPTER}")
_bad = {k: os.environ.get(k) for k, v in FILE_KEYS.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1876 refused: the keys of the served LightX2V load are {FILE_KEYS}, the environment has {_bad}")
_bad = {k: os.environ[k] for k in ABSENT_KEYS if k in os.environ}
if _bad:
    raise RuntimeError(f"T1876 refused: these keys change the forwards and must not be set: {_bad}")
if os.environ.get("MINIMAX_H3_DYNAMIC_LENGTH") != "0":
    raise RuntimeError("T1876 refused: MINIMAX_H3_DYNAMIC_LENGTH=0 (the served, bucketed path) is not set")


def _aiclk():
    """The chips' clock in MHz from the driver's sysfs files, now: [lowest, highest, chips read] (a read only)."""
    v = []
    for f in glob.glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            v.append(int(open(f).read().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return [min(v), max(v), len(v)] if v else None


def _load1():
    return float(open("/proc/loadavg").read().split()[0])


''')

cut("def _draw(generator, **kw):\n", "pm.draw_request_latents = _draw\n", '''def _draw(generator, **kw):
    """The three start-noise files of task 1825's CPU arms in place of our own draw (which is made too, and compared)."""
    cond, video, audio = _orig_draw(generator, **kw)
    facts = {"folder": str(NOISE)}
    try:
        facts["record_noise_sha256"] = json.loads((NOISE / "record.json").read_text()).get("noise_sha256")
    except Exception as exc:  # noqa: BLE001
        facts["record_noise_sha256"] = f"not read: {type(exc).__name__}"
    out = []
    for name, ours in (("noise-condition", cond), ("noise-video", video), ("noise-audio", audio)):
        if ours is None:
            raise RuntimeError(f"T1876 refused: this request draws no {name} (no start picture in the request?)")
        given = _load(NOISE / f"{name}.pt")
        if not torch.is_tensor(given) or given.numel() != ours.numel():
            raise RuntimeError(f"T1876 refused: {name}.pt is {tuple(getattr(given, 'shape', ()))}, this request "
                               f"draws {tuple(ours.shape)}")
        sha_file, sha_tensor, file_shape = _file_sha(NOISE / f"{name}.pt"), _tensor_sha(given), list(given.shape)
        how = "the file's values as they are"
        rows = given
        if given.dim() == 5:  # latent noise [1, C, T, H, W]: to rows by the tree's own patchify, as its draw does
            rows = pm.patchify_video_latents(given.float(), tuple(kw["patch_size"]))
            how = "the file's values, to rows by the tree's patchify_video_latents"
        rows = rows.reshape(ours.shape).to(ours.dtype).clone()
        facts[name] = {"file_shape": file_shape, "shape": list(rows.shape), "dtype": str(given.dtype),
                       "sha256_file": sha_file, "sha256_tensor": sha_tensor, "sha256_rows_fed": _tensor_sha(rows),
                       "sha256_rows_our_draw": _tensor_sha(ours), "equals_our_draw": bool(torch.equal(rows, ours)),
                       "max_abs_to_our_draw": float((rows - ours).abs().max()), "fed": how}
        out.append(rows)
    G["noise"] = facts
    _log(f"noise: {json.dumps(facts, default=str)[:1800]}")
    return out[0], out[1], out[2]


''')

# the fed arm: the authors' block-0 input, in the device's order text | condition | audio | target video
cut('    l, au, seq = L["l"], L["a"], L["seq"]\n', "    fed = typed_tensor_2dshard(", '''    l, c, au, seq = L["l"], L["c"], L["a"], L["seq"]
    facts = {"source": str(src), "buffer": list(host.shape), "dtype": str(host.dtype),
             "rows": {"text": [0, l], "condition_video": [l, l + c], "audio": [l + c, l + c + au],
                      "video": [l + c + au, seq]},
             "authors_proj_in_order": "taken as [condition rows | target rows] (their hidden_states order)"}
    for name, lo, hi, skip in (("token_refiner", 0, l, 0), ("proj_in", l, l + c, 0),
                               ("audio_proj_in", l + c, l + c + au, 0), ("proj_in", l + c + au, seq, c)):
        t = _load(src / f"{name}.pt").detach()
        t = t.reshape(-1, t.shape[-1])
        key = f"{name}[{lo}:{hi}]"
        if name == "proj_in" and t.shape[0] == seq - l - c - au:  # target rows only: the condition block stays ours
            if skip == 0:
                facts["condition_rows"] = "ours (the fed proj_in.pt holds target rows only)"
                continue
            skip = 0
        if t.shape[0] < skip + hi - lo or t.shape[1] != flat.shape[1]:
            raise RuntimeError(f"T1876 refused: {name} {tuple(t.shape)} does not fit rows {lo}:{hi} x {flat.shape[1]}")
        t = t[skip : skip + hi - lo]
        facts[f"{key}_theirs_dtype"] = str(t.dtype)
        facts[f"{key}_ours_against_fed"] = _against(ours[lo:hi], t.float())
        flat[lo:hi] = t.to(torch.bfloat16).to(flat.dtype)
''')

rep('''        ref = L["ref"].get(i)
        if ref is not None:  # the authors' inputs of this forward, in fp32
            f["inputs_against_authors"] = {"x": _against(x.float(), ref["x"].float()),
                                           "xa": _against(xa.float(), ref["xa"].float())}
''', '''        ref = L["ref"].get(i)
        if ref is not None:  # the authors' inputs of this forward, in fp32: their x is [condition rows | target rows]
            try:
                rx = ref["x"].reshape(-1, ref["x"].shape[-1]).float()
                f["inputs_against_authors"] = {"x_target_rows": _against(x.float(), rx[L["c"]:]),
                                               "xa": _against(xa.float(), ref["xa"].float()),
                                               "note": "ours as read from the device (bf16)"}
            except Exception as exc:  # noqa: BLE001 (a record only)
                f["inputs_against_authors"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
''')

rep('''        ref = L["ref"].get(n - 1)
        if ref is not None and "v" in ref:
            f["v_against_authors"] = {
                "v": _against(_rows(_rd(out[0], "rep", L), L["v"]).float(), ref["v"].float()),
                "va": _against(_rows(_rd(out[1], "rep", L), L["a"]).float(), ref["va"].float())}
''', '''        ref = L["ref"].get(n - 1)
        if ref is not None and "v" in ref:
            try:  # a record only; the authors' v is [condition rows | target rows]
                rv = ref["v"].reshape(-1, ref["v"].shape[-1]).float()
                f["v_against_authors"] = {
                    "v_target_rows": _against(_rows(_rd(out[0], "rep", L), L["v"]).float(), rv[L["c"]:]),
                    "va": _against(_rows(_rd(out[1], "rep", L), L["a"]).float(), ref["va"].float())}
            except Exception as exc:  # noqa: BLE001
                f["v_against_authors"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
''')

rep("pf.MiniMaxH3FlashPipeline", "pm.MiniMaxH3Pipeline", 7)

cut('    if layout.num_condition_video_rows or layout.num_condition_audio_rows:\n', '    endpoints = self._step_endpoints(sch, asch)\n', '''    nc = int(layout.num_condition_video_rows)
    if layout.num_condition_audio_rows or nc == 0:
        raise RuntimeError(f"T1876 refused: {nc} video and {layout.num_condition_audio_rows} audio condition rows; "
                           "the case has a start picture only")
    if pm._step_cache_threshold(a["step_cache_default"]) > 0:
        raise RuntimeError("T1876 refused: the step cache is on for this request; send with MINIMAX_H3_STEP_CACHE=0")
    l_len, v, au = int(layout.text_indices.shape[0]), int(a["video_rows"].shape[0]) - nc, int(a["audio_rows"].shape[0])
    seq = int(layout.sequence_length)
    if seq != l_len + nc + au + v:
        raise RuntimeError(f"T1876 refused: packed length {seq} is not text {l_len} + condition {nc} + audio {au} + "
                           f"video {v}")
    kept = tuple(range(len(tr.transformer_blocks)))
    # the device's packed order (pipeline_minimax_h3._denoise: audio_start = text + condition rows, video_start =
    # audio_start + audio rows): text | condition video | audio | target video
    ranges = {"text": [0, l_len], "condition_video": [l_len, l_len + nc], "audio": [l_len + nc, l_len + nc + au],
              "video": [l_len + nc + au, seq]}
    vi = layout.video_indices.long()
    in_order = bool(torch.equal(layout.text_indices.long(), torch.arange(*ranges["text"]))
                    and torch.equal(vi[:nc], torch.arange(*ranges["condition_video"]))
                    and torch.equal(layout.audio_indices.long(), torch.arange(*ranges["audio"]))
                    and torch.equal(vi[nc:], torch.arange(*ranges["video"])))
''')

cut('    prompt_fed = None\n', '    po, apo = tr._output_projections or (tr.proj_out, tr.audio_proj_out)\n', '''    prompt_fed = None
    if os.environ.get("T1876_FEED_PROMPT") == "1":  # the authors' prompt rows in place of our text encoder's
        try:
            theirs = _load(Path(os.environ["T1876_PROMPT_ROWS"]))["encoder_hidden_states"].float()
            theirs = theirs.reshape(-1, theirs.shape[-1])
            if prompt_host is None or torch.is_tensor(pe) or tuple(theirs.shape) != tuple(prompt_host.shape[1:]):
                raise RuntimeError(f"the authors' prompt rows {tuple(theirs.shape)} do not fit ours "
                                   f"{None if prompt_host is None else tuple(prompt_host.shape)}")
            new = prompt_full.clone().float()
            new.reshape(-1, new.shape[-1])[:l_len] = theirs
            fed_t = bf16_tensor(new, device=self.mesh_device)
            back = local_device_to_torch(fed_t).float()
            if tuple(back.shape) != tuple(prompt_full.shape) or tuple(fed_t.shape) != tuple(pe.shape):
                raise RuntimeError(f"the fed prompt rows came back as {tuple(back.shape)} (device {tuple(fed_t.shape)}), "
                                   f"ours were {tuple(prompt_full.shape)} (device {tuple(pe.shape)})")
            bk = back.reshape(-1, back.shape[-1])[:l_len]
            prompt_fed = {"fed": True, "ours_against_authors": _against(prompt_host[0].float(), theirs),
                          "fed_against_authors": _against(bk, theirs),
                          "on_device_equals_bf16_of_authors": bool(torch.equal(bk, theirs.to(torch.bfloat16).float())),
                          "source": os.environ["T1876_PROMPT_ROWS"], "sha256_authors_rows": _tensor_sha(theirs),
                          "sha256_file": _file_sha(Path(os.environ["T1876_PROMPT_ROWS"]))}
            a["prompt_embeds"] = fed_t
            prompt_host = bk.clone().unsqueeze(0)
        except Exception as exc:  # noqa: BLE001 (our own text encoder's rows stay; on record)
            a["prompt_embeds"] = pe
            prompt_fed = {"fed": False, "error": f"{type(exc).__name__}: {str(exc)[:400]}"}
        _log(f"prompt rows: {json.dumps(prompt_fed, default=str)[:900]}")
    # the picture's condition rows: ours (our VAE encode mixed with the fed condition noise) against the authors'
    cond_facts = {"rows": nc, "fed": False, "source": "our own VAE encode of the start picture, mixed with the fed "
                  "condition noise by the pipeline"}
    try:
        ours_c = a["video_rows"][:nc].float().clone()
        cond_facts["sha256_ours"] = _tensor_sha(ours_c)
        if 0 in ref:
            rx = ref[0]["x"].reshape(-1, ref[0]["x"].shape[-1]).float()
            if rx.shape[0] == nc + v and rx.shape[1] == ours_c.shape[1]:
                cond_facts["ours_against_authors"] = _against(ours_c, rx[:nc])
                cond_facts["target_rows_equal_authors_x"] = bool(torch.equal(a["video_rows"][nc:].float(), rx[nc:]))
                cond_facts["audio_rows_equal_authors_xa"] = bool(
                    torch.equal(a["audio_rows"].float(), ref[0]["xa"].reshape(a["audio_rows"].shape).float()))
                if os.environ.get("T1876_FEED_COND") == "1":
                    pcc = cond_facts["ours_against_authors"].get("pcc")
                    if pcc is not None and pcc > 0.9:
                        new_rows = a["video_rows"].clone()
                        new_rows[:nc] = rx[:nc].to(new_rows.dtype)
                        a["video_rows"] = new_rows
                        cond_facts.update(fed=True, sha256_fed=_tensor_sha(rx[:nc]),
                                          source=f"the authors' condition rows (x[:, :{nc}] of {REF / 'forward00.pt'}), "
                                                 "uploaded by the pipeline as bf16")
                    else:
                        cond_facts["why_not_fed"] = f"pcc {pcc} of ours against the authors' is not over 0.9"
            else:
                cond_facts["authors_x_shape"] = list(ref[0]["x"].shape)
    except Exception as exc:  # noqa: BLE001 (ours stay; on record)
        cond_facts["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    _log(f"condition rows: {json.dumps(cond_facts, default=str)[:900]}")
''')

rep('''"feed": armed["feed"], "seq": seq, "v": v, "a": au, "l": l_len, "rung": None,''',
    '''"feed": armed["feed"], "seq": seq, "v": v, "a": au, "l": l_len, "c": nc, "cond_facts": cond_facts, "rung": None,''')
rep('''            "text_indices": torch.arange(*ranges["text"]), "video_indices": torch.arange(*ranges["video"]),''',
    '''            "text_indices": torch.arange(*ranges["text"]), "video_indices": torch.arange(*ranges["video"]),
            "condition_indices": torch.arange(*ranges["condition_video"]),
            "condition_hidden_states": a["video_rows"][:nc].clone().unsqueeze(0),''')
rep('''            "row_order": "the device's packed order: text | audio | video (padding rows not saved); token_tags, "''',
    '''            "row_order": "the device's packed order: text | condition video (the start picture) | audio | target "
                         "video (padding rows not saved); hidden_states holds the target video rows only; token_tags, "''')
rep('''        layout={"order": "text | audio | video | padding", **ranges, "sequence_length": seq,''',
    '''        layout={"order": "text | condition_video | audio | video | padding", **ranges, "sequence_length": seq,
                "condition_rows": {"rows": nc, "range": ranges["condition_video"], "what": "the start picture's "
                                   "latent frame (anchor first), between the text rows and the audio rows"},''')
rep('''                "streams": {"text_rows": l_len, "audio_rows": au, "video_rows": v,''',
    '''                "streams": {"text_rows": l_len, "condition_video_rows": nc, "audio_rows": au, "video_rows": v,''')
rep('''                         "audio_rows": int(caps.audio_rows)}},''',
    '''                         "audio_rows": int(caps.audio_rows),
                         "condition_video_rows": int(caps.condition_video_rows)}},''')
rep('''        slot_map={"kept": list(kept), "dropped": [int(s) for s in self.flash_layout.dropped_blocks],''',
    '''        slot_map={"kept": list(kept), "dropped": [],''')
rep('''                  "gate": float(self.flash_layout.gate), "slot_roles": list(roles)},''',
    '''                  "slot_roles": list(roles)},''')
rep('''                  "step_cache_default_of_the_request": a["step_cache_default"], "step_cache": "off",''',
    '''                  "step_cache_default_of_the_request": a["step_cache_default"],
                  "step_cache": "off (MINIMAX_H3_STEP_CACHE=0, this job's own key)",
                  "keyframe_anchors": list(a["keyframe_anchors"]), "task": str(getattr(self, "task", None)),''')
rep('''        "gate": float(pipe.flash_layout.gate), "authors": authors,''',
    '''        "authors": authors, "layout": G["facts"].get("layout"), "condition_rows": L.get("cond_facts"),
        "prompt_fed": L.get("prompt_fed"), "noise": G["noise"], "adapter": G["facts"].get("adapter"),
        "aiclk_mhz_lowest_highest_chips": _aiclk(), "load1": _load1(),''')
rep('''               case={"seed": SEED, "frames": FRAMES, "width": W, "height": H, "forwards": FORWARDS, "task": "t2va"},''',
    '''               case={"seed": SEED, "frames": FRAMES, "width": W, "height": H, "forwards": FORWARDS, "task": "t2va",
                     "request": "image= (the start picture alone), num_inference_steps=5", "picture": str(PICTURE),
                     "model": "LightX2V v1.3 (MiniMaxH3TurboPipeline), forward 1 only"},
               prompt_fed=None if L is None else L.get("prompt_fed"),
               condition_rows=None if L is None else L.get("cond_facts"),''')
rep('''    want = {"f1": [1], "f2": [2], "both": [1, 2]}[MODE]''', '''    want = [1]''')
rep('''        record = json.loads((REF / "record.json").read_text())''',
    '''        record = json.loads((NOISE / "record.json").read_text())''')
cut('''        pipeline = pm.MiniMaxH3Pipeline.create_pipeline(\n''', '''        ladder = _serve_ladder(pipeline)\n''',
    '''        image = Image.open(PICTURE).convert("RGB")
        if image.size != (W, H):
            raise RuntimeError(f"T1876 refused: the picture {PICTURE} is {image.size}, not {(W, H)}")
        G["facts"]["picture"] = {"file": str(PICTURE), "sha256": _file_sha(PICTURE), "size": list(image.size)}
        # the step adapters load only through the Turbo pipeline; the arguments are tt-project/t1839/drive1839.py's
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="t2va",
            dit_fsdp=False, vae_output_type="yuv420", warmup=False, lora_path=str(ADAPTER), lora_strength=1.0)
        shifts = [float(pipeline.video_shift), float(pipeline.audio_shift)]
        if shifts != [6.0, 3.0]:
            raise RuntimeError(f"T1876 refused: the shifts are {shifts}, the case has 6.0 / 3.0")
        facts = {"file": str(ADAPTER), "bytes": ADAPTER.stat().st_size, "sha256": _file_sha(ADAPTER),
                 "lora_digest": str(getattr(pipeline, "_lora_digest", None)), "strength": float(pipeline.lora_strength),
                 "merged": [getattr(pipeline, k, None) for k in ("merged_targets", "merged_dense", "merged_sets")],
                 "pipeline": type(pipeline).__name__, "hyperflow": getattr(pipeline, "hyperflow", None) is not None,
                 "bundle_rungs": getattr(pipeline, "base_timesteps", None), "shifts": shifts}
        for key, fn in (("sol_preset", lambda: pipeline._sol_preset()),
                        ("sol_schedule", lambda: repr(pipeline._requested_sol_schedule()))):
            try:
                facts[key] = fn()
            except Exception as exc:  # noqa: BLE001
                facts[key] = f"unread: {type(exc).__name__}"
        G["facts"]["adapter"] = facts
        _log(f"adapter: {json.dumps(facts, default=str)[:900]}")
        _log(f"chip clock MHz [lowest, highest, chips] {_aiclk()}, load1 {_load1()} (after the load)")
''')
rep('''    G["armed"] = {"read": set(todo), "feed": 2 in todo}
    os.environ["H3_SOL_DENSE_JOB"] = "1"  # the dense arm of task 1792's kit: every forward dense
    job["env_at_call"] = {"H3_SOL_DENSE_JOB": "1"}
''', '''    G["armed"] = {"read": set(todo), "feed": False}
    job["aiclk_before_request"], job["load1_before_request"] = _aiclk(), _load1()
''')
rep('''        pipeline(prompt, seed=SEED, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES,
                 height=H, width=W)''', '''        pipeline(prompt, seed=SEED, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES,
                 height=H, width=W, image=image)''')
rep('''        job.update(request_s=round(time.time() - t1, 1), writer_errors_late=late,''',
    '''        job.update(request_s=round(time.time() - t1, 1), writer_errors_late=late, aiclk_end=_aiclk(), load1_end=_load1(),''')
rep('''        _log(f"job ends: {json.dumps(job, default=str)[:1500]}")''',
    '''        _log(f"chip clock MHz [lowest, highest, chips] {_aiclk()}, load1 {_load1()} (at the end)")
        _log(f"job ends: {json.dumps(job, default=str)[:1500]}")''')
open(p, "w").write(s_holder[0])
print("replacements", n[0])
