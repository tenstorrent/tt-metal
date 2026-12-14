# mkblk1876.py REF1770 OUT: writes blk1876.py = task 1740's fold/ref1770.py (arm r3, never --fold-device) with
#  1. --dtype fp32|bf16 (bf16 = task 1843's Flash control split: transformer_blocks, context_embedder, token_refiner
#     and norm_out in bf16; proj_in, proj_out, audio_proj_in, audio_proj_out and the time embedder stay fp32; latents,
#     schedulers and VAEs fp32), --blocks-dir, --ref-forward FILE (repeatable: a kept forward00.pt to check v/va against);
#  2. passive recorders of forward 1 in task 1843's format (mkblk1843.py): inputs.pt, temb.pt, each top-level part,
#     blockNN.pt (written as each block ends, temp name then rename), B0-DONE after block 0, v.pt, va.pt, scalars.json;
#  3. a clean end (exit 0, DONE-f1) after forward 1: no later forward, no decode.
# Nothing else of the file changes; the added code only reads module inputs and outputs.
import sys

src = open(sys.argv[1]).read()


def patch(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new)


patch('a = ap.parse_args()\n', '''ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32",
                help="task 1876: bf16 = the block stack, context_embedder, token_refiner and norm_out in bfloat16 "
                     "(task 1843's Flash control split); the projections and the time embedder stay fp32")
ap.add_argument("--blocks-dir", default=None, help="task 1876: where forward 1's points go (default <out>/blocks-f1)")
ap.add_argument("--ref-forward", action="append", default=[],
                help="task 1876: NAME=forward00.pt of an earlier run; rel L2 and PCC of this run's v and va against it")
a = ap.parse_args()
if a.fold_device or a.which != "r3":
    raise SystemExit("blk1876: arm r3 without --fold-device only")
''')

patch('must_have(pipe)\ntransformer = pipe.transformer\n', '''must_have(pipe)
transformer = pipe.transformer
BF16_PARTS = ("transformer_blocks", "context_embedder", "token_refiner", "norm_out")
if a.dtype == "bf16":  # before the adapter is added, so PEFT makes its A and B in each target's own dtype
    _t = time.time()
    for _name in BF16_PARTS:
        getattr(transformer, _name).to(torch.bfloat16)
    gc.collect()
    say(f"blk1876: {BF16_PARTS} cast to bfloat16 in {time.time() - _t:.0f}s; memory {memory()}")
''')

anchor = "transformer.register_forward_hook(after_forward, with_kwargs=True)\n"
add = r'''
# ---- task 1876: passive recorders of forward 1 (task 1843's format), then a clean end ----
BD = Path(a.blocks_dir) if a.blocks_dir else out / "blocks-f1"
BD.mkdir(parents=True, exist_ok=True)
blk = {"t_block": None, "scalars": {}}


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for piece in iter(lambda: fh.read(1 << 24), b""):
            h.update(piece)
    return h.hexdigest()


def blk_save(name, value):
    f = BD / (name + ".pt")
    torch.save(value, str(f) + ".tmp")
    os.replace(str(f) + ".tmp", f)


def blk_put(name, value):
    if forward["n"] != 0:
        return
    vals = value if isinstance(value, (tuple, list)) else (value,)
    for k, v in enumerate(vals):
        if torch.is_tensor(v):
            blk_save(name + ("" if len(vals) == 1 else f".{k}"), v.detach().clone())


def blk_scalars(**more):
    blk["scalars"].update(more)
    f = BD / "scalars.json"
    Path(str(f) + ".tmp").write_text(json.dumps(blk["scalars"], indent=1, default=str) + "\n")
    os.replace(str(f) + ".tmp", f)


def blk_hook(name, also=None):
    def hook(module, args, output):
        blk_put(name, output)
        if also:
            blk_put(also, output)
    return hook


blk_points = []
for _name, _module in transformer.named_children():
    if isinstance(_module, torch.nn.ModuleList):
        continue
    _module.register_forward_hook(blk_hook(_name, "temb" if _name == "time_embedder" else None))
    blk_points.append(_name)
BLK_TOTAL = len(transformer.transformer_blocks)


def blk_block_hook(i):
    def hook(module, args, output):
        if forward["n"] != 0:
            return
        now = time.time()
        blk_put(f"block{i:02d}", output)
        took = now - (blk["t_block"] or forward["t"])
        blk["t_block"] = time.time()
        t0 = output[0] if isinstance(output, (tuple, list)) else output
        say(f"blk1876: block {i:02d} ({i + 1}/{BLK_TOTAL}) done at {now - forward['t']:.0f}s of forward 1 "
            f"(this block {took:.0f}s, save {blk['t_block'] - now:.1f}s); out {tuple(t0.shape)} {t0.dtype}; "
            f"memory {memory()}")
        progress(stage="blk1876", block=i, seconds=round(now - forward["t"], 1), block_seconds=round(took, 1))
        if i == 0:
            (BD / "B0-DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    return hook


for _i, _block in enumerate(transformer.transformer_blocks):
    _block.register_forward_hook(blk_block_hook(_i))


def blk_runs(mask):
    """[first, last+1] runs of the true rows of a 1-d mask."""
    rows = mask.nonzero().reshape(-1).tolist()
    runs = []
    for r in rows:
        if runs and runs[-1][1] == r:
            runs[-1][1] = r + 1
        else:
            runs.append([r, r + 1])
    return runs[:64]


def blk_pre(module, args, kwargs):
    if forward["n"] != 0:
        return
    blk_save("inputs", {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()
                        if k != "attention_kwargs"})
    info = {"shapes": {k: [list(v.shape), str(v.dtype)] for k, v in kwargs.items() if torch.is_tensor(v)}}
    try:
        ts = kwargs["timestep"]
        info["timestep"] = ts.detach().float().reshape(-1).tolist()
        info["video_sigmas"] = [float(s) for s in pipe.scheduler.sigmas]
        info["audio_sigmas"] = [float(s) for s in pipe.audio_scheduler.sigmas]
        streams = {}
        for s in ("text", "audio", "video"):
            idx = kwargs[f"{s}_indices"].reshape(-1)
            streams[s] = {"rows": int(idx.numel()), "packed_first": int(idx.min()), "packed_last": int(idx.max()),
                          "packed_contiguous_ascending": bool(torch.equal(idx, torch.arange(int(idx[0]), int(idx[0]) + idx.numel(), device=idx.device))),
                          "token_tags": sorted(set(kwargs["token_tags"].reshape(-1)[idx].tolist())),
                          "timestep_indices": sorted(set(kwargs["timestep_indices"].reshape(-1)[idx].tolist()))}
        info["streams"] = streams
        info["packed_rows"] = int(kwargs["position_ids"].shape[0])
        vi = kwargs["video_indices"].reshape(-1)
        tsi = kwargs["timestep_indices"].reshape(-1)[vi]
        tags = kwargs["token_tags"].reshape(-1)[vi]
        # the start picture's condition rows inside the video stream: the rows whose timestep index (their noise
        # level) or token tag differs from the most frequent one of the stream
        main_t, main_tag = int(tsi.mode().values), int(tags.mode().values)
        info["video_stream"] = {
            "rows": int(vi.numel()), "main_timestep_index": main_t, "main_token_tag": main_tag,
            "rows_with_other_timestep_index": blk_runs(tsi != main_t),
            "rows_with_other_token_tag": blk_runs(tags != main_tag),
            "timestep_of_index": {str(i): float(v) for i, v in enumerate(ts.detach().float().reshape(-1).tolist())},
            "position_ids_first_row": kwargs["position_ids"][vi[0]].tolist(),
            "position_ids_row_1008": kwargs["position_ids"][vi[min(1008, vi.numel() - 1)]].tolist(),
            "position_ids_last_row": kwargs["position_ids"][vi[-1]].tolist(),
        }
    except Exception as error:
        info["stream_info_error"] = repr(error)
    blk_scalars(**info)
    say(f"blk1876: forward 1 starts; inputs.pt and scalars.json are in {BD}; "
        f"streams {json.dumps(info.get('streams'))}; video stream {json.dumps(info.get('video_stream'))}")


def blk_cmp(mine, theirs):
    x, y = mine.detach().double().reshape(-1), theirs.detach().double().reshape(-1)
    if x.numel() != y.numel():
        return {"error": f"sizes {x.numel()} and {y.numel()}"}
    rel = float((x - y).norm() / y.norm())
    xc, yc = x - x.mean(), y - y.mean()
    return {"rel_l2_percent": round(100 * rel, 6), "pcc": float((xc * yc).sum() / (xc.norm() * yc.norm())),
            "max_abs_diff": float((x - y).abs().max())}


def blk_post(module, args, kwargs, output):
    if forward["n"] != 1:
        return
    seconds = time.time() - forward["t"]
    blk_save("v", output[0].detach().clone())
    blk_save("va", output[1].detach().clone())
    checks = {}
    for item in a.ref_forward:
        tag, _, path = item.partition("=")
        try:
            kept = torch.load(path)
            checks[tag] = {
                "file": path, "keys": {k: (list(v.shape) if torch.is_tensor(v) else v) for k, v in kept.items()},
                "x_equal": bool(torch.equal(kept["x"], kwargs["hidden_states"].detach().float())),
                "xa_equal": bool(torch.equal(kept["xa"], kwargs["audio_hidden_states"].detach().float())),
                "v": blk_cmp(output[0], kept["v"]), "va": blk_cmp(output[1], kept["va"]),
            }
        except Exception as error:
            checks[tag] = {"file": path, "error": repr(error)}
        say(f"blk1876: CHECK v/va of this run ({a.dtype}, {a.threads} threads) against {tag}: {json.dumps(checks[tag])}")
    blk_scalars(forward_seconds=round(seconds, 1), checks=checks, memory_gb=memory(),
                noise_given=noise_given, noise_sha256=[sha(d) for d in draws],
                noise_shapes=[list(d.shape) for d in draws], sdpa_chunked_calls=[dict(query=q, key=k, rows=r) for q, k, r in sdpa_seen],
                ended=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    say(f"blk1876: forward 1 took {seconds / 60:.2f} min and is on disk ({BD}): ending here (no later forward, no decode)")
    for d in (out, BD):
        (d / "DONE-f1").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    sys.stdout.flush()
    os._exit(0)


transformer.register_forward_pre_hook(blk_pre, with_kwargs=True)
transformer.register_forward_hook(blk_post, with_kwargs=True)
_split = {}
for _n, _p in transformer.named_parameters():
    _key = _n.split(".")[0] + (" (adapter)" if ".lora_" in _n else "")
    _split.setdefault(_key, set()).add(str(_p.dtype).replace("torch.", ""))
_split = {k: sorted(v) for k, v in _split.items()}
try:
    import peft as _peft
    _peft_version = _peft.__version__
except Exception:
    _peft_version = None
_files = {}
for _label, _path in ([("text-state.pt", out / "text-state.pt"), ("adapter", Path(a.weights)), ("image", Path(a.image)),
                       ("prompt_file", Path(a.prompt_file))]
                      + ([(f"noise-dir/{n}.pt", Path(a.noise_dir) / f"{n}.pt") for n in ("condition", "video", "audio")]
                         if a.noise_dir else [])):
    try:
        _files[_label] = {"path": str(_path), "sha256": file_sha(_path), "bytes": _path.stat().st_size}
    except Exception as error:
        _files[_label] = {"path": str(_path), "error": repr(error)}
blk_scalars(task=1876, arm=a.which, dtype=a.dtype, dtype_split=_split, bf16_parts=list(BF16_PARTS) if a.dtype == "bf16" else [],
            threads=a.threads, torch_threads=torch.get_num_threads(), cpus=sorted(os.sched_getaffinity(0)),
            torch=torch.__version__, diffusers=diffusers.__version__, peft=_peft_version, adapter="PEFT LoraConfig, unmerged (ref1770.py's own route)",
            recipe=recipe, files=_files, seed=a.seed, height=a.height, width=a.width, num_frames=a.num_frames,
            lx_shift=a.lx_shift, sdpa_chunk_gb=a.sdpa_chunk_gb, blocks=BLK_TOTAL, top_level_points=blk_points,
            host=os.uname().nodename, started=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
say(f"blk1876: recording forward 1 into {BD}; dtype {a.dtype}; parameter dtypes by part {json.dumps(_split)}; "
    f"top-level points {blk_points}; {BLK_TOTAL} blocks; peft {_peft_version}; files {json.dumps({k: v.get('sha256', v.get('error'))[:16] for k, v in _files.items()})}")
'''
patch(anchor, anchor + add)
open(sys.argv[2], "w").write(src)
