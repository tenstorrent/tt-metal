"""make1275.py: writes task 1275's two drivers as scripted copies, each change checked by its exact text and count.
 drive_t1275.py     from t1227/drive_t1227.py (job 477's driver): arm S (video shift 6.0 on the request), arm H
                    (896x512 x 158) and, with T1275_MAIN=1, the twin (the pipeline built with job 514's kwargs).
 drive_mainc1275.py from t1257/drive_main1257.py (job 514's driver): tt-metal main at its own default load line
                    (no bucket_denoise kwarg, so the preset's dynamic length and FSDP apply; a transformer leaf
                    that is not on disk is converted in memory, nothing large written).
Run: python -I make1275.py (CPU only, reads and writes only tt-project/t1227, t1257 (read) and t1275 (write))."""
from pathlib import Path

P = Path(__file__).resolve().parent.parent


def sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count or (count is None and n > 0), (old[:80], n, count)
    return text.replace(old, new)


def driver():
    s = (P / "t1227" / "drive_t1227.py").read_text()
    s = sub(s, "T1227", "T1275", None)
    s = sub(s, "test_t1227", "test_t1275")
    s = sub(s, "# READY1227", "# READY1275")
    s = sub(s, "run1227.sh", "run1275.sh", None)
    s = sub(
        s,
        '    "sp-d": ("ex4s", "both", True), "fp-d": ("ex4", "both", True),\n}',
        '    "sp-d": ("ex4s", "both", True), "fp-d": ("ex4", "both", True),\n'
        "    # task 1275: arm S (job 477's request with the request's video shift at SHIFTS), arm H (ex4's pictures at 896x512)\n"
        '    "s6-d": ("ex4", "both", True), "hp-d": ("ex4h", "both", True),\n}',
    )
    s = sub(s, 'PLAIN_ONLY = ("p-d", "p-s", "sp-d", "fp-d")', 'PLAIN_ONLY = ("p-d", "p-s", "sp-d", "fp-d", "s6-d", "hp-d")')
    s = sub(s, '"f124a-d": (1344, 768, 124), "sp-d": (448, 256, 124)}', '"f124a-d": (1344, 768, 124), "sp-d": (448, 256, 124), "hp-d": (896, 512, 158)}')
    line = 'VIDEO_SHIFT, AUDIO_SHIFT, DIGEST = 12.0, 3.0, "e470d3043fb3"  # the adapter file\'s sha256 starts with DIGEST\n'
    s = sub(
        s,
        line,
        line
        + "SHIFTS = {\"s6-d\": 6.0}  # task 1275 arm S: this request's video shift (the schedulers are built per request)\n"
        + 'MAIN = os.environ.get("T1275_MAIN") == "1"  # the twin: the pipeline built with job 514\'s kwargs (drive_main1257.py)\n'
        + "ATTRS = (\n"
        + '    "task video_shift audio_shift coresident vae_residency_mode trace_denoise bucket_denoise dynamic_length "\n'
        + '    "encoder_dynamic_length agmm_mode trace_audio bucket_ladder vae_output_type dit_fsdp max_sequence_length "\n'
        + '    "transformer_subfolder lora_strength"\n'
        + ").split()  # drive_main1257.py's list: the twin's values sit beside job 514's setup.jsonl key by key\n"
        + "\n\n"
        + "def _plain(v):\n"
        + "    return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)[:200]\n"
        + "\n\n"
        + "def _sigmas(shift, n):  # the flow-match grid of n steps under a shift: k s / (1 + (k - 1) s)\n"
        + "    return [shift * x / (1 + (shift - 1) * x) for x in [1 - i / (n - 1) for i in range(n)]]\n",
    )
    s = sub(
        s,
        'vae_output_type="yuv420", warmup=False, lora_path=ADAPTER, lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)\n'
        "    pipeline.trace_audio, pipeline._warming_audio_trace = False, True  #",
        'vae_output_type="yuv420", warmup=False, lora_path=ADAPTER, lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT,\n'
        '        **({"bucket_denoise": False, "trace_audio": False, "dit_fsdp": None} if MAIN else {}))  # MAIN: job 514\'s kwargs\n'
        "    if not MAIN:\n"
        "        pipeline.trace_audio, pipeline._warming_audio_trace = False, True  #",
    )
    s = sub(
        s,
        '"dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),\n    }\n',
        '"dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),\n'
        '        "main_kwargs": MAIN, "attrs": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},\n    }\n',
    )
    s = sub(
        s,
        "        if dense:\n            os.environ[policy.SOL_DENSE_JOB_ENV] = \"1\"",
        "        if dense and not MAIN:\n            os.environ[policy.SOL_DENSE_JOB_ENV] = \"1\"",
    )
    s = sub(
        s,
        "        t = time.perf_counter()\n        try:\n            out = pipeline(case[\"video_prompt\"], seed=SEED,",
        "        if token in SHIFTS:  # read by _build_schedulers on each request; put back in the finally below\n"
        "            pipeline.video_shift = SHIFTS[token]\n"
        "        t = time.perf_counter()\n        try:\n            out = pipeline(case[\"video_prompt\"], seed=SEED,",
    )
    s = sub(
        s,
        "            pipeline.__dict__.pop(\"_resolve_explicit_canvas\", None)\n",
        "            pipeline.__dict__.pop(\"_resolve_explicit_canvas\", None)\n"
        "            pipeline.video_shift = VIDEO_SHIFT\n",
    )
    s = sub(s, '({policy.SOL_DENSE_JOB_ENV: "1 (this request)"} if dense else {})', '({policy.SOL_DENSE_JOB_ENV: "1 (this request)"} if dense and not MAIN else {})')
    s = sub(
        s,
        '            "switches": switches, **loaded,\n',
        '            "switches": switches, **loaded,\n            "video_shift_request": SHIFTS.get(token, VIDEO_SHIFT), "audio_shift_request": AUDIO_SHIFT,\n',
    )
    old = '            (token in SIZES or all(noise.get(k) == v for k, v in JOB411.items()), f"noise {noise} is not job 411\'s {JOB411}"),\n        ]\n'
    s = sub(
        s,
        old,
        old[: -len("        ]\n")]
        + "            (len(req.get(\"video_sigmas\", [])) == asked and all(abs(a - b) < 2e-4 for a, b in zip(req[\"video_sigmas\"], _sigmas(SHIFTS.get(token, VIDEO_SHIFT), asked))),\n"
        + "             f\"video sigmas {req.get('video_sigmas')} are not shift {SHIFTS.get(token, VIDEO_SHIFT)}'s {[round(x, 5) for x in _sigmas(SHIFTS.get(token, VIDEO_SHIFT), asked)]}\"),\n"
        + "            (len(req.get(\"audio_sigmas\", [])) == asked and all(abs(a - b) < 2e-4 for a, b in zip(req[\"audio_sigmas\"], _sigmas(AUDIO_SHIFT, asked))),\n"
        + "             f\"audio sigmas {req.get('audio_sigmas')} are not shift {AUDIO_SHIFT}'s\"),\n"
        + "        ]\n",
    )
    head = '"""task 1275\'s driver: a scripted copy of t1227/drive_t1227.py (make1275.py lists each change). Below: 1227\'s text.\n'
    assert s.startswith('"""'), s[:40]
    s = head + s[3:]
    (P / "t1275" / "drive_t1275.py").write_text(s)
    return s.count("\n")


def main_default():
    s = (P / "t1257" / "drive_main1257.py").read_text()
    s = sub(s, "T1257", "T1275", None)
    s = sub(s, "t1257-collect", "t1275-collect")
    s = sub(s, "def test_t1257(", "def test_t1275c(")
    s = sub(s, 'NAME = "main-fp-d-s44"', 'NAME = "mainc-fp-d-s44"')
    s = sub(s, "            bucket_denoise=False,\n", "")
    s = sub(
        s,
        "    if not on_disk:\n"
        "        raise RuntimeError(f\"T1275 main: no complete {kind} leaf at '{cache_dir}'; this job writes no large leaf\")\n"
        "    out = _orig_load_model(tt_model, **kw)\n"
        '    _append("prep.jsonl", {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": True})\n',
        "    if not on_disk and kind != \"transformer\":\n"
        "        raise RuntimeError(f\"T1275 main: no complete {kind} leaf at '{cache_dir}'; this job writes no large leaf\")\n"
        "    if not on_disk:  # main's default line asks for the FSDP leaf, which nobody has made: converted in memory, not written\n"
        "        kw[\"create_cache\"] = False\n"
        "        logger.info(f\"T1275 main: no leaf at '{cache_dir}': the {subfolder} weights are converted in memory, nothing written\")\n"
        "    out = _orig_load_model(tt_model, **kw)\n"
        '    _append("prep.jsonl", {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": bool(on_disk)})\n',
    )
    head = (
        "# t1275 job C: a scripted copy of t1257/drive_main1257.py (make1275.py lists each change): tt-metal main at its own\n"
        "# default load line (no bucket_denoise kwarg: the preset's dynamic length and FSDP). Below: 1257's text.\n"
    )
    (P / "t1275" / "drive_mainc1275.py").write_text(head + s)
    return s.count("\n")


if __name__ == "__main__":
    print("drive_t1275.py lines", driver(), "drive_mainc1275.py lines", main_default())
