"""mk1857.py: writes drive1857.py from task 1831's driver by exact, asserted replacements (run once on blx04, CPU only)."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:70])
    src = src.replace(old, new)


a = src.index("ARM_SET = {")
b = src.index('assert (os.environ.get("H3_SOL_ATTN") == "1")')
b = src.index("\n", b) + 1
src = src[:a] + '''CELL = os.environ["T1857_CELL"]  # A-fl, B-start or B-fl (tt-project/t1857/RULE-fl.txt)
assert CELL in ("A-fl", "B-start", "B-fl"), CELL
FL = CELL.endswith("-fl")
ARM_SET = {
    # tw: the 4-step reference arm as served (arm (a) of tasks 1810 / 1831): no shift arguments, the tree's own preset
    "tw": dict(adapter="minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", strength=1.0, forwards=4,
               first_clip_s=60.0, shifts=[12.0, 3.0], create={}),
    "s7": dict(adapter="minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors", strength=0.7, forwards=8,
               first_clip_s=75.0, shifts=[12.0, 3.0], create=dict(video_shift=12.0, audio_shift=3.0)),
    # s6: s7's file, strength and shifts at 6 forwards (order 5688: one try, only if s7 passes first + last)
    "s6": dict(adapter="minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors", strength=0.7, forwards=6,
               first_clip_s=70.0, shifts=[12.0, 3.0], create=dict(video_shift=12.0, audio_shift=3.0)),
}[ARM]
assert os.environ.get("H3_SOL_ATTN") is None, os.environ.get("H3_SOL_ATTN")
''' + src[b:]
rep("import hashlib\n", "import glob\nimport hashlib\n")
rep("N_ANCHOR = 1\n", "N_ANCHOR = 2 if FL else 1\n")
rep("LOOK = (0, 8, 24, 60, 120, 180, 235, 242)", "LOOK = (0, 8, 24, 60, 120, 180, 218, 226, 234, 235, 240, 242)")
rep('''def _load1():
''', '''def _aiclk():
    """The chips' clock in MHz from the driver's sysfs files, now: [lowest, highest, chips read]."""
    v = []
    for f in glob.glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            v.append(int(open(f).read().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return [min(v), max(v), len(v)] if v else None


def _load1():
''')
rep('''    pics = {ARM: first}
    levels = {a: round(_picture_level(p), 3) for a, p in pics.items()}
    assert abs(levels[ARM] - 128.5) < 0.1, levels
    refs = {a: [MiniMaxH3Reference(image=sheet), MiniMaxH3Reference(image=p, anchor="first")] for a, p in pics.items()}
''', '''    pics = {ARM: first}
    levels = {a: round(_picture_level(p), 3) for a, p in pics.items()}
    assert CELL != "A-fl" or abs(levels[ARM] - 128.5) < 0.1, levels
    refs = {a: [MiniMaxH3Reference(image=sheet), MiniMaxH3Reference(image=p, anchor="first")] for a, p in pics.items()}
    last_level = None
    if FL:
        last = Image.open(IN / "last.png").convert("RGB")
        assert last.size == (W, H), last.size
        last_level = round(_picture_level(last), 3)
        for r in refs.values():
            r.append(MiniMaxH3Reference(image=last, anchor="last"))
''')
rep('"refs": ["sheet", "start picture, anchored first"], "arm": ARM,',
    '"refs": ["sheet", "start picture, anchored first"] + (["last picture, anchored last"] if FL else []), "arm": ARM,\n'
    '             "cell": CELL, "last_level": last_level, "aiclk": _aiclk(), "load1": _load1(),\n'
    '             "in_sha": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(IN.glob("*.*"))},')
rep('''    try:
        _sharp_of_a()
    except Exception as exc:  # noqa: BLE001 (the read of arm (a) must not cost the clips)
        logger.info(f"T1831 SHARP-A failed: {type(exc).__name__}: {str(exc)[:300]}")
''', "")
rep('''        if type(ev).__name__ == "DenoiseStep":
''', '''        if len(st.setdefault("ev", [])) < 96:  # event name and seconds from the call's start: the reconcile line
            st["ev"].append([type(ev).__name__, round(time.time() - st.get("t1", time.time()), 3)])
        if type(ev).__name__ == "DenoiseStep":
''')
rep('''        load = _load1()
        t1 = time.time()
''', '''        load, clk = _load1(), _aiclk()
        t1 = st["t1"] = time.time()
''')
rep('''               "wall_s": round(wall, 2), "load1": load, "noise": dict(NOISE), "grid": dict(GRID),
''', '''               "wall_s": round(wall, 2), "load1": load, "load1_end": _load1(), "aiclk": clk, "cell": CELL,
               "last_level": last_level, "ev": st.get("ev"), "noise": dict(NOISE), "grid": dict(GRID),
''')
rep('''            row["sharp"] = {str(f): _sharp(frames[f, :H]) for f in SHARP_AT}
''', '''            row["sharp"] = {str(f): _sharp(frames[f, :H]) for f in SHARP_AT}
            # the rule's d(n): mean |Y(n) - Y(n-1)| in full-range grey levels, the border left out (d[0] = 0)
            yb = frames[:, M:H - M, M:W - M]
            row["d"] = [0.0] + [round(float(np.abs(yb[n].astype(np.int16) - yb[n - 1].astype(np.int16)).mean(
                dtype=np.float64)) * 255.0 / 219.0, 4) for n in range(1, len(yb))]
''')
rep("if k not in ('y', 'level')}", "if k not in ('y', 'level', 'd', 'ev')}")
rep("T1831", "T1857", src.count("T1831"))
rep("test_t1831", "test_t1857")
head = '"""drive1857.py (task 1857): task 1831\'s driver with cells (T1857_CELL), the last picture anchored \'last\' on -fl cells,\nthe twin arm tw, event times, the chip clock and d(n). Written by mk1857.py; the docstring below is task 1831\'s.\n"""\n'
Path(sys.argv[2]).write_text(head + src)
print("ok", len(src.splitlines()))
