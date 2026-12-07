"""Makes t1419/drive_main1419.py from t1205/drive_main1205.py: plan tokens name the clip whole (two lengths in one plan),
the tree's name is in the clip name, the start noise files carry the frame count."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old, src.count(old))
    src = src.replace(old, new)

sub("import os\n", "import os\nimport re\n")
sub('FRAMES = int(os.environ.get("T1205_FRAMES", "243"))', 'FRAMES = 243  # each clip sets REQUEST["num_frames"] from its plan token (task 1419)')
sub('''def clip_name(seed, mode="e"):
    return f"main-{MODEL}-ex4s-n{FRAMES}-f{M['forwards']}-{mode}-s{seed}"
''', '''TREE = os.environ.get("T1419_TREE", "main")
TOKEN = re.compile(r"ex4s-n(107|243)-f(\\d+)-a-s(42|43|44)")


def _plan():
    """Task 1419: (seed, mode, clip name, frames) of each plan token, e.g. ex4s-n107-f8-a-s44."""
    todo = []
    for tok in PLAN:
        m = TOKEN.fullmatch(tok)
        assert m and int(m.group(2)) == M["forwards"], f"unknown clip {tok}"
        todo.append((int(m.group(3)), "a", f"{TREE}-{MODEL}-{tok}", int(m.group(1))))
    return todo
''')
sub('"request": REQUEST, "tree"', '"request": dict(REQUEST), "tree"')
sub('f"{MODEL}-s{seed}-{part}.npy"', 'f"{MODEL}-n{REQUEST[\'num_frames\']}-s{seed}-{part}.npy"')
sub('(folder / f"{MODEL}-s{seed}.json")', '(folder / f"{MODEL}-n{REQUEST[\'num_frames\']}-s{seed}.json")')
sub('''    todo = [(s, m, clip_name(s, m)) for m in PLAN for s in SEEDS]
    names = [n for _, _, n in todo]
''', '''    todo = _plan()
    names = [t[2] for t in todo]
''')
sub('''    rendered = 0
    try:
        for seed, mode, name in todo:
            if (ROOT / f"{name}.mp4").exists():
                continue
''', '''    rendered = 0
    seen = set()
    try:
        for seed, mode, name, frames in todo:
            if (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
''')
sub('''            need = 40.0 if rendered == 0 else _times().get("clip_s", 10.0 + 2.25 * M["forwards"]) + 20
''', '''            need = 40.0 if rendered == 0 else _times().get(f"clip_s_n{frames}", 28.0 if frames == 243 else 18.0) + 20
''')
sub('''            _set_time("clip_s" if rendered > 1 else "first_clip_s", clip_s)
''', '''            _set_time(f"clip_s_n{frames}" if frames in seen else "first_clip_s", clip_s)
            seen.add(frames)
''')
Path(sys.argv[2]).write_text(src)
