"""t1856: make drive1856.py and job1856.sh from task 1833's kit (read only). Usage: patch1856.py <t1833 dir> <out dir> <land sha>.

The driver gets one thing: a plan token may end in -at or -ah, and before each clip `pm._rope_tables` is set to the
tip's two-line build (t: ltx-rt dc803793a692, pipeline_minimax_h3.py:2274-2275) or left as the head's helper (h).
Both arms so run in ONE process of the head's tree; the commit under test changes nothing else. Each build is timed.
"""
import sys
from pathlib import Path

src, out, land = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]


def swap(text, old, new):
    assert text.count(old) == 1, f"{old[:60]!r}: {text.count(old)} matches"
    return text.replace(old, new)


d = (src / "drive1833.py").read_text()
d = swap(d, '(?:-q(ex4|ex2|man|wom))?", token)', '(?:-q(ex4|ex2|man|wom))?(?:-a(t|h))?", token)')
d = swap(d, '"token": token, "case": case,', '"token": token, "rope_arm": m.group(13), "case": case,')
d = swap(
    d,
    "            took = render(c, rendered == 0, first_of_shape)\n",
    '            del ROPE_S[:]\n            pm._rope_tables = ROPE_ARMS[c["rope_arm"]]\n'
    "            took = render(c, rendered == 0, first_of_shape)\n",
)
d = swap(
    d,
    '"clip": name, "token": c["token"],',
    '"clip": name, "token": c["token"], "rope_arm": c["rope_arm"], "rope_build_s": list(ROPE_S),',
)
d = swap(
    d,
    "from models.tt_dit.utils.video import Audio, export_video_audio_yuv\n",
    "from models.tt_dit.utils.video import Audio, export_video_audio_yuv\n"
    """
ROPE_S = []  # t1856: seconds of each rotary-table build of the clip at hand


def _clocked(build):
    def run(position_ids, **kw):
        t0 = time.perf_counter()
        tables = build(position_ids, **kw)
        ROPE_S.append(round(time.perf_counter() - t0, 4))
        return tables

    return run


def _tip_rope(position_ids, *, rope_freq_dim, rope_theta, head_dim):
    cos, sin = pm.build_rope_tables(position_ids, rope_freq_dim=rope_freq_dim, rope_theta=rope_theta)
    return pm.prepare_rope_tables(cos, sin, head_dim)


ROPE_ARMS = {"t": _clocked(_tip_rope), "h": _clocked(pm._rope_tables), None: pm._rope_tables}
""",
)
(out / "drive1856.py").write_text(d)

j = (src / "job1833.sh").read_text().replace("1833", "1856")
j = swap(j, "W=$T/tree-9d749251aa44; WTIP=$T/tree-9d749251aa44;", f"W=$T/t1856/tree-{land[:12]}; WTIP=$W;")
(out / "job1856.sh").write_text(j)
print("patched", len(d), len(j))
