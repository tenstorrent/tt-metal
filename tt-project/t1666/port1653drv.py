#!/usr/bin/env python3
"""Hand port of tt-project/t1653/drive1653.py to the stop path of tt-project/t1658/driver.diff (commit 610bb9728a6a).
That driver has no deadline and no stop handler of its own, so the diff's hunks find no anchor: the same lines go in
by hand (the stop block without the deadline, the gate fixture, the armed test body around the measurement).
usage: port1653drv.py <in> <out>"""
import sys
from pathlib import Path

diff = (Path(__file__).resolve().parent.parent / "t1658" / "driver.diff").read_text().rstrip("\n").split("\n")
starts = [i for i, l in enumerate(diff) if l.startswith("@@")]
h1 = [l[1:] for l in diff[starts[0] + 1 : starts[1]] if l.startswith("+")]
h2 = [l[1:] for l in diff[starts[1] + 1 :] if (l or " ")[0] in " +"]
block = "\n".join(h1).strip("\n")
for old, new in (
    ("    global DEADLINE\n", ""),
    ("        DEADLINE = 0.0\n", ""),
    ("# - the first stop also collapses the deadline, so every deadline checkpoint stops as well;\n", ""),
):
    assert block.count(old) == 1, old
    block = block.replace(old, new)
assert "def _term(signum, frame):" not in block  # the diff keeps the old def line as context
i = block.index('    now = time.time()\n    if _STOP["why"] is None:')
block = block[:i] + "def _term(signum, frame):\n" + block[i:]
block = block.replace("import _thread  # noqa: E402\n", "import _thread  # noqa: E402\nimport signal  # noqa: E402\n")
block = block.replace("import threading  # noqa: E402\n", "import threading  # noqa: E402\n\nfrom loguru import logger  # noqa: E402\n")
block += "\n\n\nclass OutOfTime(RuntimeError):  # this driver has no deadline; the name is kept for the shared test body\n    pass\n"
tail = "\n".join(h2)
tail = tail[tail.index("@pytest.fixture(autouse=True)") :].rstrip("\n") + "\n"
s = Path(sys.argv[1]).read_text()
state = 'STATE = {"mesh": None, "on": False, "kind": ""}\n'
head = (
    '@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])\n'
    "def test_t1205(mesh_device):\n    ROOT.mkdir(parents=True, exist_ok=True)\n"
)
end = '    (ROOT / "done").write_text(JOB + "\\n")\n'
for a in (state, head, end):
    if s.count(a) != 1:
        sys.exit(f"port1653drv: NOT written, anchor there {s.count(a)} time(s): {a[:70]!r}")
if not s.endswith(end):
    sys.exit("port1653drv: NOT written, the test is not the file's last block")
s = s.replace(state, state + "\n" + block + "\n")
s = s.replace(head, "def _run(mesh_device):\n")
s += "\n\n" + tail
Path(sys.argv[2]).write_text(s)
print(f"port1653drv: written {sys.argv[2]}")
