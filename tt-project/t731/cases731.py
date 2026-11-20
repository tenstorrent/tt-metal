# t731: the ref2v cases, built on blx04 from sulphur's own test inputs (read only): for ex1 and ex2 the sheet.jpg
# its mode matrix's "refs" row sends as the one image reference, and the prompt it sends with it
# (tools/ltx_cases.py h3_prompt: the <Picture 1> lock line, then the case's text). -> data/t731/cases/
import hashlib
import json
import shutil
import sys
from pathlib import Path

SULPHUR = Path("/home/smarton/sulphur/ltx-server")
OUT = Path("/home/smarton/fasth3/data/t731/cases")
sys.dont_write_bytecode = True
sys.path.insert(0, str(SULPHUR / "tools"))
import ltx_cases  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
cases = {}
for name in ("ex1", "ex2"):
    case = ltx_cases.load(name)
    sheet = Path(case["sheet"])
    shutil.copyfile(sheet, OUT / f"{name}_sheet.jpg")
    prompt = case["h3_prompt"]
    assert "<Picture 1>" in prompt, prompt[:200]
    cases[name] = {"ref2v": prompt, "sheet": f"{name}_sheet.jpg", "sheet_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest()}
    print(name, sheet, len(prompt), "chars:", prompt[:160])
(OUT / "cases.json").write_text(json.dumps(cases, indent=1))
