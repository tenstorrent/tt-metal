"""t863: the prompts of the device job, as sulphur's pipeline would get them. CPU only, reads sulphur's tree, writes
tt-project/t863/prompts.json.

fox: the Sol sheet's prompt (t828's driver). ex1, ex3, ex5: the 6 s text jobs of sulphur's comparison set
(prodia-compare/compare-set.json), the ones with speech. music: this task's own prompt, not from the set (the set
has no prompt with music). `render` is h3.pipeline_prompt's text for a 10Eros-Max V1 Turbo text job: MOTION_CLAUSE
added unless the prompt names a still camera or a camera move of its own (the rule's own source, taken from HEAD).

Run: python3 -I tt-project/t863/prompts863.py
"""

import ast
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SULPHUR = "/home/smarton/sulphur"
SET = f"{SULPHUR}/prodia-compare/compare-set.json"
FOX = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
MUSIC = (
    "A street musician sits on a wooden stool in a sunlit cobblestone plaza and plays a lively, upbeat tune on an "
    "acoustic guitar, strumming full chords and tapping his foot in time. Passers-by slow down to listen and a "
    "child claps along. The camera slowly pushes in on his hands on the strings. The bright, clear guitar music "
    "is loud and fills the square, with light crowd murmur underneath."
)


def rule():
    src = subprocess.run(["git", "-C", f"{SULPHUR}/ltx-server", "show", "HEAD:ltx_server/h3.py"], capture_output=True, text=True, check=True).stdout
    head = subprocess.run(["git", "-C", f"{SULPHUR}/ltx-server", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    ns = {"re": re}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("MOTION_CLAUSE", "_CAMERA", "MOTION_SKIP"):
            exec(compile(ast.Module([node], []), "h3.py", "exec"), ns)
    return ns["MOTION_CLAUSE"], ns["MOTION_SKIP"], head


def main():
    clause, skip, head = rule()
    jobs = {j["id"]: j for j in json.loads(Path(SET).read_text())}
    prompts = {"fox": dict(prompt=FOX, source="the Sol sheet's prompt (t828)")}
    for key in ("ex1", "ex3", "ex5"):
        prompts[key] = dict(prompt=jobs[f"{key}-t2v-6s"]["prompt"], source=f"{SET} {key}-t2v-6s")
    prompts["music"] = dict(prompt=MUSIC, source="t863's own prompt: the comparison set has none with music")
    for key, p in prompts.items():
        p["clause_added"] = not any(r.search(p["prompt"]) for r in skip)
        p["render"] = p["prompt"].rstrip() + " " + clause if p["clause_added"] else p["prompt"]
        p["sulphur_head"] = head
        print(key, len(p["prompt"]), "clause added" if p["clause_added"] else "as written")
    (HERE / "prompts.json").write_text(json.dumps(prompts, indent=1) + "\n")


if __name__ == "__main__":
    main()
