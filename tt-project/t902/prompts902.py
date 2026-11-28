"""t902: the prompts of the device job, as sulphur's pipeline would get them. CPU only, reads sulphur's tree, writes
tt-project/t902/prompts.json.

Three quiet scenes, each with one distinct, loud sound event (a door slam, dog barks, a glass breaking): this
task's own prompts, as sulphur's comparison set has none of the kind. `render` is h3.pipeline_prompt's text for a
10Eros-Max V1 Turbo text job, by the rule t863's prompts863.py reads from sulphur's HEAD (MOTION_CLAUSE added unless
the prompt names a still camera or a camera move of its own).

Run: python3 -I tt-project/t902/prompts902.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t863"))
from prompts863 import rule  # noqa: E402

PROMPTS = {
    "door": (
        "A quiet, empty hallway in an old wooden house at dusk, dust drifting in the low light from a window at the "
        "far end. Nothing moves for a moment. Then a gust of wind swings the heavy oak door at the end of the hall "
        "and it slams shut with a loud bang that echoes down the hallway, and the house falls silent again."
    ),
    "dog": (
        "A golden retriever sits alone on a quiet suburban lawn in the still early morning, a few birds chirping "
        "faintly far away. The dog lifts its head, stands up and barks loudly three times at something off screen, "
        "sharp barks that ring out across the street, then it sits back down and pants softly."
    ),
    "glass": (
        "A tall drinking glass stands near the edge of a kitchen counter in a silent apartment at night, lit by a "
        "single warm lamp. A hand reaches past it and knocks it off the counter; the glass falls and shatters "
        "loudly on the tile floor, shards skittering across the tiles, and then the room is quiet again. The camera "
        "holds a steady, static close shot."
    ),
}
EVENT = {"door": "door slam", "dog": "dog barks", "glass": "glass breaking"}


def main():
    clause, skip, head = rule()
    prompts = {}
    for key, text in PROMPTS.items():
        p = dict(prompt=text, source="t902's own prompt: a quiet scene with one loud sound event", event=EVENT[key])
        p["clause_added"] = not any(r.search(text) for r in skip)
        p["render"] = text.rstrip() + " " + clause if p["clause_added"] else text
        p["sulphur_head"] = head
        prompts[key] = p
        print(key, len(text), "clause added" if p["clause_added"] else "as written")
    (HERE / "prompts.json").write_text(json.dumps(prompts, indent=1) + "\n")


if __name__ == "__main__":
    main()
