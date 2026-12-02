"""case1140o.py: case `ex4o` of task #1140 = the hedgehog case's prompt (cases.json `ex4`) put in base H3's own prompt
format, for the cut check of the 05:50 PST 12-02 update (plan token ex4so: the same start frame and start noise as ex4s).

The format is the one MiniMax's guide defines for a first-frame job (I2VA): Hugging Face MiniMaxAI/MiniMax-H3,
docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md (sha256 2cfebc096a6e0837..., our copy under h3-guides/, read as data),
sections 2.1 (the first-frame line, then a blank line), 2.2 (the three named fields), 4.2 (shot markers; no time on
the first shot), 4.4 (speaker ids and <d>[English] ...</d> around the spoken words, kept word for word), 4.6 and 4.7
(sound in 1-4 sentences; `N/A` when there is no music). The model card's first-frame example has the same layout.

What changes against `ex4`, and nothing else: the first-frame line is added; the prose goes unchanged under
`integrated_multimodal_description: [Shot 1]` (one shot, no later marker); the two spoken lines get speaker ids and
<d> tags in place of the quote marks; `overall_soundscape` is one sentence of ours (the source prompt names no sound
but the voices); `non_diegetic_music` is N/A (the source names no music).

Run: python -I case1140o.py  (rewrites cases.json through a temp file; prep1140.sh runs it after its own cases)."""
import hashlib
import json
import os

R = "/home/smarton/fasth3/data/t1140"
cases = json.load(open(f"{R}/cases.json"))
src = cases["ex4"]["video_prompt"]
assert hashlib.sha256(src.encode()).hexdigest().startswith("f5588a0c87f7"), "the ex4 prompt changed"
SWAPS = (
    ("The hedgehog gestures warmly", "The hedgehog (S1) gestures warmly"),
    ('says cheerfully: "Welcome to Greenfield! We have the best new garden tools!".',
     "says cheerfully: <d>[English] Welcome to Greenfield! We have the best new garden tools!</d>"),
    ("The rabbit then leans in slightly", "The rabbit (S2) then leans in slightly"),
    ('in a curious way: "Hold on... Does this dirt make carrots grow instantly? Asking for a friend.".',
     "in a curious way: <d>[English] Hold on... Does this dirt make carrots grow instantly? Asking for a friend.</d>"),
)
body = src
for old, new in SWAPS:
    assert body.count(old) == 1, old
    body = body.replace(old, new)
assert '"' not in body, "a quote mark is left"
SOUND = "Quiet indoor room ambience of the garden center runs under the whole clip, with the soft rustle of paws and fur as the two characters gesture."
prompt = ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
          f"integrated_multimodal_description: [Shot 1] {body}\n\noverall_soundscape: {SOUND}\n\nnon_diegetic_music: N/A")
cases["ex4o"] = {"video_prompt": prompt, "chars": len(prompt), "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                 "source": "ex4", "format": "MiniMaxAI/MiniMax-H3 docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md, I2VA"}
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("CASE1140O ex4o", len(prompt), cases["ex4o"]["sha256"][:12])
