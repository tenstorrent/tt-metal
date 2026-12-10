"""The two measured data points, through the tree's functions."""
import packlib as P

prompt = open("/home/smarton/fasth3/tt-metal/tt-project/t1667/prompt.txt").read()
print("prompt chars", len(prompt), "stripped", len(prompt.strip()))
tok = P.stub().tokenizer
for label in ("<Audio 1>: ", "<Video 1>: ", "<Video 3>: ", "<Picture 1>: ", "<0.2 seconds>", "<7.2 seconds>", "<14.8 seconds>"):
    print(repr(label), len(tok(label, add_special_tokens=False)["input_ids"]))
print("resolve 1920x1080 ->", P.pr.resolve_reference_image_size(1920, 1080, mode="match", target_width=1344, target_height=768))
for p in (prompt, prompt.strip()):
    # (a) 328 frames, one video+audio reference longer than the clip (348 frames, 14.5 s of 32 kHz sound)
    a = P.packed(p, [P.video_ref(348, samples=int(14.5 * 32000))], 328)
    print("(a) packed", a["packed"], "expected 210063")
    b = P.packed(p, [P.video_ref(348, samples=int(14.5 * 32000))], 107)
    print("(b) packed", b["packed"], "expected 70501")
