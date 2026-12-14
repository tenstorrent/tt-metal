"""tt-project/t1901/mkplan_a2.py: writes plan-a2.json, the second arm of task 1901 (the serving worker's device parameters).

Clips 0-11 are plan a1's, unchanged (same prompts, pictures and seeds 51-62), so the two arms compare clip by clip.
Clips 12-18 are for the serving project's note 6553f324ada103b3 (what a prompt that crosses padded 77824 -> 79872 costs,
once and at each return): long prompts of our own on new changed picture copies (box/stage1901b.py makes them).
A first + last request packs 77434 + prompt tokens (a1: 76 tokens -> 77510), a text request 73386 + tokens: over 390
tokens a first + last job sits on rung 79872, over 342 a text job on 75776.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = "/mnt/raid/smarton/fasth3-d30u08/t1901"

L1 = [
    "A small tabby cat walks slowly between long rows of potted plants in a bright garden center.",
    "The camera follows it at floor height on a slow, steady dolly and never cuts away.",
    "Sunlight falls through the glass roof in wide soft bands and lights the fine dust that hangs in the air.",
    "On the left stand wooden shelves of terracotta pots filled with ferns, ivy and young tomato plants; on the right a "
    "line of tall palms in dark green tubs throws striped shadows across the stone path.",
    "The cat places each paw with care, its tail held low and level, its ears turning toward every small sound.",
    "A dented metal watering can sits beside the path and drips steadily into a shallow puddle, and each drop sends a "
    "thin ring across the water.",
    "The cat stops at a tall fern, lifts its nose and sniffs one frond, which bends a little and springs back.",
    "Its whiskers twitch and it narrows its eyes against the light.",
    "Behind it a garden hose lies coiled like a sleeping snake and a wheelbarrow full of dark soil waits near a stack of "
    "empty seed trays.",
    "Somewhere off screen a door opens and closes and a trolley rattles over the tiles.",
    'A gardener who is not in the picture speaks in a calm, friendly voice and says: "Mind the seedlings, little one, '
    'they only came in this morning and they are not yet used to visitors."',
    "The cat looks up toward the voice, blinks twice and flicks one ear.",
    "Then it turns back to the path and walks on, past a bench of flowering geraniums whose red and pink heads nod in "
    "the draught from an open window.",
    "The light stays warm and even and the colors stay natural, with deep greens, soft browns and the pale grey of the "
    "stone floor.",
    "The motion is gentle and continuous, and the camera keeps the cat in the middle of the frame while the rows of "
    "plants slide past on both sides.",
    "Near the end the cat reaches a patch of direct sun and slows down, and its fur shows fine stripes of brown, black "
    "and gold.",
    "It pauses there for a moment, looks down the long aisle toward the far door, and then steps forward again at the "
    "same unhurried pace while the watering can keeps dripping behind it and the sound of the trolley fades away.",
]
L2 = [
    "A grey and white cat sits beside a red postbox on a cobbled street in an old town and watches people walk past.",
    "The late afternoon sun comes low along the street and paints the upper walls of the houses a warm orange, while "
    "the pavement lies in cool blue shadow.",
    "The camera holds a steady tracking shot at knee height and moves only when the cat moves.",
    "Shop signs hang over the doors on iron brackets: a bakery with a golden pretzel, a bookshop with a painted owl and "
    "a small cafe whose chairs stand stacked beside the entrance.",
    "The cat follows each passer-by with its eyes, its head turning slowly from left to right, and the tip of its tail "
    "taps the stones.",
    "A woman with a shopping bag goes by, then two children with school bags, then an old man who leans on a stick and "
    "nods to the cat as if to a neighbour.",
    "After a while the cat stands up, pushes its front legs forward and stretches its back in a long curve, yawns, and "
    "shakes one hind leg.",
    "Then it trots along the pavement toward the bakery door, close to the wall, past a drainpipe and a row of flower "
    "boxes with trailing petunias.",
    "In the background a bicycle rolls by over the cobbles with a soft rattle and its bell rings once.",
    "Pigeons lift off from the gutter and settle again on a window ledge above the bookshop.",
    'A passerby who stays out of frame laughs quietly and says: "Look at that, the cat is off to buy its own breakfast '
    'again, and I would bet it gets served before any of us do."',
    "The cat does not turn around; it reaches the bakery step, sits down in front of the glass door and looks up at "
    "the handle.",
    "Inside, behind the glass, trays of rolls and a tall cake stand show as soft bright shapes, and a figure in a white "
    "apron moves behind the counter.",
    "The colors are natural and a little muted, the red of the postbox being the strongest tone in the picture.",
    "The motion is smooth and continuous from the first frame to the last, with no cut, no zoom and no sudden change "
    "of light.",
    "At the end the door opens a hand's width, warm light spills over the step, and the cat rises and slips through "
    "the gap while the bicycle bell rings a second time far down the street.",
]
TL = [
    "An old lighthouse keeper in a thick navy sweater climbs the last turn of a narrow spiral staircase and steps into "
    "the lamp room at the top of a stone lighthouse.",
    "It is early evening and the sky outside the tall windows is turning from pale gold to deep blue.",
    "The camera follows him in a slow handheld shot, close enough to show the worn wool at his elbows and the brass "
    "buttons on his cuffs.",
    "In the middle of the room stands the great lens, a tower of glass prisms as tall as a man, and it throws small "
    "rainbows over the whitewashed wall.",
    "The keeper takes a soft cloth from his pocket and wipes one pane with slow round strokes, then steps back and "
    "checks his work against the light.",
    "Far below, waves break white against black rocks, and a fishing boat with a green hull makes its way toward the "
    "harbour mouth.",
    "Gulls drift past the windows at eye level and their cries come faintly through the glass.",
    "A kettle stands on a small iron stove by the door, a logbook lies open on a folding desk, and a brass telescope "
    "rests on its stand next to a mug.",
    'The keeper turns to the camera, smiles under his grey moustache and says: "Forty years I have lit this lamp, and '
    'not one night has a ship gone astray on my watch; tonight will be no different."',
    "He lays one hand flat on the brass housing of the lamp as if on the shoulder of an old friend.",
    "Then he bends down, opens a small hatch and turns a switch, and the lamp begins to glow, first dull orange, then "
    "a clear white that fills the room.",
    "The lens starts to turn with a low hum and the beam sweeps out over the darkening sea.",
    "The light on his face changes with every turn, bright and then soft, and the rainbows slide across the wall "
    "behind him.",
    "The colors stay warm and natural, with the navy of the sweater, the gold of the brass and the deep blue of the "
    "evening sky.",
    "The motion is calm and continuous without cuts, and at the end the keeper walks to the window, folds his arms and "
    "watches the fishing boat pass safely into the harbour while the beam swings above it.",
]


def text(sentences):
    return " ".join(sentences)


def swapped(sentences, opening):
    """The same sentences in another order under another opening: a new prompt of about the same length."""
    half = len(sentences) // 2
    return text([opening] + sentences[half:] + sentences[:half])


plan = json.loads((HERE / "plan-a1.json").read_text())
plan["what"] = (
    "task 1901 job a2: plan a1's 12 clips unchanged on the serving worker's device parameters, then 7 clips with long "
    "prompts of our own on new changed picture copies (H, I, J, K, M) for the prompt rung 77824 -> 79872"
)
sets = plan["sets"]
sets["fH"] = {"prompt": text(L1), "first": f"{K}/in/H/first.png", "last": f"{K}/in/H/last.png"}
sets["fI"] = {"prompt": text(L2), "first": f"{K}/in/I/first.png", "last": f"{K}/in/I/last.png"}
sets["fJ"] = {"prompt": f"@{K}/in/J/prompt.txt", "first": f"{K}/in/J/first.png", "last": f"{K}/in/J/last.png"}
sets["fK"] = {
    "prompt": swapped(L1, "The scene opens in a plant nursery on a clear morning."),
    "first": f"{K}/in/K/first.png",
    "last": f"{K}/in/K/last.png",
}
sets["fM"] = {
    "prompt": text(L2 + L1 + ["Later the same day the story goes on in another place."] + TL[:9])
    + " "
    + swapped(L2, "Once more the street, a little later."),
    "first": f"{K}/in/M/first.png",
    "last": f"{K}/in/M/last.png",
}
sets["t6"] = {
    "prompt": "A girl in a red scarf stands at a market stall under a striped awning and weighs two oranges in her "
    "hands. Crates of lemons and pears fill the table and a set of brass scales swings beside her. She looks into the "
    'camera and says: "These two are the heaviest, so they must be the sweetest ones on the whole stall." Bright '
    "midday light, static medium shot."
}
sets["tL"] = {"prompt": text(TL)}
plan["clips"] += [
    {"kind": "fl", "tag": "fl_long_first", "set": "fH", "seed": 63, "sync": 0},
    {"kind": "fl", "tag": "fl_long_again", "set": "fI", "seed": 64, "sync": 0},
    {"kind": "text", "tag": "text_after_fl_long", "set": "t6", "seed": 65, "sync": 0},
    {"kind": "fl", "tag": "fl_short_after_text", "set": "fJ", "seed": 66, "sync": 0},
    {"kind": "fl", "tag": "fl_long_back", "set": "fK", "seed": 67, "sync": 0},
    {"kind": "text", "tag": "text_long_first", "set": "tL", "seed": 68, "sync": 0},
    {"kind": "fl", "tag": "fl_xlong", "set": "fM", "seed": 69, "sync": 0},
]
(HERE / "plan-a2.json").write_text(json.dumps(plan, indent=1) + "\n")
for name in ("fH", "fI", "fK", "fM", "t6", "tL"):
    print(name, len(sets[name]["prompt"]), "chars")
print(len(plan["clips"]), "clips")
