"""t828: the worker's look per cell and arm, as text for the sheet. Writes t828/look.json ({"<cell>_<arm>@<source>": text}).

TEXT holds what was seen in the look tiles (/home/smarton/fasth3/data/t828/look/<cell>_<arm>/: the crop frame of both
clips at native size, its difference x4, the 2x crop, four other frames of each clip). The key names the source of the
clips, so a text never shows under clips that replaced the ones it describes. Two sentences of numbers are added to
each text from files: the audio numbers of the sheet (cells/<cell>_<arm>.json) and the grid check (gridcheck.json,
from gridcheck828.py). Descriptions only: the verdict is the user's.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cells828 import WORK, cells  # noqa: E402

TEXT = {
    "hyperflow_f158_t2v_s0_hf@t772": (
        "Crop frame 158 (the last). Dense: fox at the left third, side-on, turning its head. Sol: fox centred, walking straight at the "
        "camera with a trail of footprints behind it (nearer to the prompt's \"toward the camera\"). Same scene, light and style; tree "
        "line, sun position (a few tens of pixels) and snow texture differ in detail. No straight block edges, bands or grid in either "
        "frame or in the difference image: the differences follow tree tops, the fox outline and snow ridges. Sky smooth in both; fur and "
        "face equally sharp. Frames 1, 40, 79, 119: frame 1 nearly the same, then the fox's path diverges; no brightness or colour jumps "
        "in either clip."
    ),
    "hyperflow_f158_t2v_s1_hf@t772": (
        "No block edges, grid or bands in the Sol frames. The difference image has one full-width bright line at y 385-392: the "
        "snow/forest boundary, about 8 px higher in Sol; the streaks in the snow part are wavy and follow the snow ridges. Sol shows "
        "more sky and tree tops (dense is almost all dark forest), a slightly smaller fox, different foreground twigs and a larger breath "
        "cloud further left. Fur, snow sparkle and trunks as sharp as dense; no ghosting or blotches; brightness steady over the four "
        "other frames. A small dark speck on the snow left of centre stays in all four Sol frames and is not in dense. In both clips the "
        "breath is a tan cloud floating left of the head, not at the muzzle; in dense the front legs look muddled in the crop frame (a "
        "raised paw and an extra foot shape overlap)."
    ),
    "hyperflow_f158_fl2v_s0_hf@t772": (
        "No block edges, grid or bands; the difference image shows curved outlines only (fox edge, tree tops, a twig at the left edge) "
        "and irregular snow streaks; its sky part is dark and even. First and last frames match dense and the two key images; in between "
        "the fox head sits 10-20 px lower; pose, legs, tree line and tracks nearly match. Sol has a soft orange glow among the trunks "
        "left of the fox's back (x 290-440, y 250-390) that dense lacks in this frame: drifting breath or a colour blotch, I cannot tell "
        "from stills. In both clips the sun glow behind the left ear is gone by the end and the breath ends as a detached tan cloud "
        "right of the fox."
    ),
    "hyperflow_f158_fl2v_s1_hf@t772": (
        "No block edges, grid or bands; the difference image shows a white band above the ears (the head sits about 40 px lower in "
        "Sol), tree-top and leg outlines and irregular snow streaks; sky dark and even. The Sol fox's eyes look narrower and duller "
        "than in dense (dense: rounder, with clear pupils); fur, snow and trees equally sharp, no ghosting. The four other frames match "
        "dense in framing, brightness and fox shape. Both clips lose the sun glow by the end and show the breath as a detached tan cloud "
        "beside the fox."
    ),
    "hyperflow_f158_t2v_s0_d2@t772": (
        "No block edges, grid or bands; the difference image shows tree-top outlines, the sun area, the fox, the breath plume and a thin "
        "slanted line along the snow edge at left that follows the horizon; faint soft mottling in the sky without straight edges. The "
        "Sol fox faces the camera head-on (dense: three-quarters to the right); the sun is about 25 px further left with different tree "
        "shapes around it; deeper footprints in front of the fox. The Sol breath is a large orange column left of the fox where dense "
        "has only a faint haze. Sky gradient smooth, fur and trees as detailed; steady brightness over the four frames. Both clips show "
        "footprints ahead of the fox on snow it has not walked yet and a small lens-flare dot."
    ),
    "hyperflow_f158_t2v_s1_d2@t772": (
        "No straight block edges, square grid or bands in the Sol frames. In the x4 difference image the far snow strip under the tree "
        "line (y 390-470, full width) shows small rounded speckles lined up in rows; both frames have fine snow sparkle there and "
        "nothing else visible, so I read it as sparkle that differs between the clips, but I cannot rule out a pattern from stills. Sol "
        "has a taller, darker tree wall with brush at its base and bare twigs in the snow where dense has spruce saplings; the fox is "
        "smaller early on and still comes toward the camera. Fur and face as sharp as dense; the trunks are less distinct in the darker "
        "Sol forest. In both clips the breath is a brown smudge left of the fox, detached from the mouth, and the tree line changes "
        "between frames."
    ),
    "hyperflow_f158_fl2v_s0_d2@t772": (
        "No block edges, grid or bands; the difference image is black in the sky and shows wavy streaks along the snow shadows. The fox "
        "head is about 50 px lower in the crop frame (the white patch above the head in the difference image); the left ear is a dark "
        "wedge, as in the last key frame, where dense shows both ear insides; trees nearly identical. Sol has an orange-brown haze patch "
        "over the left trees (x 60-170, y 380-520) and a smaller one at the fox's right cheek that dense lacks at this frame (the cheek "
        "one looks like breath; the left one sits far behind the fox). In the third of the four other frames a sun glow shows behind the "
        "left ear that dense does not have. Fur, whiskers and snow as sharp as dense; no brightness jumps."
    ),
    "hyperflow_f158_fl2v_s1_d2@t772": (
        "No block edges, grid or bands. The difference image has one thin straight vertical line at x 140, y 320-520: a bare tree trunk "
        "that is in both frames, shifted a few pixels; bright outlines along all tree tips (the whole tree line is shifted slightly). "
        "The fox head is about 45 px lower and the body slightly larger in the crop frame. The breath puff right of the cheek is larger "
        "and more orange than in dense; the foreground snow at the bottom right is a bit smoother, with softer lumps. Fur and whiskers "
        "sharp, no ghosting; the four other frames match dense closely."
    ),
    "eros_f158_t2v_s0_card13@t807": (
        "No block edges, grid or bands in the Sol frames; the sky is black in the difference image; the middle-frame difference shows a "
        "fan of sun rays left of the head (radiating lines). The crop difference has a patch of fine blocky speckle inside a smooth snow "
        "shadow (bottom centre): it looks like mp4 block noise amplified x4, and nothing shows there in the Sol frame itself. Sol "
        "follows the dense layout frame by frame (sun in the same places, steady brightness). Changed details: deep footprints ahead of "
        "the fox where dense has smooth drifts; a snow bank and a small spruce at the right edge; the front paw planted where dense has "
        "it lifted and curled; taller ears; in the last frame rounder, browner ears (dense: pointed, black-tipped); a larger tan haze "
        "blob left of the fox. Fur sharp, no sky banding. Dense has a small green flare dot on the chest in two frames that Sol lacks."
    ),
    "eros_f158_t2v_s1_card13@t807": (
        "No block edges, grid or foreign bands; the difference images show scene outlines only (tree tops, fox outline, snow shadows); "
        "the one straight line (y 435) is the meadow edge and is in dense too; a little blocky speckle in the crop difference around "
        "the grass tuft, like amplified mp4 noise. The first three of the four other frames match dense almost object for object; in "
        "the last the Sol fox is a little closer, with its head lower and tilted. Sol's face and chest fur are slightly softer; the "
        "grass tuft left of the fox is thinner and there are fewer reed heads at right; the steam plume is larger and more sharply "
        "outlined; more small dimples in the snow. No ghosting, blotches or banding; legs and tail normal. In both clips the steam "
        "shows as puffs beside the head and sun rays are drawn over the forehead in the last frame."
    ),
    "eros_f158_t2v_s0_c@1.97@t807": (
        "No block edges, grid or foreign bands; the difference images show scene outlines, broad soft patches in the sky and a radial "
        "sun-ray pattern. Softer than card13: the fox's face is softer and its eyes darker and duller (dense: bright amber); the shrubs "
        "left of the fox are shorter and blurrier; the dry-grass strip (y 440-500) is a smoother tan band; the leading front paw is a "
        "large rounded, slightly smeared shape. The content differs more: the snowy slope at right in dense is gone (flat meadow, "
        "taller trees), clouds and steam are fainter, many deep footprints right of the fox. Sun position and fox path match dense in "
        "all four other frames; brightness steady. Dense's ears turn narrow and black-tipped in its last frame while Sol's keep one "
        "shape."
    ),
    "eros_f158_t2v_s1_c@1.97@t807": (
        "No block edges, square grid or foreign bands. The softening shows at native size: the fox's face fur is smoother and the eyes "
        "darker, with less detail; the dry grass with seed heads at left and right in dense is mostly gone (a flat tan strip along the "
        "meadow edge at y 420-450 instead; it lies on the scene's meadow edge); the grass tufts in the snow are thin and washed out. "
        "The fox is bigger and closer, ear tips at the top edge; the steam is a larger haze cloud. No ghosting, colour blotches or sky "
        "banding; legs normal; brightness and colour steady across the four other frames."
    ),
    "eros_f243_t2v_s0_card13@t828": (
        "Crop frame 1. Sol follows dense frame by frame over the whole 10 s: same sun position, tree line, fox path and framing in all "
        "five frames. No block edges, bands or grid in the frames or the difference images: the differences are outlines (fox, tree "
        "tips, twigs), the diagonal shadow lines of the fox, footprints and soft rings in the sun glow. Changed details: the stride "
        "(which leg is forward), the shape of the bare twigs, the small spruce in the last frame (fuller in Sol), the shape of the "
        "steam puff. Fur, whiskers and eyes equally sharp; sky smooth; no brightness or colour jumps in either clip. Both clips show a "
        "lens-flare dot near the steam in the first frames."
    ),
    "eros_f243_t2v_s1_card13@t828": (
        "Crop frame 243 (the last). The layout matches dense in all five frames (sun, tree line, meadow, fox path). No block edges, "
        "bands or grid; the differences follow footprints, snow shadows, twigs and the fox outline. Changed details: Sol has deep paw "
        "prints in the snow ahead of the fox where dense has smooth drifts (prints on snow the fox has not walked yet); more and larger "
        "bare twigs; in the third of the four other frames the Sol fox turns its head side-on with narrowed eyes where the dense fox "
        "looks ahead; the steam puff sits elsewhere. Fur and face sharp in both; sky smooth; no brightness jumps."
    ),
    "eros_f158_fl2v_s0_card13@t828": (
        "Sol follows dense closely in all five frames: same framing, tree line, snow shadows, fox pose and leg positions; the fox "
        "sits a few pixels higher and the tail a few pixels further right. No block edges, bands or grid in the frames or the "
        "difference image: the differences are a bright rim around the ears, back and legs, rings at the tree tips, swirls in the "
        "muzzle and chest fur, the breath puff, snow-shadow edges and one thin slanted line on the snow horizon. Changed details: ear "
        "and head position, the bare twigs at bottom left, the breath puff (a little larger in Sol), a broader orange glow around the "
        "sun in Sol. Fur, eyes, whiskers and tree tips equally sharp; no doubled edges; no brightness or colour jumps between the five "
        "frames of either clip."
    ),
    "eros_f158_fl2v_s0_c@1.97@t828": (
        "Same scene and framing, but the fox differs more than at card13: about 8 px lower and 5 px further right, the tail rounder, "
        "the right front leg thinner and lighter, the breath puff smaller (it ends near x 850; in dense it reaches x 930). Two spots "
        "only the Sol frame has: a small teal dot between the eyes (about x 667, y 440) and a warm orange haze over the trees left of "
        "the fox's back (x 300-420, y 250-400). No block edges, bands or grid: the difference image shows the tree tips, the fox "
        "outline, curved stripes along the flank, soft blobs at the breath puff and the haze, and the thin horizon line. The flank fur "
        "may be slightly smoother in Sol (hard to tell at this size); eyes, nose and tree tips alike; no doubled edges. In the other "
        "four frames Sol follows dense in position and framing; the breath puff is fainter in one and thin twigs are fewer. No "
        "brightness or colour jumps between the frames."
    ),
    "eros_f158_fl2v_s1_card13@t828": (
        "Same scene, framing and pose; the Sol fox is 15-25 px further left, its head a little lower, the steam puff slightly wider. "
        "No block edges, bands or grid: the differences are a thick outline around the ears, back and rear legs (the offset), tree "
        "tips, face fur, soft streaks along snow-shadow edges, a faint slanted line on the snow horizon and faint rings in the sky "
        "around the sun. Changed details: which leg is forward, the mouth (slightly open in dense, closed in Sol), snow shadows and "
        "footprints, a few thin twigs at lower right that only Sol has. Fur, whiskers, eyes and tree edges equally sharp; no smearing "
        "or doubled edges. Other four frames: same fox path, tree line and sun; sky and snow tones alike; no brightness or colour jumps."
    ),
    "eros_f158_fl2v_s1_c@1.97@t828": (
        "Same scene and pose; the Sol head is 25-30 px further left, the left ear is turned so its dark back shows, the steam puff is "
        "narrower with a thin plume rising from it. No block edges, bands or grid: the differences are the whole line of spruce tips "
        "(the trees sit a few px apart), two trunks at the left, the fox's ears and right edge, the steam as a soft blob, streaks along "
        "snow-shadow edges, the faint horizon line and faint rings in the sky. Changed details: head turn and ear shape, steam shape, "
        "snow drifts and shadows at the right, tree tips and twigs. Sharpness alike in fur, eyes, whiskers and trees; no doubled edges; "
        "the Sol face may be slightly smoother (unsure at this size). Other four frames: Sol follows the fox path and framing, the fox "
        "10-15 px off in one, the last nearly identical; no brightness or colour jumps."
    ),
    "eros_f243_fl2v_s0_card13@t828": (
        "Sol follows dense in framing, sun, trees, steam and snow over the 10 s. The Sol fox sits slightly differently: head about "
        "10 px lower and turned a little more, ears rounder and darker, the lifted hind leg and the tail a few px off. No block edges, "
        "bands or grid; the sky is black in the difference image; the differences follow the fox silhouette and ears, leg edges (a "
        "thick outline at the lifted hind leg), spruce tips, twigs, snow-shadow edges, the horizon line and a soft blob at the steam. "
        "Changed details: head turn, leg and tail position, twigs (thinner and more spread in Sol), steam outline. Fur, twigs and snow "
        "equally sharp; no smearing or ghosting. Other four frames: first and last alike, the two middle ones match in fox position, "
        "steam and trees; the sky turns more orange late in both clips; no brightness or colour jumps."
    ),
    "eros_f243_fl2v_s1_card13@t828": (
        "Sol follows dense closely in pose, framing, tree line and steam position; ears and nose within about 5 px; Sol has a slightly "
        "warmer glow near the sun. No block edges, bands or grid; the differences follow the fox silhouette, leg edges, tail, spruce "
        "tips at the right, twigs and snow ripples, and a large soft blob over the steam cloud (x 720-1000, y 280-490), the strongest "
        "area. Changed details: the steam cloud's shape and brightness, twigs (thinner and more spread in Sol), leg and ear edges by a "
        "few px. Fur, whiskers and eyes equally sharp; no smearing or doubled edges. Other four frames: first and last alike; in the "
        "middle two the fox is within a few px and the steam puffs sit at the same place with a different shape; no brightness or "
        "colour jumps."
    ),
    "eros_f243_t2v_s0_c@1.97@t828": (
        "Crop frame 243 (the last). Sol keeps the framing, the fox's pose and the place of the spruce, haze cloud and horizon, with "
        "more changed content than at card13: the face sits higher (nose about 27 px up), the white cheek patches are narrower, the "
        "trees are taller and spaced differently. No block edges, bands or grid; one straight bright line in the difference image, at "
        "y 492-497 on both sides of the fox, lies on the snow horizon, which is a few px lower in Sol. The other differences follow "
        "the fox silhouette and fur edge, tree tips, twigs and snow dimples. Changed details: the tall bare twig at the left of dense "
        "(x 20-160) is short low twigs in Sol; a faint cloud streak (x 280-490, y 220) and a clearer pale birch trunk (x 1200) only in "
        "Sol; the small spruce's shape. Fur, whiskers and eyes equally sharp; no smearing or doubled edges; no coloured dots or "
        "deformed limbs. Other four frames: same sun position, fox path and framing, green lens-flare dots in the first frame of both "
        "clips; no brightness or colour jumps."
    ),
    "eros_f243_t2v_s1_c@1.97@t828": (
        "Crop frame 243 (the last). Same framing, sun and trees; the Sol fox is about 20 px further right, its ears a little higher. "
        "No block edges or grid; a thin bright line at y 318-325 lies on the snow horizon, and a bright strip along the fox's left "
        "side (x 560-600) follows the body outline (the 20 px offset). The other differences follow tree tips, bushes, legs and paws, "
        "snow dimples and the two steam clouds. Changed details: the paws stand elsewhere, the right-hand steam cloud is larger in Sol "
        "(to x 1070), the sun has more visible rays, the snow has more small footprints. One spot only Sol has: a small yellow-green "
        "smudge inside the fox's right ear at about (765, 215), green in the difference image too. Fur, whiskers and eyes equally "
        "sharp; paws rounded without toes in both clips. Other four frames: same fox positions, sun, steam and shadows; Sol has faint "
        "extra haze in two places and a green flare dot in the first frame; no brightness or colour jumps."
    ),
    "eros_f243_fl2v_s0_c@1.97@t828": (
        "Crop frame 61. Same scene, trees, snow and framing; the Sol fox is about 20 px lower and slightly narrower and stands with "
        "both front legs parallel where the dense fox crosses them with the right front leg bent forward; the breath cloud is smaller. "
        "No block edges, bands or grid; the differences are a wide outline around the ears, back and legs (the offset and the other "
        "leg pose), tree tips, snow-mound shadows, the breath cloud, the thin slanted horizon line and curved patches on face and "
        "chest. Changed details: leg pose, tail and hind-leg position, breath cloud size, snow-mound shapes. Fur, whiskers and eyes "
        "equally sharp; no ghosting, doubled edges, coloured dots or deformed limbs. Other four frames: same fox position, sun, tree "
        "line and breath puff; first and last alike; no brightness or colour jumps."
    ),
    "eros_f243_fl2v_s1_c@1.97@t828": (
        "Crop frame 183. Sol follows dense closely: same composition, pose and background, the fox about 10 px right and lower, both "
        "ears showing more of their inner side, the tail a little shorter and further right. No block edges, bands or grid; the "
        "differences follow the fox outline, tree tips, bare twigs, snow shadows, patches on face and chest, and the breath cloud, "
        "which is a smaller, rounder blob in Sol (x 760-945, y 325-490) with a fairly upright right edge (soft, not on a grid). "
        "Changed details: tail, ear angle, breath cloud, snow-mound edges. Sharpness alike in fur, eyes and twigs; the Sol tail edge "
        "may be slightly softer; no ghosting or doubled edges. Other four frames: first and last alike; in the second, Sol shows a "
        "brighter sun disk behind the head than dense and the head turned slightly more to the camera; no other brightness or colour "
        "differences between frames."
    ),
    "hyperflow_f243_t2v_s0_hf@t828": (
        "Crop frame 243 (the last). Same fox, scene and framing, with different content in the details: the Sol head is about 15 px "
        "lower, the right front paw is lifted and bent where dense has both front legs together, the tree tips stand elsewhere. No "
        "block edges, bands or grid in the Sol frame or the difference image: the differences follow the fox silhouette and fur, the "
        "spruce outlines, snow ridges and a thin line on the horizon. Changed details: dense has a pale snowy clearing in the far "
        "forest at upper left (x 0-240, y 125-190) where Sol has trees; a small bare twig at the right (x 1165, y 550) is clearer in "
        "Sol; the stride. Fur, eyes and snow sparkle equally sharp; the lifted paw in Sol is slightly soft; no doubled edges. Other "
        "four frames: the fox at the same size and place, same warm sky and blue shadows, tree and twig details differ; no brightness "
        "or colour jumps."
    ),
    "hyperflow_f243_t2v_s1_hf@t828": (
        "Crop frame 243 (the last). Same fox and scene; the Sol fox is 10-20 px lower and slightly larger. No block edges or grid: the "
        "differences follow the fox outline, snowy branches, snow ridges and sparkles, plus one bright horizontal line across the "
        "full width at y 325-340; it lies on the snow horizon, which sits a few px higher in Sol. Changed details: leg pose, "
        "footprints and twigs in the snow, the shadow at bottom left, the golden glow at the top; the steam cloud is more orange in "
        "Sol and the eyes look narrower. Fur, snow sparkle and branches equally sharp; no blur or doubled edges. Other four frames: "
        "same fox positions, trees and light; a soft orange patch beside the fox is more distinct in Sol; no brightness or colour jumps."
    ),
    "hyperflow_f243_fl2v_s0_hf@t828": (
        "Crop frame 183. Same framing, tree line, tail, bushes and snow mounds; the Sol head is higher and further right (ear tips "
        "about 15 px, nose about 30 px right and 40 px up), so the face points more at the camera. No block edges, bands or grid; the "
        "differences are a wide outline around the ears and head (the offset), spruce tips, twigs, wavy streaks along snow-shadow "
        "edges and the breath cloud, which only Sol has in this frame (x 660-840, y 270-420). Changed details: head position, stride "
        "(Sol shows a dark rounded hind leg at x 385-430), two long diagonal shadows at lower left in Sol, twig shapes. Fur, whiskers "
        "and eyes equally sharp; no ghosting or doubled edges. Other four frames: same fox position, camera move and tree line; first "
        "and last alike; Sol shows a breath puff in the middle two that is smaller or missing in dense; no brightness or colour jumps. "
        "The audio cosine of this cell (0.508) is lower than in the other three HyperFlow 10 s cells (0.80-0.86): listen to the mp4."
    ),
    "hyperflow_f243_fl2v_s1_hf@t828": (
        "Crop frame 183. Sol is very close to dense: same pose, head angle, ears within 3-5 px, tail, legs and tree line. No block "
        "edges, bands or grid; the differences follow the fox contour, spruce tips, fur on face and chest, snow-shadow edges and a "
        "faint breath haze only Sol has (x 650-780, y 370-490); one long thin slanted line runs along the snow horizon from about "
        "(650, 500) to the right edge. Changed details: the mouth (an open mouth line in Sol, closed in dense), muzzle shape, the "
        "raised paw (smaller in Sol), the thin twigs in front. Fur, eyes and whiskers clear in both, the tail slightly soft in both; "
        "no ghosting or doubled edges. Other four frames: same position, legs, camera move and tree line; first and last alike; the "
        "breath cloud of the third appears in both; no brightness or colour jumps."
    ),
}


def main():
    grid = json.loads((WORK / "gridcheck.json").read_text()) if (WORK / "gridcheck.json").exists() else {}
    out, missing = {}, []
    for cell in cells():
        for arm in cell["arms"]:
            key = f"{cell['id']}_{arm['arm']}@{cell['source']}"
            if key not in TEXT:
                missing.append(key)
                continue
            text = TEXT[key]
            num = WORK / "cells" / f"{cell['id']}_{arm['arm']}.json"
            if num.exists():
                d = json.loads(num.read_text())
                if d.get("source") == cell["source"]:
                    text += (
                        f" Audio (numbers only: the worker cannot hear the clips): waveform cosine against dense {d['audio_cos']:.3f}; "
                        f"loudness (RMS) dense {d['audio_rms'][0]:.4f}, Sol {d['audio_rms'][1]:.4f}."
                    )
            g = grid.get(key)
            if g:
                a, b = g["dense"], g["sol"]
                text += (
                    " Grid check (every 8th frame, mean luma step, dense to Sol, across vertical / horizontal lines): on the 16 px lines "
                    f"{a['x']['on16']:.2f} to {b['x']['on16']:.2f} / {a['y']['on16']:.2f} to {b['y']['on16']:.2f}; inside the blocks "
                    f"{a['x']['off']:.2f} to {b['x']['off']:.2f} / {a['y']['off']:.2f} to {b['y']['off']:.2f}."
                )
            out[key] = text
    tmp = HERE / "look.json.tmp"
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    tmp.rename(HERE / "look.json")
    print(f"[look828] {len(out)} look(s) written; not written yet: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main()
