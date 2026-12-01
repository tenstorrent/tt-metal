# t1079: the blind looks (briefs fixed 22:50 PST 11-30, before any sweep clip was opened)

Each look is a fresh subagent that sees only sheets whose tiles carry random ids (rows.json maps them; the worker does
not read a clip's numbers before its windows are marked and checked). `RS` = /home/smarton/fasth3/private/fine-noise/render-sweep.
Sheets come from `m1079.py` (see its head). The scene on every still: a cartoon hedgehog on the left, a green hose reel
in the middle and a rabbit on the right, on a wooden table in a greenhouse. All looks are AI looks on stills.

Head of every brief:
> You read stills for a measurement. Use only the Read tool on the images listed and the Write tool for the one output
> file. Open nothing else and run no commands. Every tile is titled with a random id (like m123); you are told nothing
> else about the clips on purpose. Read every listed image once, at the size given. Reply with one line: `wrote N ids`.

## A. locate (step 1 of the width look; also centres the belly crops)
Images: `RS/looks/locate/loc-*.png`. Output: `RS/looks/locate.json`.
> Each tile is frame 0 of a clip at quarter size with a yellow grid; the yellow numbers are frame pixels (x along the
> top, y down the left). For every id give the hedgehog's box (the whole animal: spines, ears, feet and arms) and the
> centre of its belly fur (the soft fur on its front, below the face and between the arms: not spines, not face, not
> paws), in frame pixels read off the grid. Write JSON `{"m123": [x0, y0, x1, y1, bx, by], ...}` with every id.

## B. width (step 2; the gate is taken on these readings)
Images: `RS/looks/width/w-*.png` (second look, another looker: `RS/looks/width2/v-*.png`).
Output: `RS/looks/width-look1.json` (second look: `width-look2.json`).
> Each tile is a crop of frame 0 round a cartoon hedgehog, with a yellow grid line every 32 frame pixels; the yellow
> numbers in the strips at the top and left are frame-pixel coordinates. For every id read the x coordinate of the
> hedgehog's left edge and of its right edge at the height where the animal is widest. The spines count as the animal
> (read to the outer tips of the spines). An arm or paw that sticks out does not count: where one does, read the
> body and spine outline behind it. Interpolate between grid lines to about 4 px. Write JSON
> `{"m123": {"l": 412, "r": 660}, ...}` with every id.

## C. marking (belly windows)
Images: `RS/looks/belly/b-*.png` (second marking: `RS/looks/belly2/b-*.png`). Output: `RS/looks/wins-mark.json`
(second marking: `wins-mark2.json`).
> Each row of a sheet is one clip: three crops at full size (one screen pixel is one frame pixel) of frames 0, 40 and
> 80 round the hedgehog's belly, each titled `<id> f<frame>`, with a yellow grid line every 32 frame pixels and
> yellow frame-pixel numbers at the top and left. For every id give two windows of 96x96 frame pixels, each by its
> top-left corner [x, y], that hold only belly fur at all three frames: no spines, face, arm, paw, outline of the body,
> table or background inside the window in any of the three crops (the animal may move between frames, so check the
> same window position in each crop). The two windows may overlap. If only one such window exists give one; if none,
> give an empty list. Write JSON `{"m123": [[x, y], [x, y]], ...}` with every id.

## D. check (of the marked windows; amendment 2: at full size, 4 clips an image)
Images: `RS/looks/<wins file name>/c-*.png`. Output: `RS/looks/check1.json` (of the second marking: `check2.json`).
> Each row of a sheet is one clip: three crops at full size of frames 0, 40 and 80, each titled `<id> f<frame>`. Cyan
> squares labelled a and b are 96x96 windows. A window passes only if everything inside its square is the hedgehog's
> belly fur in all three crops: no spines, face, arm, paw, outline of the body, table or background inside it in any
> crop. Judge each window on its own and strictly. Write JSON `{"m123": {"a": true, "b": false}, ...}` with every id
> (an id with one window has only "a").

## Order
1. `m1079.py rows`, `grab SCR`, `locate SCR` -> look A -> `width SCR RS/looks/locate.json`, `belly SCR RS/looks/locate.json`.
2. Looks B and C (in parallel) -> `m1079.py gate RS/looks/width-look1.json`; `check SCR RS/looks/wins-mark.json` -> look D.
3. Clips with no kept window: ids to `RS/looks/ids-nowin.json` (a list), `belly SCR locate.json ids-nowin.json` -> second
   marking (C on belly2) -> `check SCR RS/looks/wins-mark2.json` -> look D -> `check2.json`. Still none: "no fur window".
4. Gate failed: `width2 SCR locate.json` -> look B by another model -> `width-look2.json`. Failed again: "no valid width".
5. `m1079.py scan` (TMPDIR = the scratch folder), `tex`, `table`; one `result:` note an input.
Every run: `harness/bin/fasth3-cpu $PY -I t1079/m1079.py ...` from tt-project, PY = /home/smarton/fasth3/tt-metal/python_env/bin/python
(the tree copy has none). The base H3 clips' round: the same steps with `T1079_ROUND=base` set, files under `RS/base-round/looks/`.
