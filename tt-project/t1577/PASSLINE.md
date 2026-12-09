# Pass line of the camera-hold check (task 1577, update of 20:13 PST 12-08)
Written 2026-12-08 23:56 EST, before the check job was submitted and before any of its clips exists. Never rewritten.

Measure: `sway.py` in this folder (a copy of /home/smarton/chat-run/flash1208/sway.py): shift of the sign crop
(x 0..640, y 0..224 of 1344x768) against frame 0, by phase correlation, every 4th frame, whole pixels.

An arm holds the camera on a seed when its 10 s 1344x768 first-picture ex4 clip reads max shift 0 px and largest
4-frame step 0 px, which is what HyperFlow 8-step reads on the served clips. A read of 1 px or more is a move.
The off keys (arm O) "stop the moves" only if arm O reads 0 px on seeds 43 and 45 and the as-served arm of the same
job, from the same start noise, reads a move there. A number is quoted only after the difference video under the
colour video and the crops show the same thing (task 1536's rule).
