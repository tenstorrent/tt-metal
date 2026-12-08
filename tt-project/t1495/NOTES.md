# Task 1495 notes (head dip and repaint: the card's two-pass workflow on the authors' code on CPU)

State on 2026-12-08 01:40 PST (run 5541). No clip rendered, no device job, no change to our tree.

## Done
- `wf1495.py`, `sub1495.py`: read the card's workflow file as data (`python3 -I -B`).
  Run: `python3 -I -B tt-project/t1495/sub1495.py /home/smarton/fasth3/data/t1125/card/workflow/H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json "Two-pass"`.

## Findings (sources: the workflow file and the ComfyUI node source)
1. The card's workflow as written feeds the start picture as a reference image.
   Workflow subgraph 'Starting-image two-pass generation', node 11 `MiniMaxH3ReferenceToVideo`
   (widgets "", 1344, 768, 124, "match"): `ref_images.ref_image_0` comes from top-level node 190
   (`ImageResizeKJv2`: the start picture cropped to the final size); the video VAE and the audio
   VAE are connected; width and height are the pass-1 size. Its conditioning (with `minimax_refs`)
   goes through both `MiniMaxH3AddGuide` nodes (181, 182) to both passes.
   Node source: `/home/smarton/fasth3/data/t1125/comfyui/comfy_extras/nodes_minimax_h3.py:307-382`
   (a "match" reference is scaled to the generation area, VAE-encoded into one latent frame,
   and passed to the tokenizer as `minimax_ref_items`).
   Task 1342's driver (`tt-project/t1342/ref1342.py`) and 1437's two-pass path call node 11 with
   no reference: that is arm N, what our tree runs. Arm W adds `ref_images={"ref_image_0": pic}`,
   `vae`, `audio_vae`, "match".
   Not read yet: how the tokenizer presents a reference when the prompt has no `<Picture 1>` tag.
2. Time for one 10 s clip (243 frames = 72 latent frames) on CPU, fp32, dense: ESTIMATE.
   - Pass 1 (896x512): 32,256 tokens a forward, the same count as the 107-frame 1344x768 forwards
     measured at 4,161-4,572 s each on Beanfield hosts at 26 threads (tasks 1417, 1436, 1437).
     8 forwards: about 9.6 h.
   - Pass 2 (1344x768): 72,576 tokens, never run. By operation count about 3.85 times a pass-1
     forward: about 4.6 h each, 13.8 h for 3.
   - Decode about 1.1 h (107 frames took 1,716 s in task 1417), text encode and upscaler 0.3-0.5 h.
   - Total about 25 h a clip on a Beanfield host. An exabox node (56-64 cores) is unmeasured for
     this code; perhaps half, 12 h or more. The spec's cap is 8 h a clip.
   - Memory: unchunked attention at 72,576 tokens needs about 1.2 TB (56 heads x 72,576^2 x 4
     bytes); pass 2 needs ComfyUI's split attention (`--use-split-cross-attention`, same maths).
     Peak memory of the 107-frame runs is not on record.

## Next step
- Step 1: append Addendum 17 to `/home/smarton/fasth3/private/head-dip/RULE.txt`.
- Step 2: `ref1495.py` (two arms), weight sha256 table, load proof under 10 min on blx04.
- Hand-off: the estimate is over the 8-hour cap, which this task cannot widen.
