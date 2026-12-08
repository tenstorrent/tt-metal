# Task 1500: blx04 clock limit under a dense Flash forward

Run 5563 started 03:22 PST 12-08.

## Step 1: owners' answers (03:30 PST)
- tt-buddy (note 1ee6a7cf9eb562ea): delivered, no reply yet.
- Quad (note 968a846702f4daaf): replied with note bcc23fb59cf9e77e. Reading only, no telemetry
  read under load: hwmon power1_max is 160 W on all 32 chips; firmware 19.x takes the lowest
  of its max arbiters; the drop fits the tdp or tdc/fast_tdc arbiter at 160 W ("our reading,
  not a firmware owner's statement"). Tags that tell: AICLK_ARB_MAX (66: [15:0] lowest clock,
  [31:16] which arbiter), AICLK_PPM_INFO (69). tray-test reads tags 63/66/69 about every 5 s.
- So no answer names the winning limit from a read under load: step 3 (one job) is needed.

## Next
- CPU proof: telemetry calls in the built tree; job command starts with the test's mesh parameters.
