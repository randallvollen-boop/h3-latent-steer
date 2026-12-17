# Findings: every test and its numbers

Every figure below comes from a render made on 2026-12-16 and measured with `tools/motion_match.py`.
One render per setting. Nothing here is rounded up.

## Words
- **Latent:** the model's own compressed copy of a clip, the thing it works on before it is turned into pixels. Ours is
  saved to a file when the clip is made.
- **Donor:** the clip whose moves are borrowed.
- **Step:** the model makes a clip in a fixed number of passes, from pure noise to a finished clip. Our fast setting
  uses 8.
- **Start step:** normally a clip starts at step 1 from noise. Here the new clip starts part-way, from the donor's
  latent with noise added back. Later start = more of the donor is kept.
- **Motion match:** our own measure. Split the frame into a 4 by 4 grid, measure how much each cell moves in each
  frame, compare the two clips. 1.0 is identical movement, 0 is unrelated. It measures where and when things move,
  not who is on screen.

## The donor
- One fighter, a woman in a black suit, in a neon hotel lobby at night. 8 seconds, 24 frames a second, 864 by 480.
- Two shots with one hard cut at about 4 seconds: a wide shot (punch combination, elbow, double block, low side kick),
  then a low closer shot (spinning back kick, low final punch, a held pose).
- Made from text alone by the same video model (MiniMax H3), the standard checkpoint, 14 steps.
- "John Wick style" is our shorthand for the look. No film footage, actor or reference picture was used.

## Test 1: a monk on a mountain terrace (text only, no reference picture)
The new prompt describes the person and the place and names no moves.

| New clip starts at | What it looks like | Motion match | Timing |
|---|---|---|---|
| no donor (control) | two monks, though the prompt says one | 0.07 | unrelated |
| step 3 of 8 | one monk, saffron robes, sunlit terrace, prayer flags: the new look in full | 0.42 | follows the shot plan, the spinning kick and the final low punch, off by up to about 0.7 s; the hard cut becomes a quick camera swing |
| step 4 of 8 | a blend: the lobby turns into a monastery hall, orange top, black trousers | 0.84 | in step |
| step 5 of 8 | the donor's lobby stays, only the person is re-dressed | 0.93 | in step |
| donor as a guide on every step | a copy of the donor | 1.00 | identical |

- Each new clip took under 3 minutes on one graphics card (figures: 137 to 160 seconds). Say "under three minutes".
- Stock nodes only. No new code was installed.

## Test 2: Geiru the clown in a circus ring (her reference picture + text)
The new prompt gives her reference picture, describes a big-top circus ring, and asks only for "a fast, powerful solo
fighting form: strikes, hard blocks, low stances and a spinning kick". It gives no order, no timing, no camera plan
and no cut. Fast setting, 8 steps.

| Clip | What it looks like | Motion match with the donor | Timing |
|---|---|---|---|
| clown alone (control, starts from noise) | her full costume, white tights, one wide shot from the front the whole time, a bouncy dance-like form, no shot change | 0.22 | unrelated |
| starts from the donor at step 3 of 8 | her pink hair, red nose, pink skirt, wings, gloves and rainbow cuffs, in a striped big-top tent with string lights; the wide side-on shot, then the camera swings to the low closer shot for the spinning kick and the final low punch | 0.54 | in step (no lag) |
| starts from the donor at step 4 of 8 | her head, hair, nose and gloves on the donor's black suit; the hotel lobby half-turned into a circus (sawdust floor, striped walls, the neon sign still there); hard cut kept | 0.79 | in step |

- Honest detail at step 3 (first try): her arms and legs came out black (the donor's suit colour) where her own costume
  has bare arms into long pink gloves and white tights. The donor's dark limbs leaked through.
- Honest detail at step 3, both tests: the donor's hard cut at 3.8 seconds does not survive as a hard cut. The camera
  swings quickly from the wide shot to the low shot instead. At step 4 and step 5 the hard cut is kept exactly.
- Render times: 143 and 163 seconds for the two donor-started clips, 203 seconds for the clown alone.

## Test 3: the outfit fix (same seed 4201, same reference, same donor)
A review by a GPT model pointed out that the clown prompt never described her arms or legs. One sentence was
added in three places: "Her arms are bare skin from the white shoulder wings down to long bright pink gloves. Her legs are
covered in opaque pure white tights from the skirt hem down to pink shoes."

| Clip | What it looks like | Motion match | Timing |
|---|---|---|---|
| limbs named, start at step 3 of 8 | her own outfit: bare arms, long pink gloves, white tights, pink shoes, in the tent; same shot plan (wide, then the low closer shot) | 0.51 | no lag |
| limbs named, start at step 4 of 8 | the black suit stays and her hair goes dark, in the lobby half-turned into a circus; hard cut kept | 0.80 | no lag |
| limbs named, hand-set start at 0.980 | her own outfit, full costume; follows less closely | 0.46 | 2 frames early |

- At step 3 the hard cut still becomes a camera swing.
- Render times: 143 to 163 seconds each.

## Test 4: the selective node (this repo)
H3 Latent Steer: the new clip starts from pure noise and runs all 8 steps. The donor's latent is added as a guide for
steps 1 to 3 only and is visible only to transformer blocks 0 to 19 of 50; the other blocks are blocked from seeing it.
The node's own log confirmed the donor present in steps 1 to 3 and absent in 4 to 8. Design: a Gemini model design
review; code written for this experiment on the patterns of roycho87's Geiru Context Suite. A CPU unit test passed before
install; three flaws found by a second AI review (a GPT model) were patched (fail safe without a step schedule, warnings on two silent skips).

| Clip | What it looks like | Motion match | Timing | Hard cut |
|---|---|---|---|---|
| clown (limbs named, reference) | her full outfit in a circus tent | 0.56 (0.91 overall) | no lag | kept at 3.8 s |
| monk (text only) | one monk, saffron robes, terrace and monastery | 0.64 (0.94 overall) | no lag | kept at 3.8 s |

- Render times: 277 s (clown) and 256 s (monk), longer than a plain clip because the donor rides along for 3 steps.
- One render each.

## Limits
- One donor and two new characters tested. One render per setting, shown as they came out, no repeats. The outfit fix is one test.
- The donor was made by the same model, so its latent was already saved. A real camera clip or a download has no
  latent; it would have to be encoded first. Not tested.
- One person in frame. Two or more: not tested.
- The whole scene is redrawn, not only the person. Keeping the original background is a different job.
- There is a trade: exact timing keeps the donor's set; the full new look loosens the timing.
- The selective method has one test per character and needs a custom node.

## Credit
- Geiru the clown and the Geiru Context Suite (the nodes that save and load latents) are by roycho87, u/roychodraws.
- The test plan came from a design review by a Gemini model; the purpose-made action donor was Randall's idea.
