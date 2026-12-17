# Borrowed Moves, where one AI character performs another clip's fight

*VollenData · 2026-12-16 · pairs with the video [Latent Character Swap: Geiru](https://youtu.be/rPyrgI2RkNk)*

An AI video model can make a new character perform the moves of a clip it made earlier. A clown's clip, started from the saved working copy of a fight scene, came out as that fight performed in a circus ring, with no lag we could measure. Her prompt gave no order of moves, no timing and no camera plan. It used nodes that already exist, and no new code was written for it.

The method has a cost, and we show it below: the closer the new clip follows the original's timing, the more of the original's set stays in the picture.

## What we did

A video model does not work on pixels. It works on a compressed copy of the clip, called a latent, and turns that into pixels at the end. The toolset we use can save that latent to a file.

Normally a clip starts from pure noise and the model cleans it up over a fixed number of steps. The fast setting here uses 8. One thing changes. The new clip starts part-way, from the first clip's latent with noise added back, and the prompt describes a different person in a different place.

1. **Make the donor.** One fighter in a black suit in a neon hotel lobby: 8 seconds, two shots, one hard cut. It was made from text alone. No film footage or actor reference was used.
2. **Write the new prompt.** Who and where. For the clown: her reference picture, a circus ring, and one loose sentence asking for a fast solo fighting form.
3. **Start part-way.** Load the donor's latent, skip the first steps, and let the model finish the clip under the new prompt.

Each new clip took under three minutes.

## The start step is a dial

The first run used a monk on a mountain terrace, described in text only. To put a number on the result, the frame is split into a 4 by 4 grid, the movement in each cell is measured in every frame, and the two clips are compared. A score of 1.0 means identical movement and 0 means unrelated. It measures where and when things move, not who is on screen.

| New clip starts at | What it looks like | Motion match |
|---|---|---|
| No donor | Two monks, though the prompt asks for one | 0.07 |
| Step 5 of 8 | The donor's lobby stays; only the person is re-dressed | 0.93 |
| Step 4 of 8 | A blend: the lobby turns into a monastery hall | 0.84 |
| Step 3 of 8 | The new look in full: one monk, saffron robes, a sunlit terrace | 0.42 |

A later start keeps the timing and the donor's set. An earlier start gives the new look and loosens the timing, by up to about 0.7 seconds in the monk's case.

## The clown

Geiru the clown is roycho87's character. The model was given her reference picture and a circus ring.

| Clip | What it looks like | Motion match |
|---|---|---|
| Clown alone, from noise | Her full costume, one wide front-on shot, a bouncy dance-like form | 0.22 |
| From the donor at step 4 | Her head and gloves on the donor's black suit, in a lobby half-turned into a circus | 0.79 |
| From the donor at step 3 | Her hair, nose, skirt and wings in a striped big-top tent, following the fight with no lag | 0.54 |

At step 3 she holds the wide side-on stance, the camera swings to the low closer shot, and she throws the spinning kick and the final low punch when the donor does.

On the first try, two things came out wrong:

- **Her arms and legs were black.** Her costume has bare arms into long pink gloves and white tights. The donor's dark suit leaked into her limbs.
- **The hard cut is gone.** The donor cuts from the wide shot to the low shot at 3.8 seconds. At step 3 the camera swings quickly between them instead. At steps 4 and 5 the cut is kept, and the fix below does not change this.

## One sentence fixed the outfit

A second AI, asked to review the experiment, read the clown's prompt and found the gap: it described her hair, nose, choker, gloves and costume, but never her arms or legs. Those were the only parts of her where the donor's black suit had no competition.

One sentence went into the prompt: bare arms into long bright pink gloves, and opaque white tights down to pink shoes. Everything else stayed the same, including the seed.

| Clip | What it looks like | Motion match |
|---|---|---|
| Step 3, limbs named | Her own outfit, in the tent, the same shot plan, no lag | 0.51 |
| Step 4, limbs named | The black suit stays and her hair goes dark | 0.80 |
| From 0.980, limbs named | Her own outfit, but it follows the donor less closely | 0.46 |

At step 3 the sentence wins and the motion barely moves, from 0.54 to 0.51. At step 4 too much of the donor survives for a sentence to override it.

## Guide early, then let go

The start step has a trade: start late and the timing holds but the donor's set stays; start early and the new look wins but the timing loosens. A design review by a Gemini model proposed a way around it, and we built it as a custom node on the patterns of roycho87's Geiru nodes.

The new clip starts from pure noise, as normal, and runs all 8 steps. The donor's latent rides along as a guide for the first 3 steps only, and only the first 20 of the model's 50 layers can see it. The idea is that the early layers carry pose and motion and the later layers carry the look.

| Clip | What it looks like | Motion match | Timing | Hard cut |
|---|---|---|---|---|
| Clown, selective node | Her full outfit in a circus tent | 0.56 | No lag | Kept |
| Monk, selective node | One monk in robes on the terrace | 0.64 | No lag | Kept |

Against the start-step method, the clown goes from 0.51 to 0.56 and keeps the donor's hard cut, and the monk goes from 0.42 with a 16-frame lag to 0.64 with none. Each clip took four to five minutes, a little longer than a plain one.

## What this does not prove

- **Scale.** One donor and two new characters, one render per setting, shown as they came out. The outfit fix is a single test.
- **Camera footage.** The donor came from the same model, so its latent was already saved. A clip from a camera has no latent and would have to be encoded first. That is untested.
- **More than one person.** The donor was a solo fighter on purpose.
- **Keeping the background.** The whole scene is redrawn, place and light included.
- **The selective method.** One test per character, on the custom node in this repo.

## Credit

Geiru the clown and the Geiru Context Suite, the nodes that save and load latents, are by roycho87 (u/roychodraws). The video model is MiniMax H3. The test plan came from a design review by a Gemini model.

## Settings

- Donor: standard checkpoint, 14 steps, 864 by 480, 8 seconds at 24 frames a second.
- New clips: the fast checkpoint, 8 steps, same size and length as the donor, which the method requires.
- Start step: load the saved latent, split the step schedule at the chosen step, and sample the remainder.
- Motion match: frame differences averaged over a 4 by 4 grid, correlated between the two clips across all frames.

*This article and the video were made with AI, including the narration.*
