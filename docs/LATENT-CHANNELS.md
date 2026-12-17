# Which latent channel carries motion?

Short answer: none on its own. Measured on the donor's saved latent (24 channels x 57 time steps x 30 x 54), CPU only,
with `tools/latent_channels.py`. Motion r: how well a channel's change between time steps lines up with where the donor
moves. Look r: how well the channel follows brightness.

| Channels | Motion r | Look r |
|---|---|---|
| 9 | 0.59 | +0.87 |
| 2 | 0.46 | +0.89 |
| 7 | 0.46 | -0.57 |
| 22, 16, 19 (weakest) | 0.09-0.14 | about 0.1-0.2 |
| all 24 together | 0.58 | |

- The channels that follow motion best are the ones that carry brightness and colour. Channels with little look carry
  little motion. Motion is how values move across time, shared by the look channels.
- Keeping some channels would keep the look along with the motion.
- Caveat: motion was measured as brightness change, which favours brightness channels.

Untested ideas for a motion-only donor: blur the latent in space (position and timing survive, texture and set smear), or
keep only the moving person's region and fill the rest with noise. The node in this repo works on a different axis: it
limits which steps and blocks can see the donor.
