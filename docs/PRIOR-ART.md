# Prior art: is H3 Latent Steer new? (2026-12-16)

Searched by three AI research agents (one opened posts on X; two had search summaries only), then checked by hand: the TARA-H3 README
and the code of the Viggle Remake and H3 Motion Context ComfyUI packs.

Verdict: the parts exist; the combination was not found.
- Step window: Viggle Remake's RemakeKeyframeUntil (installed here) drops H3 keyframes below a sigma; TARA-H3 has a sigma >= 0.90 preset.
- Block range: TARA-H3 limits its temporal bias to blocks 0-11 (custom start/end). Outside the range the reference is still visible (native attention).
- Latent guides in sequence: stock H3 keyframes / Add Guide, LTX guides.
- Not found anywhere: the donor HIDDEN (hard mask) from the later blocks and removed after the early steps, used to take motion
  without the donor's look and without an editing LoRA.
Why that gap matters: TARA's README says that without an editing LoRA the base Ref2VA model copies the reference person or content,
decided in the first steps, and that limiting its bias to high-noise steps did not fix it. Our two renders took the motion and
changed costume and set with no LoRA. n = 1 each; different metric from TARA's (DWPose 0.88-0.97 there; motion-energy 0.56/0.64 here),
so the two are not comparable without a head-to-head on one donor.
Closest papers: DiTFlow (CVPR 2025), MotionClone (ICLR 2025), Plug-and-Play features (CVPR 2023), HALO and TV-LiVE (unverified summaries).

Links: TARA-H3 https://github.com/alisson-anjos/TARA-H3 · DiTFlow https://arxiv.org/abs/2412.07776 · MotionClone https://arxiv.org/abs/2406.05338 · Plug-and-Play https://arxiv.org/abs/2211.12572
