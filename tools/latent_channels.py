"""Which H3 latent channels carry motion? Usage: python3 latent_channels.py donor_latent.safetensors donor_gray.raw
donor_gray.raw: the donor video as 216x120 grey frames, e.g.
  ffmpeg -i donor.mp4 -vf "scale=216:120,format=gray" -f rawvideo donor_gray.raw
The latent file is one saved with Geiru Save Latent (key "video", shape 1 x 24 x T x 30 x 54 at 864x480)."""
import sys, numpy as np
from safetensors.torch import load_file
v = load_file(sys.argv[1])['video'][0].numpy()        # C, T, H, W = 24, 57, 30, 54
C, T, H, W = v.shape
px = np.fromfile(sys.argv[2], np.uint8).reshape(-1, 120, 216).astype(np.float32) / 255
px = px.reshape(-1, 30, 4, 54, 4).mean((2, 4))                                # frames, 30, 54
def frames(s):
    b, r = divmod(s, 5); a = 17 * b + (0 if r == 0 else 1 + 4 * (r - 1)); return range(a, min(a + (1 if r == 0 else 4), len(px)))
lum = np.stack([px[list(frames(s))].mean(0) for s in range(T)])               # T,30,54 brightness per slot
mot = np.stack([np.abs(np.diff(px[max(frames(s)[0]-1,0):frames(s)[-1]+1], axis=0)).mean(0) for s in range(T)])
cut = {26, 27, 28}                                                            # our donor's hard cut at 3.79 s (frame 91); edit for yours
keep = [t for t in range(1, T) if t not in cut and t - 1 not in cut]
def corr(a, b): a = a.ravel() - a.mean(); b = b.ravel() - b.mean(); return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
rows = []
for c in range(C):
    x = v[c]; tot = x.var()
    static = x.mean(0).var() / tot                     # share of the channel that is the same picture all clip long
    dyn = x.var(0).mean() / tot                        # share that changes over time
    dx = np.abs(np.diff(x, axis=0))                    # latent change between slots
    m = corr(dx[[t - 1 for t in keep]], mot[keep])     # does its change sit where the pixels move?
    a = corr(x, lum)                                   # does it follow brightness (look)?
    rows.append((c, static, dyn, m, a))
print(" ch  static  changing  motion_r  look_r")
for c, s, d, m, a in sorted(rows, key=lambda r: -r[3]):
    print(f"{c:3d}  {s:6.2f}  {d:8.2f}  {m:8.2f}  {a:+7.2f}")
# whole-latent change map vs pixel motion
dx = np.abs(np.diff(v, axis=1)).mean(0)
print("all channels together: motion_r", round(corr(dx[[t-1 for t in keep]], mot[keep]), 2))
# share of energy in the per-position temporal mean (what a 'subtract the still picture' edit would remove)
print("energy in the still picture:", round(float((v.mean(1, keepdims=True) ** 2).sum() / (v ** 2).sum()), 2))
