"""Motion match and appearance measures (numpy + ffmpeg). Usage: python3 motion_match.py donor.mp4 control_a0.mp4 label=new.mp4 [...]
1. Motion-energy correlation: |I(t)-I(t-1)| pooled on a 4x4 grid (and 8x8), Pearson r of donor vs new over all (t, cell),
   and the lag (frames) of the best frame-wise cross-correlation of total energy. Suggested pass: r >= 0.65, |lag| <= 4.
2. Appearance: mean RGB distance of the time-median frame (background) and of the 8x8x8 colour histogram,
   new vs control and donor vs control. Suggested pass: dist(new, A0) < 0.35 * dist(donor, A0)."""
import subprocess, sys, numpy as np
def load(p):
    raw = subprocess.check_output(["ffmpeg","-v","error","-i",p,"-vf","scale=432:240,format=rgb24","-f","rawvideo","-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, 240, 432, 3).astype(np.float32)
def energy(F, n):
    g = F.mean(3); d = np.abs(g[1:] - g[:-1]); T, H, W = d.shape
    return d[:, :H - H % n, :W - W % n].reshape(T, n, H // n, n, W // n).mean((2, 4)).reshape(T, -1)
def r(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
def lag(a, b, m=24):
    a = a - a.mean(); b = b - b.mean(); best = (-2, 0)
    for k in range(-m, m + 1):
        x, y = (a[k:], b[:len(b) - k]) if k >= 0 else (a[:k], b[-k:])
        n = min(len(x), len(y)); v = r(x[:n], y[:n]); best = max(best, (v, k))
    return best
def hist(F):
    q = (F[::4] // 32).astype(int).reshape(-1, 3); h = np.bincount(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], minlength=512).astype(float)
    return h / h.sum()
D, C = load(sys.argv[1]), load(sys.argv[2])
medD, medC, hD, hC = np.median(D[::4], 0), np.median(C[::4], 0), hist(D), hist(C)
bgDC = float(np.abs(medD - medC).mean()); hDC = float(np.abs(hD - hC).sum())
print(f"donor {len(D)} frames, control {len(C)} frames; donor vs control: background {bgDC:.1f}, histogram {hDC:.3f}")
print(f"{'clip':8s} {'r 4x4':>6s} {'r 8x8':>6s} {'r total':>7s} {'best lag':>12s} | {'bg vs A0':>9s} {'ratio':>6s} {'hist vs A0':>10s} {'ratio':>6s} | {'bg vs donor':>11s}")
for arg in [f"A0={sys.argv[2]}"] + sys.argv[3:]:
    label, p = arg.split("=", 1); N = load(p); n = min(len(D), len(N))
    e4d, e4n, e8d, e8n = energy(D[:n], 4), energy(N[:n], 4), energy(D[:n], 8), energy(N[:n], 8)
    lv, lk = lag(e4d.sum(1), e4n.sum(1)); med = np.median(N[::4], 0); h = hist(N)
    bg = float(np.abs(med - medC).mean()); hd = float(np.abs(h - hC).sum())
    print(f"{label:8s} {r(e4d, e4n):6.2f} {r(e8d, e8n):6.2f} {r(e4d.sum(1), e4n.sum(1)):7.2f} {lv:5.2f}@{lk:+3d}f | {bg:9.1f} {bg/bgDC:6.2f} {hd:10.3f} {hd/hDC:6.2f} | {float(np.abs(med-medD).mean()):11.1f}")
