"""Trailer download, black-bar detection and shot picking."""
import json, re, subprocess
from pathlib import Path
import numpy as np
from .core import ffprobe_json


def download(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 100_000: return dest
    import yt_dlp
    dest.parent.mkdir(parents=True, exist_ok=True)
    opts = dict(format="bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]", outtmpl=str(dest.with_suffix(".%(ext)s")),
                merge_output_format="mp4", quiet=True, no_warnings=True, noplaylist=True)
    with yt_dlp.YoutubeDL(opts) as y: y.download([url])
    got = sorted(dest.parent.glob(dest.stem + ".*"), key=lambda p: p.stat().st_size, reverse=True)
    if not got: raise SystemExit(f"download failed: {url}")
    if got[0] != dest:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(got[0]), "-c:v", "copy", "-c:a", "aac", str(dest)], check=True)
    return dest


def probe(path):
    info = ffprobe_json(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    return dict(w=int(v["width"]), h=int(v["height"]), dur=float(info["format"]["duration"]))


def detect_crop(path, dur):
    """Active picture area (removes letterbox bars). Returns 'w:h:x:y'."""
    crops = []
    for frac in (0.3, 0.5, 0.7):
        out = subprocess.run(["ffmpeg", "-ss", f"{dur * frac:.2f}", "-t", "4", "-i", str(path), "-vf", "cropdetect=24:2:0", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
        m = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", out)
        if m: crops.append(tuple(map(int, m[-1])))
    if not crops: return None
    w = max(c[0] for c in crops); h = max(c[1] for c in crops)
    c = next(c for c in crops if c[0] == w) ; c2 = next(c for c in crops if c[1] == h)
    return f"{w - w % 2}:{h - h % 2}:{c[2]}:{c2[3]}"


def _shots(luma, dark, diff, cuts, rate):
    shots = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2: continue
        motion = diff[a + 1:b].mean() if b - a > 1 else 0
        shots.append(dict(t0=a / rate, t1=b / rate, luma=float(luma[a:b].mean()), dark=float(dark[a:b].mean()), motion=float(motion)))
    return shots


def profile(path, crop=None, rate=6):
    """Frame-level look at a trailer (tiny grayscale pass + audio level).
    Returns dict(rate, shots, luma, diff, bad, cut, loud, subs):
      bad[i]  -> black / fade / flat title-card sample, never used
      cut[i]  -> a cut happens at sample i
      loud[i] -> audio level in dB (for picking the moments where the film sound should play alone)
      subs    -> the trailer has burned-in subtitles at the bottom"""
    vf = (f"crop={crop}," if crop else "") + f"fps={rate},scale=48:27"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 27, 48).astype(np.float32)
    n = len(fr); luma = fr.mean((1, 2)); dark = (fr < 22).mean((1, 2)); std = fr.std((1, 2))
    diff = np.r_[0, np.abs(np.diff(fr, axis=0)).mean((1, 2))]
    cuts = [0] + [i for i in range(1, n) if diff[i] > 28 and diff[i] > 2.5 * np.median(diff[max(0, i - 6):i + 6] + 1)] + [n]
    cut = np.zeros(n, bool); cut[[c for c in cuts[1:-1]]] = True
    static = np.convolve(diff < 1.2, np.ones(3), "same") >= 3
    bad = (luma < 20) | (dark > 0.8) | (std < 11) | (static & (std < 24))          # black, fades, flat cards with text
    bad = np.convolve(bad, np.ones(3), "same") > 0                                      # and the frame on each side
    sr = 16000; hop = sr // rate
    a = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(a, np.float32)
    loud = np.full(n, -60.0, np.float32); impact = np.zeros(n, np.float32)
    if len(x) > hop:
        m = min(n, len(x) // hop); fr_a = x[:m * hop].reshape(m, hop)
        r = np.sqrt((fr_a ** 2).mean(1)); loud[:m] = 20 * np.log10(r + 1e-5)
        mag = np.abs(np.fft.rfft(fr_a * np.hanning(hop), axis=1)); lg = np.log1p(mag * 10)
        flux = np.r_[0, np.maximum(0, np.diff(lg, axis=0)).sum(1)]                 # transients: gunshots, hits, debris
        low = 20 * np.log10(mag[:, 1:int(150 * hop / sr) + 1].mean(1) + 1e-5)    # the boom of explosions
        z = lambda v: (v - v.mean()) / (v.std() + 1e-6)
        impact[:m] = z(flux) + 0.6 * z(low) + 0.4 * z(loud[:m])
    return dict(rate=rate, shots=_shots(luma, dark, diff, cuts, rate), luma=luma, diff=diff, bad=bad, cut=cut, loud=loud, impact=impact,
                subs=hardsubs(path, crop))


def hardsubs(path, crop=None):
    """True when the picture carries burned-in subtitles (dense lettering in the bottom band, frame after frame)."""
    vf = (f"crop={crop}," if crop else "") + "fps=1,scale=256:144"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    if len(raw) < 256 * 144: return False
    fr = np.frombuffer(raw, np.uint8)[: len(raw) // (256 * 144) * 256 * 144].reshape(-1, 144, 256).astype(np.int16)
    fr = fr[int(len(fr) * 0.1): int(len(fr) * 0.85)]                 # skip studio logos and the end card
    if len(fr) < 5: return False
    edge = (np.abs(np.diff(fr, axis=2)) > 40) & (fr[:, :, 1:] > 150)       # sharp bright strokes = lettering
    def dens(y0, y1): return edge[:, int(144 * y0):int(144 * y1), 50:206].mean((1, 2))
    low, mid = dens(0.78, 0.97), dens(0.50, 0.67)
    hit = (low > 0.025) & (low > 2.5 * mid + 0.005)
    return bool(hit.mean() > 0.3)


def find_logo(path, crop=None, w=None, h=None):
    """A channel / studio watermark that sits still in a corner (Apple TV, Netflix, ...) -> ffmpeg delogo filter, or None.
    Coordinates are in the cropped picture."""
    if not (w and h):
        i = probe(path); w, h = i["w"], i["h"]
    cw, ch = (int(crop.split(":")[0]), int(crop.split(":")[1])) if crop else (w, h)
    vf = (f"crop={crop}," if crop else "") + "fps=1,scale=256:144"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (256 * 144)
    if n < 12: return None
    fr = np.frombuffer(raw[:n * 256 * 144], np.uint8).reshape(n, 144, 256).astype(np.float32)
    fr = fr[int(n * 0.08): int(n * 0.9)]
    med, std = np.median(fr, 0), fr.std(0)
    stable = (np.abs(fr - med) < 14).mean(0)               # share of frames where the pixel looks exactly like its usual self
    edge = np.zeros_like(med); edge[:, 1:] = np.abs(np.diff(med, axis=1)); edge[1:, :] = np.maximum(edge[1:, :], np.abs(np.diff(med, axis=0)))
    still = (stable > 0.7) & (edge > 25) & (med > 90)       # the same bright, sharp shape in most frames
    best = None
    for (y0, y1, x0, x1) in ((0, 40, 0, 72), (0, 40, 184, 256), (104, 144, 0, 72), (104, 144, 184, 256)):
        m = still[y0:y1, x0:x1]
        if m.sum() < 12 or std[y0:y1, x0:x1].mean() < 15: continue   # the corner itself must be moving footage
        ys, xs = np.where(m); bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
        if (bx1 - bx0) * (by1 - by0) > 0.5 * (y1 - y0) * (x1 - x0): continue
        score = m.sum()
        if not best or score > best[0]: best = (score, x0 + bx0, y0 + by0, x0 + bx1, y0 + by1)
    if not best: return None
    _, a, b, c, d = best; sx, sy = cw / 256, ch / 144; pad = 4
    X, Y = max(1, int((a - pad) * sx)), max(1, int((b - pad) * sy)); W_, H_ = int((c - a + 2 * pad) * sx), int((d - b + 2 * pad) * sy)
    W_, H_ = min(W_, cw - X - 2), min(H_, ch - Y - 2)
    return f"delogo=x={X}:y={Y}:w={W_}:h={H_}" if W_ > 4 and H_ > 4 else None


def sub_crop(crop, w, h):
    """Crop that drops the bottom fifth (where burned-in subtitles sit), same aspect ratio."""
    cw, ch, cx, cy = map(int, crop.split(":")) if crop else (w, h, 0, 0)
    nh = int(ch * 0.8) // 2 * 2; nw = int(cw * 0.8) // 2 * 2
    return f"{nw}:{nh}:{cx + (cw - nw) // 2}:{cy}"


def loudness(path, start=0.0, length=300):
    """Integrated loudness (LUFS) of the sound track (first 5 minutes is plenty for a trailer or a film sample)."""
    out = subprocess.run(["ffmpeg", "-v", "info", "-nostdin", "-ss", f"{start:.1f}", "-t", str(length), "-i", str(path), "-vn",
                          "-af", "ebur128=framelog=quiet", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", out)
    v = float(m[-1]) if m else -20.0
    return v if v > -60 else -20.0


def analyze(path, crop=None, rate=6):
    return profile(path, crop, rate)["shots"]


def good_shots(shots, dur, skip_head=0.07, skip_tail=0.13, use_range=None, exclude=()):
    lo, hi = (use_range if use_range else (dur * skip_head, dur * (1 - skip_tail)))
    def bad(s):
        if s["t1"] <= lo or s["t0"] >= hi: return True
        if s["luma"] < 28 or s["dark"] > 0.62: return True        # black / title-card frames
        return any(not (s["t1"] <= a or s["t0"] >= b) for a, b in exclude)
    good = [dict(s, t0=max(s["t0"], lo), t1=min(s["t1"], hi)) for s in shots if not bad(s) and min(s["t1"], hi) - max(s["t0"], lo) >= 0.5]
    return good or [dict(t0=lo, t1=hi, luma=60, dark=0, motion=5)], lo, hi


def card_shot(good, lo):
    calm = sorted([s for s in good if s["t1"] - s["t0"] >= 2.0], key=lambda s: (s["motion"], -(s["t1"] - s["t0"])))
    c = calm[0] if calm else max(good, key=lambda s: s["t1"] - s["t0"])
    return max(lo, c["t0"] + 0.2), c


def clip_from(shot, clen, lo, hi):
    mid = (shot["t0"] + shot["t1"]) / 2
    return max(lo, min(mid - clen / 2, hi - clen))


def pick(shots, dur, n, clen, skip_head=0.07, skip_tail=0.13, use_range=None, exclude=()):
    """Choose n clip start times (each clen long) spread across the trailer, plus a calm card shot."""
    good, lo, hi = good_shots(shots, dur, skip_head, skip_tail, use_range, exclude)
    card_t, card = card_shot(good, lo)
    pool = [s for s in good if s is not card] or good
    picks = [clip_from(pool[i], clen, lo, hi) for i in np.linspace(0, len(pool) - 1, min(n, len(pool))).round().astype(int)]
    while len(picks) < n:
        picks.append(lo + (hi - lo - clen) * (len(picks) % n) / max(1, n))
    return sorted(picks)[:n], card_t
