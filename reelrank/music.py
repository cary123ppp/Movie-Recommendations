"""Background music: pick a track from the user's folder, find its beats and its climax."""
import json, random, re, subprocess
from pathlib import Path
import numpy as np

EXTS = (".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg")
SR, HOP = 22050, 512


def list_tracks(folder):
    p = Path(folder).expanduser()
    return sorted([f for f in p.rglob("*") if f.suffix.lower() in EXTS]) if p.exists() else []


KEYWORDS = {"action": ["史诗", "震撼", "预告", "热血", "燃", "紧张", "rising", "epic", "trailer", "invasion", "final", "大片", "开场"],
            "emotional": ["叙事", "心灵", "回忆", "往事", "励志", "微光", "时间", "感动", "灵魂"],
            "dark": ["悬疑", "低语", "空灵", "无人", "迷离", "孤影"]}


def pick(cfg, ep, tracks):
    """Episode 'music' (file name or path) > config 'music' > DeepSeek pick > keyword pick."""
    want = ep.get("music") or cfg.get("music")
    if want:
        p = Path(str(want)).expanduser()
        if p.exists(): return p
        hit = [t for t in tracks if str(want).lower() in t.name.lower()]
        if hit: return hit[0]
        print(f"  ! music '{want}' not found, choosing automatically")
    if not tracks: return None
    theme = f"{ep['hook'].get('overline', '')} {ep['hook'].get('headline', '')}: " + ", ".join(f["title"] for f in ep["films"])
    if cfg.get("deepseek_key"):
        try:
            from . import llm
            names = "\n".join(f"{i}. {t.stem}" for i, t in enumerate(tracks))
            r = llm.chat_json(cfg, "You pick background music for a 1-3 minute movie-ranking video. The music must feel epic and driving "
                                   "under narration (trailer/epic/tension tracks), matching the episode's mood. Return JSON only.",
                              f"Episode: {theme}\n\nTracks (file names, may be Chinese):\n{names}\n\n" + 'JSON: {"index": int, "why": str}')
            i = int(r.get("index", -1))
            if 0 <= i < len(tracks): return tracks[i]
        except SystemExit: raise
        except Exception as e:
            print("  (music pick by DeepSeek failed:", e, ")")
    mood = "action"
    if re.search(r"horror|scary|fright|thriller|mystery", theme, re.I): mood = "dark"
    elif re.search(r"cry|sad|love|tearjerker|emotional", theme, re.I): mood = "emotional"
    scored = sorted(tracks, key=lambda t: -sum(k.lower() in t.stem.lower() for k in KEYWORDS[mood]))
    top = [t for t in scored if sum(k.lower() in t.stem.lower() for k in KEYWORDS[mood]) == sum(k.lower() in scored[0].stem.lower() for k in KEYWORDS[mood])]
    return random.Random(ep["slug"]).choice(top)


def _decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def analyze(path, cache_dir):
    """{'dur', 'tempo', 'beats': [s], 'energy': per-second RMS, 'climax': s} — cached."""
    cache = Path(cache_dir) / "music" / (re.sub(r"[^\w]+", "_", Path(path).stem) + ".json")
    if cache.exists(): return json.loads(cache.read_text(encoding="utf-8"))
    y = _decode(path); dur = len(y) / SR
    # onset strength: positive spectral flux on a log-magnitude STFT
    n = 2048; win = np.hanning(n); frames = max(1, (len(y) - n) // HOP)
    idx = np.arange(n)[None, :] + HOP * np.arange(frames)[:, None]
    S = np.log1p(10 * np.abs(np.fft.rfft(y[idx] * win, axis=1)))
    flux = np.maximum(0, np.diff(S, axis=0)).sum(1); flux = np.r_[0, flux]
    flux = (flux - flux.mean()) / (flux.std() + 1e-9)
    fps = SR / HOP
    # tempo by autocorrelation (70-180 BPM)
    ac = np.correlate(flux, flux, "full")[len(flux) - 1:]
    lags = np.arange(int(fps * 60 / 180), int(fps * 60 / 70))
    w = np.exp(-0.5 * (np.log2(60 * fps / lags / 120)) ** 2)        # prefer ~120 BPM
    period = lags[np.argmax(ac[lags] * w)]; tempo = 60 * fps / period
    # beat phase: offset that collects the most onset energy, then let each beat snap to the local peak
    best = max(range(period), key=lambda p: flux[p::period].sum())
    beats = []
    for b in range(best, len(flux), period):
        lo, hi = max(0, b - period // 8), min(len(flux), b + period // 8 + 1)
        beats.append((lo + int(np.argmax(flux[lo:hi]))) / fps)
    sec = int(dur); energy = [float(np.sqrt(np.mean(y[i * SR:(i + 1) * SR] ** 2))) for i in range(sec)]
    sm = np.convolve(energy, np.ones(4) / 4, "same") if sec > 4 else np.array(energy)
    climax = float(np.argmax(sm)) if len(sm) else 0.0
    res = dict(dur=round(dur, 3), tempo=round(float(tempo), 1), beats=[round(b, 3) for b in beats], energy=[round(e, 4) for e in energy], climax=climax)
    cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(res), encoding="utf-8")
    return res


def place(info, total, climax_at):
    """Music start offset so the track's climax lands at timeline time `climax_at`.
    Layout in the mix: the track from `offset` to its end, then the whole track looped.
    Returns (offset, beat times in timeline seconds)."""
    dur = info["dur"]; e = info["energy"]; peak = max(e) if e else 1
    off = max(0.0, info["climax"] - climax_at)
    if dur - off < min(total, dur) * 0.5: off = max(0.0, dur - total)      # keep most of the video on the first pass
    while int(off) < len(e) - 1 and e[int(off)] < 0.12 * peak and off < info["climax"] - 2: off += 1.0   # skip silent intro
    beats = [b - off for b in info["beats"] if b >= off]
    t0 = dur - off
    while t0 < total and dur > 1:
        beats += [t0 + b for b in info["beats"]]; t0 += dur
    return round(off, 3), [round(b, 3) for b in beats if 0 <= b <= total]


def snap(bounds, beats, lo, hi, tol=0.22, min_len=0.35):
    """Move interior cut points onto nearby beats (keeps order and a minimum clip length)."""
    if not beats: return bounds
    b = np.array(beats); out = [bounds[0]]
    for i, x in enumerate(bounds[1:-1], 1):
        j = int(np.argmin(np.abs(b - x))); y = float(b[j]) if abs(b[j] - x) <= tol else x
        y = min(max(y, out[-1] + min_len), bounds[i + 1] - min_len) if bounds[i + 1] - out[-1] >= 2 * min_len else x
        out.append(y)
    return out + [bounds[-1]]
