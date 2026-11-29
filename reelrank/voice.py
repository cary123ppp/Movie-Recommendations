"""Voice-over generation with per-word timing for captions."""
import base64, json, os, re, subprocess, urllib.request
from pathlib import Path
import numpy as np

SR = 24000
KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"


CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
PUNCT = "，。！？、：；…—“”‘’《》（）,.!?;:\"'"


def _sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+|(?<=[。！？])", t.strip()) if s.strip()]


def _spread(sentence, t0, dur):
    ws = sentence.split(); wt = [len(re.sub(r"\W", "", w)) + 2 for w in ws]; tot = sum(wt); out = []; acc = t0 + 0.03
    for w, k in zip(ws, wt):
        d = (dur - 0.06) * k / tot; out.append([w, round(acc, 3), round(acc + d, 3)]); acc += d
    return out


_kokoro = None
def _kokoro_model(models_dir):
    global _kokoro
    if _kokoro is None:
        from kokoro_onnx import Kokoro
        md = Path(models_dir); md.mkdir(parents=True, exist_ok=True)
        for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
            if not (md / f).exists():
                print(f"  downloading voice model {f} (one time, ~300MB)...")
                urllib.request.urlretrieve(KOKORO_URL + f, md / f)
        _kokoro = Kokoro(str(md / "kokoro-v1.0.onnx"), str(md / "voices-v1.0.bin"))
    return _kokoro


def kokoro(text, out_wav, vcfg, models_dir):
    import soundfile as sf
    k = _kokoro_model(models_dir); parts, words, t = [], [], 0.0
    for s in _sentences(text):
        a, _ = k.create(s, voice=vcfg["kokoro_voice"], speed=float(vcfg["kokoro_speed"]), lang="en-us")
        idx = np.where(np.abs(a) > 0.01)[0]
        a = a[max(0, idx[0] - 600): idx[-1] + 1200] if len(idx) else a
        dur = len(a) / SR; words += _spread(s, t, dur)
        gap = 0.32
        parts += [a, np.zeros(int(gap * SR), dtype=a.dtype)]; t += dur + gap
    audio = np.concatenate(parts); sf.write(out_wav, audio, SR)
    return words, len(audio) / SR


def elevenlabs(text, out_wav, vcfg):
    import urllib.error
    vid = vcfg.get("elevenlabs_voice_id") or "k7UWtAf3INdUFD3oosvR"      # "铁嗓旁白" (ReelRank narrator) if none set
    body = json.dumps(dict(text=text, model_id=MODEL,
                           voice_settings=dict(stability=float(vcfg.get("stability", 0.6)), similarity_boost=float(vcfg.get("similarity", 0.7)),
                                               style=float(vcfg.get("style", 0.15)), use_speaker_boost=bool(vcfg.get("speaker_boost", False)),
                                               speed=float(vcfg.get("speed", 1.05))))).encode()
    req = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{vid}/with-timestamps",
                                 data=body, headers={"xi-api-key": vcfg["elevenlabs_key"], "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r: res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="ignore")[:300]
        hint = {401: "API key is wrong or expired (check elevenlabs_key in config.yaml)",
                402: "out of ElevenLabs credits/characters for this month",
                404: "voice ID not found (check elevenlabs_voice_id)",
                429: "too many requests, wait a minute and run again"}.get(e.code, "")
        raise SystemExit(f"ElevenLabs error {e.code}: {hint}\n{detail}")
    mp3 = Path(out_wav).with_suffix(".mp3"); mp3.write_bytes(base64.b64decode(res["audio_base64"]))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-ar", str(SR), "-ac", "1", str(out_wav)], check=True)
    al = res.get("alignment") or res.get("normalized_alignment")
    words, cur, start, end = [], "", None, 0
    for ch, a, b in zip(al["characters"], al["character_start_times_seconds"], al["character_end_times_seconds"]):
        if ch.isspace():
            if cur: words.append([cur, round(start, 3), round(end, 3)]); cur = ""
            continue
        opening = ch in "《“‘（("
        lone = cur and all(c in "《“‘（(" for c in cur)            # cur holds only opening marks so far
        if CJK.match(ch):                                         # Chinese: every character is its own "word"
            if cur and not lone: words.append([cur, round(start, 3), round(end, 3)]); cur = ""
            if not cur: start = a
            cur += ch; end = b; continue
        if opening:                                               # 《 “ ( open the next word
            if cur and not lone: words.append([cur, round(start, 3), round(end, 3)]); cur = ""
            if not cur: start = a
            cur += ch; continue
        if ch in PUNCT and cur:                                   # closing punctuation rides on the word before it
            cur += ch; end = b; continue
        if cur and not lone and (CJK.match(cur[-1]) or cur[-1] in PUNCT):     # digits / Latin after Chinese start a new word
            words.append([cur, round(start, 3), round(end, 3)]); cur = ""
        if not cur: start = a
        cur += ch; end = b
    if cur: words.append([cur, round(start, 3), round(end, 3)])
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out_wav)],
                               capture_output=True, text=True).stdout)
    return words, dur


def refine_with_whisper(wav, words):
    """If faster-whisper is installed, snap word times to the real audio."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return words
    global _whisper
    try: _whisper
    except NameError: _whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
    segs, _ = _whisper.transcribe(str(wav), word_timestamps=True, language="en")
    heard = [w for s in segs for w in (s.words or [])]
    if abs(len(heard) - len(words)) > max(2, len(words) * 0.15): return words
    # align by index within the overlapping length; keep script spelling
    out = []
    for i, (w, a, b) in enumerate(words):
        j = min(len(heard) - 1, round(i * (len(heard) - 1) / max(1, len(words) - 1)))
        out.append([w, round(heard[j].start, 3), round(heard[j].end, 3)])
    return out


MODEL = "eleven_v4"          # the only ElevenLabs model this project uses (best pronunciation in every language we tested)
V4_PACE = {"zh": (0.28, 0.15, 1.12), "en": (0.28, 0.14, 1.15), "es": (0.28, 0.14, 1.15)}   # max_pause, max_comma, tempo
SENT_END = "。！？.!?…"
SOFT_END = "，、；：,;:—"


def silences(x, sr, min_len=0.15):
    """True silences in a take: [(start, end)] in seconds (noise-floor aware, so breathy voices work too)."""
    h = int(sr * 0.01); n = len(x) // h
    if n < 3: return []
    db = 20 * np.log10(np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(1)) + 1e-9)
    thr = max(db.max() - 38, np.percentile(db, 5) + 6)
    out, s0 = [], None
    for i, q in enumerate(db < thr):
        if q and s0 is None: s0 = i
        if not q and s0 is not None:
            if (i - s0) * 0.01 >= min_len: out.append((s0 * 0.01, i * 0.01))
            s0 = None
    return out


def tighten(wav, words, max_pause=None, max_comma=None, tempo=1.0):
    """Shorten long silences (after a sentence -> max_pause, elsewhere -> max_comma), then speed up without changing
    pitch. Only the middle of a real silence is ever removed, so no sound is cut. Word times follow. Returns (words, dur)."""
    import soundfile as sf
    x, sr = sf.read(str(wav), dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    cut_at = []
    if max_pause or max_comma:
        mp, mc = max_pause or max_comma, max_comma or max_pause
        ends = [(w[2], w[0].strip()[-1:]) for w in words]
        for a, b in silences(x, sr):
            prev = [c for t, c in ends if t <= a + 0.35]
            lim = mp if (prev and prev[-1] in SENT_END) else mc
            if b - a > lim + 0.04: cut_at.append((a + lim / 2, b - lim / 2))
    if cut_at:
        segs, pos = [], 0.0
        for c0, c1 in cut_at: segs.append((pos, c0)); pos = c1
        segs.append((pos, len(x) / sr))
        fade = int(sr * 0.006); parts = []
        for s0, s1 in segs:
            seg = x[int(s0 * sr):int(s1 * sr)].copy()
            if len(seg) > 2 * fade: seg[:fade] *= np.linspace(0, 1, fade); seg[-fade:] *= np.linspace(1, 0, fade)
            parts.append(seg)
        x = np.concatenate(parts)
        def moved(t):
            d = 0.0
            for c0, c1 in cut_at:
                if t >= c1: d += c1 - c0
                elif t > c0: d += t - c0
            return t - d
        words = [[w, round(moved(a), 3), round(moved(b), 3)] for w, a, b in words]
        sf.write(str(wav), x, sr)
    if tempo and abs(tempo - 1) > 0.005:
        tmp = str(wav) + ".t.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af", f"atempo={tempo:.3f}", tmp], check=True)
        os.replace(tmp, str(wav))
        words = [[w, round(a / tempo, 3), round(b / tempo, 3)] for w, a, b in words]
    info = sf.info(str(wav))
    return words, info.frames / info.samplerate


def synth_all(items, cfg, work):
    """items: list of (key, text). Returns {key: {dur, words}}; only changed text is re-voiced."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    vcfg = dict(cfg["voice"]); models = Path(cfg["cache_dir"]) / "models"
    if vcfg.get("engine") == "elevenlabs":
        asked = vcfg.get("elevenlabs_model")
        if asked and asked != MODEL: print(f"> voice: elevenlabs_model '{asked}' ignored -- this project always uses {MODEL}")
        vcfg["elevenlabs_model"] = MODEL
        if items and not any(k in vcfg for k in ("max_pause", "max_comma", "tempo")):      # v4 pauses a lot; keep a recap pace
            from . import voiceqa
            vcfg["max_pause"], vcfg["max_comma"], vcfg["tempo"] = V4_PACE.get(voiceqa.language(" ".join(t for _, t in items), cfg), V4_PACE["en"])
        cfg = dict(cfg, voice=vcfg)
    sig = json.dumps([vcfg.get("engine"), vcfg.get("kokoro_voice"), vcfg.get("kokoro_speed"), vcfg.get("elevenlabs_voice_id"),
                      vcfg.get("elevenlabs_model"), vcfg.get("stability"), vcfg.get("style"), vcfg.get("speed"),
                      vcfg.get("similarity"), vcfg.get("speaker_boost"), vcfg.get("max_pause"), vcfg.get("max_comma"), vcfg.get("tempo")])
    meta_f = work / "vo.json"; meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.exists() else {}
    for key, text in items:
        wav = work / f"vo_{key}.wav"
        if meta.get(key, {}).get("text") == text and meta[key].get("sig") == sig and wav.exists(): continue
        if not text.strip():
            import soundfile as sf; sf.write(wav, np.zeros(int(SR * 0.5), np.float32), SR); meta[key] = dict(text=text, sig=sig, dur=0.5, words=[]); continue
        print(f"  voice: {key}")
        from . import voiceqa
        tries = 1 + (int(vcfg.get("qa_retries", 2)) if vcfg.get("qa", True) else 0); best = None
        for attempt in range(tries):
            take = work / f"vo_{key}.try{attempt}.wav"
            if vcfg.get("engine") == "elevenlabs":
                if not vcfg.get("elevenlabs_key"): raise SystemExit("voice.engine is elevenlabs but voice.elevenlabs_key is empty in config.yaml")
                words, dur = elevenlabs(text, take, vcfg)
            else:
                words, dur = kokoro(text, take, vcfg, models); words = refine_with_whisper(take, words)
            if vcfg.get("max_pause") or vcfg.get("max_comma") or vcfg.get("tempo"):
                words, dur = tighten(take, words, vcfg.get("max_pause"), vcfg.get("max_comma"), float(vcfg.get("tempo") or 1.0))
            qa = voiceqa.check(take, text, words, cfg) if vcfg.get("qa", True) else None
            score = qa["error"] if qa else 0.0
            if best is None or score < best[0]: best = (score, take, words, dur, qa)
            if not qa or qa["ok"]: break
            print(f"    heard differently ({score:.0%} off) -> taking it again")
        score, take, words, dur, qa = best
        os.replace(take, wav)
        for extra in list(work.glob(f"vo_{key}.try*.wav")) + list(work.glob(f"vo_{key}.try*.mp3")): extra.unlink()
        meta[key] = dict(text=text, sig=sig, dur=round(dur, 3), words=words, qa=qa)
        meta_f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    meta_f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if vcfg.get("qa", True):
        from . import voiceqa; voiceqa.report(meta, [k for k, _ in items], work)
    return meta
