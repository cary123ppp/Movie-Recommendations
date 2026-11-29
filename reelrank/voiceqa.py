"""Voice check: transcribe every narration take and compare it with the script, so mispronounced or swallowed words
are caught without anyone having to understand the language. Uses ElevenLabs speech-to-text (Scribe) when an
ElevenLabs key is set, otherwise the local faster-whisper model."""
import json, re, subprocess, unicodedata
from pathlib import Path

LANG = {"zh": ("zho", "zh"), "en": ("eng", "en"), "es": ("spa", "es")}          # (Scribe, whisper)
LIMIT = {"zh": 0.03, "en": 0.05, "es": 0.05}                                     # error rate above which a take is redone
NUM_WORDS = {
    "en": "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
          "nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion".split(),
    "es": "cero uno una un dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete "
          "dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco treinta cuarenta cincuenta sesenta "
          "setenta ochenta noventa cien ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos "
          "novecientos mil millón millones".split(),
}
CJK = re.compile(r"[㐀-鿿豈-﫿]")


def language(text, cfg):
    lang = (cfg.get("voice") or {}).get("language")
    if lang: return lang
    if CJK.search(text): return "zh"
    if re.search(r"[ñ¿¡áéíóúü]", text.lower()): return "es"
    return "en"


def _plain(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(c if not unicodedata.category(c).startswith(("P", "S")) else " " for c in s)


def tokens(s, lang):
    """Comparable units: characters for Chinese, words otherwise; any written-out or digit number becomes '#'."""
    s = _plain(s)
    if lang == "zh":
        s = re.sub(r"[0-9]+(\s*[.,]\s*[0-9]+)?", "#", s)
        s = re.sub(r"[零〇一二三四五六七八九十百千万亿两]+", "#", s)
        s = re.sub(r"#+", "#", s)
        return [c for c in s if not c.isspace()]
    ws = s.replace("-", " ").split()
    ws = ["#" if (w.isdigit() or re.fullmatch(r"[0-9]+(st|nd|rd|th|s)?", w) or w in NUM_WORDS.get(lang, [])) else w for w in ws]
    ws = [("#" if (w in ("y", "and") and 0 < i < len(ws) - 1 and ws[i - 1] == "#" and ws[i + 1] == "#") else w) for i, w in enumerate(ws)]
    out = []
    for w in ws:
        if not (w == "#" and out and out[-1] == "#"): out.append(w)
    return out


def distance(a, b):
    """Edit distance plus the aligned differences (for the report)."""
    n, m = len(a), len(b); d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, diffs = n, m, []
    while i > 0 or j > 0:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]: diffs.append((a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1: diffs.append((a[i - 1], "")); i -= 1
        else: diffs.append(("", b[j - 1])); j -= 1
    return d[n][m], diffs[::-1]


def transcribe(path, lang, cfg):
    key = (cfg.get("voice") or {}).get("elevenlabs_key")
    if key:
        out = subprocess.run(["curl", "-s", "-H", f"xi-api-key: {key}", "-F", "model_id=scribe_v1", "-F", f"language_code={LANG[lang][0]}",
                              "-F", "tag_audio_events=false", "-F", f"file=@{path}", "https://api.elevenlabs.io/v1/speech-to-text"],
                             capture_output=True, text=True).stdout
        try: return json.loads(out)["text"]
        except Exception: pass                                   # fall back to the local model
    from faster_whisper import WhisperModel
    global _W
    try: _W
    except NameError: _W = WhisperModel("small", device="cpu", compute_type="int8")
    segs, _ = _W.transcribe(str(path), language=LANG[lang][1], beam_size=5)
    return "".join(s.text for s in segs) if lang == "zh" else " ".join(s.text.strip() for s in segs)


def check(path, text, words, cfg):
    """{'ok', 'error', 'heard', 'diffs', 'breaks'} for one take."""
    lang = language(text, cfg)
    try: heard = transcribe(path, lang, cfg)
    except Exception as e:
        print(f"    (voice check skipped: {e})"); return None
    a, b = tokens(text, lang), tokens(heard, lang)
    dist, diffs = distance(a, b); err = dist / max(1, len(a))
    # unnatural pauses: a long silence that is not at a punctuation mark
    import soundfile as sf
    from .voice import silences, SENT_END, SOFT_END
    x, sr = sf.read(str(path), dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    breaks = []
    for s0, s1 in silences(x, sr, 0.45):
        near = [w for w in words if s0 - 0.6 <= w[2] <= s1 + 0.4]          # timings can be off by a few hundred ms
        if any(w[0].strip()[-1:] in SENT_END + SOFT_END for w in near): continue
        prev = [w for w in words if w[2] <= s0 + 0.35]
        if prev and s0 > 0.1 and s1 < len(x) / sr - 0.1:
            nxt = [w for w in words if w[1] >= s1 - 0.35]
            breaks.append(f"{prev[-1][0]} | {nxt[0][0] if nxt else ''}  ({s1 - s0:.1f}s)")
    return dict(ok=err <= LIMIT.get(lang, 0.08), error=round(err, 3), heard=heard, lang=lang,
                diffs=[f"{x or '∅'}→{y or '∅'}" for x, y in diffs if not (x == "#" or y == "#")][:12], breaks=breaks)


def report(meta, keys, work):
    """Write voice_check.md next to the build and print a one-line summary."""
    rows = [(k, meta[k].get("qa")) for k in keys if k in meta]
    rows = [(k, q) for k, q in rows if q]
    if not rows: return
    bad = [(k, q) for k, q in rows if not q["ok"]]; pauses = [(k, q) for k, q in rows if q.get("breaks")]
    L = ["# 配音检查", "", f"共 {len(rows)} 段，读音可能有问题 {len(bad)} 段，句中异常停顿 {len(pauses)} 段。", "",
         "误差 = 听写结果和文案对不上的比例（数字的写法不算）。超过阈值的段落已自动重录过，这里是重录后最好的一版。", ""]
    for k, q in rows:
        flag = "⚠️ " if not q["ok"] else ("⏸ " if q.get("breaks") else "")
        L += [f"## {flag}{k}  —  误差 {q['error']:.0%}", "", f"- 应该说：{meta[k]['text']}", f"- 听到的：{q['heard']}"]
        if q.get("diffs"): L.append(f"- 对不上的地方：{'，'.join(q['diffs'])}")
        if q.get("breaks"): L.append(f"- 句中停顿：{'；'.join(q['breaks'])}")
        L.append("")
    (Path(work) / "voice_check.md").write_text("\n".join(L), encoding="utf-8")
    msg = f"> voice check: {len(rows) - len(bad)}/{len(rows)} takes match the script"
    if bad: msg += f"; {len(bad)} still off after retries -> see {Path(work) / 'voice_check.md'}"
    print(msg)
