"""Episode -> finished 16:9 (YouTube) and 9:16 (TikTok) videos."""
import json, os, re, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .core import FPS, run
from . import movies, trailer, voice, render, dialogue, semantic, music, beats

VO_IN = 0.25        # narration starts right on the hero shot
HERO = 2.0          # hold on the film's hero shot while the title package plays
HOOK_CUT = 0.45     # hook montage cut length
SPEED_FIRST, SPEED_LAST = 1.15, 0.8   # cut-length multiplier: first film -> #1 (the countdown speeds up)
ART_LEN = render.ART_LEN
LIST = 3.4          # ranking card at the very end
PAD = 0.15          # breathing room around an original-audio moment

GRADE = ("eq=contrast=1.12:saturation=1.12:gamma=0.95,"
         "colorbalance=rs=-0.05:gs=-0.01:bs=0.07:rh=0.07:gh=0.02:bh=-0.07,unsharp=5:5:0.4")
GLOW = ("format=gbrp,split[gm][gg];[gg]gblur=sigma=16,curves=all='0/0 0.6/0.03 1/0.75'[gb];"
        "[gm][gb]blend=all_mode=screen:all_opacity=0.22")
WARM = "colorchannelmixer=rr=1.06:gg=0.97:bb=0.86"


def _zoom(d, zin):
    return f"(1+0.06*t/{d:.3f})" if zin else f"(1.06-0.06*t/{d:.3f})"


def shape(fmt, kind, d, zin):
    """ffmpeg filter for one clip. kind: mont (main picture), full (9:16 full-bleed), card (blurred background)."""
    z = _zoom(max(d, 0.1), zin)
    if kind == "card":
        if fmt == "h": return f"crop='min(iw,ih*16/9)':'min(ih,iw*9/16)',scale=1920:1080,gblur=sigma=6,eq=saturation=0.7,{WARM},vignette=PI/3.2"
        return f"crop='min(iw,ih*9/16)':ih,scale=1080:1920,gblur=sigma=8,eq=saturation=0.7,{WARM},vignette=PI/3.2"
    if fmt == "h":
        return (f"crop='min(iw,ih*16/9)':'min(ih,iw*9/16)',scale=w='trunc(1920*{z}/2)*2':h=-2:eval=frame,crop=1920:1080,"
                f"{GRADE},{GLOW},vignette=PI/5,noise=alls=3:allf=t")
    if kind == "full":
        return (f"crop='min(iw,ih*9/16)':ih,scale=w='trunc(1080*{z}/2)*2':h=-2:eval=frame,crop=1080:1920,"
                f"{GRADE},{GLOW},vignette=PI/4,noise=alls=3:allf=t")
    return (f"crop='min(iw,ih*16/9)':'min(ih,iw*9/16)',scale=w='trunc(1080*{z}/2)*2':h=-2:eval=frame,crop=1080:608,"
            f"{GRADE},{GLOW},vignette=PI/6,noise=alls=3:allf=t,pad=1080:1920:0:690:black")


def sentences(text):
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


# ---------------------------------------------------------------- films, trailers, dialogue
def _source(path, f, key, skip):
    info = trailer.probe(path)
    crop = f.get("crop") or trailer.detect_crop(path, info["dur"])
    return dict(key=key, path=str(path), crop=crop, dur=info["dur"], shots=trailer.analyze(path, crop), use_range=f.get("use_range"),
                exclude=[tuple(x) for x in f.get("exclude", [])], hero_at=f.get("hero_at", f.get("card_at")), skip=skip,
                lines=None, audio=dialogue.has_audio(path))


def prepare_films(ep, cfg):
    """Picture source per film (local movie file if given, else the trailer) + a dialogue source (trailer when available)."""
    metas, sources = {}, {}
    for f in ep["films"]:
        print(f"> #{f['rank']} {f['title']}")
        m = movies.fetch_movie(cfg, f, cfg["cache_dir"]); metas[f["key"]] = m
        tpath = None
        if f.get("trailer_file"):
            tpath = Path(f["trailer_file"]).expanduser()
        elif m.get("trailer_url"):
            tpath = Path(cfg["cache_dir"]) / "trailers" / f"{m.get('tmdb_id', f['key'])}.mp4"
            if tpath.exists() and not dialogue.has_audio(tpath): tpath.unlink()     # older silent download
            if not tpath.exists(): print("  downloading trailer...")
            try: tpath = trailer.download(m["trailer_url"], tpath)
            except BaseException as e:
                if not f.get("movie_file"): raise
                print("  ! trailer download failed, using the movie file only:", e); tpath = None
        if f.get("movie_file"):
            mpath = Path(f["movie_file"]).expanduser()
            if not mpath.exists(): raise SystemExit(f"movie_file not found: {mpath}")
            print("  analysing movie file (first time takes a few minutes)...")
            src = _source(mpath, f, f["key"], (0.04, 0.09))
            src["dlg"] = _source(tpath, {}, f["key"], (0.07, 0.13)) if tpath else src
        elif tpath:
            src = _source(tpath, f, f["key"], (0.07, 0.13)); src["dlg"] = src
        else:
            raise SystemExit(f"No trailer found for {f['title']}. Add  trailer_url: <youtube link>  or  movie_file: <path>  to the episode file.")
        sources[f["key"]] = src
    return metas, sources


def _lines(src, cfg):
    src = src["dlg"]
    if src["lines"] is None:
        cache = Path(cfg["cache_dir"]) / "dialogue" / (Path(src["path"]).stem + ".json"); cache.parent.mkdir(parents=True, exist_ok=True)
        src["all_lines"] = dialogue.transcribe(src["path"], cache)
        src["lines"] = dialogue.usable(src["all_lines"], src["dur"])
    return src["lines"]


def _all_lines(src): return src["dlg"].get("all_lines") or []


def resolve_originals(ep, cfg, sources):
    """Fill f['_orig'] = [dict(quote, at, after_sentence)] and ep['_cold'] = dict(film, quote, at) | None."""
    ocfg = cfg.get("originals") or {}; auto = bool(ocfg.get("auto")); per = int(ocfg.get("per_film", 1))
    can_llm = bool(cfg.get("deepseek_key"))
    for f in ep["films"]:
        src = sources[f["key"]]; sents = sentences(f["vo"]); spec = f.get("originals")
        if spec is None and auto and can_llm and per > 0: spec = "auto"
        out = []
        if spec == "auto":
            lines = _lines(src, cfg)
            if lines: out = dialogue.pick_moments(cfg, f, sents, lines, per)
        elif isinstance(spec, list):
            for o in spec:
                o = dict(o)
                if not o.get("at"):
                    _lines(src, cfg); hit = dialogue.find_quote(_all_lines(src), o.get("quote", ""))
                    if not hit: print(f"  ! couldn't find \"{o.get('quote')}\" in the {f['title']} trailer, skipping"); continue
                    o["at"] = [hit["t0"], hit["t1"]]; o["quote"] = o.get("quote") or hit["text"]
                o["after_sentence"] = max(2, min(len(sents), int(o.get("after_sentence", len(sents)))))
                out.append(o)
        f["_orig"] = sorted(out, key=lambda o: o["after_sentence"])
        for o in f["_orig"]: print(f"  #{f['rank']} original audio after sentence {o['after_sentence']}: \"{o['quote']}\"")
    cold = ep.get("cold_open")
    if cold is None and auto and can_llm and ocfg.get("cold_open", True): cold = "auto"
    ep["_cold"] = None
    if cold == "auto" and can_llm:
        def free(f):
            used = [o["at"] for o in f["_orig"]]
            return [l for l in _lines(sources[f["key"]], cfg) if all(l["t1"] <= a - 0.3 or l["t0"] >= b + 0.3 for a, b in used)]
        pools = {f["key"]: (f, free(f)) for f in ep["films"]}
        ep["_cold"] = dialogue.pick_cold_open(cfg, f"{ep['hook'].get('overline', '')} {ep['hook'].get('headline', '')}", pools)
    elif isinstance(cold, dict) and cold.get("quote"):
        key = cold.get("film") or ep["films"][-1]["key"]
        if isinstance(key, int) or str(key).isdigit(): key = f"r{key}"
        at = cold.get("at")
        if not at:
            hit = None
            for k in [key] + [f["key"] for f in ep["films"] if f["key"] != key]:
                _lines(sources[k], cfg); hit = dialogue.find_quote(_all_lines(sources[k]), cold["quote"])
                if hit: key = k; break
            at = [hit["t0"], hit["t1"]] if hit else None
        if at: ep["_cold"] = dict(film=key, quote=cold["quote"], at=at)
    if ep["_cold"]: print(f"> cold open: \"{ep['_cold']['quote']}\"")


def voice_items(ep):
    """Split each film's narration at its original-audio moments -> list of (key, text)."""
    items = [("hook", ep["hook"]["vo"])]
    for f in ep["films"]:
        sents = sentences(f["vo"])
        cuts = sorted({o["after_sentence"] for o in f["_orig"] if o["after_sentence"] < len(sents)} | set(f.get("_pauses", [])))
        bounds = [0] + cuts + [len(sents)]; f["_parts"] = []
        for i in range(len(bounds) - 1):
            k = f"{f['key']}_p{i}"; items.append((k, " ".join(sents[bounds[i]:bounds[i + 1]]))); f["_parts"].append((k, bounds[i + 1]))
    items.append(("outro", ep["outro"]["vo"]))
    return items


# ---------------------------------------------------------------- timeline
def build_timeline(ep, vo):
    secs, t = [], 0.0
    def add(**k):
        nonlocal t
        k["start"] = round(t, 3); secs.append(k); t += k["dur"]
    c = ep.get("_cold")
    if c:
        d = (c["at"][1] - c["at"][0]) + 2 * PAD
        add(kind="cold", key="cold", dur=round(d + 0.1, 3), blocks=[dict(type="orig", film=c["film"], at=0.0, dur=round(d, 3), t0=c["at"][0] - PAD, quote=c["quote"])])
    add(kind="hook", key="hook", dur=round(max(4.0, vo["hook"]["dur"] + 0.45), 3), blocks=[dict(type="vo", key="hook", at=0.15, dur=vo["hook"]["dur"])])
    for f in ep["films"]:
        blocks, x, origs = [], VO_IN, {}
        for o in f["_orig"]: origs.setdefault(o["after_sentence"], []).append(o)
        for k, end_sent in f["_parts"]:
            blocks.append(dict(type="vo", key=k, at=round(x, 3), dur=vo[k]["dur"])); x += vo[k]["dur"]
            if end_sent in f.get("_pauses", []) and end_sent not in origs: x += beats.PAUSE
            for o in origs.get(end_sent, []):
                x = max(x + 0.1, HERO + 0.4); d = (o["at"][1] - o["at"][0]) + 2 * PAD
                blocks.append(dict(type="orig", film=f["key"], at=round(x, 3), dur=round(d, 3), t0=o["at"][0] - PAD, quote=o["quote"])); x += d + 0.12
        add(kind="film", key=f["key"], dur=round(max(HERO + 3, x + 0.2), 3), blocks=blocks)
    la = round(max(2.6, vo["outro"]["dur"] + 0.4), 3)
    add(kind="outro", key="outro", dur=round(la + LIST, 3), list_at=la, blocks=[dict(type="vo", key="outro", at=0.15, dur=vo["outro"]["dur"])])
    return dict(total=round(t, 3), frames=round(t * FPS), sections=secs)


ACTION_TXT = "an explosion in a war movie, intense battle action, soldiers firing guns"


class ShotChooser:
    """Picks clips from one trailer: matched to the narration when CLIP is available, else spread evenly."""
    def __init__(self, src, cfg, avoid=()):
        self.src = src
        ex = list(src.get("exclude", ())) + list(avoid)
        sk = src.get("skip", (0.07, 0.13))
        self.good, self.lo, self.hi = trailer.good_shots(src["shots"], src["dur"], sk[0], sk[1], use_range=src.get("use_range"), exclude=ex)
        self.used = np.zeros(len(self.good)); self.last = -1; self.emb = None
        if cfg.get("semantic_shots", True) and semantic.available():
            try:
                cache = Path(cfg["cache_dir"]) / "clip" / (Path(src["path"]).stem + f"_{len(self.good)}_{int(self.lo)}_{int(self.hi)}.npz")
                cache.parent.mkdir(parents=True, exist_ok=True)
                self.emb = semantic.shot_embeddings(src["path"], self.good, src.get("crop"), cache)
            except Exception as e:
                print("  (shot matching unavailable:", e, ")")
        m = np.array([s["motion"] for s in self.good]); l = np.array([s["luma"] for s in self.good])
        self.punch = (m - m.mean()) / (m.std() + 1e-6) - np.abs(l - 105) / 60          # lively and well exposed
        if self.emb is not None:
            self.punch = self.punch + 4 * (self.emb @ semantic.text_embeddings([ACTION_TXT])[0])

    def hero(self, need=HERO + 0.2):
        if self.src.get("hero_at") is not None: return float(self.src["hero_at"]), -1
        long = [i for i, s in enumerate(self.good) if s["t1"] - s["t0"] >= need * 0.8] or list(range(len(self.good)))
        i = max(long, key=lambda i: self.punch[i]); self.used[i] += 2
        return trailer.clip_from(self.good[i], need, self.lo, self.hi), i

    def best(self, n, L):
        order = list(np.argsort(-self.punch))[:max(n, 1)]
        for i in order: self.used[i] += 1
        return [trailer.clip_from(self.good[i], L, self.lo, self.hi) for i in order]

    def plan(self, slots, texts):
        n = len(slots)
        if n == 0: return []
        if self.emb is None:
            idx = np.linspace(0, len(self.good) - 1, n).round().astype(int) if n > 1 else [len(self.good) // 2]
            out = []
            for i, L in zip(idx, slots):
                if self.used[i] >= 2: i = int(np.argmin(self.used))
                self.used[i] += 1
                out.append(trailer.clip_from(self.good[i], L, self.lo, self.hi))
            return out
        tem = semantic.text_embeddings(texts); out = []
        for i, L in enumerate(slots):
            score = self.emb @ tem[i] + 0.05 * self.punch - 0.08 * self.used
            if self.last >= 0: score[self.last] -= 1.0
            j = int(np.argmax(score)); self.used[j] += 1; self.last = j
            out.append(trailer.clip_from(self.good[j], L, self.lo, self.hi))
        return out


def _spoken(sec, vo):
    spans = []
    for b in sec["blocks"]:
        if b["type"] != "vo" or not vo[b["key"]]["words"]: continue
        cur, a = [], None
        for w, ws, we in vo[b["key"]]["words"]:
            if a is None: a = ws
            cur.append(w)
            if re.search(r"[.?!]$", w): spans.append((b["at"] + a, b["at"] + we, " ".join(cur))); cur, a = [], None
        if cur: spans.append((b["at"] + a, b["at"] + vo[b["key"]]["words"][-1][2], " ".join(cur)))
    return spans


def _split_mood(a, b, mood_at, speed, beat_times, sec_start):
    """Cut points between a and b; each clip's length follows the mood of the sentence being spoken."""
    bounds = [a]; x = a
    while b - x > 0.05:
        L = beats.CUT[mood_at(x + 0.2)] * speed
        x = min(b, x + L)
        if b - x < 0.35: x = b
        bounds.append(x)
    local = [t - sec_start for t in beat_times if sec_start + a < t < sec_start + b]
    return music.snap(bounds, local, a, b)


def _split(a, b, L, beats, sec_start):
    n = max(1, round((b - a) / L)); bounds = [a + (b - a) * i / n for i in range(n + 1)]
    local = [x - sec_start for x in beats if sec_start + a < x < sec_start + b]
    return music.snap(bounds, local, a, b)


def build_jobs(ep, tl, vo, sources, cfg, beat_times):
    jobs = []; films = {f["key"]: f for f in ep["films"]}; keys = [f["key"] for f in ep["films"]]; top = keys[-1]
    choosers = {}
    def chooser(k):
        if k not in choosers:
            f = films[k]; same = sources[k]["dlg"] is sources[k]
            avoid = [(o["at"][0] - 0.5, o["at"][1] + 0.5) for o in f["_orig"]] if same else []
            if same and ep.get("_cold") and ep["_cold"]["film"] == k: avoid.append((ep["_cold"]["at"][0] - 0.5, ep["_cold"]["at"][1] + 0.5))
            choosers[k] = ShotChooser(sources[k], cfg, avoid)
        return choosers[k]
    def frames(sec, a, b): return round((sec["start"] + b) * FPS) - round((sec["start"] + a) * FPS)
    def add(sec, kind, src, t, a, b, audio=True):
        n = frames(sec, a, b)
        if n > 0: jobs.append(dict(kind=kind, src=src, t=max(0.0, t), n=n, audio=audio, zin=len(jobs) % 2 == 0))
    for sec in tl["sections"]:
        S = sec["start"]
        if sec["kind"] == "cold":
            b = sec["blocks"][0]; add(sec, "mont", sources[b["film"]]["dlg"], b["t0"], 0, sec["dur"], audio=False); continue
        if sec["kind"] == "hook":
            bounds = _split(0, sec["dur"], HOOK_CUT, beat_times, S); n = len(bounds) - 1
            per = {k: chooser(k).best(n, HOOK_CUT + 0.1) for k in keys}
            order = [keys[::-1][i % len(keys)] for i in range(n)]          # #1 first, then round-robin
            for i in range(n):
                k = order[i]; lst = per[k]; add(sec, "full", sources[k], lst[(i // len(keys)) % len(lst)], bounds[i], bounds[i + 1])
            continue
        if sec["kind"] == "outro":
            la = sec["list_at"]; bounds = _split(0, la, 0.6, beat_times, S); n = len(bounds) - 1
            picks = chooser(top).plan([0.7] * n, [films[top]["title"]] * n)
            for i in range(n): add(sec, "full", sources[top], picks[i], bounds[i], bounds[i + 1])
            add(sec, "card", sources[top], chooser(top).hero()[0], la, sec["dur"], audio=False)
            continue
        k = sec["key"]; src = sources[k]; ch = chooser(k); f = films[k]
        prog = keys.index(k) / max(1, len(keys) - 1); speed = SPEED_FIRST + (SPEED_LAST - SPEED_FIRST) * prog
        spans = _spoken(sec, vo); moods = f.get("_moods") or []
        if len(moods) != len(spans): moods = beats.heuristic([sp[2] for sp in spans])[0]
        def cur_span(tm):
            idx = [i for i, sp in enumerate(spans) if sp[0] <= tm + 0.3]
            return idx[-1] if idx else 0
        def mood_at(tm):
            if not spans: return "info"
            i = cur_span(tm)
            return "action" if tm > spans[i][1] + 0.2 else moods[i]      # in a pause: let the action breathe fast
        def said(tm): return spans[cur_span(tm)][2] if spans else f["title"]
        ht, _ = ch.hero(); add(sec, "mont", src, ht, 0, HERO)
        cuts, x = [], HERO
        for b in [b for b in sec["blocks"] if b["type"] == "orig"] + [None]:
            end = b["at"] if b else sec["dur"]
            if end - x > 0.05:
                bd = _split_mood(x, end, mood_at, speed, beat_times, S); cuts += [("m", bd[i], bd[i + 1], None) for i in range(len(bd) - 1)]
            if b: cuts.append(("o", b["at"], b["at"] + b["dur"], b)); x = b["at"] + b["dur"]
        ms = [c for c in cuts if c[0] == "m"]
        starts = iter(ch.plan([c[2] - c[1] + 0.1 for c in ms], [said((c[1] + c[2]) / 2) for c in ms]))
        art = None
        for kind, a, b, blk in cuts:
            if kind == "m":
                t = next(starts); add(sec, "mont", src, t, a, b)
                art_lo = render.CTA_AT + render.CTA_LEN + 0.2 if f.get("cta") else render.PKG + 0.6
                if art_lo <= a <= sec["dur"] - ART_LEN - 0.3:
                    sh = next((s_ for s_ in src["shots"] if s_["t0"] <= t + 0.2 < s_["t1"]), None)
                    if sh:
                        score = sh["luma"] / 40 + sh["motion"] / 8 + (1 if mood_at(a) == "action" else 0)
                        if art is None or score > art[0]: art = (score, a)
            else: add(sec, "mont", src["dlg"], blk["t0"], a, b, audio=False)
        if art: sec["art_at"] = round(art[1], 3)
    total = sum(j["n"] for j in jobs)
    if total != tl["frames"]: jobs[-1]["n"] += tl["frames"] - total
    return jobs


# ---------------------------------------------------------------- footage
def build_base(fmt, jobs, work):
    cdir = Path(work) / f"clips_{fmt}"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir(parents=True)
    def one(i_j):
        i, j = i_j; out = cdir / f"c{i:03d}.mp4"
        kind = "mont" if (fmt == "h" and j["kind"] == "full") else j["kind"]
        vf = (f"crop={j['src']['crop']}," if j["src"].get("crop") else "") + shape(fmt, kind, j["n"] / FPS, j["zin"]) + ",format=yuv420p"
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{j['t']:.3f}", "-i", j["src"]["path"], "-filter_complex", vf, "-r", str(FPS), "-frames:v", str(j["n"]),
             "-an", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out) + ".tmp.mp4"])
        os.replace(str(out) + ".tmp.mp4", out); return out
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2)))) as ex:
        files = list(ex.map(one, enumerate(jobs)))
    (cdir / "list.txt").write_text("".join(f"file '{p.name}'\n" for p in files), encoding="utf-8")
    base = Path(work) / f"base_{fmt}.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(cdir / "list.txt"), "-c", "copy", str(base)])
    return base


def build_stem(jobs, work):
    """Trailer sound (gunfire, explosions) aligned with the picture; silent where original lines or cards play."""
    sdir = Path(work) / "stem"; shutil.rmtree(sdir, ignore_errors=True); sdir.mkdir(parents=True)
    def one(i_j):
        i, j = i_j; out = sdir / f"s{i:03d}.wav"; d = j["n"] / FPS
        if j["audio"] and j["src"].get("audio"):
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{j['t']:.3f}", "-t", f"{d:.4f}", "-i", j["src"]["path"], "-vn", "-ac", "2", "-ar", "48000",
                 "-af", f"apad=whole_dur={d:.4f},afade=t=in:d=0.02,afade=t=out:st={max(0, d - 0.03):.4f}:d=0.03", "-t", f"{d:.4f}", str(out)])
        else:
            run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{d:.4f}", str(out)])
        return out
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2)))) as ex:
        files = list(ex.map(one, enumerate(jobs)))
    (sdir / "list.txt").write_text("".join(f"file '{p.name}'\n" for p in files), encoding="utf-8")
    out = Path(work) / "stem.wav"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(sdir / "list.txt"), "-c:a", "pcm_s16le", str(out)])
    return out


# ---------------------------------------------------------------- sound
def make_sfx(work):
    w = Path(work)
    if not (w / "impact.wav").exists():
        run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
             "aevalsrc='0.95*sin(2*PI*(62-30*t)*t)*exp(-2.6*t)+0.5*(random(0)*2-1)*exp(-18*t)+0.25*(random(1)*2-1)*exp(-4*t)':s=48000:d=2.2",
             "-af", "lowpass=f=2500,aecho=0.6:0.5:60|120:0.25|0.15,volume=1.4", "-ac", "2", str(w / "impact.wav")])
        run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=c=pink:d=0.7:r=48000:a=0.6",
             "-af", "bandpass=f=2200:w=2400,afade=t=in:d=0.6:curve=exp,afade=t=out:st=0.6:d=0.1,volume=0.9", "-ac", "2", str(w / "whoosh.wav")])
        run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.6*sin(2*PI*55*t)':s=48000:d=40", "-ac", "2", "-af", "volume=0.6", str(w / "drone.wav")])


# mix levels (linear gain). Film sound and music are always there; they dip under the narration.
STEM_OPEN, STEM_UNDER_VO = 1.0, 0.2         # trailer sound: full in gaps, about -14 dB under narration
MUSIC_OPEN, MUSIC_UNDER_VO, MUSIC_UNDER_LINE = 0.75, 0.32, 0.25
STEM_PEAK = "acompressor=threshold=-22dB:ratio=5:attack=5:release=150"   # explosions can't jump over the voice
RAMP = 0.12


def speech_spans(tl, vo):
    """Timeline intervals where narration is speaking, and where original movie lines play."""
    narr, lines = [], []
    for s in tl["sections"]:
        for b in s["blocks"]:
            off = s["start"] + b["at"]
            if b["type"] == "orig": lines.append((off, off + b["dur"])); continue
            words = vo[b["key"]]["words"]
            if not words: continue
            cur = [off + words[0][1], off + words[0][2]]
            for _, ws, we in words[1:]:
                if off + ws - cur[1] < 0.3: cur[1] = off + we        # short pauses stay ducked
                else: narr.append(tuple(cur)); cur = [off + ws, off + we]
            narr.append(tuple(cur))
    return narr, lines


def envelope(total, spans_levels, base, sr=1000):
    """Gain curve: `base`, dipping to each span's level with RAMP-second fades. Returns float32 array at sr Hz."""
    n = int(total * sr) + 1; t = np.arange(n) / sr; g = np.full(n, base, np.float32)
    for (a, b), lvl in spans_levels:
        a, b = a - 0.06, b + 0.10
        k = np.clip(np.minimum((t - (a - RAMP)) / RAMP, ((b + RAMP) - t) / RAMP), 0, 1)
        g = np.minimum(g, base - (base - lvl) * k)
    return g


def write_env(path, g, sr=1000):
    import soundfile as sf
    sf.write(str(path), g, sr, subtype="FLOAT")


VO_FX = ("highpass=f=70,agate=threshold=0.025:ratio=2:range=0.3:attack=5:release=60:knee=4,"
         "acompressor=threshold=-22dB:ratio=3:attack=6:release=250:makeup=3")
# natural voice: quiet sentence tails (vocal fry) are pulled down first, then a slow compressor keeps the level steady
# without lifting those tails back up
VO_GAIN = 1.4       # narration sits clearly on top of film sound and music


def mix_audio(tl, work, sources, stem, vo, track=None, offset=0.0):
    """Returns {'h': wav at -14 LUFS (YouTube), 'v': wav at -10 LUFS (TikTok)}."""
    w = Path(work); make_sfx(w); tot = tl["total"]
    ins, fl, voices, sfx = [], [], [], []; n_in = [0]
    def inp(*a):
        ins.extend(a); n_in[0] += 1; return n_in[0] - 1
    def add(path, t, vol, group, fx=""):
        i = inp("-i", str(path)); lbl = f"a{i}"
        fl.append(f"[{i}]aformat=sample_rates=48000:channel_layouts=stereo,{fx + ',' if fx else ''}adelay={int(t * 1000)}:all=1,volume={vol}[{lbl}]")
        group.append(lbl)
    for s in tl["sections"]:
        if s["kind"] == "hook": add(w / "impact.wav", s["start"] + 0.02, 0.9, sfx)
        if s["kind"] == "film": add(w / "whoosh.wav", max(0, s["start"] - 0.6), 0.5, sfx); add(w / "impact.wav", s["start"], 1.0, sfx)
        if s["kind"] == "outro": add(w / "impact.wav", s["start"] + s["list_at"], 0.8, sfx)
        for i, b in enumerate(s["blocks"]):
            if b["type"] == "vo": add(w / f"vo_{b['key']}.wav", s["start"] + b["at"], VO_GAIN, voices, VO_FX)
            else:
                clip = w / f"orig_{s['key']}_{i}.wav"
                dialogue.cut_clip(sources[b["film"]]["dlg"]["path"], b["t0"] + PAD, b["t0"] + b["dur"] - PAD, clip, PAD)
                add(clip, s["start"] + b["at"], 1.1, voices)
    fl.append("".join(f"[{l}]" for l in voices) + f"amix=inputs={len(voices)}:normalize=0,apad=whole_dur={tot}[vo]")
    si = inp("-i", str(stem))
    narr, olines = speech_spans(tl, vo)
    write_env(w / "env_stem.wav", envelope(tot, [(x, STEM_UNDER_VO) for x in narr], STEM_OPEN))
    write_env(w / "env_music.wav", envelope(tot, [(x, MUSIC_UNDER_VO) for x in narr] + [(x, MUSIC_UNDER_LINE) for x in olines], MUSIC_OPEN))
    ei = inp("-i", str(w / "env_stem.wav")); em = inp("-i", str(w / "env_music.wav"))
    fl.append(f"[{ei}]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad=whole_dur={tot}[es];"
              f"[{em}]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad=whole_dur={tot}[em]")
    fl.append(f"[{si}]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,apad=whole_dur={tot},{STEM_PEAK},volume=0.8[st0];[st0][es]amultiply[stem]")
    parts = [f"[{l}]" for l in sfx] + ["[vo]", "[stem]"]
    if track:
        a = inp("-ss", f"{offset:.3f}", "-i", str(track)); b = inp("-stream_loop", "-1", "-i", str(track))
        fl.append(f"[{a}]aformat=sample_rates=48000:channel_layouts=stereo[m0];[{b}]aformat=sample_rates=48000:channel_layouts=stereo[m1];"
                  f"[m0][m1]concat=n=2:v=0:a=1,atrim=0:{tot},afade=t=in:d=0.3,afade=t=out:st={max(0, tot - 1.8)}:d=1.8,"
                  f"aformat=sample_fmts=fltp,volume=0.8[mu];[mu][em]amultiply[music]")
    else:
        d = inp("-stream_loop", "-1", "-i", str(w / "drone.wav"))
        fl.append(f"[{d}]atrim=0:{tot},aformat=sample_fmts=fltp:channel_layouts=stereo,volume=0.3[dr];[dr][em]amultiply[music]")
    parts.append("[music]")
    fl.append("".join(parts) + f"amix=inputs={len(parts)}:normalize=0,alimiter=limit=0.95,asplit=2[mh][mv]")
    fl.append("[mh]loudnorm=I=-14:TP=-1.5:LRA=9,aresample=48000[oh]")
    fl.append("[mv]acompressor=threshold=-16dB:ratio=3:attack=10:release=150:makeup=2,loudnorm=I=-10:TP=-1:LRA=6,aresample=48000[ov]")
    oh, ov = w / "mix_h.wav", w / "mix_v.wav"
    run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", ";".join(fl), "-map", "[oh]", "-t", str(tot), "-c:a", "pcm_s16le", str(oh),
         "-map", "[ov]", "-t", str(tot), "-c:a", "pcm_s16le", str(ov)])
    return {"h": oh, "v": ov}


# ---------------------------------------------------------------- main entry
def choose_music(ep, cfg, tl):
    tracks = music.list_tracks(cfg.get("music_dir") or "")
    track = music.pick(cfg, ep, tracks) if (tracks or ep.get("music") or cfg.get("music")) else None
    if not track:
        print("> music: none (set music_dir in config.yaml)"); return None, 0.0, []
    info = music.analyze(track, cfg["cache_dir"])
    top = [s for s in tl["sections"] if s["kind"] == "film"][-1]
    off, beats = music.place(info, tl["total"], top["start"])
    print(f"> music: {Path(track).name}  ({info['tempo']:.0f} BPM, starts at {off:.1f}s, climax on #1)")
    ep["_music"] = Path(track).name
    return track, off, beats


def build(ep, cfg, formats=("h", "v"), preview=False):
    slug = ep["slug"]; work = Path(cfg["cache_dir"]) / "work" / slug; work.mkdir(parents=True, exist_ok=True)
    outdir = Path(cfg["output_dir"]); outdir.mkdir(parents=True, exist_ok=True)
    metas, sources = prepare_films(ep, cfg)
    resolve_originals(ep, cfg, sources)
    beats.annotate(cfg, ep, sentences, cfg["cache_dir"])
    for f in ep["films"]:
        if f["_pauses"]: print(f"  #{f['rank']} dramatic pause after sentence {', '.join(map(str, f['_pauses']))}")
    print("> voice-over"); vo = voice.synth_all(voice_items(ep), cfg, work)
    tl = build_timeline(ep, vo)
    track, offset, beat_times = choose_music(ep, cfg, tl)
    jobs = build_jobs(ep, tl, vo, sources, cfg, beat_times)
    (work / "timeline.json").write_text(json.dumps(tl, indent=1), encoding="utf-8")
    print(f"> timeline: {tl['total']:.1f}s, {len(jobs)} shots")
    results = []
    for fmt in formats:
        print(f"> footage [{fmt}]"); base = build_base(fmt, jobs, work)
        if preview:
            films = [s for s in tl["sections"] if s["kind"] == "film"]
            times = [s["start"] + 2.2 for s in tl["sections"] if s["kind"] == "hook"] + [s["start"] + 1.2 for s in films[:2]] + \
                    [s["start"] + 4.5 for s in films[:2]] + [s["start"] + s["art_at"] + 0.45 for s in films if s.get("art_at")][:2] + \
                    [s["start"] + b["at"] + b["dur"] / 2 for s in tl["sections"] for b in s["blocks"] if b["type"] == "orig"][:2] + \
                    [tl["sections"][-1]["start"] + 1.5, tl["total"] - 1.0]
            results += render.render(fmt, tl, ep, metas, vo, cfg["brand"], base, outdir / f"{slug}_preview_{fmt}", only=times); continue
        print(f"> rendering [{fmt}]")
        results.append(render.render(fmt, tl, ep, metas, vo, cfg["brand"], base, work / f"video_{fmt}.mp4"))
    if preview: return results
    print("> sound"); stem = build_stem(jobs, work)
    mixes = mix_audio(tl, work, sources, stem, vo, track, offset)
    finals = []
    for fmt in formats:
        name = outdir / f"{slug}_{'16x9' if fmt == 'h' else '9x16'}.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-i", str(work / f"video_{fmt}.mp4"), "-i", str(mixes[fmt]), "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-crf", "22", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k",
             "-shortest", "-movflags", "+faststart", str(name)])
        finals.append(name)
    return finals
