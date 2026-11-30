"""Episode -> finished 16:9 (YouTube) and 9:16 (TikTok) videos."""
import json, os, re, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .core import FPS, run
from . import movies, trailer, voice, render, dialogue, semantic, music, beats

VO_IN = 0.9         # each film opens on its own sound for a beat before the narration comes in
HERO = 2.0          # hold on the film's hero shot while the title package plays
HOOK_CUT = 0.6      # hook montage: one trailer shot per cut
SPEED_FIRST, SPEED_LAST = 1.15, 0.8   # cut-length multiplier: first film -> #1 (the countdown speeds up)
ART_LEN = render.ART_LEN
LIST = 5.5          # ranking card at the very end (long enough to read / screenshot)
PAD = 0.15          # breathing room around an original-audio moment

GRADE = ("eq=contrast=1.12:saturation=1.12:gamma=0.95,"
         "colorbalance=rs=-0.05:gs=-0.01:bs=0.07:rh=0.07:gh=0.02:bh=-0.07,unsharp=5:5:0.4")
GLOW = ("format=gbrp,split[gm][gg];[gg]gblur=sigma=16,curves=all='0/0 0.6/0.03 1/0.75'[gb];"
        "[gm][gb]blend=all_mode=screen:all_opacity=0.22")
WARM = "colorchannelmixer=rr=1.06:gg=0.97:bb=0.86"


def _zp(w, h, d, zin):
    """Slow push in/out. zoompan with a fixed output size (per-frame scale crashes some Windows ffmpeg builds)."""
    n = max(1, round(d * FPS)); z = f"1+0.06*on/{n}" if zin else f"1.06-0.06*on/{n}"
    return f"zoompan=z='{z}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={FPS}"


def shape(fmt, kind, d, zin, push=False, bgcrop=None):
    """ffmpeg filter for one clip. The trailer frame is never cropped or enlarged: it is fitted whole (black bars where
    the shape differs). kind: mont (the picture), full (9:16 hook/outro: whole picture over a blurred copy of itself),
    card (blurred background for the ranking card). push=True adds a slow 6% push-in/out."""
    bc = f"crop={bgcrop}," if bgcrop else ""
    def fit(w, h): return f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
    zp = lambda w, h: (f",{_zp(w, h, d, zin)}" if push else "")
    if kind == "card":
        if fmt == "h": return f"{bc}scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,gblur=sigma=6,eq=saturation=0.7,{WARM},vignette=PI/3.2"
        return f"{bc}scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=8,eq=saturation=0.7,{WARM},vignette=PI/3.2"
    if fmt == "h":
        return f"{fit(1920, 1080)}{zp(1920, 1080)},{GRADE},{GLOW},vignette=PI/5,noise=alls=3:allf=t"
    if kind == "full":
        return (f"split[pa][pb];[pa]{bc}scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=26,"
                f"eq=brightness=-0.12:saturation=0.8[pbg];[pb]{fit(1080, 608)}{zp(1080, 608)},{GRADE},{GLOW}[pfg];"
                f"[pbg][pfg]overlay=0:690,noise=alls=3:allf=t")
    return f"{fit(1080, 608)}{zp(1080, 608)},{GRADE},{GLOW},vignette=PI/6,noise=alls=3:allf=t,pad=1080:1920:0:690:black"


def sentences(text):
    return voice._sentences(text)


def _join(ws):
    """Join caption/sentence tokens: no spaces between Chinese characters."""
    out = ""
    for w in ws:
        out += w if (not out or voice.CJK.match(w[:1]) or voice.CJK.match(out[-1:])) else " " + w
    return out


# ---------------------------------------------------------------- films, trailers, dialogue
def _source(path, f, key, skip):
    info = trailer.probe(path)
    acrop = f.get("crop") or trailer.detect_crop(path, info["dur"])      # for analysis only: black bars don't count as picture
    prof = trailer.profile(path, acrop)
    crop = f.get("crop")                                                  # the picture itself is shown whole unless asked
    if f.get("hardsubs") is True:
        crop = trailer.sub_crop(acrop, info["w"], info["h"]); print(f"  {Path(path).name}: cropping off burned-in subtitles (hardsubs: true)")
    elif prof["subs"]:
        print(f"  {Path(path).name}: has burned-in subtitles (kept; add hardsubs: true to this film to crop them off)")
    logo = trailer.find_logo(path, crop or acrop, info["w"], info["h"]) if f.get("logo") is True else None
    return dict(key=key, path=str(path), crop=crop, acrop=acrop, delogo=logo, dur=info["dur"], prof=prof, shots=prof["shots"], use_range=f.get("use_range"),
                exclude=[tuple(x) for x in f.get("exclude", [])], hero_at=f.get("hero_at", f.get("card_at")), skip=skip,
                lines=None, audio=dialogue.has_audio(path), lufs=trailer.loudness(path, info["dur"] * 0.1 if info["dur"] > 900 else 0.0))


def prepare_films(ep, cfg):
    """Picture source per film (local movie file if given, else the trailer) + a dialogue source (trailer when available)."""
    metas, sources = {}, {}
    mats = load_materials(ep)
    for f in ep["films"]:
        print(f"> #{f['rank']} {f['title']}")
        m = movies.fetch_movie(cfg, f, cfg["cache_dir"]); metas[f["key"]] = m
        mf = mats.get(f["key"])
        if mf and mf["sources"] and not f.get("trailer_file") and not f.get("movie_file"):
            f["trailer_file"] = mf["sources"][0]["path"]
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
        src["mat"] = mf; src["extra"] = {}
        sources[f["key"]] = src
    return metas, sources


def load_materials(ep):
    """materials.json written by `gather` (shots and stills per film), keyed by film key."""
    p = ep.get("materials")
    if not p: return {}
    p = Path(p)
    if p.is_dir(): p = p / "materials.json"
    if not p.exists(): raise SystemExit(f"materials not found: {p}  (run: python -m reelrank gather <script>)")
    data = json.loads(p.read_text(encoding="utf-8"))
    return {f["key"]: f for f in data["films"]}


def resolve_pin(src, pid):
    """A pinned shot / still id from the materials -> (source dict, start time, natural length) or None."""
    mf = src.get("mat")
    if not mf: return None
    pid, _, off = str(pid).strip().partition("@")          # "V2-005@1.5" = start 1.5 s into that shot
    off = float(off or 0)
    for st in mf["stills"]:
        if st["id"] == pid:
            return dict(key=src["key"], path=st["path"], crop=None, still=True, audio=False, dur=999.0), 0.0, 99.0
    for sh in mf["shots"]:
        if sh["id"] == pid:
            if sh["src"] not in src["extra"]:
                sd = next(x for x in mf["sources"] if x["id"] == sh["src"])
                src["extra"][sh["src"]] = src if Path(sd["path"]) == Path(src["path"]) else \
                    _source(Path(sd["path"]), {}, src["key"], (0.0, 0.0))
            off = min(max(0.0, off), max(0.0, sh["t1"] - sh["t0"] - 0.5))
            return src["extra"][sh["src"]], sh["t0"] + 0.04 + off, sh["t1"] - sh["t0"] - 0.08 - off
    return None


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
BREAK_TARGET = {"action": 2.0, "info": 2.2, "tension": 2.8, "emotion": 3.0}


def plan_breaks(ep, sources, cfg):
    """Pick the film moment for every narration break first, so each break lasts as long as its moment needs."""
    for f in ep["films"]:
        f["_breaks"] = {}
        if not f.get("_pauses"): continue
        src = sources[f["key"]]; same = src["dlg"] is src
        avoid = [(o["at"][0] - 0.5, o["at"][1] + 0.5) for o in f["_orig"]] if same else []
        pk = Picker(src, cfg, avoid); moods = f.get("_moods") or []
        given = f.get("pause_after") if isinstance(f.get("pause_after"), dict) else {}
        given = {int(k): float(v) for k, v in given.items() if v}
        for k in f["_pauses"]:
            if k in given:                                   # the editor chose the length (and will choose the picture)
                f["_breaks"][k] = (0.0, given[k]); continue
            mood = moods[k - 1] if 0 < k <= len(moods) else "action"
            target = BREAK_TARGET.get(mood, 2.2) + (0.5 if f["rank"] == 1 else 0)
            f["_breaks"][k] = pk.pick_break(target)
        print(f"  #{f['rank']} film-sound break: " + ", ".join(f"after sentence {k} -> {L:.1f}s" for k, (t, L) in f["_breaks"].items()))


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
            if end_sent in f.get("_pauses", []) and end_sent not in origs:          # narration stops, the film sound plays alone
                L = (f.get("_breaks") or {}).get(end_sent, (None, beats.PAUSE))[1]
                blocks.append(dict(type="brk", at=round(x + 0.05, 3), dur=L, sent=end_sent)); x += L + 0.15
            for o in origs.get(end_sent, []):
                x = max(x + 0.1, HERO + 0.4); d = (o["at"][1] - o["at"][0]) + 2 * PAD
                blocks.append(dict(type="orig", film=f["key"], at=round(x, 3), dur=round(d, 3), t0=o["at"][0] - PAD, quote=o.get("caption") or o["quote"])); x += d + 0.12
        add(kind="film", key=f["key"], dur=round(max(HERO + 3, x + 0.2), 3), blocks=blocks)
    la = round(max(2.6, vo["outro"]["dur"] + 0.4), 3)
    add(kind="outro", key="outro", dur=round(la + LIST, 3), list_at=la, blocks=[dict(type="vo", key="outro", at=0.15, dur=vo["outro"]["dur"])])
    return dict(total=round(t, 3), frames=round(t * FPS), sections=secs)


ACTION_TXT = "an explosion in a war movie, intense battle action, soldiers firing guns"


class Picker:
    """Chooses continuous stretches of one trailer. A stretch keeps the trailer's own cuts and its own sound, never starts
    or ends on a sliver of a shot, and never contains black, fade, logo or title-card frames."""
    SLIVER = 0.3

    def __init__(self, src, cfg, avoid=()):
        self.src = src; p = src["prof"]; r = self.r = p["rate"]; dur = src["dur"]
        sk = src.get("skip", (0.07, 0.13))
        self.lo, self.hi = src.get("use_range") or (dur * sk[0], dur * (1 - sk[1]))
        bad = p["bad"].copy()
        for a, b in list(src.get("exclude", ())) + list(avoid):
            bad[max(0, int(a * r)):int(b * r) + 1] = True
        self.cbad = np.r_[0, np.cumsum(bad)]
        self.cuts = np.where(p["cut"])[0] / r
        cflag = p["cut"].astype(int); self.cmicro = np.r_[0, np.cumsum(cflag[1:] & cflag[:-1])]       # back-to-back cuts = flicker
        d = p["diff"]; self.cm = np.r_[0, np.cumsum(d)]; self.mmu, self.msd = float(d.mean()), float(d.std() + 1e-6)
        ld = p.get("impact", p["loud"]); self.cl = np.r_[0, np.cumsum(ld)]; self.lmu, self.lsd = float(ld.mean()), float(ld.std() + 1e-6)
        lu = p["luma"]; self.clu = np.r_[0, np.cumsum(lu)]
        bounds = [0.0] + list(self.cuts) + [dur]; st = set()
        for a, b in zip(bounds[:-1], bounds[1:]):
            x = a
            while x < b - 0.5: st.add(round(x, 3)); x += 0.7          # long shots can be entered part-way
        self.starts = np.array(sorted(t for t in st if self.lo <= t < self.hi)) if st else np.array([self.lo])
        self.used, self.last, self._hero = [], None, None
        self.shots = [sh for sh in src["shots"] if sh["t1"] - sh["t0"] >= 0.5]; self.emb = None
        if cfg.get("semantic_shots", True) and semantic.available() and self.shots:
            try:
                cache = Path(cfg["cache_dir"]) / "clip" / (Path(src["path"]).stem + f"_{len(self.shots)}.npz")
                cache.parent.mkdir(parents=True, exist_ok=True)
                self.emb = semantic.shot_embeddings(src["path"], self.shots, src.get("acrop") or src.get("crop"), cache)
                self.act = self.emb @ semantic.text_embeddings([ACTION_TXT])[0]
            except Exception as e:
                print("  (shot matching unavailable:", e, ")"); self.emb = None

    def _i(self, t): return min(len(self.cbad) - 1, max(0, int(round(t * self.r))))

    def stat(self, t, L):
        i0, i1 = self._i(t), max(self._i(t) + 1, self._i(t + L))
        n = i1 - i0
        return dict(bad=self.cbad[i1] - self.cbad[i0], motion=((self.cm[i1] - self.cm[i0]) / n - self.mmu) / self.msd,
                    loud=((self.cl[i1] - self.cl[i0]) / n - self.lmu) / self.lsd, luma=(self.clu[i1] - self.clu[i0]) / n)

    def _shot(self, t):
        for i, sh in enumerate(self.shots):
            if sh["t0"] <= t + 0.2 < sh["t1"]: return i
        return None

    def pick(self, L, mode="info", text=None, strict=True):
        """Start time of a clean L-second stretch. mode: action | info | tension | emotion | loud | hero."""
        tem = semantic.text_embeddings([text])[0] if (text and self.emb is not None and not voice.CJK.search(text)) else None
        best, best_s = None, -1e9
        for level in ((0, True), (0, False), (99, False)):
            for t in self.starts:
                if t + L > self.hi: continue
                inner = self.cuts[(self.cuts > t + 0.02) & (self.cuts < t + L - 0.02)]
                if level[1] and len(inner) and (inner[0] - t < self.SLIVER or t + L - inner[-1] < self.SLIVER): continue
                st = self.stat(t, L)
                if st["bad"] > level[0]: continue
                m, nc = st["motion"], len(inner)
                if mode == "action": sc = m + 0.25 * min(nc, 3)
                elif mode == "loud": sc = 1.4 * st["loud"] + 0.4 * m - 0.2 * nc
                elif mode == "hero": sc = 0.5 * m - 0.8 * nc - abs(st["luma"] - 110) / 50 + 0.6 * st["loud"]
                elif mode in ("tension", "emotion"): sc = -0.35 * abs(m) - 0.5 * nc
                else: sc = 0.3 * m
                sc -= st["bad"] * 0.5
                if mode not in ("emotion", "hero") and st["luma"] < 45: sc -= 1.0          # murky shots read as dead air
                i0, i1 = self._i(t), min(len(self.cmicro) - 1, self._i(t + L))
                flick = self.cmicro[i1] - self.cmicro[i0]
                if flick: sc -= (0.3 if mode == "action" else 0.8) * flick                 # stretches full of the trailer's own flash cuts
                if mode in ("action", "info", "loud") and st["motion"] < -0.7: sc -= 0.5   # and so do static ones
                if self.emb is not None:
                    i = self._shot(t)
                    if i is not None:
                        sc += 3.0 * float(self.emb[i] @ tem) if tem is not None else 0
                        if mode in ("action", "loud", "hero"): sc += 2.0 * float(self.act[i])
                for a, b in self.used:
                    ov = max(0.0, min(b, t + L) - max(a, t))
                    if ov > 0: sc -= 4 * ov / L + 1
                if self.last is not None and t >= self.last: sc += 0.4          # story moves forward through the trailer
                if sc > best_s: best, best_s = float(t), sc
            if best is not None and (best_s > -3 or level[0] == 99): break
        if best is None: best = max(self.lo, min(self.hi - L, self.lo))
        self.used.append((best, best + L)); self.last = best + L
        return best

    def pick_break(self, target, lo=1.4, hi=3.6):
        """The film moment for a narration break, and its length: the strongest sound event that ends naturally
        (on one of the trailer's own cuts, or as the sound dies away). Returns (start, length)."""
        imp = self.src["prof"].get("impact", self.src["prof"]["loud"]); r = self.r
        best, best_s = None, -1e9
        for L in np.arange(lo, hi + 0.001, 0.1):
            for t in self.starts:
                if t + L > self.hi: continue
                inner = self.cuts[(self.cuts > t + 0.02) & (self.cuts < t + L - 0.02)]
                if len(inner) and (inner[0] - t < self.SLIVER or t + L - inner[-1] < self.SLIVER): continue
                st = self.stat(t, L)
                if st["bad"]: continue
                i0, i1 = self._i(t), max(self._i(t) + 2, self._i(t + L))
                w = imp[i0:i1]
                if len(w) < 3: continue
                pk = int(np.argmax(w)); tail = w[-max(1, int(0.3 * r)):].mean()
                sc = 1.4 * st["loud"] + 0.3 * st["motion"] - 0.3 * abs(L - target) - 0.15 * len(inner)
                if np.any(np.abs(self.cuts - (t + L)) < 0.09): sc += 0.8            # ends on the trailer's own cut
                elif w[pk] - tail > 1.5: sc += 0.6                                   # or as the sound dies away
                if pk < 0.7 * len(w): sc += 0.3                                      # the hit lands early enough to breathe
                for a, b in self.used:
                    ov = max(0.0, min(b, t + L) - max(a, t))
                    if ov > 0: sc -= 4 * ov / L + 1
                if sc > best_s: best, best_s = (float(t), round(float(L), 2)), sc
        if best is None: best = (self.pick(target, "loud"), target)
        else: self.used.append((best[0], best[0] + best[1]))
        return best

    def hero(self):
        if self.src.get("hero_at") is not None: return float(self.src["hero_at"])
        if self._hero is None: self._hero = self.pick(HERO + 0.1, "hero")
        return self._hero


def _spoken(sec, vo):
    spans = []
    for b in sec["blocks"]:
        if b["type"] != "vo" or not vo[b["key"]]["words"]: continue
        cur, a = [], None
        for w, ws, we in vo[b["key"]]["words"]:
            if a is None: a = ws
            cur.append(w)
            if re.search(r"[.?!。！？]$", w): spans.append((b["at"] + a, b["at"] + we, _join(cur))); cur, a = [], None
        if cur: spans.append((b["at"] + a, b["at"] + vo[b["key"]]["words"][-1][2], _join(cur)))
    return spans


def _runs(a, b, spans, moods, speed, beat_times, sec_start, phrases=()):
    """Split [a, b] into stretches: a new stretch at every sentence start, long sentences split by their mood.
    Returns [(a, b, mood, sentence)]."""
    def which(tm):
        idx = [i for i, sp in enumerate(spans) if sp[0] <= tm + 0.3]
        return idx[-1] if idx else 0
    pts = [a] + [sp[0] for sp in spans if a + 0.8 < sp[0] < b - 0.8] + [b]
    out = []
    for x, y in zip(pts[:-1], pts[1:]):
        i = which(x + 0.05); mood = moods[i] if spans else "info"
        n = max(1, round((y - x) / (beats.RUN[mood] * speed)))
        out += [x + (y - x) * k / n for k in range(n)]
    bounds = music.snap(out + [b], [t - sec_start for t in beat_times if sec_start + a < t < sec_start + b], a, b, min_len=0.7)
    if phrases:                                # cut where the caption changes, so picture and narration breathe together
        bb = list(bounds)
        for k in range(1, len(bb) - 1):
            near = [p for p in phrases if abs(p - bb[k]) <= 0.45 and bb[k - 1] + 0.7 <= p <= bb[k + 1] - 0.7]
            if near: bb[k] = min(near, key=lambda p: abs(p - bb[k]))
        bounds = bb
    res = []
    for x, y in zip(bounds[:-1], bounds[1:]):
        i = which((x + y) / 2); res.append((x, y, moods[i] if spans else "info", spans[i][2] if spans else "", i + 1))
    return res


def _split(a, b, L, beats, sec_start):
    n = max(1, round((b - a) / L)); bounds = [a + (b - a) * i / n for i in range(n + 1)]
    local = [x - sec_start for x in beats if sec_start + a < x < sec_start + b]
    return music.snap(bounds, local, a, b)


def section_edit(sec, ep, films):
    if sec["kind"] == "film": return films[sec["key"]].get("edit")
    if sec["kind"] in ("hook", "outro"): return (ep.get(sec["kind"]) or {}).get("edit")
    return None


def resolve_use(use, sec, sources, films):
    """'V1-012', 'V1-012@0.4', 'P03' (this film) or 'r3:V1-012' / '#3:V1-012' (another film; needed in hook/outro)."""
    use = str(use).strip(); key = sec.get("key")
    m = re.match(r"^(?:r|#)(\d+)\s*:\s*(.+)$", use)
    if m:
        key = next((k for k, f in films.items() if str(f["rank"]) == m.group(1)), None); use = m.group(2)
    if key is None or key not in sources: return None
    return resolve_pin(sources[key], use)


def edl_jobs(sec, ep, sources, add, films):
    """Cut a section exactly as the editor's list says: each item = which shot, and the moment (seconds into the section)
    where the next item takes over. Returns False when the section has no list (the automatic editor is used)."""
    edit = section_edit(sec, ep, films)
    if not edit: return False
    end = sec["list_at"] if sec["kind"] == "outro" else sec["dur"]
    origs = [(b["at"], b["at"] + b["dur"]) for b in sec["blocks"] if b["type"] == "orig"]
    name = sec.get("key", sec["kind"]); valid = []
    for n, item in enumerate(edit):
        item = item if isinstance(item, dict) else {"use": item}
        r = resolve_use(item.get("use"), sec, sources, films)
        if r: valid.append((item, r))
        else: print(f"  ! {name} edit item {n + 1}: unknown shot {item.get('use')!r}, skipped")
    if not valid: return False
    a, art = 0.0, None
    for n, (item, (src, t, _)) in enumerate(valid):
        b = end if n == len(valid) - 1 else min(end, float(item.get("to", end)))
        if n == len(valid) - 1 and item.get("to") is not None and float(item["to"]) < end - 0.05:
            print(f"  ! {name}: the edit list stops at {float(item['to']):.2f}s but the section runs to {end:.2f}s; the last shot is held")
        if b - a < 2 / FPS:
            print(f"  ! {name} edit item {n + 1} ({item.get('use')}) gets no time (its 'to' is not after the previous one), skipped"); continue
        kind = "full" if sec["kind"] in ("hook", "outro") else "mont"
        cuts = sorted({a, b, *[x for o in origs for x in o if a < x < b]})          # original lines carry their own sound
        for x, y in zip(cuts[:-1], cuts[1:]):
            inside = any(o0 - 0.01 <= x and y <= o1 + 0.01 for o0, o1 in origs)
            add(sec, kind, src, t + (x - a), x, y, audio=not inside, label=f"{n + 1}: {item.get('use')}")
        if item.get("art"): art = a
        a = b
        if a >= end - 1e-3: break
    if sec["kind"] == "outro":
        top = sorted(ep["films"], key=lambda f: f["rank"])[0]; src = sources[top["key"]]
        add(sec, "card", src, Picker(src, {"semantic_shots": False}).hero(), sec["list_at"], sec["dur"], audio=False)
    if art is not None: sec["art_at"] = round(art, 3)
    return True


def build_jobs(ep, tl, vo, sources, cfg, beat_times):
    jobs = []; films = {f["key"]: f for f in ep["films"]}; keys = [f["key"] for f in ep["films"]]; top = keys[-1]
    pickers = {}
    def picker(k):
        if k not in pickers:
            f = films[k]; same = sources[k]["dlg"] is sources[k]
            avoid = [(o["at"][0] - 0.5, o["at"][1] + 0.5) for o in f["_orig"]] if same else []
            if same and ep.get("_cold") and ep["_cold"]["film"] == k: avoid.append((ep["_cold"]["at"][0] - 0.5, ep["_cold"]["at"][1] + 0.5))
            avoid += [(t, t + L) for t, L in (f.get("_breaks") or {}).values()]          # the break moments stay unique
            pickers[k] = Picker(sources[k], cfg, avoid)
        return pickers[k]
    def frames(sec, a, b): return round((sec["start"] + b) * FPS) - round((sec["start"] + a) * FPS)
    def add(sec, kind, src, t, a, b, audio=True, label=None):
        n = frames(sec, a, b)
        if n > 0: jobs.append(dict(kind=kind, src=src, t=max(0.0, t), n=n, audio=audio, zin=len(jobs) % 2 == 0,
                                   sec=sec.get("key", sec["kind"]), a=round(a, 3), b=round(b, 3), label=label))
    for sec in tl["sections"]:
        S = sec["start"]
        if edl_jobs(sec, ep, sources, add, films): continue
        if sec["kind"] == "cold":
            b = sec["blocks"][0]; add(sec, "mont", sources[b["film"]]["dlg"], b["t0"], 0, sec["dur"], audio=False); continue
        if sec["kind"] == "hook":
            bounds = _split(0, sec["dur"], HOOK_CUT, beat_times, S); n = len(bounds) - 1
            order = [keys[::-1][i % len(keys)] for i in range(n)]          # #1 first, then round-robin
            for i in range(n):
                k = order[i]; L = bounds[i + 1] - bounds[i]
                add(sec, "full", sources[k], picker(k).pick(L + 0.05, "action"), bounds[i], bounds[i + 1])
            continue
        if sec["kind"] == "outro":
            la = sec["list_at"]; pk = picker(top)
            bounds = _split(0, la, 1.6, beat_times, S)
            for i in range(len(bounds) - 1):
                L = bounds[i + 1] - bounds[i]; add(sec, "full", sources[top], pk.pick(L + 0.05, "emotion"), bounds[i], bounds[i + 1])
            add(sec, "card", sources[top], pk.hero(), la, sec["dur"], audio=False)
            continue
        k = sec["key"]; src = sources[k]; pk = picker(k); f = films[k]
        prog = keys.index(k) / max(1, len(keys) - 1); speed = SPEED_FIRST + (SPEED_LAST - SPEED_FIRST) * prog
        spans = _spoken(sec, vo); moods = f.get("_moods") or []
        phrases = sorted(b["at"] + c[0] for b in sec["blocks"] if b["type"] == "vo" for c in render._chunks(vo[b["key"]]["words"]))
        if len(moods) != len(spans): moods = beats.heuristic([sp[2] for sp in spans])[0]
        h0 = (f.get("shots") or {}).get(0) or (f.get("shots") or {}).get("0")
        hp = resolve_pin(src, h0[0]) if h0 else None
        if hp: add(sec, "mont", hp[0], hp[1], 0, HERO)
        else: add(sec, "mont", src, pk.hero(), 0, HERO)
        segs, x = [], HERO
        for b in sorted([b for b in sec["blocks"] if b["type"] in ("orig", "brk")], key=lambda b: b["at"]) + [None]:
            end = b["at"] if b else sec["dur"]
            if end - x > 0.05: segs += [("m",) + r for r in _runs(x, end, spans, moods, speed, beat_times, S, phrases)]
            if b: segs.append((b["type"], b["at"], b["at"] + b["dur"], b, "", None)); x = b["at"] + b["dur"]
        pins = {int(k): v for k, v in (f.get("shots") or {}).items() if v}
        merged = []                                  # a sentence with pinned shots is cut over its whole span
        for sg in segs:
            if sg[0] == "m" and sg[5] in pins:
                if merged and merged[-1][0] == "p" and merged[-1][5] == sg[5]: merged[-1] = ("p", merged[-1][1], sg[2], sg[3], sg[4], sg[5])
                else: merged.append(("p",) + sg[1:])
            else: merged.append(sg)
        segs = merged
        art = None; art_lo = render.CTA_AT + render.CTA_LEN + 0.2 if f.get("cta") else render.PKG + 0.6
        for kind, a, b, info, text, idx in segs:
            if kind == "orig": add(sec, "mont", src["dlg"], info["t0"], a, b, audio=False); continue
            if kind == "p":
                items = [r for r in (resolve_pin(src, i) for i in pins[idx]) if r]
                if items:
                    n = max(1, min(len(items), int((b - a) / 0.7)))
                    lens = np.array([min(max(it[2], 0.7), 4.0) for it in items[:n]]); cuts_ = a + np.r_[0, np.cumsum(lens / lens.sum())] * (b - a)
                    for k_, it in enumerate(items[:n]):
                        add(sec, "mont", it[0], it[1], cuts_[k_], cuts_[k_ + 1])
                        if it[0] is src: pk.used.append((it[1], it[1] + cuts_[k_ + 1] - cuts_[k_]))
                    continue
                kind = "m"
            planned = (f.get("_breaks") or {}).get(info.get("sent")) if kind == "brk" else None
            t = planned[0] if planned else pk.pick(b - a + 0.05, "loud" if kind == "brk" else info, text)
            add(sec, "mont", src, t, a, b)
            if kind == "m" and art_lo <= a <= sec["dur"] - ART_LEN - 0.3:
                st = pk.stat(t, min(1.0, b - a)); score = st["motion"] + st["luma"] / 60 + (1 if info == "action" else 0)
                if art is None or score > art[0]: art = (score, a)
        if art: sec["art_at"] = round(art[1], 3)
    total = sum(j["n"] for j in jobs)
    if total != tl["frames"]: jobs[-1]["n"] += tl["frames"] - total
    return jobs


# ---------------------------------------------------------------- footage
def _src_vf(src):
    """Same frame selection everywhere: crop, then a fixed 30 fps grid starting at the seek point."""
    return (f"crop={src['crop']}," if src.get("crop") else "") + f"fps={FPS}"


def fix_edges(jobs, edge=3, reach=12):
    """Frame-accurate clip edges: no clip may start or end within `edge` frames of one of the trailer's own cuts
    (that is what shows up as a 1-2 frame flash of the neighbouring shot). Each clip is moved by the smallest
    shift (up to `reach` frames either way) that keeps both ends clean. Frames are read exactly as the render reads them."""
    def bad_edges(j, t):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", j["src"]["path"], "-vf", _src_vf(j["src"]) + ",scale=48:27,format=gray",
                              "-frames:v", str(j["n"]), "-f", "rawvideo", "-"], capture_output=True).stdout
        k = len(raw) // (48 * 27)
        if k < 4: return False
        x = np.frombuffer(raw[:k * 48 * 27], np.uint8).reshape(k, 27, 48).astype(np.float32)
        d = np.r_[0, np.abs(np.diff(x, axis=0)).mean((1, 2))]; thr = max(24, 4 * (np.median(d) + 1))
        return any(d[i] > thr for i in list(range(1, min(k, edge + 1))) + list(range(max(1, k - edge), k)))
    def one(j):
        if j["src"].get("still") or j["n"] < 2 * edge + 4 or not bad_edges(j, j["t"]): return False
        for k in sorted(range(-reach, reach + 1), key=abs)[1:]:
            t = j["t"] + k / FPS
            if t >= 0 and not bad_edges(j, t): j["t"] = t; return True
        return False
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2)))) as ex:
        n = sum(1 for m in ex.map(one, jobs) if m)
    if n: print(f"  edges: moved {n} clip(s) a few frames so no stray frame of a neighbouring shot gets in")


def build_base(fmt, jobs, work):
    cdir = Path(work) / f"clips_{fmt}"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir(parents=True)
    def one(i_j):
        i, j = i_j; out = cdir / f"c{i:03d}.mp4"
        kind = "mont" if (fmt == "h" and j["kind"] == "full") else j["kind"]
        vf = ("" if j["src"].get("still") else _src_vf(j["src"]) + ",") + (f"{j['src']['delogo']}," if j["src"].get("delogo") else "") + \
             shape(fmt, kind, j["n"] / FPS, j["zin"], j.get("push", False), j["src"].get("acrop")) + ",format=yuv420p"
        inp = ["-loop", "1", "-framerate", str(FPS), "-i", j["src"]["path"]] if j["src"].get("still") else ["-ss", f"{j['t']:.3f}", "-i", j["src"]["path"]]
        run(["ffmpeg", "-v", "error", "-y", *inp, "-filter_complex", vf, "-r", str(FPS), "-frames:v", str(j["n"]),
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
            gain = 10 ** ((STEM_LUFS - j["src"].get("lufs", STEM_LUFS)) / 20)          # every trailer at the same loudness
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{j['t']:.3f}", "-t", f"{d:.4f}", "-i", j["src"]["path"], "-vn", "-ac", "2", "-ar", "48000",
                 "-af", f"volume={gain:.4f},apad=whole_dur={d:.4f},afade=t=in:d=0.02,afade=t=out:st={max(0, d - 0.03):.4f}:d=0.03", "-t", f"{d:.4f}", str(out)])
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
STEM_LUFS = -18.0                          # each trailer's sound is levelled to this before mixing
STEM_OPEN, STEM_BREAK = 1.4, 1.8             # trailer sound in gaps / in the breaks where the narration stops
STEM_MID_UNDER_VO = 0.2                      # under narration only the voice band (220 Hz - 4.5 kHz) of the film ducks (-17 dB) ...
STEM_ENDS_UNDER_VO = 1.0                     # ... the boom and the crack stay (-3 dB): the film keeps thundering under the voice
XOVER = (220, 4500)
MUSIC_OPEN, MUSIC_UNDER_VO, MUSIC_UNDER_LINE, MUSIC_UNDER_BREAK = 0.85, 0.5, 0.3, 0.22
RAMP = 0.12


def speech_spans(tl, vo):
    """Timeline intervals where narration is speaking, and where original movie lines play."""
    narr, lines = [], []
    for s in tl["sections"]:
        for b in s["blocks"]:
            off = s["start"] + b["at"]
            if b["type"] in ("orig", "brk"): continue
            words = vo[b["key"]]["words"]
            if not words: continue
            cur = [off + words[0][1], off + words[0][2]]
            for _, ws, we in words[1:]:
                if off + ws - cur[1] < 0.3: cur[1] = off + we        # short pauses stay ducked
                else: narr.append(tuple(cur)); cur = [off + ws, off + we]
            narr.append(tuple(cur))
    for s in tl["sections"]:
        for b in s["blocks"]:
            if b["type"] == "orig": lines.append((s["start"] + b["at"], s["start"] + b["at"] + b["dur"]))
    return narr, lines


def break_spans(tl):
    return [(s["start"] + b["at"], s["start"] + b["at"] + b["dur"]) for s in tl["sections"] for b in s["blocks"] if b["type"] == "brk"]


def envelope(total, spans_levels, base, sr=1000):
    """Gain curve: `base`, dipping to each span's level with RAMP-second fades. Returns float32 array at sr Hz."""
    n = int(total * sr) + 1; t = np.arange(n) / sr; g = np.full(n, base, np.float32)
    for (a, b), lvl in spans_levels:
        a, b = a - 0.06, b + 0.10
        k = np.clip(np.minimum((t - (a - RAMP)) / RAMP, ((b + RAMP) - t) / RAMP), 0, 1)
        g = np.minimum(g, base - (base - lvl) * k) if lvl <= base else np.maximum(g, base + (lvl - base) * k)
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
            elif b["type"] == "orig":
                clip = w / f"orig_{s['key']}_{i}.wav"
                dialogue.cut_clip(sources[b["film"]]["dlg"]["path"], b["t0"] + PAD, b["t0"] + b["dur"] - PAD, clip, PAD)
                add(clip, s["start"] + b["at"], 1.1, voices)
    fl.append("".join(f"[{l}]" for l in voices) + f"amix=inputs={len(voices)}:normalize=0,apad=whole_dur={tot}[vo]")
    si = inp("-i", str(stem))
    narr, olines = speech_spans(tl, vo); brk = break_spans(tl)
    write_env(w / "env_mid.wav", envelope(tot, [(x, STEM_MID_UNDER_VO) for x in narr] + [(x, STEM_BREAK) for x in brk], STEM_OPEN))
    write_env(w / "env_ends.wav", envelope(tot, [(x, STEM_ENDS_UNDER_VO) for x in narr] + [(x, STEM_BREAK) for x in brk], STEM_OPEN))
    write_env(w / "env_music.wav", envelope(tot, [(x, MUSIC_UNDER_VO) for x in narr] + [(x, MUSIC_UNDER_LINE) for x in olines] +
                                                 [(x, MUSIC_UNDER_BREAK) for x in brk], MUSIC_OPEN))
    e1 = inp("-i", str(w / "env_mid.wav")); e2 = inp("-i", str(w / "env_ends.wav")); em = inp("-i", str(w / "env_music.wav"))
    fmt = f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad=whole_dur={tot}"
    fl.append(f"[{e1}]{fmt}[e1];[{e2}]{fmt}[e2];[{em}]{fmt}[em]")
    lo, hi = XOVER      # split the film sound in three bands; mid = full - low - high, so the bands always add back to the original
    fl.append(f"[{si}]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,apad=whole_dur={tot},volume=0.8,asplit=3[s1][s2][s3];"
              f"[s1]lowpass=f={lo},lowpass=f={lo},asplit=2[lo1][lo2];[s2]highpass=f={hi},highpass=f={hi},asplit=2[hi1][hi2];"
              f"[lo1]volume=-1[nl];[hi1]volume=-1[nh];[s3][nl][nh]amix=inputs=3:normalize=0[mid];[lo2][hi2]amix=inputs=2:normalize=0[ends];"
              f"[mid][e1]amultiply[mid2];[ends][e2]amultiply[ends2];[mid2][ends2]amix=inputs=2:normalize=0[stem]")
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
    fl.append("".join(parts) + f"amix=inputs={len(parts)}:normalize=0[pre]")
    pre = w / "premix.wav"
    run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", ";".join(fl), "-map", "[pre]", "-t", str(tot), "-c:a", "pcm_f32le", str(pre)])
    oh, ov = w / "mix_h.wav", w / "mix_v.wav"
    master(pre, oh, -14.0, -1.5)                                                            # YouTube
    master(pre, ov, -10.0, -1.0, "acompressor=threshold=-18dB:ratio=2.5:attack=15:release=200:makeup=1,")   # TikTok: louder, a bit denser
    return {"h": oh, "v": ov}


def master(src, out, target, tp, pre_fx=""):
    """Measure, set the gain, then a brick-wall limiter: hits around the target loudness without flattening the explosions."""
    lim = f"alimiter=limit={10 ** ((tp - 0.6) / 20):.4f}:attack=2:release=80:level=disabled:latency=1"
    gain = target - trailer.loudness(src, 0, 100000)
    for _ in range(3):
        run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", f"{pre_fx}volume={gain:.2f}dB,{lim}", "-ar", "48000", "-c:a", "pcm_s16le", str(out)])
        got = trailer.loudness(out, 0, 100000)
        if abs(got - target) < 0.3: break
        gain += target - got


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


def stage(ep, cfg, quiet=False):
    """Everything up to the shot list: films, sources, voice, timeline, music, shots. Shared by build / timing / draft."""
    if ep.get("voice"): cfg = dict(cfg, voice={**cfg["voice"], **ep["voice"]})       # per-episode voice (e.g. a Chinese version)
    if ep.get("language"): cfg = dict(cfg, voice={**cfg["voice"], "language": ep["language"]})
    slug = ep["slug"]; work = Path(cfg["cache_dir"]) / "work" / slug; work.mkdir(parents=True, exist_ok=True)
    metas, sources = prepare_films(ep, cfg)
    resolve_originals(ep, cfg, sources)
    beats.annotate(cfg, ep, sentences, cfg["cache_dir"])
    for f in ep["films"]:
        if f["_pauses"] and not quiet: print(f"  #{f['rank']} narration stops after sentence {', '.join(map(str, f['_pauses']))}")
    plan_breaks(ep, sources, cfg)
    print("> voice-over"); vo = voice.synth_all(voice_items(ep), cfg, work)
    tl = build_timeline(ep, vo)
    track, offset, beat_times = choose_music(ep, cfg, tl)
    (work / "timeline.json").write_text(json.dumps(tl, indent=1), encoding="utf-8")
    return dict(ep=ep, cfg=cfg, work=work, metas=metas, sources=sources, vo=vo, tl=tl, track=track, offset=offset, beats=beat_times)


def make_jobs(c):
    jobs = build_jobs(c["ep"], c["tl"], c["vo"], c["sources"], c["cfg"], c["beats"]); fix_edges(jobs)
    for j in jobs: j["push"] = bool(c["ep"].get("push", False))
    return jobs


def build(ep, cfg, formats=("h", "v"), preview=False):
    c = stage(ep, cfg); cfg = c["cfg"]; work = c["work"]; slug = ep["slug"]
    metas, sources, vo, tl, track, offset = c["metas"], c["sources"], c["vo"], c["tl"], c["track"], c["offset"]
    outdir = Path(cfg["output_dir"]); outdir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(c)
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
