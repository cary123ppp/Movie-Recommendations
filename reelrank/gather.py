"""Step 1 of the script-first workflow: collect and index everything we can show for every film in a script.

    python -m reelrank gather scripts/my_script.txt

Writes materials/<slug>/:
    films.json          the films found in the script (edit it if a title/year is wrong, then run gather again)
    materials.json      every usable shot (id, source, time, sound impact, dialogue) and still, per film
    sheets/*.jpg        contact sheets: one numbered thumbnail per shot / still, for looking at the footage
    descriptions.json   {shot_or_still_id: ""} -- to be filled in by whoever looks at the sheets (Codex)
"""
import json, re, subprocess, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from . import movies, trailer, planner, dialogue
from .core import FONTS

MAX_VIDEOS = 4          # official trailers / teasers / clips per film
MAX_STILLS = 16
THUMB = (384, 216)
STRIP = 72              # three small frames (start / middle / end) under each shot thumbnail


def _slug(s): return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "episode"


# ---------------------------------------------------------------- films in the script
def films_from_script(cfg, script, out):
    f = out / "films.json"
    if f.exists(): return json.loads(f.read_text(encoding="utf-8"))
    data = planner.parse_script(cfg, script)
    films = [dict(rank=x["rank"], title=x["title"], year=x.get("year")) for x in data["films"]]
    f.write_text(json.dumps(dict(slug=data.get("slug"), films=films), indent=1, ensure_ascii=False), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- downloads
def official_videos(cfg, tmdb_id):
    """Official YouTube videos listed on TMDB, best first: trailers, then clips, then teasers."""
    d = movies._tmdb(cfg, f"/movie/{tmdb_id}/videos")
    vids = [v for v in d.get("results", []) if v.get("site") == "YouTube" and v.get("type") in ("Trailer", "Teaser", "Clip", "Featurette")]
    rank = {"Trailer": 0, "Clip": 1, "Teaser": 2, "Featurette": 3}
    vids.sort(key=lambda v: (rank[v["type"]], not v.get("official"), v.get("iso_639_1") != "en", -(v.get("size") or 0)))
    seen, out = set(), []
    for v in vids:
        if v["key"] in seen: continue
        seen.add(v["key"]); out.append(dict(url=f"https://www.youtube.com/watch?v={v['key']}", name=v.get("name", v["type"]), kind=v["type"]))
    return out


def subtitles(url, dest):
    """English subtitles (uploaded or automatic) for a YouTube video -> [(start, end, text)]. Empty if none."""
    try:
        import yt_dlp
        opts = dict(skip_download=True, writesubtitles=True, writeautomaticsub=True, subtitleslangs=["en", "en-US", "en-GB"],
                    subtitlesformat="vtt", outtmpl=str(dest.with_suffix("")), quiet=True, no_warnings=True)
        with yt_dlp.YoutubeDL(opts) as y: y.download([url])
    except Exception:
        return []
    vtts = sorted(dest.parent.glob(dest.stem + "*.vtt"))
    return parse_vtt(vtts[0].read_text(encoding="utf-8", errors="ignore")) if vtts else []


def parse_vtt(text):
    def sec(t):
        h, m, s = (["0"] + t.replace(",", ".").split(":"))[-3:]; return int(h) * 3600 + int(m) * 60 + float(s)
    out = []
    for blk in re.split(r"\n\s*\n", text):
        m = re.search(r"(\d[\d:.,]+)\s+-->\s+(\d[\d:.,]+)", blk)
        if not m: continue
        body = " ".join(l for l in blk.splitlines()[1:] if "-->" not in l)
        body = re.sub(r"<[^>]+>", "", body).strip()
        if body and (not out or out[-1][2] != body): out.append((round(sec(m.group(1)), 2), round(sec(m.group(2)), 2), body))
    return out


def stills(cfg, tmdb_id, folder):
    d = movies._tmdb(cfg, f"/movie/{tmdb_id}/images", include_image_language="en,null")
    imgs = sorted(d.get("backdrops", []), key=lambda b: -(b.get("vote_count", 0) * 10 + b.get("vote_average", 0)))[:MAX_STILLS]
    import requests
    out = []
    for i, b in enumerate(imgs, 1):
        p = folder / f"P{i:02d}.jpg"
        if not p.exists():
            r = requests.get("https://image.tmdb.org/t/p/w1280" + b["file_path"], timeout=30)
            if r.ok: p.write_bytes(r.content)
        if p.exists(): out.append(p)
    return out


# ---------------------------------------------------------------- analysis
def index_video(path, vid, sub_lines, cfg):
    info = trailer.probe(path); crop = trailer.detect_crop(path, info["dur"]); prof = trailer.profile(path, crop)
    if prof["subs"]: crop = trailer.sub_crop(crop, info["w"], info["h"])
    logo = trailer.find_logo(path, crop, info["w"], info["h"])
    if not sub_lines and dialogue.has_audio(path):
        try:
            cache = Path(cfg["cache_dir"]) / "dialogue" / (Path(path).stem + ".json"); cache.parent.mkdir(parents=True, exist_ok=True)
            sub_lines = [(l["start"], l["end"], l["text"]) for l in dialogue.transcribe(str(path), cache)]
        except BaseException as e:                                  # no speech recognition installed -> just no dialogue info
            print("    (no dialogue transcript:", e, ")")
    r = prof["rate"]; dur = info["dur"]; imp = prof["impact"]; bad = prof["bad"]; shots = []
    for i, sh in enumerate(prof["shots"]):
        a, b = sh["t0"], sh["t1"]
        if b - a < 0.5: continue
        i0, i1 = int(a * r), max(int(a * r) + 1, int(b * r))
        if bad[i0:i1].mean() > 0.5: continue                       # black, fades, logos, title cards
        if a < dur * 0.03 or b > dur * 0.96: continue               # studio logos / end card
        said = " ".join(t for s0, s1, t in sub_lines if s0 < b and s1 > a)
        shots.append(dict(id=f"{vid}-{len(shots) + 1:03d}", src=vid, t0=round(a, 2), t1=round(b, 2), dur=round(b - a, 2),
                          impact=round(float(imp[i0:i1].mean()), 2), motion=round(sh["motion"], 1), said=said[:160]))
    return dict(id=vid, path=str(path), crop=crop, dur=round(dur, 2), hardsubs=bool(prof["subs"]), delogo=logo), shots


def _frame(path, t, crop, size, logo=None):
    vf = (f"crop={crop}," if crop else "") + (f"{logo}," if logo else "") + f"scale={size[0]}:{size[1]}:force_original_aspect_ratio=increase,crop={size[0]}:{size[1]}"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1", "-vf", vf, "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    if len(raw) < size[0] * size[1] * 3: return Image.new("RGB", size, (30, 30, 30))
    return Image.frombuffer("RGB", size, raw[:size[0] * size[1] * 3])


def _thumb(path, t0, t1, crop, logo=None):
    """Big middle frame + a strip of start / middle / end, so a shot that changes inside is visible."""
    im = Image.new("RGB", (THUMB[0], THUMB[1] + STRIP), (12, 12, 12))
    im.paste(_frame(path, (t0 + t1) / 2, crop, THUMB, logo), (0, 0))
    w = THUMB[0] // 3
    for k, t in enumerate((t0 + 0.08, (t0 + t1) / 2, t1 - 0.1)):
        im.paste(_frame(path, t, crop, (w - 2, STRIP - 2), logo), (k * w + 1, THUMB[1] + 1))
    return im


def sheets(cells, out_prefix, cols=4, rows=5):
    """cells: [(label, PIL image)] -> numbered contact sheets."""
    f = ImageFont.truetype(str(FONTS / "Montserrat.ttf"), 22); f.set_variation_by_axes([700]) if hasattr(f, "set_variation_by_axes") else None
    paths, per = [], cols * rows
    for k in range(0, len(cells), per):
        page = cells[k:k + per]; ch = THUMB[1] + STRIP + 34; W, H = cols * THUMB[0], ((len(page) + cols - 1) // cols) * ch
        im = Image.new("RGB", (W, H), (12, 12, 12)); d = ImageDraw.Draw(im)
        for i, (label, th) in enumerate(page):
            x, y = (i % cols) * THUMB[0], (i // cols) * ch
            im.paste(th, (x, y + 34)); d.text((x + 8, y + 5), label, font=f, fill=(240, 200, 110))
        p = Path(f"{out_prefix}_{k // per + 1}.jpg"); im.save(p, quality=86); paths.append(str(p))
    return paths


# ---------------------------------------------------------------- main
def gather(cfg, script_path, slug=None):
    script = Path(script_path).read_text(encoding="utf-8")
    slug = slug or _slug(Path(script_path).stem)
    out = Path("materials") / slug; (out / "sheets").mkdir(parents=True, exist_ok=True)
    fl = films_from_script(cfg, script, out)
    films, desc = [], {}
    dfile = out / "descriptions.json"
    if dfile.exists(): desc = json.loads(dfile.read_text(encoding="utf-8"))
    for film in fl["films"]:
        key = f"r{film['rank']}"; print(f"> #{film['rank']} {film['title']} ({film.get('year')})")
        meta = movies.fetch_movie(cfg, film, cfg["cache_dir"])
        fdir = Path(cfg["cache_dir"]) / "materials" / str(meta.get("tmdb_id") or _slug(film["title"])); fdir.mkdir(parents=True, exist_ok=True)
        vids = [dict(url=None, name=Path(p).name, kind="local", path=p) for p in film.get("videos", [])]      # local files, if given
        if not vids and meta.get("tmdb_id") and cfg.get("tmdb_token"):
            vids = official_videos(cfg, meta["tmdb_id"])[:MAX_VIDEOS]
        if not vids and meta.get("trailer_url"): vids = [dict(url=meta["trailer_url"], name="Trailer", kind="Trailer")]
        sources, shots = [], []
        for n, v in enumerate(vids, 1):
            vid = f"V{n}"; path = Path(v["path"]) if v.get("path") else fdir / f"{vid}.mp4"
            subs = []
            try:
                if v.get("url"):
                    print(f"  {vid}: {v['name']}"); trailer.download(v["url"], path); subs = subtitles(v["url"], fdir / f"{vid}.subs")
                src, sh = index_video(path, vid, subs, cfg)
            except BaseException as e:
                print(f"  ! {vid} skipped: {e}"); continue
            src.update(name=v["name"], kind=v["kind"], url=v.get("url")); sources.append(src); shots += sh
            print(f"    {len(sh)} usable shots, {len(subs)} subtitle lines")
        pics = [Path(p) for p in film.get("stills", [])]
        if not pics and meta.get("tmdb_id") and cfg.get("tmdb_token"):
            try: pics = stills(cfg, meta["tmdb_id"], fdir)
            except Exception as e: print("  ! stills skipped:", e)
        still_list = [dict(id=f"P{i:02d}", path=str(p)) for i, p in enumerate([p for p in pics if Path(p).exists()], 1)]
        # contact sheets
        srcs = {s["id"]: s for s in sources}
        with ThreadPoolExecutor(4) as ex:
            thumbs = list(ex.map(lambda s: _thumb(srcs[s["src"]]["path"], s["t0"], s["t1"], srcs[s["src"]]["crop"], srcs[s["src"]].get("delogo")), shots))
        cells = [(f"{s['id']}  {s['dur']:.1f}s" + ("  LOUD" if s["impact"] > 0.8 else ""), th) for s, th in zip(shots, thumbs)]
        cells += [(f"{st['id']}  still", Image.open(st["path"]).convert("RGB").resize(THUMB)) for st in still_list]
        sh_paths = sheets(cells, out / "sheets" / f"{key}") if cells else []
        for s in shots + still_list: desc.setdefault(f"{key}:{s['id']}", "")
        films.append(dict(key=key, rank=film["rank"], title=meta.get("title", film["title"]), year=meta.get("year"),
                          director=meta.get("director"), overview=meta.get("overview", ""), genres=meta.get("genres", []),
                          imdb=meta.get("imdb"), sources=sources, shots=shots, stills=still_list, sheets=sh_paths))
        print(f"  {len(shots)} shots from {len(sources)} videos, {len(still_list)} stills -> {len(sh_paths)} contact sheets")
    (out / "materials.json").write_text(json.dumps(dict(slug=slug, script=str(script_path), films=films), indent=1, ensure_ascii=False), encoding="utf-8")
    dfile.write_text(json.dumps(desc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"> materials: {out / 'materials.json'}  ({sum(len(f['shots']) for f in films)} shots, {sum(len(f['stills']) for f in films)} stills)")
    print(f"> next: look at {out / 'sheets'} and fill {dfile}, then write episodes/{slug}.yaml (see CODEX.md)")
    return out
