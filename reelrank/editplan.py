"""The editor's tools (used by Codex as the editor):

    python -m reelrank timing episodes/x.yaml   voice first, then a timing sheet: when every sentence and phrase is said,
                                                where the narration stops, where original lines play, the music beats
    python -m reelrank draft  episodes/x.yaml   render the edit as a plain draft (picture + sound, no titles) and a
                                                review sheet per section: every cut with its frames and the words under it
"""
import json, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from . import pipeline as P, render
from .core import FPS, FONTS, run


def _phrases(c, sec):
    vo = c["vo"]; out = []
    for b in sec["blocks"]:
        if b["type"] != "vo": continue
        for a, e, words in render._chunks(vo[b["key"]]["words"]):
            out.append((b["at"] + a, b["at"] + min(e, words[-1][2] + 0.05), P._join([w for w, _, _ in words])))
    return out


def _sections(c):
    films = {f["key"]: f for f in c["ep"]["films"]}
    for sec in c["tl"]["sections"]:
        if sec["kind"] == "film": name = f"#{films[sec['key']]['rank']} {films[sec['key']]['title']}"
        else: name = sec["kind"]
        yield sec, name


def write_timing(c):
    ep, tl = c["ep"], c["tl"]; films = {f["key"]: f for f in ep["films"]}
    out_dir = Path(ep.get("materials") or c["work"]); out_dir = out_dir if out_dir.is_dir() else out_dir.parent
    L = [f"# Timing sheet — {ep['slug']}", "",
         f"Video length {tl['total']:.2f}s. Music: {Path(c['track']).name if c['track'] else 'none'}.",
         "All times below are seconds from the start of each section. An edit list item's `to` is one of these times.", ""]
    data = []
    for sec, name in _sections(c):
        S = sec["start"]; end = sec["list_at"] if sec["kind"] == "outro" else sec["dur"]
        L += [f"## {name}  (key `{sec.get('key', sec['kind'])}`, {end:.2f}s to cut, starts at {S:.2f}s in the video)", ""]
        if sec["kind"] == "film":
            L.append(f"- 0.00–{P.render.PKG:.2f}  title card is on screen (pick the film's strongest image for the first item)")
        if sec["kind"] == "outro": L.append(f"- {sec['list_at']:.2f}  the ranking card takes over (automatic, not part of the edit)")
        sents = []
        if sec["kind"] == "film":
            sp = P._spoken(sec, c["vo"])
            for i, (a, b, t) in enumerate(sp, 1):
                L.append(f"- sentence {i}: {a:.2f}–{b:.2f}  {t}"); sents.append(dict(n=i, start=round(a, 2), end=round(b, 2), text=t))
        ph = _phrases(c, sec)
        L.append("- phrases (caption changes): " + " | ".join(f"{a:.2f} {t}" for a, e, t in ph))
        for b in sec["blocks"]:
            if b["type"] == "brk": L.append(f"- {b['at']:.2f}–{b['at'] + b['dur']:.2f}  NARRATION STOPS ({b['dur']:.1f}s): film sound only — put a moment here that lands and finishes")
            if b["type"] == "orig": L.append(f"- {b['at']:.2f}–{b['at'] + b['dur']:.2f}  ORIGINAL LINE \"{b.get('quote')}\" plays (use the shot where it is said; its sound is added automatically)")
        bt = [round(t - S, 2) for t in c["beats"] if S <= t < S + end]
        if bt: L.append(f"- music beats: {' '.join(f'{t:.2f}' for t in bt)}")
        L.append("")
        data.append(dict(key=sec.get("key", sec["kind"]), name=name, length=round(end, 2), start=round(S, 2), sentences=sents,
                         phrases=[dict(at=round(a, 2), text=t) for a, e, t in ph], beats=bt,
                         breaks=[dict(at=b["at"], dur=b["dur"]) for b in sec["blocks"] if b["type"] == "brk"],
                         originals=[dict(at=b["at"], dur=b["dur"], quote=b.get("quote")) for b in sec["blocks"] if b["type"] == "orig"]))
    md = out_dir / "timing.md"; md.write_text("\n".join(L), encoding="utf-8")
    (out_dir / "timing.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return md


# ---------------------------------------------------------------- draft review
def _frame(path, t, size=(320, 180)):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0, t):.3f}", "-i", str(path), "-frames:v", "1", "-vf",
                          f"scale={size[0]}:{size[1]}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    if len(raw) < size[0] * size[1] * 3: return Image.new("RGB", size, (30, 30, 30))
    return Image.frombuffer("RGB", size, raw[:size[0] * size[1] * 3])


def _flashes(video):
    """1-3 frame shots in the cut (what reads as flicker), as times."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", "scale=48:27,format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.uint8).reshape(-1, 27, 48).astype(np.float32)
    d = np.r_[0, np.abs(np.diff(x, axis=0)).mean((1, 2))]
    cuts = [i for i in range(1, len(d)) if d[i] > max(24, 4 * (np.median(d[max(0, i - 15):i + 15]) + 1))]
    return [cuts[k] / FPS for k in range(len(cuts) - 1) if cuts[k + 1] - cuts[k] <= 3]


def draft(ep, cfg):
    c = P.stage(ep, cfg); work = c["work"]; tl = c["tl"]
    write_timing(c)
    jobs = P.make_jobs(c)
    print(f"> draft: {tl['total']:.1f}s, {len(jobs)} shots")
    base = P.build_base("h", jobs, work)
    stem = P.build_stem(jobs, work); mixes = P.mix_audio(tl, work, c["sources"], stem, c["vo"], c["track"], c["offset"])
    out_dir = Path(ep.get("materials") or work); out_dir = (out_dir if out_dir.is_dir() else out_dir.parent) / "draft"
    out_dir.mkdir(parents=True, exist_ok=True)
    video = out_dir / f"{ep['slug']}_draft.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(base), "-i", str(mixes["h"]), "-map", "0:v", "-map", "1:a", "-vf", "scale=960:540",
         "-c:v", "libx264", "-crf", "26", "-preset", "veryfast", "-c:a", "aac", "-b:a", "160k", "-shortest", str(video)])
    # review sheets: one row per cut -> first / middle / last frame + what is being said
    f = ImageFont.truetype(str(FONTS / "Montserrat.ttf"), 18)
    try: cj = ImageFont.truetype(render.cjk_font(ep.get("cjk_font")).split("#")[0], 18)
    except BaseException: cj = f
    flashes = _flashes(base); t0 = 0.0; rows = {}; issues = []
    secs = {s.get("key", s["kind"]): (s, n) for s, n in _sections(c)}
    for j in jobs:
        d = j["n"] / FPS; sec, name = secs[j["sec"]]
        said = " | ".join(t for a, e, t in _phrases(c, sec) if a < j["b"] and e > j["a"])
        fl = [x for x in flashes if t0 - 0.05 <= x <= t0 + d + 0.05]
        if d < 0.3: issues.append(f"{name}: {j['label'] or 'auto'} at {j['a']:.2f}s is only {d:.2f}s")
        if fl: issues.append(f"{name}: 1-3 frame flash inside {j['label'] or 'auto shot'} at {j['a']:.2f}s (the trailer's own flash cut, or pick another start)")
        rows.setdefault(j["sec"], []).append((t0, d, j, said, bool(fl))); t0 += d
    sheets = []
    for key, items in rows.items():
        sec, name = secs[key]; W, rh = 320 * 3 + 520, 200
        im = Image.new("RGB", (W, 40 + rh * len(items)), (14, 14, 14)); dr = ImageDraw.Draw(im)
        dr.text((10, 10), f"{name} — {len(items)} cuts", font=f, fill=(240, 200, 110))
        for r, (t, d, j, said, fl) in enumerate(items):
            y = 40 + r * rh
            for k, tt in enumerate((t + 2 / FPS, t + d / 2, t + d - 2 / FPS)): im.paste(_frame(base, tt), (k * 320, y))
            col = (255, 110, 90) if fl or d < 0.3 else (230, 230, 230)
            dr.text((970, y + 4), f"{j['a']:.2f}–{j['b']:.2f}s  ({d:.2f}s)", font=f, fill=col)
            dr.text((970, y + 30), f"{j['label'] or 'auto'}", font=f, fill=(240, 200, 110))
            line = ""; yy = y + 60
            for ch in said:
                line += ch
                if dr.textlength(line, font=cj) > 500: dr.text((970, yy), line, font=cj, fill=(200, 200, 200)); yy += 24; line = ""
                if yy > y + rh - 30: break
            if line and yy <= y + rh - 30: dr.text((970, yy), line, font=cj, fill=(200, 200, 200))
            if fl: dr.text((970, y + rh - 28), "FLASH", font=f, fill=(255, 110, 90))
        p = out_dir / f"{key}.jpg"; im.save(p, quality=84); sheets.append(p)
    rep = out_dir / "report.md"
    rep.write_text("# Draft review\n\n" + (f"Video: {video}\n\nSheets: one per section in this folder (first / middle / last frame of every cut, "
                   "the words being said, problems in red).\n\n## Problems\n\n" + ("\n".join(f"- {x}" for x in issues) if issues else "None found.")),
                   encoding="utf-8")
    print(f"> draft video: {video}\n> review sheets: {out_dir}  ({len(issues)} problem(s) listed in report.md)")
    return video
