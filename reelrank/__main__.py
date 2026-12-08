"""Command line.

  python -m reelrank gather scripts/my_script.txt    download + index trailers, clips, stills -> materials/<slug>/ (see CODEX.md)
  python -m reelrank storyboard episodes/x.yaml      numbered sentences per film + which shots each uses (checks the shot ids)
  python -m reelrank timing episodes/x.yaml          voice first, then the timing sheet the edit is cut against
  python -m reelrank draft  episodes/x.yaml          plain draft of the edit + review sheets (every cut, its frames, the words)
  python -m reelrank review scripts/my_script.txt    script check: suggestions in scripts/my_script.review.md
  python -m reelrank plan  scripts/my_script.txt     free-form script -> episodes/<slug>.yaml (edit plan, review it)
  python -m reelrank check episodes/x.yaml           look up films + trailers only
  python -m reelrank build episodes/x.yaml           make one 1920x1080 16:9 video
"""
import argparse, sys, time
from pathlib import Path
from .core import ROOT, load_config, load_episode, normalize_episode


def plan(a, cfg):
    from . import planner, pipeline
    text = Path(a.script).read_text(encoding="utf-8")
    print("> reading the script with DeepSeek...")
    data = planner.parse_script(cfg, text)
    ep = normalize_episode(dict(data))
    for f in ep["films"]:
        if not f.get("originals"): f.pop("originals", None)       # no [ORIGINAL] marker -> let auto-pick decide
    if not ep.get("cold_open"): ep.pop("cold_open", None)
    if not cfg.get("tmdb_token"): sys.exit("No TMDB token in config.yaml")
    metas, sources = pipeline.prepare_films(ep, cfg)
    pipeline.resolve_originals(ep, cfg, sources)
    from . import beats
    beats.annotate(cfg, ep, pipeline.sentences, cfg["cache_dir"])
    out = dict(slug=ep["slug"], hook=ep["hook"], cold_open=False, films=[], outro=ep["outro"])
    if ep.get("_music"): out["music"] = ep["_music"]
    if ep.get("_cold"):
        c = ep["_cold"]; rank = next(f["rank"] for f in ep["films"] if f["key"] == c["film"])
        out["cold_open"] = dict(film=rank, quote=c["quote"], at=[round(x, 2) for x in c["at"]])
    for f in ep["films"]:
        m = metas[f["key"]]
        e = dict(rank=f["rank"], title=f["title"], year=m.get("year") or f.get("year"), tagline=f.get("tagline"), vo=f["vo"])
        if f.get("_orig"):
            e["originals"] = [dict(quote=o["quote"], at=[round(x, 2) for x in o["at"]], after_sentence=o["after_sentence"]) for o in f["_orig"]]
        else:
            e["originals"] = []
        e["moods"] = f["_moods"]; e["pause_after"] = f["_pauses"]
        out["films"].append(e)
    dest = ROOT / "episodes" / f"{ep['slug']}.yaml"; i = 2
    while dest.exists() and not a.force: dest = ROOT / "episodes" / f"{ep['slug']}_{i}.yaml"; i += 1
    planner.write_episode(out, dest)
    print(f"\nEdit plan written to: {dest}")
    print("Open it, check the films, narration split and original-audio moments, then run build (or drag it onto make.bat).")


def storyboard(a, cfg):
    from . import pipeline
    ep = load_episode(a.episode); mats = pipeline.load_materials(ep); problems = 0
    for f in ep["films"]:
        mf = mats.get(f["key"]); ids = {x["id"] for x in (mf["shots"] + mf["stills"])} if mf else set()
        pins = {int(k): v for k, v in (f.get("shots") or {}).items()}
        print(f"\n#{f['rank']} {f['title']}")
        if 0 in pins:
            b0 = [x for x in pins[0] if str(x).split("@")[0] not in ids]; problems += len(b0)
            print(f"   0  [title card]  -> {', '.join(pins[0])}" + (f"   UNKNOWN: {', '.join(b0)}" if b0 else ""))
        for i, snt in enumerate(pipeline.sentences(f.get("vo", "")), 1):
            use = pins.get(i, []); bad = [x for x in use if str(x).split("@")[0] not in ids]; problems += len(bad)
            mark = "!!" if bad else ("  " if use else " ~")
            print(f" {mark}{i:2d}  {snt}\n        -> {', '.join(use) if use else '(auto)'}" + (f"   UNKNOWN: {', '.join(bad)}" if bad else ""))
        extra = [k for k in pins if k > len(pipeline.sentences(f.get("vo", "")))]
        if extra: print(f"   !! shots given for sentence(s) {extra}, but the narration has only {len(pipeline.sentences(f.get('vo', '')))}"); problems += 1
    print(f"\n{'OK' if not problems else str(problems) + ' problem(s)'}  ( ~ = no shots given, the editor picks automatically )")


def main():
    ap = argparse.ArgumentParser(prog="reelrank", description="Turn a ranking script into one finished 1920x1080 16:9 video.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review", help="script check: DeepSeek suggestions, written next to the script (never edits it)")
    r.add_argument("script")
    p = sub.add_parser("plan", help="free-form script (.txt) -> editable episode plan (.yaml)")
    p.add_argument("script"); p.add_argument("--force", action="store_true", help="overwrite an existing plan with the same name")
    b = sub.add_parser("build", help="make one 1080p video")
    b.add_argument("episode"); b.add_argument("--only", choices=["h", "v"], help="h = 16:9 only, v = 9:16 only")
    b.add_argument("--preview", action="store_true", help="render a few still frames instead of the full video (fast check)")
    c = sub.add_parser("check", help="look up the films and trailers without rendering")
    c.add_argument("episode")
    g = sub.add_parser("gather", help="script -> download and index every trailer, clip and still (materials/<slug>/)")
    g.add_argument("script"); g.add_argument("--slug", default=None)
    sb = sub.add_parser("storyboard", help="list each film's numbered sentences and the shots pinned to them")
    sb.add_argument("episode")
    tm = sub.add_parser("timing", help="make the voice-over and write the timing sheet (materials/<slug>/timing.md)")
    tm.add_argument("episode")
    dr = sub.add_parser("draft", help="render the edit as a plain draft + review sheets (materials/<slug>/draft/)")
    dr.add_argument("episode")
    for x in (r, p, b, c, g, sb, tm, dr): x.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cmd == "gather":
        from .gather import gather
        return gather(cfg, a.script, a.slug)
    if a.cmd == "storyboard":
        return storyboard(a, cfg)
    if a.cmd == "timing":
        from . import pipeline, editplan
        c = pipeline.stage(load_episode(a.episode), cfg); print("> timing sheet:", editplan.write_timing(c)); return
    if a.cmd == "draft":
        from . import editplan
        return editplan.draft(load_episode(a.episode), cfg)

    if a.cmd == "plan":
        return plan(a, cfg)
    if a.cmd == "review":
        from .review import review
        if not cfg.get("deepseek_key"): sys.exit("The script check needs deepseek_key in config.yaml")
        dest, score = review(cfg, a.script)
        print(f"Script check written to: {dest}  (score {score}/100)"); return
    if a.episode.lower().endswith((".txt", ".md")):
        sys.exit("That's a script, not an episode plan. Run plan on it first:  python -m reelrank plan " + a.episode)
    ep = load_episode(a.episode)
    if not cfg.get("tmdb_token") and not all(f.get("trailer_file") or f.get("trailer_url") for f in ep["films"]):
        sys.exit("No TMDB token. Copy config.example.yaml to config.yaml and fill in tmdb_token.")
    if a.cmd == "check":
        from .movies import fetch_movie
        for f in ep["films"]:
            m = fetch_movie(cfg, f, cfg["cache_dir"])
            print(f"#{f['rank']}  {m['title']} ({m.get('year')})  dir. {m.get('director')}  {m['rating_label']} {m['imdb']}  "
                  f"fact: {' / '.join(m['fact'])}\n     trailer: {f.get('trailer_file') or m.get('trailer_url')}")
        return
    from .pipeline import build
    t0 = time.time()
    out = build(ep, cfg, formats=[a.only] if a.only else ["h"], preview=a.preview)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min:")
    for p_ in out: print("  ", p_)


if __name__ == "__main__":
    main()
