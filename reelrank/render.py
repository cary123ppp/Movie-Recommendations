"""Frame renderer for 16:9 (h, full-frame) and 9:16 (v, header + 16:9 picture) versions."""
import math, os, re, subprocess, functools
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from . import ornament as orn
from .core import FONTS, FPS

CINZEL, LIME, MONT = str(FONTS / "Cinzel.ttf"), str(FONTS / "Limelight.ttf"), str(FONTS / "Montserrat.ttf")
BRUSH = str(FONTS / "KaushanScript.ttf")
GOLD = (236, 186, 98)
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
PKG = 3.6           # seconds the title package stays up at the start of each film
ART_LEN = 1.8       # seconds the big brush title stays up (timed to an explosion mid-film)
HOOK_PKG = 3.2      # the opening title card leaves after this; the hook montage then plays clean with captions
OUTRO_Q = 3.0       # same for the closing question

LAY = {
    "h": dict(W=1920, H=1080, band=(0, 1080), cap_y=968, cap_size=56, cap_max=1500),
    "v": dict(W=1080, H=1920, band=(690, 1298), cap_y=1440, cap_size=62, cap_max=900),
}
S = {}


CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
CJK_FONTS = ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
             "/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc#2",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc#2"]          # "#n" = face index inside a .ttc


def cjk_font(pref=None):
    from pathlib import Path as _P
    for c in ([pref] if pref else []) + CJK_FONTS:
        if c and _P(c.split("#")[0]).exists(): return c
    raise SystemExit("Chinese captions need a Chinese font: set cjk_font: <path to .ttf/.ttc> in the episode file")


@functools.lru_cache(None)
def font(p, s, w=None):
    p, _, idx = str(p).partition("#")
    f = ImageFont.truetype(p, int(s), index=int(idx or 0))
    if w:
        try: f.set_variation_by_axes([w])
        except Exception: pass
    return f

def ease(x): x = min(1, max(0, x)); return 1 - (1 - x) ** 3
def back(x):
    x = min(1, max(0, x)); c = 1.70158
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2
def ramp(t, a, b): return min(1, max(0, (t - a) / (b - a)))


# ---------- text ----------
@functools.lru_cache(maxsize=4096)
def text_mask(s, fp, size, w, track):
    f = font(fp, size, w); l, t, r, b = f.getbbox(s)
    wid = int(sum(f.getlength(c) for c in s) + track * (len(s) - 1)) + 8 if track else r - l + 8
    m = Image.new("L", (int(wid), b - t + 8), 0); d = ImageDraw.Draw(m)
    if track:
        x = 4
        for c in s: d.text((x, 4 - t), c, font=f, fill=255); x += f.getlength(c) + track
    else: d.text((4 - l, 4 - t), s, font=f, fill=255)
    return m

def tint(mask, kind, alpha=1.0, sweep=None):
    w, h = mask.size
    if kind == "gold":
        y = np.linspace(0, 1, h)[:, None, None]
        rgb = np.repeat(orn.FLAT_TOP * (1 - y) + orn.FLAT_BOT * y, w, 1)
        if sweep is not None:
            xx = np.arange(w)[None, :] + np.arange(h)[:, None] * 0.6
            rgb = rgb + np.exp(-((xx - sweep * (w + h)) / 60.0) ** 2)[..., None] * 60
    else: rgb = np.full((h, w, 3), 255 if kind == "white" else 200, np.float32)
    a = np.asarray(mask, np.float32) * alpha
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255), a]).astype(np.uint8), "RGBA")

def place(cv, im, x, y, anchor="mm", shadow=0.75, glow=None):
    if anchor == "mm": x, y = x - im.width / 2, y - im.height / 2
    elif anchor == "lm": y = y - im.height / 2
    elif anchor == "rm": x, y = x - im.width, y - im.height / 2
    x, y = int(x), int(y)
    if shadow:
        a = im.getchannel("A").filter(ImageFilter.GaussianBlur(8)).point(lambda v: int(v * shadow))
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); sh.putalpha(a); cv.alpha_composite(sh, (x + 3, y + 5))
    if glow:
        pad = 30; ga = Image.new("L", (im.width + 2 * pad, im.height + 2 * pad), 0); ga.paste(im.getchannel("A"), (pad, pad))
        ga = ga.filter(ImageFilter.GaussianBlur(16)).point(lambda v: int(v * glow))
        g = Image.new("RGBA", ga.size, (255, 190, 90, 0)); g.putalpha(ga); cv.alpha_composite(g, (x - pad, y - pad))
    cv.alpha_composite(im, (x, y))

def txt(cv, s, fp, size, kind, x, y, w=None, track=0, anchor="mm", alpha=1.0, shadow=0.75, glow=None, sweep=None):
    m = text_mask(s, fp, int(size), w, int(track))
    place(cv, tint(m, kind, alpha, sweep), x, y, anchor, shadow * alpha, glow)
    return m.size

def reveal(cv, s, fp, size, kind, x, y, t, t0, dur=0.7, w=None, track=0, track_from=None, sweep_t=None, shadow=0.75, glow=None,
           anchor="mm", dx=0, dy=18):
    p = ease(ramp(t, t0, t0 + dur))
    if p <= 0: return
    tr = track if track_from is None else track_from + (track - track_from) * p
    sw = None
    if sweep_t is not None:
        sw = ramp(t, sweep_t, sweep_t + 0.9) * 1.3 - 0.15
        if sw <= -0.1 or sw >= 1.1: sw = None
    txt(cv, s, fp, size, kind, x - (1 - p) * dx, y + (1 - p) * dy, w, round(tr), anchor, p, shadow, glow, sw)

def fit(s, fp, size, w, track, maxw):
    size = int(size)
    while size > 18 and text_mask(s, fp, size, w, int(track)).size[0] > maxw: size -= 4
    return size

def split2(s):
    w = s.split()
    if len(w) < 2: return [s]
    k = min(range(1, len(w)), key=lambda k: abs(len(" ".join(w[:k])) - len(" ".join(w[k:]))))
    return [" ".join(w[:k]), " ".join(w[k:])]

@functools.lru_cache(maxsize=2048)
def cap_word(word, size, gold):
    """Caption word: heavy sans with a dark outline (readable on any footage)."""
    f = font(S["cjk"], size) if (S.get("cjk") and CJK.search(word)) else font(MONT, size, 800); st = max(3, size // 14)
    l, t, r, b = f.getbbox(word, stroke_width=st)
    im = Image.new("RGBA", (r - l + 4, b - t + 4), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((2 - l, 2 - t), word, font=f, fill=(246, 200, 112, 255) if gold else (255, 255, 255, 255),
                            stroke_width=st, stroke_fill=(10, 10, 10, 235))
    return im


# ---------- effects ----------
def _init_embers():
    rng = np.random.default_rng(7); N = 150; W, H = S["W"], S["H"]
    S["P"] = dict(x=rng.uniform(-0.2, 1.0, N) * W, y=rng.uniform(0, 1.3, N) * H, vx=rng.uniform(120, 420, N), vy=-rng.uniform(140, 420, N),
                  z=rng.uniform(0.3, 1.6, N), ph=rng.uniform(0, 6.28, N))

def embers(t):
    W, H, P = S["W"], S["H"], S["P"]
    sharp = Image.new("RGB", (W, H)); d = ImageDraw.Draw(sharp); bok = Image.new("RGB", (W, H)); db = ImageDraw.Draw(bok)
    for i in range(len(P["x"])):
        z = P["z"][i]
        x = (P["x"][i] + P["vx"][i] * z * t + 30 * math.sin(t * 2 + P["ph"][i])) % (W * 1.2) - W * 0.1
        y = (P["y"][i] + P["vy"][i] * z * t) % (H * 1.3) - H * 0.15
        fl = 0.6 + 0.4 * math.sin(t * 9 + P["ph"][i] * 3)
        col = tuple(int(c * fl) for c in ((255, 214, 150) if i % 3 else (255, 150, 60)))
        if z > 1.3: r = 6 * z; db.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(c * 0.35) for c in col))
        else:
            k = 0.045 * z; d.line([(x, y), (x - P["vx"][i] * z * k, y - P["vy"][i] * z * k)], fill=col, width=max(1, int(2.2 * z)))
    return (np.asarray(sharp, np.float32) + np.asarray(sharp.filter(ImageFilter.GaussianBlur(5)), np.float32) * 1.6
            + np.asarray(bok.filter(ImageFilter.GaussianBlur(10)), np.float32))

def flash(cv, k):
    if k > 0: cv.alpha_composite(Image.new("RGBA", cv.size, (255, 250, 240, int(255 * min(1, k)))))

def black(cv, k):
    if k > 0: cv.alpha_composite(Image.new("RGBA", cv.size, (0, 0, 0, int(255 * min(1, k)))))

def _grad(w, h, a0, a1, horizontal=False):
    g = np.linspace(a0, a1, w if horizontal else h)
    a = np.tile(g[None, :], (h, 1)) if horizontal else np.tile(g[:, None], (1, w))
    return Image.fromarray(np.dstack([np.zeros((h, w, 3)), (a * 255)]).astype(np.uint8), "RGBA")


# ---------- ornaments ----------
def stars_for(r10):
    v = round(float(r10)) / 2
    return int(v), (v - int(v)) >= 0.5

def rule(cv, x, y, half, p=1.0):
    if p <= 0: return
    d = ImageDraw.Draw(cv)
    d.line([(x - half * p, y), (x + half * p, y)], fill=GOLD + (int(170 * p),), width=2)
    d.polygon([(x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)], fill=GOLD + (int(255 * p),))

def side(cv, x, y, top, lines, t, t0, r=26, sz=(34, 20)):
    if top[0] == "stars":
        nf, half = stars_for(top[1]); pops = [back(ramp(t, t0 + i * 0.13, t0 + i * 0.13 + 0.35)) for i in range(5)]
        place(cv, orn.stars(nf, half, r, pops), x, y, "mm", 0.55)
    rule(cv, x, y + 50, 150 if S["fmt"] == "h" else 130, ease(ramp(t, t0 + 0.4, t0 + 1.1)))
    for i, (s, kind) in enumerate(lines):
        size = sz[0] if i == 0 else sz[1]; size = fit(s, MONT, size, 800, 4, 340 if S["fmt"] == "h" else 420)
        reveal(cv, s, MONT, size, kind, x, y + 92 + i * (sz[0] + 14), t, t0 + 0.55 + i * 0.12, 0.6, w=800 if i == 0 else 600, track=4, shadow=0.8)

def laurel_block(cv, x, y, R, t, t0, inner):
    place(cv, orn.laurel(R, int(round(ease(ramp(t, t0, t0 + 0.8)) * 100))), x, y, "mm", 0.6)
    for i, (s, fp, size, w, kind) in enumerate(inner):
        reveal(cv, s, fp, size, kind, x, y + (i - (len(inner) - 1) / 2) * size * 1.2, t, t0 + 0.35 + i * 0.1, 0.5, w=w, track=3, shadow=0.85)


# ---------- hook (over a fast montage) ----------
def hook(cv, t):
    h, W, H, brand = S["ep"]["hook"], S["W"], S["H"], S["brand"]; n = len(S["ep"]["films"])
    lau = [(brand["name"], MONT, 30, 800, "white"), ("OFFICIAL", MONT, 26, 700, "white"), ("SELECTION", MONT, 26, 700, "white"), (str(brand["year"]), MONT, 24, 600, "gold")]
    head = h["headline"].upper()
    if S["fmt"] == "h":
        reveal(cv, h["overline"], LIME, fit(h["overline"], LIME, 74, None, 6, 1600), "gold", W / 2, 300, t, 0.05, 0.5, track=6, track_from=30, sweep_t=0.9, glow=0.5)
        reveal(cv, head, CINZEL, fit(head, CINZEL, 240, 900, 20, 1760), "white", W / 2, 480, t, 0.25, 0.45, w=900, track=20, track_from=70, shadow=0.9)
        laurel_block(cv, W / 2, 790, 140, t, 1.0, lau)
        side(cv, 520, 735, ("stars", 10), [(h["left"][0], "white"), (h["left"][1], "gold")], t, 1.2, sz=(30, 22))
        side(cv, 1400, 735, ("stars", 10), [(h["right"][0], "white"), (h["right"][1], "gold")], t, 1.3, sz=(30, 22))
    else:
        ol = split2(h["overline"]) if len(h["overline"]) > 14 else [h["overline"]]
        for i, l in enumerate(ol):
            reveal(cv, l, LIME, fit(l, LIME, 92, None, 6, 960), "gold", W / 2, 430 + i * 110, t, 0.05 + i * 0.08, 0.5, track=6, track_from=30, sweep_t=0.9, glow=0.5)
        hl = split2(head) if len(head) > 7 else [head]; size = min(fit(l, CINZEL, 230, 900, 18, 980) for l in hl)
        y0 = 430 + (len(ol) - 1) * 110 + 190
        for i, l in enumerate(hl):
            reveal(cv, l, CINZEL, size, "white", W / 2, y0 + i * size, t, 0.25 + i * 0.1, 0.45, w=900, track=18, track_from=60, shadow=0.9)
        ly = max(1260, y0 + len(hl) * size + 110)
        laurel_block(cv, W / 2, ly, 130, t, 1.0, [(a, b, c - 3, d, e) for a, b, c, d, e in lau])
        side(cv, 270, ly + 230, ("stars", 10), [(h["left"][0], "white"), (h["left"][1], "gold")], t, 1.2, r=19, sz=(28, 20))
        side(cv, 810, ly + 230, ("stars", 10), [(h["right"][0], "white"), (h["right"][1], "gold")], t, 1.3, r=19, sz=(28, 20))
    flash(cv, 0.85 * (1 - ramp(t, 0, 0.12)))
    flash(cv, 0.55 * (1 - ramp(t, 1.0, 1.12)) * (t >= 1.0))


# ---------- film: title package ----------
def meta_text(m):
    bits = [f"{m['rating_label']} {m['imdb']}"]
    if m.get("director"): bits.append(f"Dir. {m['director']}")
    if m.get("year"): bits.append(str(m["year"]))
    return "   ·   ".join(bits)

def tagline(f, m):
    return f.get("tagline") or "  ·  ".join(x.title() for x in m["fact"] if x)

def package_h(cv, f, m, lt):
    if lt > PKG: return
    out = 1 - ease(ramp(lt, PKG - 0.3, PKG)); x0 = 110
    cv.alpha_composite(S["lscrim"], (0, 0)) if out > 0.99 else cv.alpha_composite(_fade(S["lscrim"], out), (0, 0))
    title = f["title"].upper(); size = fit(title, CINZEL, 104, 800, 6, 1150)
    reveal(cv, f"Nº {f['rank']}", CINZEL, 46, "gold", x0, 585, lt, 0.05, 0.4, w=800, anchor="lt", dx=60, dy=0, shadow=0.7 * out)
    rule_x = x0 + text_mask(f"Nº {f['rank']}", CINZEL, 46, 800, 0).size[0] + 22
    p = ease(ramp(lt, 0.15, 0.6)) * out
    if p > 0: ImageDraw.Draw(cv).line([(rule_x, 612), (rule_x + 260 * p, 612)], fill=GOLD + (int(200 * p),), width=2)
    reveal(cv, title, CINZEL, size, "white", x0, 640, lt, 0.12, 0.45, w=800, track=6, anchor="lt", dx=80, dy=0, shadow=0.9 * out)
    tl_ = tagline(f, m); reveal(cv, tl_, LIME, fit(tl_, LIME, 44, None, 3, 1100), "gold", x0 + 2, 640 + size + 22, lt, 0.3, 0.45, track=3,
                                anchor="lt", dx=80, dy=0, sweep_t=0.8, glow=0.35 * out)
    yy = 640 + size + 100
    nf, half = stars_for(m["imdb"]); pops = [back(ramp(lt, 0.5 + i * 0.08, 0.8 + i * 0.08)) * out for i in range(5)]
    st = orn.stars(nf, half, 15, pops); place(cv, st, x0, yy, "lm", 0.5)
    reveal(cv, meta_text(m), MONT, 28, "white", x0 + st.width + 18, yy, lt, 0.6, 0.4, w=600, track=2, anchor="lm", dx=40, dy=0, shadow=0.8 * out)
    if out < 1: pass

def _fade(im, k):
    a = im.getchannel("A").point(lambda v: int(v * k)); o = im.copy(); o.putalpha(a); return o

def header_v(cv, f, m, lt):
    W = S["W"]
    ladder(cv, f["rank"], W / 2, 215, 30)
    p = ease(ramp(lt, 0, 0.6))
    place(cv, orn.laurel(70, int(round(p * 100))), W / 2, 330, "mm", 0.5)
    reveal(cv, f"Nº {f['rank']}", CINZEL, 58, "gold", W / 2, 338, lt, 0.1, 0.4, w=800, shadow=0.6)
    title = f["title"].upper()
    reveal(cv, title, CINZEL, fit(title, CINZEL, 76, 800, 4, 980), "white", W / 2, 478, lt, 0.15, 0.45, w=800, track=4, dy=24)
    tl_ = tagline(f, m)
    reveal(cv, tl_, LIME, fit(tl_, LIME, 40, None, 2, 980), "gold", W / 2, 548, lt, 0.3, 0.45, track=2, sweep_t=0.8, glow=0.35)
    nf, half = stars_for(m["imdb"]); pops = [back(ramp(lt, 0.45 + i * 0.08, 0.75 + i * 0.08)) for i in range(5)]
    st = orn.stars(nf, half, 14, pops); mt = meta_text(m); mw = text_mask(mt, MONT, 26, 600, 1).size[0]
    x0 = W / 2 - (st.width + 16 + mw) / 2
    place(cv, st, x0, 612, "lm", 0.5)
    reveal(cv, mt, MONT, 26, "white", x0 + st.width + 16, 612, lt, 0.55, 0.4, w=600, track=1, anchor="lm", dy=0)
    rule(cv, W / 2, 668, 160, ease(ramp(lt, 0.2, 0.8))); rule(cv, W / 2, 1320, 160, ease(ramp(lt, 0.2, 0.8)))

def ladder(cv, cur, x, y, size, alpha=1.0):
    n = len(S["ep"]["films"]); order = list(range(n, 0, -1)); gap = size * 1.7; x0 = x - gap * (n - 1) / 2
    for i, r in enumerate(order):
        txt(cv, ROMAN[r - 1], CINZEL, size, "gold" if r == cur else "dim", x0 + i * gap, y, w=700, alpha=alpha * (1.0 if r == cur else 0.5), shadow=0.6)


# ---------- big brush title ----------
@functools.lru_cache(maxsize=32)
def art_img(title, size):
    """Cream brush lettering with a distressed edge."""
    m = text_mask(title, BRUSH, size, None, 2)
    rng = np.random.default_rng(len(title) * 31 + size)
    a = np.asarray(m, np.float32) / 255
    speck = rng.random(a.shape) > 0.035                       # tiny dry-brush holes
    streak = np.repeat(rng.random((a.shape[0], 1)) > 0.08, a.shape[1], 1)
    a = a * speck * (0.86 + 0.14 * streak)
    rgb = np.empty(a.shape + (3,), np.float32); rgb[...] = (247, 238, 222)
    return Image.fromarray(np.dstack([rgb, a * 255]).astype(np.uint8), "RGBA")

def art_title(cv, f, m, u, cx, cy, maxw, size0):
    if not (0 <= u < ART_LEN): return
    title = f["title"]; size = fit(title, BRUSH, size0, None, 2, maxw)
    im = art_img(title, size)
    sc = (1.22 - 0.22 * ease(u / 0.28)) * (1 + 0.04 * u / ART_LEN)
    a = min(1, u / 0.06) * (1 - ramp(u, ART_LEN - 0.3, ART_LEN))
    im2 = im.resize((int(im.width * sc), int(im.height * sc)), Image.BICUBIC)
    if a < 1: im2.putalpha(im2.getchannel("A").point(lambda v: int(v * a)))
    place(cv, im2, cx, cy, "mm", 0.8 * a, glow=0.75 * a)
    sub = "  ·  ".join(x for x in [str(m.get("year") or ""), (m.get("director") or "").upper()] if x)
    if sub: reveal(cv, sub, MONT, 26 if S["fmt"] == "h" else 24, "white", cx, cy + im2.height / 2 + 26, u, 0.2, 0.35, w=600, track=8, shadow=0.8)
    flash(cv, 0.75 * (1 - ramp(u, 0, 0.1)))


# ---------- mid-video "like" prompt (cta: true on a film in the episode file) ----------
CTA_AT, CTA_LEN = PKG + 0.3, 1.6

def cta(cv, f, lt):
    u = lt - CTA_AT
    if not f.get("cta") or not (0 <= u < CTA_LEN): return
    a = min(1, u / 0.12) * (1 - ramp(u, CTA_LEN - 0.25, CTA_LEN)); sc = 1.25 - 0.25 * back(u / 0.3)
    text = str(f.get("cta")) if isinstance(f.get("cta"), str) else "SMASH LIKE IF YOU'RE STILL HERE"
    size = 46 if S["fmt"] == "h" else 44
    m = text_mask(text, MONT, size, 800, 3); w, h = m.size
    pill = Image.new("RGBA", (w + 70, h + 34), (0, 0, 0, 0))
    ImageDraw.Draw(pill).rounded_rectangle([0, 0, pill.width - 1, pill.height - 1], radius=pill.height // 2, fill=(236, 186, 98, int(235 * a)))
    ink = Image.new("RGBA", m.size, (20, 16, 10, 0)); ink.putalpha(m.point(lambda v: int(v * a)))
    pill.alpha_composite(ink, (35, 17))
    pill = pill.resize((int(pill.width * sc), int(pill.height * sc)), Image.BICUBIC)
    y = S["H"] * 0.3 if S["fmt"] == "h" else (S["lay"]["band"][0] + S["lay"]["band"][1]) / 2
    place(cv, pill, S["W"] / 2, y, "mm", 0.6 * a)


# ---------- captions ----------
ZH_PUNCT = "，。！？、：；…—“”‘’《》（）"


def _chunks(words, most=6):
    """Caption lines: a phrase at a time (up to `most` words), broken at punctuation, so the line stays put while it is read."""
    zh = any(CJK.search(w[0]) for w in words)
    if zh: most = 14                                    # Chinese: up to 14 characters a line, broken at punctuation
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w); left = len(words) - i - 1
        tok = w[0].strip()
        if zh: end = re.search(r"[，。！？；：…,.!?;:]$", tok) and len(cur) >= 4 or re.search(r"[。！？]$", tok) or len(cur) >= most
        else: end = re.search(r"[.?!;:]$", w[0]) or (re.search(r",$", w[0]) and len(cur) >= 3) or len(cur) >= most
        if end and 0 < left < 2 and not re.search(r"[.?!]$", w[0]): end = False          # don't strand one word
        if end: out.append(cur); cur = []
    if cur: out.append(cur)
    res = []
    for i, c in enumerate(out):
        end = out[i + 1][0][1] if i + 1 < len(out) else c[-1][2] + 0.35
        res.append((c[0][1] - 0.05, min(end, c[-1][2] + 0.5), c))
    return res

def draw_caption(cv, t):
    L = S["lay"]
    for a, b, kind, c in S["caps"]:
        if not (a <= t < b): continue
        p = ease((t - a) / 0.08)
        if kind == "quote":
            q = "“" + c.strip().strip('"').strip() + "”"
            if CJK.search(q) and S.get("cjk"):
                im = cap_word(q.strip("“”"), L["cap_size"] + 6, True); place(cv, im, S["W"] / 2, L["cap_y"] + (1 - p) * 8, "mm", 0.8 * p)
                return
            size = fit(q, CINZEL, L["cap_size"] + 8, 700, 1, L["cap_max"])
            txt(cv, q, CINZEL, size, "white", S["W"] / 2, L["cap_y"] + (1 - p) * 8, w=700, track=1, alpha=p, shadow=0.95)
            return
        zh = any(CJK.search(w) for w, _, _ in c)
        if zh: words = [w.strip().translate({ord(x): None for x in ZH_PUNCT + ",.!?;:\"'"}) or " " for w, _, _ in c]
        else: words = [re.sub(r'^["\'“”]+|["\'“”]+$', "", w).upper() for w, _, _ in c]
        size = L["cap_size"]
        imgs = [cap_word(w, size, False) for w in words]; sp = (-0.10 if zh else 0.28) * size
        tot = sum(i.width for i in imgs) + sp * (len(imgs) - 1)
        if tot > L["cap_max"]:
            size = int(size * L["cap_max"] / tot); imgs = [cap_word(w, size, False) for w in words]; sp = (-0.10 if zh else 0.28) * size
            tot = sum(i.width for i in imgs) + sp * (len(imgs) - 1)
        pop = 1 + 0.06 * (1 - p); x = S["W"] / 2 - tot * pop / 2
        for (w, ws, we), ww, im in zip(c, words, imgs):
            on = ws <= t < we + 0.02
            im2 = cap_word(ww, size, True) if on else im
            if pop != 1: im2 = im2.resize((int(im2.width * pop), int(im2.height * pop)), Image.BICUBIC)
            cv.alpha_composite(im2, (int(x), int(L["cap_y"] - im2.height / 2)))
            x += (im.width + sp) * pop
        return


# ---------- outro ----------
def outro(cv, s, lt):
    W, H = S["W"], S["H"]; q = S["ep"]["outro"]["question"]; big = q[1].upper(); la = s["list_at"]
    if lt < la:
        if S["fmt"] == "h":
            reveal(cv, q[0], LIME, 84, "gold", W / 2, 420, lt, 0.1, 0.5, track=6, track_from=26, sweep_t=0.8, glow=0.5)
            reveal(cv, big, CINZEL, fit(big, CINZEL, 150, 900, 12, 1760), "white", W / 2, 580, lt, 0.3, 0.5, w=900, track=12, track_from=50, shadow=0.9)
        else:
            reveal(cv, q[0], LIME, 96, "gold", W / 2, 720, lt, 0.1, 0.5, track=6, track_from=26, sweep_t=0.8, glow=0.5)
            ls = split2(big) if len(big) > 9 else [big]; size = min(fit(l, CINZEL, 160, 900, 12, 980) for l in ls)
            for i, l in enumerate(ls):
                reveal(cv, l, CINZEL, size, "white", W / 2, 900 + i * size * 1.1, lt, 0.3 + i * 0.1, 0.5, w=900, track=12, track_from=50, shadow=0.9)
        return
    u = lt - la; films = sorted(S["ep"]["films"], key=lambda f: f["rank"]); n = len(films)
    hfmt = S["fmt"] == "h"
    reveal(cv, "THE RANKING", CINZEL, 72 if hfmt else 70, "white", W / 2, 110 if hfmt else 330, u, 0.05, 0.4, w=800, track=14, track_from=40)
    rule(cv, W / 2, 168 if hfmt else 395, 220, ease(ramp(u, 0.15, 0.6)))
    row_h = min(110, (790 if hfmt else 900) / max(1, n)); y0 = (200 if hfmt else 500) + row_h / 2
    for i, f in enumerate(films):
        m = S["metas"][f["key"]]; y = y0 + i * row_h; t0 = 0.2 + i * 0.12
        col = "gold" if f["rank"] == 1 else "white"
        if hfmt:
            fs = int(min(60, row_h * 0.66))
            reveal(cv, f"Nº {f['rank']}", CINZEL, fs - 4, "gold", 330, y, u, t0, 0.35, w=800, anchor="lm", dx=40, dy=0)
            title = f["title"].upper()
            reveal(cv, title, CINZEL, fit(title, CINZEL, fs, 700, 3, 900), col, 500, y, u, t0 + 0.04, 0.35, w=700, track=3, anchor="lm", dx=40, dy=0)
            nf, half = stars_for(m["imdb"]); pops = [back(ramp(u, t0 + 0.2 + k * 0.05, t0 + 0.45 + k * 0.05)) for k in range(5)]
            st = orn.stars(nf, half, 18, pops); place(cv, st, 1560 - st.width, y, "lm", 0.5)
            reveal(cv, f"{m['imdb']}", MONT, 36, "white", 1580, y, u, t0 + 0.2, 0.35, w=700, anchor="lm", dy=0)
        else:
            reveal(cv, f"Nº {f['rank']}", CINZEL, 46, "gold", 80, y - 22, u, t0, 0.35, w=800, anchor="lm", dx=40, dy=0)
            title = f["title"].upper()
            reveal(cv, title, CINZEL, fit(title, CINZEL, 50, 700, 3, 780), col, 210, y - 22, u, t0 + 0.04, 0.35, w=700, track=3, anchor="lm", dx=40, dy=0)
            nf, half = stars_for(m["imdb"]); pops = [back(ramp(u, t0 + 0.2 + k * 0.05, t0 + 0.45 + k * 0.05)) for k in range(5)]
            st = orn.stars(nf, half, 13, pops); place(cv, st, 212, y + 30, "lm", 0.5)
            reveal(cv, f"{m['rating_label']} {m['imdb']}", MONT, 24, "white", 212 + st.width + 14, y + 30, u, t0 + 0.2, 0.35, w=600, anchor="lm", dy=0)
    name = S["brand"]["name"]
    reveal(cv, f"Follow {name} for more rankings", LIME, 40 if hfmt else 42, "gold", W / 2, (1030 if hfmt else 1540), u, 0.8, 0.5, track=2, sweep_t=1.2, glow=0.4)
    flash(cv, 0.6 * (1 - ramp(u, 0, 0.12)))


# ---------- frame ----------
def frame(base, t):
    tl = S["tl"]; W, H = S["W"], S["H"]; hfmt = S["fmt"] == "h"
    s = next((x for x in tl["sections"] if x["start"] <= t < x["start"] + x["dur"]), tl["sections"][-1])
    lt = t - s["start"]; kind = s["kind"]
    if kind == "film":
        f = S["films"][s["key"]]; m = S["metas"][s["key"]]
        u = lt - s.get("art_at", -99); burst = (0 <= u < ART_LEN) * (1 - ramp(u, ART_LEN - 0.4, ART_LEN))
        if hfmt:
            if burst > 0: base = np.clip(base.astype(np.float32) * (1 - 0.18 * burst) + embers(t) * 0.8 * burst, 0, 255).astype(np.uint8)
            cv = Image.fromarray(base).convert("RGBA")
            cv.alpha_composite(S["tscrim"], (0, 0)); cv.alpha_composite(S["bscrim"], (0, H - S["bscrim"].height))
            package_h(cv, f, m, lt)
            art_title(cv, f, m, u, W / 2, H * 0.44, 1500, 190)
            a = ease(ramp(lt, PKG - 0.2, PKG + 0.3))
            if a > 0:
                txt(cv, f"Nº {f['rank']}", CINZEL, 32, "gold", 110, 70, w=800, anchor="lm", alpha=a, shadow=0.6)
                nw = text_mask(f"Nº {f['rank']}", CINZEL, 32, 800, 0).size[0]
                txt(cv, f["title"].upper(), CINZEL, 32, "white", 110 + nw + 16, 70, w=700, track=4, anchor="lm", alpha=0.92 * a, shadow=0.6)
            ladder(cv, f["rank"], W - 110 - 26 * 1.7 * (len(S["ep"]["films"]) - 1) / 2, 70, 26)
        else:
            a = S["vbg"] + S["rng"].normal(0, 3.5, (H, W))[..., None]
            y0, y1 = S["lay"]["band"]; a[y0:y1] = base[y0:y1]
            if burst > 0: a = a + embers(t) * 0.7 * burst
            cv = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")
            header_v(cv, f, m, lt)
            art_title(cv, f, m, u, W / 2, (y0 + y1) / 2 - 10, 980, 150)
        cta(cv, f, lt)
        draw_caption(cv, t)
        flash(cv, 0.9 * (1 - ramp(lt, 0, 0.13)))
        return cv.convert("RGB")
    if kind == "cold":
        if hfmt:
            cv = Image.fromarray(base).convert("RGBA"); cv.alpha_composite(S["bscrim"], (0, H - S["bscrim"].height))
        else:
            a = S["vbg"].copy(); y0, y1 = S["lay"]["band"]; a[y0:y1] = base[y0:y1]
            cv = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")
        draw_caption(cv, t); black(cv, ramp(lt, s["dur"] - 0.12, s["dur"]) * 0.0)
        return cv.convert("RGB")
    if kind == "hook" or (kind == "outro" and lt < s["list_at"]):
        hold = HOOK_PKG if kind == "hook" else OUTRO_Q; k = 1 - ease(ramp(lt, hold, hold + 0.35))
        dim = (0.5 if kind == "hook" else 0.42) * k + 0.95 * (1 - k)
        a = base.astype(np.float32) * dim + embers(t) * 0.6 * k
        cv = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")
        if k > 0:
            layer = Image.new("RGBA", cv.size, (0, 0, 0, 0))
            hook(layer, lt) if kind == "hook" else outro(layer, s, lt)
            cv.alpha_composite(layer if k >= 0.999 else _fade(layer, k))
        if k < 1:
            if hfmt: cv.alpha_composite(S["bscrim"], (0, H - S["bscrim"].height))
            draw_caption(cv, t)
        return cv.convert("RGB")
    a = base.astype(np.float32) * 0.32 + embers(t) * 0.9 + S["rng"].normal(0, 4, (H, W))[..., None]
    cv = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")
    outro(cv, s, lt); black(cv, ramp(lt, s["dur"] - 0.4, s["dur"]))
    return cv.convert("RGB")


def setup(fmt, tl, ep, metas, vo, brand):
    L = LAY[fmt]; S.clear()
    S.update(fmt=fmt, lay=L, W=L["W"], H=L["H"], tl=tl, ep=ep, metas=metas, brand=brand, rng=np.random.default_rng(11),
             films={f["key"]: f for f in ep["films"]})
    S["cjk"] = cjk_font(ep.get("cjk_font")) if any(CJK.search(f.get("vo", "")) for f in ep["films"]) else None
    _init_embers()
    W, H = S["W"], S["H"]
    y, x = np.mgrid[0:H, 0:W]
    b = 14 + 10 * np.exp(-(((x - W / 2) / 700) ** 2 + ((y - H * 0.42) / 900) ** 2))
    S["vbg"] = np.dstack([b * 1.08, b * 0.98, b * 0.88]).astype(np.float32)
    if fmt == "h":
        S["tscrim"] = _grad(W, 150, 0.55, 0.0); S["bscrim"] = _grad(W, 260, 0.0, 0.7)
        S["lscrim"] = _grad(1250, H, 0.62, 0.0, horizontal=True)
    caps = []
    for s in tl["sections"]:
        for b in s["blocks"]:
            off = s["start"] + b["at"]
            if b["type"] == "orig":
                caps.append((off + 0.1, off + b["dur"] - 0.05, "quote", b["quote"])); continue
            if b["type"] != "vo": continue
            lo = s["start"] + (HOOK_PKG if s["kind"] == "hook" else OUTRO_Q if s["kind"] == "outro" else 0)
            hi = s["start"] + (s["list_at"] if s["kind"] == "outro" else s["dur"])
            caps += [(max(a + off, lo), min(bb + off, hi), "words", [(w, ws + off, we + off) for w, ws, we in c])
                     for a, bb, c in _chunks(vo[b["key"]]["words"]) if bb + off > lo + 0.3 and a + off < hi]
    S["caps"] = sorted(caps, key=lambda c: -c[0])


def render(fmt, tl, ep, metas, vo, brand, base_path, out_path, only=None):
    setup(fmt, tl, ep, metas, vo, brand); W, H = S["W"], S["H"]
    if only:
        outs = []
        for t in only:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(base_path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 capture_output=True, check=True).stdout
            p = f"{out_path}_{t:.1f}.jpg"; frame(np.frombuffer(raw, np.uint8).reshape(H, W, 3), t).save(p, quality=90); outs.append(p)
        return outs
    tmp = str(out_path) + ".tmp.mp4"
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(base_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    n = W * H * 3; i = 0; total = tl["frames"]
    while True:
        b = dec.stdout.read(n)
        if len(b) < n: break
        enc.stdin.write(frame(np.frombuffer(b, np.uint8).reshape(H, W, 3), i / FPS).tobytes()); i += 1
        if i % 150 == 0: print(f"  [{fmt}] {i}/{total} frames", flush=True)
    enc.stdin.close(); enc.wait(); os.replace(tmp, out_path)
    return out_path
