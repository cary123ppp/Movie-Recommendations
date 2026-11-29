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


# ---------- editorial type system (option B): Cormorant Garamond italic + Montserrat small caps ----------
SERIF, SERIF_I = str(FONTS / "CormorantGaramond.ttf"), str(FONTS / "CormorantGaramond-Italic.ttf")
IVORY, GOLD_E, DIM_E = (240, 234, 224), (232, 190, 112), (175, 166, 152)
try:
    from PIL import features as _pf
    FEAT = ["lnum"] if _pf.check("raqm") else None          # lining figures (Cormorant defaults to old-style)
except Exception:
    FEAT = None


@functools.lru_cache(maxsize=2048)
def spr(s, fp, size, w=None, fill=IVORY, track=0.0, stroke=0, stroke_fill=None):
    """Text sprite with lining figures. .info['base'] = baseline y inside the sprite."""
    size = int(size); f = font(fp, size, w); probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    serif = fp in (SERIF, SERIF_I)
    def glyph(c):
        if c.isdigit() and serif and FEAT is None: return font(CINZEL, int(size * 0.78), 500), None
        return f, (FEAT if serif else None)
    def length(c):
        ff, ft = glyph(c); return probe.textlength(c, font=ff, features=ft) if ft else probe.textlength(c, font=ff)
    ws = [length(c) for c in s]; tw = sum(ws) + track * max(0, len(s) - 1)
    asc, desc = f.getmetrics(); pad = 8 + stroke
    im = Image.new("RGBA", (int(tw + 2 * pad) + 1, asc + desc + 2 * pad), (0, 0, 0, 0)); d = ImageDraw.Draw(im); x = pad
    for c, wd in zip(s, ws):
        ff, ft = glyph(c); kw = dict(font=ff, fill=fill, anchor="ls", stroke_width=stroke, stroke_fill=stroke_fill)
        if ft: kw["features"] = ft
        d.text((x, pad + asc), c, **kw); x += wd + track
    im.info["base"] = pad + asc
    return im


def _al(im, a):
    if a >= 0.999: return im
    o = im.copy(); o.putalpha(im.getchannel("A").point(lambda v: int(v * a))); o.info["base"] = im.info.get("base"); return o


def put(cv, im, x, y, anchor="l", a=1.0, shadow=0.0):
    """Place a sprite by its baseline."""
    if a <= 0.003: return
    ox = {"l": 0, "m": im.width / 2, "r": im.width}[anchor]
    place(cv, _al(im, a), x - ox, y - im.info["base"], "lt", shadow * a)


def rise(cv, im, x, y, p, anchor="l", shadow=0.0):
    """Editorial line-rise: the text slides up from behind its own baseline."""
    if p <= 0: return
    e = ease(p); dy = (1 - e) * im.height * 0.85; h = int(im.height - dy)
    if h <= 0: return
    ox = {"l": 0, "m": im.width / 2, "r": im.width}[anchor]
    part = im.crop((0, 0, im.width, h))
    place(cv, _al(part, min(1, 0.3 + e)), x - ox, y - im.info["base"] + dy, "lt", shadow * e)


def hair(cv, x0, x1, y, p, a=70, col=IVORY):
    if p > 0: ImageDraw.Draw(cv).line([(x0, y), (x0 + (x1 - x0) * ease(p) if p < 1 else x1, y)], fill=col + (a,), width=1)


def fit_lines(text, fp, size, w, maxw, min_single=None):
    """One line if it fits at >= min_single, otherwise two balanced lines. Returns (lines, size)."""
    s = int(size); lo = min_single or size * 0.62
    while s > lo and spr(text, fp, s, w).width > maxw: s -= 4
    if spr(text, fp, s, w).width <= maxw: return [text], s
    ls = split2(text); s = int(size)
    while s > 36 and max(spr(l, fp, s, w).width for l in ls) > maxw: s -= 4
    return ls, s


def soft_case(s):
    return s.title() if s.isupper() else s


def big_numeral(n, size):
    return spr(str(n), SERIF, size, 300, (0, 0, 0, 0), 0, 2, GOLD_E + (110,))


# ---------- hook ----------
def hook(cv, t):
    h, W, brand = S["ep"]["hook"], S["W"], S["brand"]; hfmt = S["fmt"] == "h"
    x0, maxw = (140, 1300) if hfmt else (96, 888)
    y = 330 if hfmt else 560; sh = 0.85
    rise(cv, spr(f"{brand['name']}  PRESENTS", MONT, 22, 700, GOLD_E, 10), x0, y, ramp(t, 0.0, 0.45), shadow=sh)
    hair(cv, x0, x0 + maxw, y + 30, ramp(t, 0.1, 0.9))
    ls, size = fit_lines(h["overline"], SERIF_I, 120 if hfmt else 96, 500, maxw)
    y += 30 + size * 0.95
    for i, l in enumerate(ls):
        rise(cv, spr(l, SERIF_I, size, 500, IVORY), x0 - 4, y, ramp(t, 0.3 + i * 0.12, 0.9 + i * 0.12), shadow=sh); y += size * 0.92
    hl = soft_case(h["headline"]); ls2, s2 = fit_lines(hl, SERIF_I, 150 if hfmt else 124, 600, maxw)
    y += s2 * 0.08
    for i, l in enumerate(ls2):
        rise(cv, spr(l, SERIF_I, s2, 600, GOLD_E), x0 - 4, y, ramp(t, 0.55 + i * 0.12, 1.15 + i * 0.12), shadow=sh); y += s2 * 0.92
    items = [x for pair in (h.get("left", []), h.get("right", [])) for x in pair]
    rows = [items] if hfmt else [items[:2], items[2:]]
    y += 40
    for r, row in enumerate(rows):
        x = x0
        for k, it in enumerate(row):
            im = spr(it.upper(), MONT, 20, 600, DIM_E if k % 2 else IVORY, 4)
            rise(cv, im, x, y, ramp(t, 0.9 + (r * 2 + k) * 0.08, 1.35 + (r * 2 + k) * 0.08), shadow=sh); x += im.width + 18
            if k < len(row) - 1:
                if ramp(t, 0.9 + k * 0.08, 1.35) > 0.5: ImageDraw.Draw(cv).line([(x - 9, y - 16), (x - 9, y + 2)], fill=IVORY + (80,), width=1)
        y += 44
    flash(cv, 0.5 * (1 - ramp(t, 0, 0.12)))


# ---------- film: title card ----------
def meta_text(m):
    bits = [f"{m['rating_label']} {m['imdb']}"]
    if m.get("director"): bits.append(f"Dir. {m['director']}")
    if m.get("year"): bits.append(str(m["year"]))
    return "   ·   ".join(bits)

def tagline(f, m):
    return f.get("tagline") or "  ·  ".join(x.title() for x in m["fact"] if x)

def title_card(cv, f, m, lt, P, sh=0.0):
    """NO. 10 of 10 / hairline / big italic title / tagline / meta, with a giant outlined numeral behind."""
    n = len(S["ep"]["films"]); x0, maxw = P["x0"], P["maxw"]
    bx, by, bs, ba = P["big"]
    num = big_numeral(f["rank"], bs)
    put(cv, num, bx + 30 * (1 - ease(ramp(lt, 0.2, 1.4))), by + num.info["base"] - num.height / 2, "r", ease(ramp(lt, 0.2, 1.2)) * ba)
    kick = spr(f"NO. {f['rank']:02d}", MONT, 22, 700, GOLD_E, 8)
    rise(cv, kick, x0, P["kick"], ramp(lt, 0.0, 0.45), shadow=sh)
    rise(cv, spr(f"of {n}", SERIF_I, 30, 500, DIM_E), x0 + kick.width - 2, P["kick"], ramp(lt, 0.1, 0.55), shadow=sh)
    hair(cv, x0, x0 + maxw, P["kick"] + 25, ramp(lt, 0.1, 0.8))
    ls, size = fit_lines(f["title"], SERIF_I, P["tsize"], 600, maxw, P["tsize"] * 0.66)
    y = P["title"] - (len(ls) - 1) * size * 0.9
    for i, l in enumerate(ls):
        rise(cv, spr(l, SERIF_I, size, 600, IVORY), x0 - 6, y, ramp(lt, 0.35 + i * 0.1, 1.05 + i * 0.1), shadow=sh); y += size * 0.9
    tg = tagline(f, m); tsz = P["tag_size"]
    while tsz > 26 and spr(tg, SERIF_I, tsz, 500).width > maxw: tsz -= 2
    rise(cv, spr(tg, SERIF_I, tsz, 500, GOLD_E), x0, P["tag"], ramp(lt, 0.7, 1.25), shadow=sh)
    bits = [(f"{m['rating_label']} {m['imdb']}", IVORY, 600)] + ([(f"Dir. {m['director']}", DIM_E, 500)] if m.get("director") else []) + \
           ([(str(m["year"]), DIM_E, 500)] if m.get("year") else [])
    x = x0
    for k, (b, col, wt) in enumerate(bits):
        im = spr(b, MONT, P["meta_size"], wt, col, 3); p = ramp(lt, 1.0 + k * 0.1, 1.45 + k * 0.1)
        rise(cv, im, x, P["meta"], p, shadow=sh); x += im.width + 22
        if k < len(bits) - 1 and p > 0.5: ImageDraw.Draw(cv).line([(x - 13, P["meta"] - 18), (x - 13, P["meta"] + 2)], fill=IVORY + (80,), width=1)

PV = dict(x0=96, maxw=888, kick=140, title=405, tsize=150, tag=482, tag_size=44, meta=592, meta_size=20, big=(1040, 330, 520, 0.95))
PH = dict(x0=110, maxw=900, kick=515, title=690, tsize=150, tag=765, tag_size=46, meta=835, meta_size=22, big=(1230, 630, 600, 0.8))

def package_h(cv, f, m, lt):
    if lt > PKG: return
    out = 1 - ease(ramp(lt, PKG - 0.3, PKG))
    cv.alpha_composite(S["lscrim"] if out > 0.99 else _fade(S["lscrim"], out), (0, 0))
    layer = Image.new("RGBA", cv.size, (0, 0, 0, 0)); title_card(layer, f, m, lt, PH, sh=0.7)
    cv.alpha_composite(layer if out > 0.99 else _fade(layer, out))

def _fade(im, k):
    a = im.getchannel("A").point(lambda v: int(v * k)); o = im.copy(); o.putalpha(a); return o

def header_v(cv, f, m, lt):
    title_card(cv, f, m, lt, PV)

def corner_h(cv, f, a):
    """Small running label once the title card has left: NO. 10  Warfare ........ progress dashes."""
    if a <= 0: return
    k = spr(f"NO. {f['rank']:02d}", MONT, 18, 700, GOLD_E, 6); put(cv, k, 110, 80, "l", a, 0.7)
    put(cv, spr(f["title"], SERIF_I, 36, 600, IVORY), 110 + k.width + 12, 80, "l", a, 0.7)
    n = len(S["ep"]["films"]); d = ImageDraw.Draw(cv); x1 = S["W"] - 110; w, g = 18, 8
    for i, r in enumerate(range(n, 0, -1)):
        x = x1 - (n - i) * (w + g) + g; col = GOLD_E if r == f["rank"] else IVORY
        d.line([(x, 74), (x + w, 74)], fill=col + (int(255 * a * (1 if r == f["rank"] else 0.35)),), width=3 if r == f["rank"] else 2)


# ---------- big brush title ----------
@functools.lru_cache(maxsize=32)
def art_img(title, size):
    """Big ivory italic title (editorial)."""
    return spr(title, SERIF_I, size, 600, IVORY)

def art_title(cv, f, m, u, cx, cy, maxw, size0):
    if not (0 <= u < ART_LEN): return
    title = f["title"]; size = int(size0)
    while size > 40 and spr(title, SERIF_I, size, 600).width > maxw: size -= 6
    im = art_img(title, size)
    sc = (1.22 - 0.22 * ease(u / 0.28)) * (1 + 0.04 * u / ART_LEN)
    a = min(1, u / 0.06) * (1 - ramp(u, ART_LEN - 0.3, ART_LEN))
    im2 = im.resize((int(im.width * sc), int(im.height * sc)), Image.BICUBIC)
    if a < 1: im2.putalpha(im2.getchannel("A").point(lambda v: int(v * a)))
    place(cv, im2, cx, cy, "mm", 0.8 * a, glow=0.75 * a)
    sub = "  ·  ".join(x for x in [str(m.get("year") or ""), (m.get("director") or "").upper()] if x)
    if sub: reveal(cv, sub, MONT, 24 if S["fmt"] == "h" else 22, "white", cx, cy + im2.height / 2 + 22, u, 0.2, 0.35, w=600, track=8, shadow=0.8)
    flash(cv, 0.5 * (1 - ramp(u, 0, 0.1)))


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
    W, H = S["W"], S["H"]; hfmt = S["fmt"] == "h"; la = s["list_at"]
    if lt < la:                                              # the closing question
        q = S["ep"]["outro"]["question"]; x0, maxw = (140, 1500) if hfmt else (96, 888)
        l1, s1 = fit_lines(q[0], SERIF_I, 110 if hfmt else 92, 500, maxw)
        l2, s2 = fit_lines(soft_case(q[1]), SERIF_I, 160 if hfmt else 132, 600, maxw)
        y = (440 if hfmt else 800) - (len(l1) - 1) * s1 * 0.9
        for i, l in enumerate(l1): rise(cv, spr(l, SERIF_I, s1, 500, IVORY), x0, y, ramp(lt, 0.1 + i * 0.1, 0.7 + i * 0.1), shadow=0.85); y += s1 * 0.92
        y += s2 * 0.12
        for i, l in enumerate(l2): rise(cv, spr(l, SERIF_I, s2, 600, GOLD_E), x0, y, ramp(lt, 0.35 + i * 0.1, 0.95 + i * 0.1), shadow=0.85); y += s2 * 0.9
        return
    u = lt - la; films = sorted(S["ep"]["films"], key=lambda f: f["rank"]); n = len(films); top = films[0]; mt = S["metas"][top["key"]]
    hk = S["ep"]["hook"]; brand = S["brand"]["name"]
    head = [hk["overline"], soft_case(hk["headline"])]
    if hfmt: x0, x1, lx1 = 140, 1780, 820
    else: x0, x1, lx1 = 96, 984, 984
    rise(cv, spr("THE  RANKING", MONT, 24, 700, GOLD_E, 12), x0, 130 if hfmt else 190, ramp(u, 0.0, 0.5))
    rise(cv, spr(f"{n} films", SERIF_I, 34, 500, DIM_E), x1, 130 if hfmt else 190, ramp(u, 0.2, 0.7), "r")
    hair(cv, x0, x1, 160 if hfmt else 222, ramp(u, 0.1, 1.0), 90)
    # headline (from the hook) + No. 1
    y = 255 if hfmt else 330; hs = 64 if hfmt else 76
    for k, txt_ in enumerate(head):
        ls, sz = fit_lines(txt_, SERIF_I, hs, 500, lx1 - x0)
        for l in ls:
            rise(cv, spr(l, SERIF_I, sz, 500, GOLD_E if k else IVORY), x0, y, ramp(u, 0.35 + k * 0.12, 0.95 + k * 0.12)); y += sz * 1.1
    num = big_numeral(1, 600 if hfmt else 980)
    nb = (y + 170) if hfmt else (y + 230)
    put(cv, num, (900 if hfmt else 1100) + 40 * (1 - ease(ramp(u, 2.6, 3.8))), nb + num.info["base"] - num.height / 2 - (40 if hfmt else 120), "r", ease(ramp(u, 2.6, 3.6)) * 0.9)
    y += 50 if hfmt else 70
    rise(cv, spr("NO. 01", MONT, 22, 700, GOLD_E, 8), x0, y, ramp(u, 2.7, 3.1)); y += 120 if hfmt else 130
    ls, sz = fit_lines(top["title"], SERIF_I, 110 if hfmt else 118, 600, lx1 - x0, 76)
    for i, l in enumerate(ls):
        rise(cv, spr(l, SERIF_I, sz, 600, IVORY), x0 - 6, y, ramp(u, 2.85 + i * 0.1, 3.6 + i * 0.1)); y += sz * 0.92
    rise(cv, spr(meta_text(mt).replace("   ·   ", "  ·  "), MONT, 20, 500, DIM_E, 3), x0, y - sz * 0.92 + 52, ramp(u, 3.2, 3.7))
    # the list, #2 down
    rest = films[1:]
    if hfmt: rx0, ry0, ry1 = 980, 230, 990
    else: rx0, ry0, ry1 = x0, y + 40, 1730
    rh = min(86, (ry1 - ry0) / max(1, len(rest)))
    tsz = int(min(48, rh * 0.58))
    for i, f in enumerate(rest):
        m = S["metas"][f["key"]]; t0 = 1.1 + i * 0.14; yy = ry0 + i * rh; base = yy + rh * 0.66
        hair(cv, rx0, x1, yy, ramp(u, t0, t0 + 0.6), 40)
        rise(cv, spr(f"{f['rank']:02d}", MONT, 22, 600, GOLD_E, 2), rx0, base - 6, ramp(u, t0 + 0.05, t0 + 0.5))
        title = f["title"]; s_ = tsz
        while s_ > 24 and spr(title, SERIF_I, s_, 500).width > (x1 - rx0 - 86 - 90): s_ -= 2
        rise(cv, spr(title, SERIF_I, s_, 500, IVORY), rx0 + 86, base, ramp(u, t0 + 0.1, t0 + 0.65))
        rise(cv, spr(str(m.get("year") or m["imdb"]), MONT, 20, 500, DIM_E, 2), x1, base - 6, ramp(u, t0 + 0.2, t0 + 0.6), "r")
    hair(cv, rx0, x1, ry0 + len(rest) * rh, ramp(u, 1.1 + len(rest) * 0.14, 1.7 + len(rest) * 0.14), 40)
    fy = 1010 if hfmt else 1830
    rise(cv, spr(brand, MONT, 22, 700, GOLD_E, 10), x0, fy, ramp(u, 4.0, 4.4))
    rise(cv, spr("Follow for the next list", SERIF_I, 30, 500, DIM_E), (lx1 if hfmt else x1), fy, ramp(u, 4.15, 4.6), "r")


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
            corner_h(cv, f, ease(ramp(lt, PKG - 0.2, PKG + 0.3)))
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
        dim = (0.42 if kind == "hook" else 0.36) * k + 0.95 * (1 - k)
        a = base.astype(np.float32) * dim
        cv = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")
        if k > 0:
            layer = Image.new("RGBA", cv.size, (0, 0, 0, 0))
            hook(layer, lt) if kind == "hook" else outro(layer, s, lt)
            cv.alpha_composite(layer if k >= 0.999 else _fade(layer, k))
        if k < 1:
            if hfmt: cv.alpha_composite(S["bscrim"], (0, H - S["bscrim"].height))
            draw_caption(cv, t)
        return cv.convert("RGB")
    a = base.astype(np.float32) * 0.16 + S["rng"].normal(0, 3, (H, W))[..., None]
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
