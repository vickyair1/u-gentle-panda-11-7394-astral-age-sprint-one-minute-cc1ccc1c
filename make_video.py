#!/usr/bin/env python3
"""Astral Age — One Minute of Star Magic.

Generates video.mp4: a 64-second vertical (1080x1920) pilot for an
80s New Age space-magic fantasy series. Everything is procedural and
original: nebula skies, chrome geometry, glowing sigils, a hooded
traveller, a small orb familiar, and a synth-pad score composed in
code. Fixed seed: re-running produces a byte-identical file.

Usage: python3 make_video.py [output_path]
Requires: Pillow, numpy, ffmpeg on PATH.
"""

import math
import os
import random
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 24
DUR = 64.0
NFRAMES = int(FPS * DUR)
SEED = 1987
SHOT = 8.0  # eight shots of eight seconds

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# ---------------------------------------------------------------- helpers


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def smooth(a, b, x):
    """Smoothstep of x between a and b."""
    t = clamp((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def ease_io(t):
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def pulse(t, period, phase=0.0):
    return 0.5 + 0.5 * math.sin(2.0 * math.pi * (t / period + phase))


def lerp_color(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


def gradient_map(values, stops):
    """Map a float array in [0,1] through RGB stops [(pos, (r,g,b)), ...]."""
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    v = np.clip(values, 0.0, 1.0)
    out = np.empty(v.shape + (3,), dtype=np.float64)
    for ch in range(3):
        out[..., ch] = np.interp(v, pos, cols[:, ch])
    return out


def value_noise(rng, w, h, cells_x, cells_y):
    """Smooth value noise: random grid bilinearly upsampled with easing."""
    grid = rng.random((cells_y + 1, cells_x + 1))
    ys = np.linspace(0, cells_y, h)
    xs = np.linspace(0, cells_x, w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    fy = ys - y0
    fx = xs - x0
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    y1 = np.minimum(y0 + 1, cells_y)
    x1 = np.minimum(x0 + 1, cells_x)
    top = grid[np.ix_(y0, x0)] * (1 - fx)[None, :] + grid[np.ix_(y0, x1)] * fx[None, :]
    bot = grid[np.ix_(y1, x0)] * (1 - fx)[None, :] + grid[np.ix_(y1, x1)] * fx[None, :]
    return top * (1 - fy)[:, None] + bot * fy[:, None]


def fbm(rng, w, h, octaves=5, base_cells=3):
    total = np.zeros((h, w), dtype=np.float64)
    amp, norm = 1.0, 0.0
    cx, cy = base_cells, base_cells * 2
    for _ in range(octaves):
        total += amp * value_noise(rng, w, h, cx, cy)
        norm += amp
        amp *= 0.55
        cx *= 2
        cy *= 2
    return total / norm


# ------------------------------------------------------------------- sky

# Airbrushed 80s palette: indigo depths to violet, magenta, teal, peach.
NEBULA_STOPS = [
    (0.00, (4, 2, 18)),
    (0.30, (16, 8, 48)),
    (0.50, (44, 16, 92)),
    (0.68, (92, 30, 128)),
    (0.82, (150, 48, 140)),
    (0.93, (70, 150, 180)),
    (1.00, (255, 200, 160)),
]


def nebula_image(seed, w, h, hue_shift=0.0, glow_spots=()):
    """Nebula sky: fbm clouds colour-mapped, plus radial core glows."""
    rng = np.random.default_rng(seed)
    small_w, small_h = 288, 512
    clouds = fbm(rng, small_w, small_h, octaves=5, base_cells=3)
    detail = fbm(rng, small_w, small_h, octaves=4, base_cells=6)
    field = np.clip((clouds * 0.55 + detail * 0.20 - 0.16) / 0.72, 0.0, 1.0)
    field = np.power(field, 1.5)
    if hue_shift:
        field = np.clip(field + hue_shift * (field - 0.5), 0.0, 1.0)
    rgb = gradient_map(field, NEBULA_STOPS)
    img = Image.fromarray(rgb.astype(np.uint8), "RGB").resize((w, h), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float64)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    for (gx, gy, gr, gcol, gamp) in glow_spots:
        d2 = ((xx - gx * w) ** 2 + (yy - gy * h) ** 2) / (gr * w) ** 2
        glow = np.exp(-d2 * 2.2) * (gamp / 255.0)
        for ch in range(3):
            arr[..., ch] += glow * gcol[ch]
    # gentle vignette
    vx = (xx / w - 0.5) * 2.0
    vy = (yy / h - 0.5) * 2.0
    vig = 1.0 - 0.38 * np.clip(vx * vx + vy * vy - 0.35, 0.0, 1.0)
    arr *= vig[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def star_layer(seed, w, h, count, sparkle_count=14):
    """Transparent starfield with a few four-point sparkles."""
    rnd = random.Random(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for _ in range(count):
        x = rnd.uniform(0, w)
        y = rnd.uniform(0, h)
        r = rnd.choice([1, 1, 1, 2, 2, 3])
        a = rnd.randint(90, 255)
        tint = rnd.choice([(255, 255, 255), (190, 230, 255), (255, 230, 200), (255, 200, 240)])
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint + (a,))
    for _ in range(sparkle_count):
        x = rnd.uniform(30, w - 30)
        y = rnd.uniform(30, h - 30)
        s = rnd.uniform(9, 20)
        a = rnd.randint(170, 255)
        d.line([x - s, y, x + s, y], fill=(255, 255, 255, a), width=2)
        d.line([x, y - s, x, y + s], fill=(255, 255, 255, a), width=2)
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 255, 255, 255))
    return img


def glow_sprite(size, color, power=2.0):
    """Soft radial glow disc, transparent edges."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    c = size / 2.0
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / c
    a = np.clip(1.0 - d, 0.0, 1.0) ** power
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = color
    arr[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


_GLOW_CACHE = {}


def paste_glow(frame, cx, cy, size, color, alpha, power=2.0):
    key = (size, color, power)
    base = _GLOW_CACHE.get(key)
    if base is None:
        base = glow_sprite(size, color, power)
        _GLOW_CACHE[key] = base
    g = base
    if alpha < 1.0:
        g = base.copy()
        g.putalpha(g.split()[3].point(lambda v: int(v * alpha)))
    frame.alpha_composite(g, (int(cx - size / 2), int(cy - size / 2)))


def planet_sprite(radius, base=(120, 90, 200), ring=True, seed=7):
    """Banded gas giant with terminator shading and a chrome ring."""
    rng = np.random.default_rng(seed)
    d = radius * 2
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float64)
    cx = cy = radius
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    bands = 0.5 + 0.5 * np.sin((yy / radius) * 9.0 + fbm(rng, d, d, 3, 2) * 3.0)
    light = np.clip(1.15 - dist * 0.55 - (xx - cx) / radius * 0.35, 0.12, 1.2)
    stops = [(0.0, (40, 24, 90)), (0.45, base), (0.75, (210, 150, 230)), (1.0, (255, 230, 210))]
    rgb = gradient_map(bands, stops) * light[..., None]
    alpha = np.clip((1.0 - dist) * radius, 0.0, 1.0) * 255
    arr = np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8)
    body = Image.fromarray(arr, "RGBA")
    if not ring:
        return body
    pad = int(radius * 0.95)
    canvas = Image.new("RGBA", (d + pad * 2, d + pad * 2), (0, 0, 0, 0))
    rd = ImageDraw.Draw(canvas)
    rcx, rcy = canvas.width / 2, canvas.height / 2
    rw, rh = radius * 1.85, radius * 0.42
    for i, (scale, col, wd) in enumerate([
        (1.00, (170, 220, 255, 200), 7),
        (0.92, (255, 190, 240, 170), 5),
        (0.84, (140, 200, 255, 140), 4),
    ]):
        rd.arc([rcx - rw * scale, rcy - rh * scale, rcx + rw * scale, rcy + rh * scale],
               start=0, end=360, fill=col, width=wd)
    canvas.alpha_composite(body, (pad, pad))
    # front half of the ring passes over the planet's lower limb
    front = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    fd = ImageDraw.Draw(front)
    fd.arc([rcx - rw, rcy - rh, rcx + rw, rcy + rh], start=8, end=172,
           fill=(200, 235, 255, 230), width=7)
    fd.arc([rcx - rw * 0.92, rcy - rh * 0.92, rcx + rw * 0.92, rcy + rh * 0.92],
           start=8, end=172, fill=(255, 205, 245, 200), width=5)
    canvas.alpha_composite(front)
    return canvas


def moon_sprite(radius, tint=(235, 240, 255), seed=11):
    rng = np.random.default_rng(seed)
    d = radius * 2
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float64)
    dist = np.sqrt((xx - radius) ** 2 + (yy - radius) ** 2) / radius
    shade = np.clip(1.05 - (xx - radius) / radius * 0.5 - dist * 0.25, 0.15, 1.05)
    craters = 0.9 + 0.1 * fbm(rng, d, d, 3, 4)
    rgb = np.empty((d, d, 3))
    for ch in range(3):
        rgb[..., ch] = tint[ch] * shade * craters
    alpha = np.clip((1.0 - dist) * radius, 0.0, 1.0) * 255
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8), "RGBA")


# ----------------------------------------------------------------- chrome

CHROME_STOPS = [
    (0.00, (250, 252, 255)),
    (0.30, (150, 220, 255)),
    (0.48, (40, 70, 170)),
    (0.54, (245, 250, 255)),
    (0.72, (255, 150, 220)),
    (1.00, (70, 30, 130)),
]


def chrome_fill_poly(size, poly, stops=CHROME_STOPS, vertical=True):
    """Polygon filled with a chrome gradient; returns RGBA sprite."""
    w, h = size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    t = np.linspace(0, 1, h)[:, None] if vertical else np.linspace(0, 1, w)[None, :]
    t = np.broadcast_to(t, (h, w))
    rgb = gradient_map(t, stops)
    arr = np.dstack([rgb, np.asarray(mask)]).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def pyramid_sprite(w, h, neon=(90, 240, 255)):
    """Chrome pyramid with a neon-lit apex edge."""
    apex = (w * 0.52, 0)
    left = (0, h)
    right = (w, h)
    mid = (w * 0.52, h)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    img.alpha_composite(chrome_fill_poly((w, h), [apex, left, mid]))
    dark = [(0.0, (200, 220, 255)), (0.5, (60, 60, 140)), (1.0, (30, 16, 80))]
    img.alpha_composite(chrome_fill_poly((w, h), [apex, mid, right], stops=dark))
    d = ImageDraw.Draw(img)
    d.line([apex, left], fill=neon + (255,), width=4)
    d.line([apex, right], fill=(255, 120, 220, 255), width=4)
    d.line([left, right], fill=(255, 255, 255, 160), width=3)
    return img


def obelisk_sprite(w, h, seed=3):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    body = [(w * 0.18, h), (w * 0.30, h * 0.16), (w * 0.50, 0),
            (w * 0.70, h * 0.16), (w * 0.82, h)]
    img.alpha_composite(chrome_fill_poly((w, h), body))
    d = ImageDraw.Draw(img)
    rnd = random.Random(seed)
    for _ in range(26):
        x = rnd.uniform(w * 0.30, w * 0.68)
        y = rnd.uniform(h * 0.22, h * 0.92)
        c = rnd.choice([(120, 240, 255), (255, 170, 240), (255, 230, 160)])
        d.rectangle([x, y, x + 5, y + 7], fill=c + (255,))
    d.line([(w * 0.50, 0), (w * 0.30, h * 0.16)], fill=(255, 255, 255, 255), width=3)
    return img


def shard_sprite(w, h, flip=False):
    poly = [(w * 0.5, 0), (w, h * 0.72), (w * 0.62, h), (0, h * 0.55)]
    if flip:
        poly = [(w - x, y) for x, y in poly]
    img = chrome_fill_poly((w, h), poly)
    d = ImageDraw.Draw(img)
    d.line([poly[0], poly[1]], fill=(160, 240, 255, 255), width=3)
    return img


# -------------------------------------------------------------- traveller

SS = 3  # supersample factor for character sprites


def _cloak_mask(w, h, pose):
    """Silhouette mask of the hooded traveller in a 400x760 design box."""
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    sx, sy = w / 400.0, h / 760.0

    def P(x, y):
        return (x * sx, y * sy)

    if pose == "front":
        cloak = [P(200, 150), P(268, 205), P(300, 330), P(322, 520),
                 P(340, 700), P(296, 742), P(244, 706), P(200, 748),
                 P(156, 706), P(104, 742), P(60, 700), P(78, 520),
                 P(100, 330), P(132, 205)]
        d.polygon(cloak, fill=255)
        d.ellipse([P(138, 38), P(262, 196)], fill=255)          # hood
        d.polygon([P(262, 300), P(316, 420), P(330, 470), P(288, 452),
                   P(252, 360)], fill=255)                       # staff arm
    elif pose == "walk":
        cloak = [P(236, 150), P(300, 220), P(318, 380), P(300, 560),
                 P(330, 720), P(250, 700), P(210, 736), P(150, 690),
                 P(66, 716), P(96, 540), P(120, 360), P(150, 220)]
        d.polygon(cloak, fill=255)
        d.ellipse([P(172, 40), P(296, 196)], fill=255)
        d.polygon([P(120, 640), P(190, 640), P(176, 752), P(128, 752)], fill=255)  # stride
        d.polygon([P(268, 300), P(330, 400), P(344, 448), P(300, 436),
                   P(262, 350)], fill=255)
    elif pose == "kneel":
        cloak = [P(196, 240), P(268, 300), P(300, 440), P(340, 600),
                 P(366, 700), P(310, 736), P(200, 748), P(90, 736),
                 P(34, 700), P(62, 600), P(98, 440), P(126, 300)]
        d.polygon(cloak, fill=255)
        d.ellipse([P(134, 138), P(258, 288)], fill=255)
        d.polygon([P(252, 390), P(338, 492), P(358, 532), P(312, 526),
                   P(244, 448)], fill=255)                       # reaching arm
    return m


def traveller_sprite(pose="front"):
    """Hooded traveller: indigo cloak, cyan/magenta rim light, amber eyes,
    magenta sash, glowing crystal staff. Drawn supersampled, then shrunk."""
    w, h = 400 * SS, 760 * SS
    mask = _cloak_mask(w, h, pose)
    sx, sy = w / 400.0, h / 760.0

    def P(x, y):
        return (x * sx, y * sy)

    # cloak shading: vertical indigo gradient inside the silhouette
    t = np.linspace(0, 1, h)[:, None]
    t = np.broadcast_to(t, (h, w))
    stops = [(0.0, (38, 26, 84)), (0.45, (18, 12, 48)), (1.0, (8, 5, 26))]
    rgb = gradient_map(t, stops)
    cloak = Image.fromarray(
        np.dstack([rgb, np.asarray(mask)]).astype(np.uint8), "RGBA")

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    # rim light: offset tinted copies peeking from behind the silhouette
    for dx, col in ((7, (70, 225, 255)), (-7, (255, 90, 210))):
        rim = Image.new("RGBA", (w, h), col + (255,))
        rim.putalpha(mask)
        img.alpha_composite(rim, (dx * SS, 0))
    img.alpha_composite(cloak)

    d = ImageDraw.Draw(img)
    # hood shadow + glowing eyes
    if pose == "front":
        face = [P(162, 78), P(238, 172)]
        eyes = [(182, 122), (218, 122)]
    elif pose == "walk":
        face = [P(196, 80), P(272, 172)]
        eyes = [(232, 122), (256, 122)]
    else:
        face = [P(158, 172), P(234, 262)]
        eyes = [(178, 216), (212, 216)]
    d.ellipse(face, fill=(4, 2, 14, 255))
    for ex, ey in eyes:
        d.ellipse([P(ex - 7, ey - 4), P(ex + 7, ey + 4)], fill=(255, 196, 80, 255))
    # hood rim arc
    d.arc([face[0][0] - 14 * SS, face[0][1] - 16 * SS,
           face[1][0] + 14 * SS, face[1][1] + 14 * SS],
          start=200, end=340, fill=(140, 235, 255, 255), width=3 * SS)
    # magenta sash with gold trim
    sash_y = 300 if pose != "kneel" else 350
    d.polygon([P(128, sash_y), P(272, sash_y + 90), P(272, sash_y + 132),
               P(128, sash_y + 42)], fill=(196, 40, 150, 255))
    d.line([P(128, sash_y), P(272, sash_y + 90)], fill=(255, 214, 120, 255), width=3 * SS)
    # crystal brooch
    bx, by = P(200, sash_y + 6)
    r = 13 * SS
    d.polygon([(bx, by - r), (bx + r * 0.7, by), (bx, by + r), (bx - r * 0.7, by)],
              fill=(150, 245, 255, 255))
    # staff + crystal (not while kneeling: staff planted beside)
    if pose == "front":
        top, bot = P(330, 210), P(352, 720)
    elif pose == "walk":
        top, bot = P(344, 250), P(372, 700)
    else:
        top, bot = P(84, 300), P(64, 720)
    d.line([top, bot], fill=(210, 190, 150, 255), width=7 * SS)
    cx, cy = top
    r = 32 * SS
    d.polygon([(cx, cy - r * 1.5), (cx + r * 0.62, cy - r * 0.2), (cx, cy + r * 0.7),
               (cx - r * 0.62, cy - r * 0.2)], fill=(190, 250, 255, 255))
    d.polygon([(cx, cy - r * 1.5), (cx + r * 0.62, cy - r * 0.2), (cx, cy + r * 0.7)],
              fill=(255, 255, 255, 255))
    out = img.resize((400, 760), Image.LANCZOS)
    return out


def familiar_sprite():
    """Small ringed orb companion with a bright core and dot eyes."""
    s = 220 * SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    c = s / 2
    r = s * 0.30
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float64)
    dist = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / r
    light = np.clip(1.2 - dist * 0.5 - (yy - c) / r * 0.25, 0.2, 1.25)
    stops = [(0.0, (255, 255, 255)), (0.4, (150, 240, 255)), (1.0, (60, 90, 220))]
    rgb = gradient_map(np.clip(dist, 0, 1), stops) * light[..., None]
    alpha = np.clip((1.0 - dist) * r, 0.0, 1.0) * 255
    orb = Image.fromarray(np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8), "RGBA")
    d = ImageDraw.Draw(img)
    rw, rh = r * 1.7, r * 0.42
    d.arc([c - rw, c - rh, c + rw, c + rh], start=0, end=360,
          fill=(255, 214, 120, 255), width=5 * SS)
    img.alpha_composite(orb)
    d = ImageDraw.Draw(img)
    d.arc([c - rw, c - rh, c + rw, c + rh], start=15, end=165,
          fill=(255, 230, 160, 255), width=5 * SS)
    for ex in (-0.32, 0.32):
        x, y = c + ex * r, c - r * 0.08
        d.ellipse([x - 6 * SS, y - 8 * SS, x + 6 * SS, y + 8 * SS], fill=(10, 10, 40, 255))
    return img.resize((220, 220), Image.LANCZOS)


# ------------------------------------------------------------------ sigil

GLYPH_GOLD = (255, 216, 120)
GLYPH_CYAN = (140, 240, 255)


def _glyph(d, cx, cy, r, kind, color, width):
    if kind == 0:  # triangle
        pts = [(cx + r * math.cos(a), cy + r * math.sin(a))
               for a in (-math.pi / 2, math.pi * 5 / 6, math.pi / 6)]
        d.polygon(pts, outline=color, width=width)
    elif kind == 1:  # diamond
        d.polygon([(cx, cy - r), (cx + r * 0.7, cy), (cx, cy + r), (cx - r * 0.7, cy)],
                  outline=color, width=width)
    elif kind == 2:  # circle with dot
        d.ellipse([cx - r * 0.8, cy - r * 0.8, cx + r * 0.8, cy + r * 0.8],
                  outline=color, width=width)
        d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=color)
    else:  # cross-star
        d.line([cx - r, cy, cx + r, cy], fill=color, width=width)
        d.line([cx, cy - r, cx, cy + r], fill=color, width=width)


_SIGIL_CACHE = {}


def draw_sigil(img, ox, oy, radius, progress=1.0, rot=0.0, alpha=255, width=5):
    """Draw a glowing spell sigil: rings, ticks, glyph ring, inner star.
    progress in [0,1] sweeps the draw-on. Rendered on a local layer with
    its glow baked in, cached by quantised rotation/progress."""
    key = (int(radius), round(clamp(progress), 2), round(rot) % 360, alpha, width)
    combined = _SIGIL_CACHE.get(key)
    if combined is None:
        if len(_SIGIL_CACHE) > 60:
            _SIGIL_CACHE.clear()
        combined = _render_sigil_layer(radius, key[1], key[2], alpha, width)
        _SIGIL_CACHE[key] = combined
    img.alpha_composite(combined,
                        (int(ox - combined.width / 2), int(oy - combined.height / 2)))


def _render_sigil_layer(radius, progress, rot, alpha, width):
    pad = int(radius * 0.22) + 30
    size = int(radius * 2) + pad * 2
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size / 2.0, size / 2.0
    sweep = 360.0 * clamp(progress)
    gold = GLYPH_GOLD + (alpha,)
    cyan = GLYPH_CYAN + (alpha,)
    white = (255, 255, 255, alpha)
    d.arc([cx - radius, cy - radius, cx + radius, cy + radius],
          start=-90 + rot, end=-90 + rot + sweep, fill=gold, width=width)
    r2 = radius * 0.86
    d.arc([cx - r2, cy - r2, cx + r2, cy + r2],
          start=-90 - rot, end=-90 - rot + sweep, fill=cyan, width=max(2, width - 2))
    r3 = radius * 0.58
    d.arc([cx - r3, cy - r3, cx + r3, cy + r3],
          start=-90 + rot * 0.5, end=-90 + rot * 0.5 + sweep, fill=white,
          width=max(2, width - 2))
    # tick ring
    n_ticks = 36
    shown = int(n_ticks * clamp(progress))
    for i in range(shown):
        a = math.radians(rot + i * 360.0 / n_ticks)
        long_tick = (i % 3 == 0)
        r_in = radius * (0.90 if long_tick else 0.94)
        d.line([cx + r_in * math.cos(a), cy + r_in * math.sin(a),
                cx + radius * 0.99 * math.cos(a), cy + radius * 0.99 * math.sin(a)],
               fill=gold, width=max(2, width - 2))
    # glyph ring
    n_glyph = 12
    shown_g = int(n_glyph * clamp(progress * 1.15))
    for i in range(shown_g):
        a = math.radians(-rot + i * 360.0 / n_glyph + 15)
        gx, gy = cx + radius * 0.72 * math.cos(a), cy + radius * 0.72 * math.sin(a)
        _glyph(d, gx, gy, radius * 0.075, i % 4, gold if i % 2 else cyan, max(2, width - 2))
    # inner star polygon + centre diamond
    if progress > 0.55:
        pts = []
        for i in range(6):
            a = math.radians(rot * 0.7 + i * 60 - 90)
            pts.append((cx + r3 * math.cos(a), cy + r3 * math.sin(a)))
        d.line(pts + [pts[0]], fill=cyan, width=max(2, width - 1))
        pts2 = [(cx + r3 * math.cos(math.radians(rot * 0.7 + i * 60 - 60)),
                 cy + r3 * math.sin(math.radians(rot * 0.7 + i * 60 - 60))) for i in range(6)]
        d.line(pts2 + [pts2[0]], fill=gold, width=max(2, width - 1))
    if progress > 0.8:
        r = radius * 0.16
        d.polygon([(cx, cy - r), (cx + r * 0.65, cy), (cx, cy + r), (cx - r * 0.65, cy)],
                  fill=white)
    glow = layer.filter(ImageFilter.GaussianBlur(radius * 0.05 + 4))
    combined = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    combined.alpha_composite(glow)
    combined.alpha_composite(layer)
    return combined


# --------------------------------------------------------------- crystals

def crystal_sprite(w, h, seed=5, tint=(120, 230, 255)):
    """Cluster of faceted glowing crystals."""
    rnd = random.Random(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    shards = []
    n = 5
    for i in range(n):
        cx = w * (0.16 + 0.68 * i / (n - 1)) + rnd.uniform(-8, 8)
        tall = h * rnd.uniform(0.38, 0.82) * (1.0 - abs(i - n // 2) * 0.10)
        half = w * rnd.uniform(0.14, 0.20)
        lean = rnd.uniform(-0.12, 0.12) * tall
        shards.append((cx, tall, half, lean))
    for cx, tall, half, lean in shards:
        tip = (cx + lean, h - tall)
        bl, br = (cx - half, h), (cx + half, h)
        mid = (cx + lean * 0.4, h - tall * 0.45)
        light = lerp_color(tint, (255, 255, 255), 0.55)
        deep = lerp_color(tint, (20, 30, 120), 0.55)
        d.polygon([tip, bl, mid], fill=light + (255,))
        d.polygon([tip, mid, br], fill=deep + (255,))
        d.line([tip, mid], fill=(255, 255, 255, 255), width=3)
        d.line([tip, bl], fill=(255, 255, 255, 200), width=2)
        d.line([bl, br], fill=(255, 255, 255, 120), width=2)
    glow = img.filter(ImageFilter.GaussianBlur(10))
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.alpha_composite(glow)
    out.alpha_composite(img)
    return out


def platform_sprite(w=980, h=300):
    """Chrome ring platform with glowing rune ticks, seen at an angle."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = w / 2, h / 2
    for scale, col, wd in [(1.0, (200, 235, 255, 255), 10),
                           (0.9, (255, 190, 240, 220), 6),
                           (0.78, (150, 220, 255, 200), 5)]:
        d.ellipse([cx - w * 0.48 * scale, cy - h * 0.42 * scale,
                   cx + w * 0.48 * scale, cy + h * 0.42 * scale], outline=col, width=wd)
    d.ellipse([cx - w * 0.30, cy - h * 0.26, cx + w * 0.30, cy + h * 0.26],
               fill=(16, 20, 60, 190))
    for i in range(24):
        a = i * 2 * math.pi / 24
        x1 = cx + w * 0.415 * math.cos(a)
        y1 = cy + h * 0.36 * math.sin(a)
        x2 = cx + w * 0.46 * math.cos(a)
        y2 = cy + h * 0.40 * math.sin(a)
        d.line([x1, y1, x2, y2], fill=(255, 216, 120, 255), width=4)
    glow = img.filter(ImageFilter.GaussianBlur(8))
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.alpha_composite(glow)
    out.alpha_composite(img)
    return out


# -------------------------------------------------------------------- text

def _tracked_text_mask(text, font, tracking):
    """Render letterspaced text into an L mask; returns (mask, w, h)."""
    widths = []
    for ch in text:
        bbox = font.getbbox(ch)
        widths.append(bbox[2] - bbox[0])
    total = sum(widths) + tracking * (len(text) - 1)
    ascent, descent = font.getmetrics()
    h = ascent + descent
    mask = Image.new("L", (int(total) + 8, h + 8), 0)
    d = ImageDraw.Draw(mask)
    x = 4
    for ch, cw in zip(text, widths):
        bbox = font.getbbox(ch)
        d.text((x - bbox[0], 4), ch, font=font, fill=255)
        x += cw + tracking
    return mask


def chrome_text(text, size, tracking=None):
    """80s chrome-gradient title text with dark outline and soft glow."""
    font = ImageFont.truetype(FONT_BOLD, size)
    if tracking is None:
        tracking = int(size * 0.16)
    mask = _tracked_text_mask(text, font, tracking)
    w, h = mask.size
    t = np.linspace(0, 1, h)[:, None]
    t = np.broadcast_to(t, (h, w))
    rgb = gradient_map(t, CHROME_STOPS)
    body = Image.fromarray(np.dstack([rgb, np.asarray(mask)]).astype(np.uint8), "RGBA")
    out = Image.new("RGBA", (w + 24, h + 24), (0, 0, 0, 0))
    outline = Image.new("RGBA", (w + 24, h + 24), (0, 0, 0, 0))
    od = ImageDraw.Draw(outline)
    font2 = font
    x = 16
    for ch in text:
        bbox = font2.getbbox(ch)
        od.text((x - bbox[0], 12), ch, font=font2, fill=(6, 4, 30, 255),
                stroke_width=max(3, size // 14), stroke_fill=(6, 4, 30, 255))
        x += (bbox[2] - bbox[0]) + tracking
    glow = outline.filter(ImageFilter.GaussianBlur(6))
    out.alpha_composite(glow)
    out.alpha_composite(outline)
    out.alpha_composite(body, (12, 12))
    return out


def caption_text(text, size=46):
    """Chapter caption: letterspaced white text with gold rules either side."""
    font = ImageFont.truetype(FONT_BOLD, size)
    tracking = int(size * 0.30)
    mask = _tracked_text_mask(text, font, tracking)
    w, h = mask.size
    pad = 90
    out = Image.new("RGBA", (w + pad * 2, h + 30), (0, 0, 0, 0))
    shadow = Image.new("RGBA", out.size, (0, 0, 0, 0))
    sh = Image.new("RGBA", (w, h), (4, 2, 20, 255))
    sh.putalpha(mask)
    shadow.alpha_composite(sh, (pad + 3, 18))
    out.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(4)))
    body = Image.new("RGBA", (w, h), (255, 250, 240, 255))
    body.putalpha(mask)
    out.alpha_composite(body, (pad, 15))
    d = ImageDraw.Draw(out)
    cy = 15 + h // 2
    d.line([8, cy, pad - 22, cy], fill=(255, 216, 120, 255), width=4)
    d.line([pad + w + 22, cy, pad * 2 + w - 8, cy], fill=(255, 216, 120, 255), width=4)
    for gx in (pad - 14, pad + w + 14):
        d.polygon([(gx, cy - 8), (gx + 7, cy), (gx, cy + 8), (gx - 7, cy)],
                  fill=(255, 216, 120, 255))
    return out


# ------------------------------------------------------------------ assets

BG_W, BG_H = 1152, 2048  # oversized for parallax drift


def portal_sprite(size=1020, seed=21):
    """Swirling nebula vortex disc."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    c = size / 2.0
    dx, dy = (xx - c) / c, (yy - c) / c
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    swirl = fbm(rng, size, size, octaves=4, base_cells=4)
    wave = 0.5 + 0.5 * np.sin(theta * 3.0 + r * 16.0 + swirl * 7.0)
    field = np.clip(wave * 0.65 + swirl * 0.5 - r * 0.25, 0.0, 1.0)
    stops = [(0.0, (16, 6, 48)), (0.35, (90, 30, 160)), (0.6, (210, 70, 190)),
             (0.82, (110, 220, 255)), (1.0, (255, 255, 255))]
    rgb = gradient_map(field, stops)
    core = np.exp(-r * r * 14.0)
    rgb += core[..., None] * np.array([200, 220, 255])
    alpha = np.clip((1.0 - r) * size * 0.5, 0.0, 1.0) * 255
    alpha *= 0.35 + 0.65 * np.clip(1.2 - r, 0.0, 1.0)
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8), "RGBA")


def build_assets():
    a = {}
    glow_specs = [
        [(0.72, 0.20, 0.55, (150, 80, 200), 80), (0.25, 0.55, 0.4, (40, 160, 190), 60)],
        [(0.30, 0.18, 0.5, (120, 70, 190), 70), (0.80, 0.45, 0.4, (200, 80, 160), 52)],
        [(0.62, 0.38, 0.5, (200, 90, 170), 84), (0.20, 0.70, 0.4, (50, 140, 200), 52)],
        [(0.50, 0.45, 0.6, (170, 80, 210), 88), (0.85, 0.15, 0.35, (60, 180, 210), 56)],
        [(0.25, 0.25, 0.5, (130, 70, 200), 70), (0.75, 0.60, 0.4, (210, 90, 160), 52)],
        [(0.55, 0.30, 0.55, (60, 190, 190), 74), (0.20, 0.60, 0.4, (150, 70, 190), 56)],
        [(0.50, 0.35, 0.65, (220, 110, 190), 100), (0.50, 0.35, 0.35, (120, 220, 255), 74)],
        [(0.72, 0.20, 0.55, (170, 90, 210), 88), (0.25, 0.55, 0.4, (50, 170, 200), 64)],
    ]
    a["bgs"] = [nebula_image(SEED + i * 101, BG_W, BG_H, glow_spots=glow_specs[i])
                for i in range(8)]
    a["stars_far"] = star_layer(SEED + 1, BG_W, BG_H, 260, sparkle_count=8)
    a["stars_near"] = star_layer(SEED + 2, BG_W, BG_H, 130, sparkle_count=18)
    a["planet"] = planet_sprite(300, seed=7)
    a["moon_a"] = moon_sprite(95, seed=11)
    a["moon_b"] = moon_sprite(62, tint=(255, 226, 235), seed=13)
    a["trav_front"] = traveller_sprite("front")
    a["trav_walk"] = traveller_sprite("walk")
    a["trav_kneel"] = traveller_sprite("kneel")
    a["familiar"] = familiar_sprite()
    a["platform"] = platform_sprite()
    a["crystal_cyan"] = crystal_sprite(560, 760, seed=5, tint=(120, 230, 255))
    a["crystal_pink"] = crystal_sprite(560, 760, seed=9, tint=(255, 150, 230))
    a["crystal_gold"] = crystal_sprite(560, 760, seed=14, tint=(255, 214, 130))
    a["pyramid"] = pyramid_sprite(430, 380)
    a["obelisk"] = obelisk_sprite(210, 620)
    a["shard_a"] = shard_sprite(150, 190)
    a["shard_b"] = shard_sprite(150, 190, flip=True)
    a["portal"] = portal_sprite()
    a["portal_small"] = a["portal"].resize((510, 510), Image.LANCZOS)
    # comet ribbon for shot 5 (static layer, composited per frame)
    ribbon = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pts = []
    for i in range(61):
        u = i / 60.0
        pts.append((-60 + u * (W + 120),
                    980 - 260 * math.sin(u * math.pi) + 40 * math.sin(u * 9.0 + 1.0)))
    rd = ImageDraw.Draw(ribbon)
    rd.line(pts, fill=(120, 230, 255, 255), width=30, joint="curve")
    ribbon = ribbon.filter(ImageFilter.GaussianBlur(14))
    ImageDraw.Draw(ribbon).line(pts, fill=(220, 250, 255, 255), width=9, joint="curve")
    a["ribbon"] = ribbon
    # light beams for shot 7 (alpha scaled per frame)
    beams = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beams)
    for bx, spread in ((300, 90), (540, 130), (780, 90)):
        bd.polygon([(540, 750), (bx - spread, 1720), (bx + spread, 1720)],
                   fill=(190, 235, 255, 72))
    a["beams"] = beams.filter(ImageFilter.GaussianBlur(18))
    a["title"] = chrome_text("ASTRAL AGE", 148)
    if a["title"].width > 980:
        tw = 980
        a["title"] = a["title"].resize(
            (tw, int(a["title"].height * tw / a["title"].width)), Image.LANCZOS)
    a["end_sub"] = caption_text("EPISODE ONE", size=38)
    a["end_sub2"] = caption_text("THE STAR ROAD OPENS", size=34)
    a["captions"] = {
        1: caption_text("THE CRYSTAL ROAD"),
        2: caption_text("THE FIRST SIGIL"),
        3: caption_text("THE STAR GATE"),
        4: caption_text("THE CHROME CITY"),
        5: caption_text("THE GARDEN OF LIGHT"),
        6: caption_text("THE GREAT SIGIL"),
    }
    # stable cache names for every sprite place() transforms
    for name, sprite in a.items():
        if isinstance(sprite, Image.Image):
            sprite.info["mf_key"] = name
    for i, cap in a["captions"].items():
        cap.info["mf_key"] = f"caption_{i}"
    return a


def bg_frame(a, idx, t, drift=10.0, zoom=0.0):
    """Crop the oversized sky with a slow drift (and optional push-in).
    Cached at 4 steps/second; the drift is slow enough that this is
    invisible, and it keeps rendering fast."""
    cache = a.setdefault("_bg_cache", {})
    if len(cache) > 24:
        cache.clear()
    key = (idx, int(t * 2), round(zoom * 200))
    hit = cache.get(key)
    if hit is not None:
        return hit.copy()
    scale = 1.0 + zoom
    cw, ch = int(W / scale), int(H / scale)
    cx = (BG_W - cw) / 2 + drift * math.sin(t * 0.11 + idx)
    cy = (BG_H - ch) / 2 + drift * 0.6 * math.cos(t * 0.09 + idx * 2.0)
    box = (int(cx), int(cy), int(cx) + cw, int(cy) + ch)
    frame = a["bgs"][idx].crop(box).resize((W, H), Image.BICUBIC).convert("RGBA")
    far = a["stars_far"].crop(box).resize((W, H), Image.BICUBIC)
    frame.alpha_composite(far)
    nx = int(cx + drift * 1.6 * math.sin(t * 0.11 + idx)) % 60
    near = a["stars_near"].crop((int(cx) + nx, int(cy), int(cx) + nx + cw, int(cy) + ch))
    frame.alpha_composite(near.resize((W, H), Image.BICUBIC))
    cache[key] = frame
    return frame.copy()


_PLACE_CACHE = {}


def place(frame, sprite, cx, cy, scale=1.0, angle=0.0, flip=False, alpha=1.0):
    # Quantised transform cache: sway/drift angles repeat at 0.25-degree
    # steps, so most frames reuse a resized+rotated sprite. The cache key
    # is the sprite's stable name (sprite.info["mf_key"]), never id():
    # a freed sprite's id can be reused by a different image, which would
    # make the cache return the wrong sprite and break determinism.
    name = sprite.info.get("mf_key")
    key = (name, round(scale, 3), round(angle * 4) / 4.0, flip) if name else None
    sp = _PLACE_CACHE.get(key) if key else None
    if sp is None:
        if key and len(_PLACE_CACHE) > 80:
            _PLACE_CACHE.clear()
        sp = sprite
        if flip:
            sp = sp.transpose(Image.FLIP_LEFT_RIGHT)
        if scale != 1.0:
            sp = sp.resize((max(1, int(sp.width * scale)),
                            max(1, int(sp.height * scale))), Image.LANCZOS)
        if angle:
            sp = sp.rotate(round(angle * 4) / 4.0, resample=Image.BICUBIC, expand=True)
        if key:
            _PLACE_CACHE[key] = sp
    if alpha < 1.0:
        sp = sp.copy()
        sp.putalpha(sp.split()[3].point(lambda v: int(v * alpha)))
    frame.alpha_composite(sp, (int(cx - sp.width / 2), int(cy - sp.height / 2)))
    return sp.width, sp.height


def motes(frame, seed, t, count=46, color=(255, 224, 160)):
    rnd = random.Random(seed)
    d = ImageDraw.Draw(frame)
    for _ in range(count):
        bx = rnd.uniform(0, W)
        by = rnd.uniform(0, H)
        vx = rnd.uniform(-7, 7)
        vy = rnd.uniform(-16, -4)
        x = (bx + vx * t) % W
        y = (by + vy * t + 8 * math.sin(t * 0.8 + bx)) % H
        r = rnd.choice([2, 2, 3, 3, 4])
        al = int(90 + 110 * pulse(t, rnd.uniform(1.6, 3.2), bx))
        d.ellipse([x - r, y - r, x + r, y + r], fill=color + (al,))


def place_caption(frame, cap, t, cy=1690):
    alpha = smooth(0.6, 1.7, t)
    if alpha > 0:
        rise = int((1.0 - alpha) * 26)
        place(frame, cap, W / 2, cy + rise, alpha=alpha)


def traveller(frame, sprite, cx, feet_y, height, t, sway=1.2, flip=False, alpha=1.0):
    scale = height / sprite.height
    angle = sway * math.sin(t * 0.9)
    bob = 6 * math.sin(t * 1.7)
    w, h = place(frame, sprite, cx, feet_y - height / 2 + bob,
                 scale=scale, angle=angle, flip=flip, alpha=alpha)
    # staff-crystal glow anchor (design point 330,190 of 400x760)
    gx = cx + (0.825 - 0.5) * w * (1 if not flip else -1)
    gy = feet_y - height + bob + 0.25 * h
    return gx, gy


# ------------------------------------------------------------------- shots


def shot1(a, t):
    """Hook: traveller huge on the ring platform, planet, chrome title."""
    zoom = 0.05 * (t / SHOT)
    f = bg_frame(a, 0, t, zoom=zoom)
    place(f, a["planet"], 770, 440, scale=1.05)
    paste_glow(f, 770, 440, 900, (150, 110, 230), 0.35)
    place(f, a["shard_a"], 150, 620 + 14 * math.sin(t * 0.7), scale=0.8, angle=8)
    place(f, a["shard_b"], 950, 980 + 12 * math.cos(t * 0.6), scale=0.65, angle=-10)
    place(f, a["platform"], 540, 1585, scale=1.02)
    gx, gy = traveller(f, a["trav_front"], 430, 1580, 1060, t)
    paste_glow(f, gx, gy, 260, (150, 240, 255), 0.55 + 0.3 * pulse(t, 1.8))
    motes(f, SEED + 31, t)
    alpha = smooth(0.7, 1.6, t)
    if alpha > 0:
        place(f, a["title"], 540, 1760 + int((1 - alpha) * 30), alpha=alpha)
    return f


def shot2(a, t):
    """The Crystal Road: walk the floating bridge to the monolith."""
    f = bg_frame(a, 1, t)
    place(f, a["moon_a"], 210, 300, scale=1.0)
    place(f, a["moon_b"], 880, 210, scale=1.0)
    d = ImageDraw.Draw(f)
    # bridge slabs along a rising line
    for i in range(9):
        x0 = -40 + i * 135
        y = 1330 - i * 26
        slab = chrome_fill_poly((150, 56), [(0, 12), (150, 2), (150, 44), (0, 56)])
        f.alpha_composite(slab, (x0, int(y)))
        d.line([x0, y + 12, x0 + 150, y + 2], fill=(120, 240, 255, 255), width=4)
    paste_glow(f, 900, 1150, 700, (120, 230, 255), 0.4 + 0.2 * pulse(t, 2.4))
    place(f, a["crystal_cyan"], 905, 1230, scale=1.25)
    x = lerp(150, 600, ease_io(t / SHOT))
    feet = 1330 - (x / 135) * 26 + 10 + 7 * abs(math.sin(t * 3.4))
    gx, gy = traveller(f, a["trav_walk"], x, feet, 620, t, sway=0.8)
    paste_glow(f, gx, gy, 170, (150, 240, 255), 0.5)
    motes(f, SEED + 32, t)
    place_caption(f, a["captions"][1], t)
    return f


def shot3(a, t):
    """The First Sigil: the spell draws itself in the air."""
    f = bg_frame(a, 2, t)
    gx, gy = traveller(f, a["trav_front"], 290, 1680, 1000, t)
    paste_glow(f, gx, gy, 240, (150, 240, 255), 0.6)
    # casting light from the staff crystal to the sigil
    sx, sy, sr = 705, 745, 335
    prog = smooth(0.7, 4.4, t)
    d = ImageDraw.Draw(f)
    if prog > 0:
        d.line([gx, gy, sx, sy], fill=(160, 240, 255, int(120 * prog)), width=3)
    paste_glow(f, sx, sy, 780, (255, 210, 120), 0.30 * prog + 0.25 * pulse(t, 2.0) * prog)
    draw_sigil(f, sx, sy, sr, progress=prog, rot=t * 7.0, width=6)
    if prog >= 1.0:
        paste_glow(f, sx, sy, 420, (255, 255, 255), 0.25 + 0.2 * pulse(t, 1.3))
    motes(f, SEED + 33, t, color=(255, 216, 140))
    place_caption(f, a["captions"][2], t)
    return f


def shot4(a, t):
    """The Star Gate: portal vortex, traveller small before it."""
    f = bg_frame(a, 3, t)
    cx, cy = 540, 860
    paste_glow(f, cx, cy, 1150, (190, 100, 230), 0.5)
    rot_cache = a.setdefault("_portal_rot", {})
    aq = round(t * 9.0 * 2) / 2.0
    portal = rot_cache.get(("o", aq))
    if portal is None:
        if len(rot_cache) > 80:
            rot_cache.clear()
        portal = a["portal_small"].rotate(aq, resample=Image.BICUBIC)
        portal.info["mf_key"] = f"portal_o_{aq}"
        rot_cache[("o", aq)] = portal
    place(f, portal, cx, cy, scale=1.84)
    bq = round(-t * 14.0 * 2) / 2.0
    inner = rot_cache.get(("i", bq))
    if inner is None:
        inner = a["portal_small"].rotate(bq, resample=Image.BICUBIC)
        inner.info["mf_key"] = f"portal_i_{bq}"
        rot_cache[("i", bq)] = inner
    place(f, inner, cx, cy, scale=1.0, alpha=0.85)
    draw_sigil(f, cx, cy, 480, progress=1.0, rot=t * 5.0, alpha=170, width=5)
    for i in range(6):
        ang = math.radians(t * 16 + i * 60)
        ox, oy = cx + 560 * math.cos(ang), cy + 560 * math.sin(ang) * 0.92
        place(f, a["shard_a"] if i % 2 else a["shard_b"], ox, oy,
              scale=0.55, angle=math.degrees(ang) + 90)
    paste_glow(f, 540, 1560, 620, (150, 200, 255), 0.55)
    traveller(f, a["trav_front"], 540, 1740, 540, t)
    motes(f, SEED + 34, t)
    place_caption(f, a["captions"][3], t)
    return f


def shot5(a, t):
    """The Chrome City: ride a comet ribbon over floating chrome towers."""
    f = bg_frame(a, 4, t)
    place(f, a["moon_a"], 840, 260, scale=1.1)
    place(f, a["moon_b"], 180, 420, scale=0.9)
    place(f, a["pyramid"], 220, 1560, scale=1.15)
    place(f, a["pyramid"], 880, 1620, scale=0.9, flip=True)
    place(f, a["obelisk"], 560, 1500, scale=1.05)
    place(f, a["obelisk"], 120, 1380, scale=0.7)
    place(f, a["shard_a"], 960, 760 + 12 * math.sin(t * 0.8), scale=0.7, angle=12)
    place(f, a["shard_b"], 140, 900 + 10 * math.cos(t * 0.7), scale=0.6, angle=-8)
    # comet ribbon (pre-rendered layer)
    f.alpha_composite(a["ribbon"])
    u = ease_io(t / SHOT)
    x = -60 + u * (W + 120)
    y = 980 - 260 * math.sin(u * math.pi) + 40 * math.sin(u * 9.0 + 1.0)
    paste_glow(f, x, y - 120, 320, (150, 240, 255), 0.6)
    traveller(f, a["trav_walk"], x, y + 6, 430, t, sway=1.6)
    motes(f, SEED + 35, t)
    place_caption(f, a["captions"][4], t)
    return f


def shot6(a, t):
    """The Garden of Light: kneel, touch crystal, meet the familiar."""
    f = bg_frame(a, 5, t)
    place(f, a["moon_b"], 860, 300, scale=1.2)
    paste_glow(f, 540, 1500, 1000, (80, 200, 210), 0.35 + 0.15 * pulse(t, 2.6))
    place(f, a["crystal_pink"], 165, 1330, scale=1.05)
    place(f, a["crystal_cyan"], 920, 1300, scale=1.15)
    place(f, a["crystal_gold"], 600, 1560, scale=0.55)
    traveller(f, a["trav_kneel"], 420, 1660, 780, t, sway=0.7)
    hx, hy = 660, 1330
    paste_glow(f, hx, hy, 300, (150, 240, 255), 0.5 + 0.3 * pulse(t, 1.6))
    # familiar arrives
    appear = smooth(1.4, 3.0, t)
    if appear > 0:
        fy = 1060 + 22 * math.sin(t * 1.9)
        paste_glow(f, 770, fy, 330, (150, 240, 255), 0.45 * appear)
        place(f, a["familiar"], 770, fy, scale=1.05 * appear, alpha=appear)
    motes(f, SEED + 36, t, color=(170, 255, 230))
    place_caption(f, a["captions"][5], t)
    return f


def shot7(a, t):
    """The Great Sigil: climax — the wheel fills the sky, beams fall."""
    f = bg_frame(a, 6, t)
    cx, cy, r = 540, 690, 475
    prog = smooth(0.0, 2.2, t)
    paste_glow(f, cx, cy, 1300, (255, 200, 140), 0.4 * prog + 0.15 * pulse(t, 1.8))
    # light beams (pre-rendered, alpha follows the sigil's arrival)
    if prog > 0:
        place(f, a["beams"], W / 2, H / 2, alpha=prog)
    draw_sigil(f, cx, cy, r, progress=prog, rot=t * 6.0, width=7)
    for i in range(8):
        ang = math.radians(-t * 8 + i * 45)
        ox, oy = cx + 560 * math.cos(ang), cy + 560 * math.sin(ang)
        if 0 < ox < W and 0 < oy < H:
            place(f, a["shard_a"] if i % 2 else a["shard_b"], ox, oy,
                  scale=0.5, angle=math.degrees(ang) + 90)
    gx, gy = traveller(f, a["trav_front"], 450, 1720, 660, t)
    paste_glow(f, gx, gy, 220, (255, 230, 160), 0.6)
    fy = 1440 + 18 * math.sin(t * 2.1)
    paste_glow(f, 720, fy, 300, (150, 240, 255), 0.5)
    place(f, a["familiar"], 720, fy, scale=0.95)
    motes(f, SEED + 37, t, count=70, color=(255, 230, 170))
    place_caption(f, a["captions"][6], t)
    return f


def shot8(a, t):
    """Bookend: back on the platform, sigil in the sky, end card."""
    zoom = 0.05 * (1.0 - t / SHOT)
    f = bg_frame(a, 7, t, zoom=zoom)
    place(f, a["planet"], 770, 440, scale=1.05)
    draw_sigil(f, 770, 440, 310, progress=1.0, rot=t * 4.0, alpha=150, width=5)
    paste_glow(f, 770, 440, 900, (170, 120, 240), 0.35)
    place(f, a["platform"], 540, 1585, scale=1.02)
    gx, gy = traveller(f, a["trav_front"], 430, 1580, 980, t)
    paste_glow(f, gx, gy, 240, (150, 240, 255), 0.55 + 0.3 * pulse(t, 1.8))
    fy = 1150 + 20 * math.sin(t * 1.9)
    paste_glow(f, 780, fy, 300, (150, 240, 255), 0.45)
    place(f, a["familiar"], 780, fy, scale=1.0)
    motes(f, SEED + 38, t)
    alpha = smooth(0.8, 1.8, t)
    if alpha > 0:
        place(f, a["title"], 540, 1688 + int((1 - alpha) * 24), scale=0.92, alpha=alpha)
        place(f, a["end_sub"], 540, 1806, alpha=smooth(1.6, 2.6, t))
        place(f, a["end_sub2"], 540, 1872, alpha=smooth(2.0, 3.0, t))
    return f


SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]


# ------------------------------------------------------------------- audio

SR = 44100


def _midi_freq(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def _lowpass(x, cutoff):
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    gain = 1.0 / (1.0 + (freqs / cutoff) ** 2)
    return np.fft.irfft(spec * gain, len(x))


def synth_audio():
    """New Age synth pads + bell arpeggio, composed and rendered in code."""
    rng = random.Random(SEED + 99)
    total = int(SR * DUR)
    mix = np.zeros((total, 2), dtype=np.float64)
    # Am9 - Fmaj9 - Cmaj9 - Gadd9, eight seconds each, twice through
    chords = [
        [45, 52, 55, 59, 64],
        [41, 48, 52, 55, 59],
        [48, 52, 55, 59, 62],
        [43, 50, 55, 57, 62],
    ]
    chord_len = int(SR * 10)  # 8s + 2s overlap tail
    tt = np.arange(chord_len) / SR
    env = np.minimum(1.0, tt / 2.5) * np.minimum(1.0, (10.0 - tt) / 2.5)
    env = env * env * (3 - 2 * env)
    for ci in range(8):
        notes = chords[ci % 4]
        start = int(ci * 8 * SR)
        for ni, m in enumerate(notes):
            f = _midi_freq(m)
            for ch in range(2):
                detune = 1.0 + (0.0009 if ch == 0 else -0.0009) * (1 + ni * 0.3)
                voice = (
                    np.sin(2 * np.pi * f * detune * tt)
                    + 0.45 * np.sin(2 * np.pi * f * 2 * detune * tt + 0.4)
                    + 0.18 * np.sin(2 * np.pi * f * 3 * detune * tt + 1.1)
                )
                trem = 1.0 + 0.10 * np.sin(2 * np.pi * 0.13 * tt + ni)
                seg = _lowpass(voice * trem, 1400) * env * 0.055
                end = min(total, start + chord_len)
                mix[start:end, ch] += seg[: end - start]
        # sub root
        f0 = _midi_freq(notes[0] - 12)
        sub = np.sin(2 * np.pi * f0 * tt) * env * 0.05
        end = min(total, start + chord_len)
        mix[start:end, 0] += sub[: end - start]
        mix[start:end, 1] += sub[: end - start]
    # bell arpeggio on an A-minor pentatonic, denser at the climax
    scale = [69, 72, 74, 76, 79, 81, 84, 86]
    bell_len = int(SR * 1.6)
    bt = np.arange(bell_len) / SR
    decay = np.exp(-bt * 3.2)
    step = 0.5
    n_steps = int(DUR / step)
    for s in range(n_steps):
        t0 = s * step
        density = 0.42 if 48 <= t0 < 56 else 0.26
        if rng.random() > density:
            continue
        m = scale[rng.randrange(len(scale))]
        f = _midi_freq(m)
        bell = (np.sin(2 * np.pi * f * bt) + 0.35 * np.sin(2 * np.pi * f * 2.76 * bt)) * decay
        start = int(t0 * SR)
        end = min(total, start + bell_len)
        pan = (m - 69) / 17.0  # higher notes lean right
        gl = 0.10 * (1.0 - 0.4 * pan)
        gr = 0.10 * (0.6 + 0.4 * pan)
        mix[start:end, 0] += bell[: end - start] * gl
        mix[start:end, 1] += bell[: end - start] * gr
    # master: gentle fades + peak normalise
    fade_in = int(SR * 1.0)
    fade_out = int(SR * 2.0)
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    mix[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    peak = np.max(np.abs(mix))
    mix *= 0.89 / peak
    return (mix * 32767).astype(np.int16)


def write_wav(path, pcm):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


# -------------------------------------------------------------------- main


_PREV_CACHE = {}


def render_frame(a, frame_idx):
    t_global = frame_idx / FPS
    shot_idx = min(7, int(t_global // SHOT))
    t_local = t_global - shot_idx * SHOT
    frame = SHOTS[shot_idx](a, t_local)
    # 12-frame crossfade at each cut
    local_frame = frame_idx - shot_idx * int(SHOT * FPS)
    if shot_idx > 0 and local_frame < 12:
        prev = _PREV_CACHE.get(shot_idx)
        if prev is None:
            prev = SHOTS[shot_idx - 1](a, SHOT - 1.0 / FPS)
            _PREV_CACHE[shot_idx] = prev
        alpha = (local_frame + 1) / 12.0
        frame = Image.blend(prev, frame, alpha)
    return frame.convert("RGB")


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
    workdir = os.path.dirname(os.path.abspath(out_path))
    wav_path = os.path.join(workdir, "_score.wav")
    print("building assets...", flush=True)
    assets = build_assets()
    print("composing score...", flush=True)
    write_wav(wav_path, synth_audio())
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-", "-i", wav_path,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-threads", "1", "-g", "48",
        "-c:a", "aac", "-b:a", "160k", "-ar", str(SR),
        "-flags", "+bitexact", "-fflags", "+bitexact",
        "-movflags", "+faststart", "-shortest", out_path,
    ]
    print("rendering frames...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(NFRAMES):
            frame = render_frame(assets, i)
            proc.stdin.write(frame.tobytes())
            if i % 192 == 0:
                print(f"  frame {i}/{NFRAMES}", flush=True)
    finally:
        proc.stdin.close()
    proc.wait()
    os.remove(wav_path)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    print(os.path.abspath(out_path))


if __name__ == "__main__":
    main()
