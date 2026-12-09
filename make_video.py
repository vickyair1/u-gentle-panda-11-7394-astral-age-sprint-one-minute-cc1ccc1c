#!/usr/bin/env python3
"""Astral Age — One Minute of Star Magic (push-2300 rebuild).

Builds a 64-second vertical pilot for an 80s New Age space-magic series.
Four original airbrushed key paintings (assets/, generated for this entry)
are staged into eight shots: slow camera moves, drifting star motes, a
rotating sigil, a chrome city skyline, a garden of light crystals, an orb
familiar, and chrome title cards. A synth-pad score is composed in code.

Everything is deterministic: fixed seed, no clocks, no randomness at
render time. Running twice produces a byte-identical MP4.

Encode: x264 CRF 25 (single-threaded) so video.mp4 stays under the
25MB GitHub web-upload cap; visuals, shots, and audio are unchanged.

Usage: python3 make_video.py [output.mp4]
Needs: Pillow, numpy, ffmpeg on PATH.
"""

import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1080, 1920
FPS = 24
SHOT_SECONDS = 8
N_SHOTS = 8
TOTAL_FRAMES = FPS * SHOT_SECONDS * N_SHOTS
SEED = 20261209

SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# ---------------------------------------------------------------- assets


def load_asset(name):
    return Image.open(os.path.join(HERE, "assets", name)).convert("RGB")


def fit_canvas(img, flip=False, crop=None, grade=(1.0, 1.0), tint=None):
    """Return a 1296x2304 canvas (1.2x headroom for camera moves)."""
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if crop is not None:
        w, h = img.size
        box = (int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h))
        img = img.crop(box)
    canvas = img.resize((1296, 2304), Image.LANCZOS)
    sat, bright = grade
    if sat != 1.0:
        canvas = ImageEnhance.Color(canvas).enhance(sat)
    if bright != 1.0:
        canvas = ImageEnhance.Brightness(canvas).enhance(bright)
    if tint is not None:
        arr = np.asarray(canvas).astype(np.float32)
        tr, tg, tb, ta = tint
        arr[:, :, 0] = arr[:, :, 0] * (1 - ta) + tr * ta * (arr[:, :, 0] / 255.0) * 2
        arr[:, :, 1] = arr[:, :, 1] * (1 - ta) + tg * ta * (arr[:, :, 1] / 255.0) * 2
        arr[:, :, 2] = arr[:, :, 2] * (1 - ta) + tb * ta * (arr[:, :, 2] / 255.0) * 2
        canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return canvas


def light_beam(x0, y0, x1, y1, width=90):
    """Translucent gold beam between two points (staff to vortex)."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    dx, dy = x1 - x0, y1 - y0
    length = max(1.0, math.hypot(dx, dy))
    px, py = -dy / length * width, dx / length * width
    d.polygon([(x0 + px, y0 + py), (x0 - px, y0 - py), (x1, y1)],
              fill=(255, 215, 130, 70))
    d.line([(x0, y0), (x1, y1)], fill=(255, 240, 200, 200), width=6)
    d.ellipse([x1 - 60, y1 - 60, x1 + 60, y1 + 60], fill=(255, 240, 200, 120))
    return layer.filter(ImageFilter.GaussianBlur(6))


def garden_lights(rng, n=26):
    """Cluster of glowing light orbs drifting over the crystal garden."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(n):
        cx = int(rng.integers(40, W - 40))
        cy = int(rng.integers(1150, 1750))
        r = int(rng.integers(8, 30))
        hue = [(255, 230, 160), (160, 240, 255), (255, 180, 240)][int(rng.integers(0, 3))]
        d.ellipse([cx - r * 2, cy - r * 2, cx + r * 2, cy + r * 2], fill=hue + (36,))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=hue + (190,))
        d.ellipse([cx - r // 3, cy - r // 3, cx + r // 3, cy + r // 3],
                  fill=(255, 255, 255, 230))
    return layer.filter(ImageFilter.GaussianBlur(2))


def bloom(canvas, strength=0.35, radius=18):
    """Screen-blend a blurred bright pass for airbrushed glow."""
    arr = np.asarray(canvas).astype(np.float32)
    bright = np.clip(arr - 120.0, 0, None) * (255.0 / 135.0)
    glow = Image.fromarray(bright.astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius)
    )
    g = np.asarray(glow).astype(np.float32)
    out = 255.0 - (255.0 - arr) * (255.0 - g * strength) / 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- text


def chrome_text(text, size, spacing=6):
    """Render letterspaced text filled with a chrome gradient."""
    font = ImageFont.truetype(SERIF, size)
    widths = []
    total = 0
    for ch in text:
        b = font.getbbox(ch)
        w = (b[2] - b[0]) if ch != " " else size // 3
        widths.append(w)
        total += w + spacing
    total -= spacing
    mask = Image.new("L", (total + 8, size + 24), 0)
    d = ImageDraw.Draw(mask)
    x = 4
    for ch, w in zip(text, widths):
        if ch != " ":
            b = font.getbbox(ch)
            d.text((x - b[0], 6 - b[1]), ch, font=font, fill=255)
        x += w + spacing
    grad = np.zeros((mask.size[1], mask.size[0], 3), dtype=np.uint8)
    stops = [(0.0, (190, 240, 255)), (0.35, (255, 255, 255)),
             (0.55, (140, 170, 220)), (0.75, (255, 170, 230)),
             (1.0, (120, 90, 200))]
    for y in range(mask.size[1]):
        t = y / max(1, mask.size[1] - 1)
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t0 <= t <= t1:
                f = (t - t0) / (t1 - t0)
                grad[y, :, :] = [int(c0[k] + (c1[k] - c0[k]) * f) for k in range(3)]
                break
    out = Image.fromarray(grad)
    out.putalpha(mask)
    return out


def caption_layer(text, y, size=44):
    """Letterspaced caption on a soft dark band; returns RGBA layer."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    band = Image.new("RGBA", (W, 150), (8, 4, 24, 150))
    band = band.filter(ImageFilter.GaussianBlur(18))
    layer.paste(band, (0, y - 45), band)
    txt = chrome_text(text, size, spacing=10)
    layer.paste(txt, ((W - txt.size[0]) // 2, y), txt)
    d = ImageDraw.Draw(layer)
    cy = y + size // 2 + 4
    tw = txt.size[0]
    d.line([(W // 2 - tw // 2 - 90, cy), (W // 2 - tw // 2 - 24, cy)],
           fill=(255, 210, 120, 220), width=3)
    d.line([(W // 2 + tw // 2 + 24, cy), (W // 2 + tw // 2 + 90, cy)],
           fill=(255, 210, 120, 220), width=3)
    return layer


def title_block(lines, y_top):
    """Stack of (text, size, spacing) chrome lines centered."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    band = Image.new("RGBA", (W, 430), (6, 3, 20, 165))
    band = band.filter(ImageFilter.GaussianBlur(24))
    layer.paste(band, (0, y_top - 40), band)
    y = y_top
    for text, size, spacing in lines:
        txt = chrome_text(text, size, spacing=spacing)
        glow = txt.filter(ImageFilter.GaussianBlur(6))
        layer.paste(glow, ((W - txt.size[0]) // 2, y), glow)
        layer.paste(txt, ((W - txt.size[0]) // 2, y), txt)
        y += size + 34
    return layer


# ---------------------------------------------------------------- overlays


def chrome_city(rng):
    """Procedural chrome skyline with lit windows, bottom of frame."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x = -20
    while x < W + 20:
        bw = int(rng.integers(70, 170))
        bh = int(rng.integers(260, 620))
        top = H - bh
        grad = np.zeros((bh, bw, 3), dtype=np.uint8)
        for yy in range(bh):
            t = yy / bh
            grad[yy, :, :] = (int(12 + 22 * t), int(16 + 26 * t), int(38 + 44 * t))
        tower = Image.fromarray(grad).convert("RGBA")
        td = ImageDraw.Draw(tower)
        td.line([(0, 0), (bw, 0)], fill=(170, 235, 255, 255), width=3)
        td.line([(0, 0), (0, bh)], fill=(120, 200, 240, 160), width=2)
        td.line([(bw - 1, 0), (bw - 1, bh)], fill=(255, 170, 230, 140), width=2)
        for _ in range(bw * bh // 2600):
            wx = int(rng.integers(8, bw - 14))
            wy = int(rng.integers(14, bh - 20))
            c = [(255, 220, 150), (170, 240, 255), (255, 180, 240)][int(rng.integers(0, 3))]
            td.rectangle([wx, wy, wx + 6, wy + 9], fill=c + (255,))
        layer.paste(tower, (x, top), tower)
        if rng.random() < 0.5:
            d.line([(x + bw // 2, top), (x + bw // 2, top - int(rng.integers(40, 120)))],
                   fill=(190, 235, 255, 230), width=3)
        x += bw + int(rng.integers(4, 26))
    glow = layer.filter(ImageFilter.GaussianBlur(10))
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.paste(glow, (0, 0), glow)
    out.paste(layer, (0, 0), layer)
    return out


def crystal_garden(rng):
    """Glowing crystal clusters along the bottom edge."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x = -30
    while x < W + 30:
        cw = int(rng.integers(60, 150))
        ch = int(rng.integers(300, 640))
        base = H + 10
        tipx = x + cw // 2 + int(rng.integers(-14, 14))
        hue = [(120, 230, 255), (200, 160, 255), (140, 255, 220)][int(rng.integers(0, 3))]
        d.polygon([(x, base), (tipx, base - ch), (x + cw, base)],
                  fill=hue + (205,), outline=hue + (255,))
        d.polygon([(x + cw // 3, base), (tipx, base - ch), (x + cw // 2, base)],
                  fill=(255, 255, 255, 70))
        x += cw + int(rng.integers(6, 40))
    glow = layer.filter(ImageFilter.GaussianBlur(12))
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.paste(glow, (0, 0), glow)
    out.paste(layer, (0, 0), layer)
    return out


def orb_familiar(cx, cy, r=54):
    """Small glowing ringed orb with two eyes."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for rr, a in [(r * 2.2, 40), (r * 1.6, 70), (r * 1.25, 110)]:
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(120, 220, 255, a))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(150, 225, 255, 255),
              outline=(255, 255, 255, 255), width=3)
    d.ellipse([cx - r, cy - r // 3, cx + r, cy + r // 3],
              outline=(255, 215, 130, 255), width=5)
    d.ellipse([cx - 16, cy - 8, cx - 7, cy + 2], fill=(20, 30, 60, 230))
    d.ellipse([cx + 7, cy - 8, cx + 16, cy + 2], fill=(20, 30, 60, 230))
    d.ellipse([cx - 30, cy - 34, cx - 8, cy - 16], fill=(255, 255, 255, 200))
    return layer.filter(ImageFilter.GaussianBlur(1))


def sigil_rings(size=760):
    """Gold sigil: concentric rings, star polygon, glyph ticks. RGBA."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = size // 2
    gold = (255, 205, 105, 255)
    for r, wdt in [(c - 6, 5), (c - 46, 3), (int(c * 0.72), 4), (int(c * 0.45), 3)]:
        d.ellipse([c - r, c - r, c + r, c + r], outline=gold, width=wdt)
    pts = []
    for i in range(16):
        ang = i * math.pi / 8
        r = int(c * 0.72) if i % 2 == 0 else int(c * 0.45)
        pts.append((c + r * math.cos(ang), c + r * math.sin(ang)))
    d.polygon(pts, outline=gold, width=4)
    for i in range(24):
        ang = i * math.pi / 12
        r0, r1 = c - 46, c - 18
        d.line([(c + r0 * math.cos(ang), c + r0 * math.sin(ang)),
                (c + r1 * math.cos(ang), c + r1 * math.sin(ang))],
               fill=gold, width=3)
    d.polygon([(c, c - 70), (c + 44, c), (c, c + 70), (c - 44, c)],
              fill=(255, 240, 200, 255))
    glow = img.filter(ImageFilter.GaussianBlur(8))
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(glow, (0, 0), glow)
    out.paste(img, (0, 0), img)
    return out


# ---------------------------------------------------------------- shots

RING = None


def build_shots():
    global RING
    rng = np.random.default_rng(SEED)
    hero = load_asset("hero.jpg")
    road = load_asset("road.jpg")
    sigil = load_asset("sigil.jpg")
    gate = load_asset("gate.jpg")
    RING = sigil_rings()

    shots = []
    # 1 — opening: hero portrait + main title
    shots.append(dict(
        canvas=bloom(fit_canvas(hero)),
        overlay=title_block([("ASTRAL AGE", 118, 10),
                             ("ONE MINUTE OF STAR MAGIC", 40, 8)], 1560),
        move=(1.00, 1.07, 0, -18), ring=None))
    # 2 — the crystal road, traveller full-length and large
    shots.append(dict(
        canvas=bloom(fit_canvas(road)),
        overlay=caption_layer("THE CRYSTAL ROAD", 1700),
        move=(1.05, 1.00, -14, 10), ring=None))
    # 3 — first sigil drawn in the sky, ring slowly turning
    shots.append(dict(
        canvas=bloom(fit_canvas(sigil)),
        overlay=caption_layer("THE FIRST SIGIL", 1700),
        move=(1.00, 1.06, 12, -12), ring=(W // 2 + 120, 430, 0.55, 14)))
    # 4 — the star gate
    shots.append(dict(
        canvas=bloom(fit_canvas(gate)),
        overlay=caption_layer("THE STAR GATE", 1700),
        move=(1.06, 1.00, 0, 16), ring=None))
    # 5 — chrome city: road flipped, skyline in front
    city = chrome_city(rng)
    cap = caption_layer("THE CHROME CITY", 1290)
    city.alpha_composite(cap)
    shots.append(dict(
        canvas=bloom(fit_canvas(road, flip=True, crop=(0.10, 0.0, 0.92, 0.82),
                                grade=(1.10, 0.98), tint=(40, 90, 130, 0.10))),
        overlay=city,
        move=(1.00, 1.05, 16, -8), ring=None))
    # 6 — garden of light: close crop, crystal garden, orb familiar
    garden = crystal_garden(rng)
    garden.alpha_composite(garden_lights(rng))
    garden.alpha_composite(orb_familiar(830, 1180))
    garden.alpha_composite(caption_layer("THE GARDEN OF LIGHT", 1240))
    shots.append(dict(
        canvas=bloom(fit_canvas(sigil, crop=(0.0, 0.30, 0.78, 1.0),
                                grade=(1.05, 1.02), tint=(30, 110, 80, 0.08))),
        overlay=garden,
        move=(1.04, 1.00, -10, 12), ring=None))
    # 7 — the great sigil over the gate, rings turning, beam to the vortex
    great = light_beam(330, 1180, W // 2, 520)
    great.alpha_composite(caption_layer("THE GREAT SIGIL", 1700))
    shots.append(dict(
        canvas=bloom(fit_canvas(gate, crop=(0.06, 0.0, 0.94, 0.88),
                                grade=(1.08, 1.02), tint=(130, 80, 30, 0.10))),
        overlay=great,
        move=(1.00, 1.07, 0, -14), ring=(W // 2, 560, 0.85, -20)))
    # 8 — return: hero mirrored, orb familiar, end card
    end = orb_familiar(210, 1240)
    end.alpha_composite(title_block([("ASTRAL AGE", 104, 10),
                                     ("EPISODE ONE", 46, 12),
                                     ("THE STAR ROAD OPENS", 40, 8)], 1500))
    shots.append(dict(
        canvas=bloom(fit_canvas(hero, flip=True, grade=(1.04, 1.0),
                                tint=(120, 60, 90, 0.07))),
        overlay=end,
        move=(1.07, 1.00, -12, 10), ring=None))
    return shots


# ---------------------------------------------------------------- particles


class Motes:
    def __init__(self, n=90):
        rng = np.random.default_rng(SEED + 7)
        self.x = rng.uniform(0, W, n)
        self.y = rng.uniform(0, H, n)
        self.speed = rng.uniform(14, 46, n)
        self.size = rng.uniform(1.2, 3.4, n)
        self.phase = rng.uniform(0, math.tau, n)

    def draw(self, img, t):
        d = ImageDraw.Draw(img)
        for i in range(len(self.x)):
            y = (self.y[i] - self.speed[i] * t) % H
            x = self.x[i] + 14 * math.sin(t * 0.4 + self.phase[i])
            tw = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 2.2 + self.phase[i]))
            r = self.size[i]
            a = int(200 * tw)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 245, 220, a))
            if r > 2.6:
                d.line([(x - r * 3, y), (x + r * 3, y)], fill=(255, 245, 220, a // 2), width=1)
                d.line([(x, y - r * 3), (x, y + r * 3)], fill=(255, 245, 220, a // 2), width=1)


# ---------------------------------------------------------------- frames


def shot_frame(shot, local_t, motes, global_t):
    z0, z1, dx, dy = shot["move"]
    f = local_t / SHOT_SECONDS
    ease = f * f * (3 - 2 * f)
    zoom = z0 + (z1 - z0) * ease
    canvas = shot["canvas"]
    cw, ch = canvas.size
    vw, vh = W / zoom * 1.2, H / zoom * 1.2
    vw = min(vw, cw)
    vh = min(vh, ch)
    cx = cw / 2 + dx * ease * 1.2
    cy = ch / 2 + dy * ease * 1.2
    left = max(0, min(cw - vw, cx - vw / 2))
    top = max(0, min(ch - vh, cy - vh / 2))
    frame = canvas.crop((int(left), int(top), int(left + vw), int(top + vh)))
    frame = frame.resize((W, H), Image.LANCZOS).convert("RGBA")
    if shot["ring"] is not None:
        rcx, rcy, scale, speed = shot["ring"]
        ang = (local_t * speed) % 360
        ring = RING.rotate(ang, resample=Image.BICUBIC, expand=False)
        rs = int(ring.size[0] * scale)
        ring = ring.resize((rs, rs), Image.LANCZOS)
        pulse = 0.82 + 0.18 * math.sin(local_t * 1.4)
        alpha = ring.getchannel("A").point(lambda v: int(v * pulse))
        ring.putalpha(alpha)
        frame.paste(ring, (rcx - rs // 2, rcy - rs // 2), ring)
    fade = min(1.0, local_t / 0.9)
    overlay = shot["overlay"]
    if fade < 1.0:
        overlay = overlay.copy()
        overlay.putalpha(overlay.getchannel("A").point(lambda v: int(v * fade)))
    frame.alpha_composite(overlay)
    motes.draw(frame, global_t)
    return frame.convert("RGB")


def render_frames(shots, proc):
    motes = Motes()
    prev = None
    fade_len = 12
    for idx, shot in enumerate(shots):
        for fr in range(FPS * SHOT_SECONDS):
            local_t = fr / FPS
            global_t = (idx * FPS * SHOT_SECONDS + fr) / FPS
            frame = shot_frame(shot, local_t, motes, global_t)
            if prev is not None and fr < fade_len:
                a = (fr + 1) / (fade_len + 1)
                frame = Image.blend(prev, frame, a)
            proc.stdin.write(np.asarray(frame).tobytes())
            if fr == FPS * SHOT_SECONDS - 1:
                prev = frame
        print(f"shot {idx + 1}/{N_SHOTS} done", flush=True)


# ---------------------------------------------------------------- audio

SR = 44100


def synth_score():
    dur = SHOT_SECONDS * N_SHOTS
    n = SR * dur
    t = np.arange(n) / SR
    out = np.zeros((n, 2), dtype=np.float64)
    chords = [
        [110.0, 164.81, 261.63, 329.63, 493.88],   # Am9
        [87.31, 174.61, 261.63, 329.63, 440.0],    # Fmaj9
        [130.81, 196.0, 329.63, 493.88, 587.33],   # Cmaj9
        [98.0, 146.83, 293.66, 392.0, 440.0],      # Gadd9
    ]
    seg = dur // 4
    for ci, chord in enumerate(chords):
        s0, s1 = ci * seg * SR, (ci + 1) * seg * SR
        tt = t[s0:s1]
        env = np.minimum(1.0, np.minimum((tt - tt[0]) / 2.5, (tt[-1] - tt) / 2.5 + 0.4))
        pad = np.zeros(s1 - s0)
        for fi, f in enumerate(chord):
            for harm, amp in [(1, 0.16), (2, 0.05), (3, 0.02)]:
                pad += amp * np.sin(math.tau * f * harm * tt + fi * 0.7) * (
                    0.85 + 0.15 * np.sin(math.tau * 0.07 * tt + fi))
        out[s0:s1, 0] += pad * env
        out[s0:s1, 1] += pad * env
    rng = np.random.default_rng(SEED + 3)
    scale = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0, 1046.5]
    for k in range(48):
        start = int(rng.uniform(1.0, dur - 3.0) * SR)
        f = scale[int(rng.integers(0, len(scale)))]
        length = int(1.8 * SR)
        tt = np.arange(length) / SR
        bell = (np.sin(math.tau * f * tt) + 0.4 * np.sin(math.tau * f * 2.76 * tt)) * np.exp(-tt * 2.6)
        pan = rng.uniform(0.3, 0.7)
        out[start:start + length, 0] += bell * 0.10 * (1 - pan)
        out[start:start + length, 1] += bell * 0.10 * pan
    out *= 0.75 / max(1e-9, np.max(np.abs(out)))
    return (out * 32767).astype(np.int16)


def write_wav(path):
    data = synth_score()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(data.tobytes())


# ---------------------------------------------------------------- main


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "video.mp4")
    shots = build_shots()
    wav_path = os.path.join(HERE, "_score.wav")
    write_wav(wav_path)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-preset", "fast", "-crf", "25",
        "-threads", "1", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
        "-t", str(SHOT_SECONDS * N_SHOTS),
        "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    render_frames(shots, proc)
    proc.stdin.close()
    rc = proc.wait()
    os.remove(wav_path)
    if rc != 0:
        raise SystemExit(f"ffmpeg failed with code {rc}")
    print(out_path)


if __name__ == "__main__":
    main()
