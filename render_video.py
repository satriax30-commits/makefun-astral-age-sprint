#!/usr/bin/env python3
"""
ASTRAL AGE — One Minute of Star Magic
Render program for the make.fun bounty
u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c

Makes, from nothing but code:
  video.mp4    — 60 s vertical MP4 (720x1280, 24 fps, H.264 + AAC synth pads)
  keyframes.jpg — the judge's sheet: 8 stills, exact ffmpeg commands from RULES.txt
  audio.wav    — intermediate synth-pad soundtrack (numpy, fully original)

Everything is drawn/synthesised by this file: original characters, original
visuals, original audio. No borrowed clips, art, music, logos or characters.
Deterministic: every random choice comes from random.Random(SEED).

Structure: 8 shots x 7.5 s. The judge takes stills at t = 3.75, 11.25, 18.75,
26.25, 33.75, 41.25, 48.75, 56.25 s — exactly the middle of each shot, so
every still is a different, fully-played shot. The hooded traveller meets the
viewer in shot 1 and returns in shot 8, same ridge, same framing.

Run on the builder's machine (needs Pillow, numpy, ffmpeg):
    python3 render_video.py            # full 60 s render + audio + sheet
    python3 render_video.py --stills   # only the 8 midpoint frames as PNG
"""
import math
import os
import random
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

SEED = 20261207
W, H = 720, 1280          # vertical frame
OW, OH = 760, 1350        # overscan background (room for pan / zoom)
FPS = 24
DUR = 60.0
N_SHOTS = 8
SHOT_LEN = DUR / N_SHOTS  # 7.5 s
N_FRAMES = int(DUR * FPS)  # 1440

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(OUT_DIR, "video.mp4")
AUDIO = os.path.join(OUT_DIR, "audio.wav")
SHEET = os.path.join(OUT_DIR, "keyframes.jpg")

# ---------------------------------------------------------------- palette
# 80s New Age: deep indigo skies, magenta / teal nebulae, chrome silver,
# glowing cyan + gold sigils. One accent pair per shot so the pilot travels.
SKY = [  # (top, mid, bottom) per shot
    ((16, 8, 48), (74, 18, 96), (16, 90, 110)),
    ((10, 12, 54), (30, 30, 110), (90, 20, 110)),
    ((24, 8, 52), (80, 24, 90), (120, 80, 20)),
    ((8, 40, 60), (20, 90, 100), (110, 70, 30)),
    ((40, 14, 60), (120, 40, 90), (30, 110, 90)),
    ((20, 8, 60), (70, 20, 110), (140, 90, 30)),
    ((14, 10, 56), (90, 30, 100), (30, 100, 110)),
    ((16, 8, 48), (74, 18, 96), (16, 90, 110)),
]
NEBULA = [  # (colour, x, y, radius, strength) blobs per shot
    [((255, 60, 160), 0.25, 0.30, 0.55, 0.55), ((40, 220, 220), 0.80, 0.55, 0.50, 0.45), ((255, 200, 90), 0.60, 0.12, 0.30, 0.30)],
    [((60, 120, 255), 0.30, 0.25, 0.55, 0.55), ((255, 60, 180), 0.75, 0.60, 0.50, 0.45), ((80, 240, 200), 0.55, 0.10, 0.30, 0.30)],
    [((255, 170, 60), 0.70, 0.30, 0.55, 0.55), ((140, 80, 255), 0.20, 0.60, 0.50, 0.45), ((60, 220, 220), 0.50, 0.12, 0.30, 0.30)],
    [((40, 220, 200), 0.25, 0.30, 0.55, 0.55), ((255, 200, 80), 0.75, 0.55, 0.50, 0.45), ((150, 90, 255), 0.55, 0.12, 0.30, 0.30)],
    [((255, 120, 150), 0.30, 0.30, 0.55, 0.55), ((255, 210, 90), 0.75, 0.55, 0.50, 0.45), ((90, 230, 170), 0.55, 0.12, 0.30, 0.30)],
    [((150, 90, 255), 0.25, 0.30, 0.55, 0.55), ((60, 220, 230), 0.80, 0.55, 0.50, 0.45), ((255, 190, 70), 0.60, 0.12, 0.30, 0.30)],
    [((255, 70, 170), 0.70, 0.30, 0.55, 0.55), ((90, 140, 255), 0.20, 0.60, 0.50, 0.45), ((255, 200, 90), 0.50, 0.12, 0.30, 0.30)],
    [((255, 60, 160), 0.25, 0.30, 0.55, 0.55), ((40, 220, 220), 0.80, 0.55, 0.50, 0.45), ((255, 200, 90), 0.60, 0.12, 0.30, 0.30)],
]
GLOW_CYAN = (90, 240, 255)
GLOW_GOLD = (255, 205, 100)
GLOW_MAGENTA = (255, 90, 190)
CHROME_HI = (245, 248, 255)
CHROME_MID = (170, 185, 210)
CHROME_LO = (70, 82, 110)
CLOAK = (24, 18, 52)
CLOAK_EDGE = (52, 44, 96)

rng = random.Random(SEED)


# ---------------------------------------------------------------- helpers
def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v, lo=0, hi=255):
    return max(lo, min(hi, int(v)))


def vgrad(w, h, top, mid, bot):
    """Vertical three-stop gradient as an RGB numpy array."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float64)
    arr = np.zeros((h, w, 3), dtype=np.float64)
    for c in range(3):
        upper = np.where(ys < 0.5, lerp(top[c], mid[c], ys * 2),
                         lerp(mid[c], bot[c], (ys - 0.5) * 2))
        arr[:, :, c] = upper[:, None]
    return arr


def add_blob(arr, colour, cx, cy, rad, strength):
    """Add a soft radial colour blob (cx, cy, rad in fractions of size)."""
    h, w = arr.shape[0], arr.shape[1]
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx - cx * w) / (rad * w)
    dy = (yy - cy * h) / (rad * h)
    d2 = dx * dx + dy * dy
    fall = np.exp(-d2 * 2.2) * strength
    for c in range(3):
        arr[:, :, c] += fall * colour[c]
    return arr


def make_stars(w, h, n, seed):
    """Deterministic star list: (x, y, r, base_brightness, phase, colour)."""
    r = random.Random(seed)
    stars = []
    for _ in range(n):
        x = r.uniform(0, w)
        y = r.uniform(0, h * 0.72)
        rad = r.choice([0.8, 1.0, 1.2, 1.6, 2.2])
        bright = r.uniform(0.45, 1.0)
        phase = r.uniform(0, 6.283)
        col = r.choice([(255, 255, 255), (255, 255, 255), (200, 230, 255),
                        (255, 220, 180)])
        stars.append((x, y, rad, bright, phase, col))
    return stars


def draw_stars(draw, stars, t, horizon=0.72):
    """Twinkling star field on a PIL draw context."""
    for (x, y, rad, bright, phase, col) in stars:
        b = bright * (0.65 + 0.35 * math.sin(t * 1.7 + phase))
        if b < 0.25:
            continue
        c = tuple(clamp(v * b) for v in col)
        if rad >= 1.6:
            draw.line([x - rad * 2.2, y, x + rad * 2.2, y], fill=c, width=1)
            draw.line([x, y - rad * 2.2, x, y + rad * 2.2], fill=c, width=1)
        draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=c)


def screen(base, layer):
    """Screen-blend a glow layer onto the base image."""
    return ImageChops.screen(base, layer)


class Glow:
    """Draw glow shapes at half res, blur, upscale, screen onto the frame."""

    def __init__(self, w=W, h=H):
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w // 2, h // 2), (0, 0, 0))
        self.d = ImageDraw.Draw(self.img)

    def dot(self, x, y, r, colour, core=0.55):
        """Soft radial halo: concentric rings fading out (no hard disc)."""
        sx, sy, sr = x / 2, y / 2, max(1.0, r / 2)
        steps = 5
        for k in range(steps, 0, -1):
            f = k / steps
            rr = sr * f
            dim = tuple(int(v * (0.28 + 0.72 * (1 - f))) for v in colour)
            self.d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=dim)
        cr = sr * core * 0.5
        self.d.ellipse([sx - cr, sy - cr, sx + cr, sy + cr],
                       fill=tuple(min(255, v + 60) for v in colour))

    def line(self, p0, p1, colour, width=3):
        self.d.line([(p0[0] / 2, p0[1] / 2), (p1[0] / 2, p1[1] / 2)],
                    fill=colour, width=max(1, width // 2))

    def ring(self, cx, cy, r, colour, width=3):
        self.d.ellipse([cx / 2 - r / 2, cy / 2 - r / 2,
                        cx / 2 + r / 2, cy / 2 + r / 2],
                       outline=colour, width=max(1, width // 2))

    def apply(self, base, blur=9):
        g = self.img.filter(ImageFilter.GaussianBlur(blur))
        g = g.resize((self.w, self.h), Image.BILINEAR)
        return screen(base, g)


def chrome_poly(base, points, direction="v"):
    """Fill a polygon with a chrome gradient (bright band + dark band)."""
    w, h = base.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    span = (y1 - y0) if direction == "v" else (x1 - x0)
    span = max(span, 1)
    grad = np.zeros((max(1, y1 - y0 + 1), max(1, x1 - x0 + 1), 3))
    stops = [(0.0, CHROME_LO), (0.28, CHROME_HI), (0.45, CHROME_MID),
             (0.62, CHROME_HI), (0.80, CHROME_LO), (1.0, CHROME_MID)]
    for i in range(grad.shape[0] if direction == "v" else grad.shape[1]):
        t = i / span
        for s in range(len(stops) - 1):
            t0, c0 = stops[s]
            t1, c1 = stops[s + 1]
            if t0 <= t <= t1:
                f = (t - t0) / max(t1 - t0, 1e-6)
                col = tuple(lerp(c0[k], c1[k], f) for k in range(3))
                break
        else:
            col = stops[-1][1]
        if direction == "v":
            grad[i, :, :] = col
        else:
            grad[:, i, :] = col
    gimg = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8))
    tmp = Image.new("RGB", (w, h), (0, 0, 0))
    tmp.paste(gimg, (x0, y0))
    base.paste(tmp, (0, 0), mask)
    return base


def sigil(draw, glow, cx, cy, r, t, colour=GLOW_CYAN, spokes=12, spin=0.0):
    """A glowing circular sigil: rings, spokes, tick marks, centre star."""
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=3)
    draw.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72],
                 outline=colour, width=2)
    for i in range(spokes):
        a = spin + i * (2 * math.pi / spokes)
        x0 = cx + math.cos(a) * r * 0.72
        y0 = cy + math.sin(a) * r * 0.72
        x1 = cx + math.cos(a) * r
        y1 = cy + math.sin(a) * r
        draw.line([x0, y0, x1, y1], fill=colour, width=2)
    # four-point centre star
    for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
        x1 = cx + math.cos(a) * r * 0.42
        y1 = cy + math.sin(a) * r * 0.42
        draw.line([cx, cy, x1, y1], fill=colour, width=3)
    draw.ellipse([cx - r * 0.14, cy - r * 0.14, cx + r * 0.14, cy + r * 0.14],
                 fill=colour)
    glow.dot(cx, cy, r * 0.55, colour)


def draw_planet(img, glow, cx, cy, r, t):
    """Ringed planet with 80s slat stripes (upper sky anchor)."""
    d = ImageDraw.Draw(img)
    # back half of the ring (upper arc, hidden behind the body later)
    d.arc([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
          180, 360, fill=(220, 200, 255), width=5)
    # body on its own layer, clipped to a clean circle
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for i, band in enumerate([(255, 170, 120), (255, 120, 160), (140, 90, 220),
                              (255, 200, 140), (90, 60, 160)]):
        y0 = cy - r + i * (2 * r / 5)
        y1 = cy - r + (i + 1) * (2 * r / 5)
        ld.ellipse([cx - r, y0, cx + r, y1], fill=band)
    # slat gaps (synthwave cut lines)
    for i in range(5):
        y = cy - r + (i + 0.5) * (2 * r / 5)
        ld.line([cx - r, y, cx + r, y], fill=(20, 10, 50), width=3)
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    img.paste(layer, (0, 0), mask)
    # front half of the ring (lower arc, crossing the body)
    d.arc([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
          0, 180, fill=(240, 225, 255), width=4)
    glow.dot(cx, cy, r * 0.9, (255, 150, 180))


def draw_comet(draw, glow, x0, y0, x1, y1, t):
    """Bright head + fading tail."""
    glow.dot(x1, y1, 46, (255, 240, 200))
    draw.line([x0, y0, x1, y1], fill=(255, 240, 200), width=4)
    draw.line([x0, y0, x1, y1], fill=(255, 255, 255), width=2)
    draw.ellipse([x1 - 7, y1 - 7, x1 + 7, y1 + 7], fill=(255, 255, 255))


def draw_traveller(draw, glow, cx, base_y, s, t, facing="back",
                   arm=False, kneel=False):
    """The hooded traveller — one locked design, every shot.

    Dark indigo cloak, hood peak, face in shadow, cyan eye-glint when facing
    camera, gold sigil disc on the chest, cyan rim light on one edge.
    s = scale (1.0 ~ 340 px tall). base_y = hem line.
    """
    hgt = 340 * s
    top = base_y - hgt
    sh_w = 74 * s          # shoulder half-width
    hem_w = 108 * s        # hem half-width
    bob = math.sin(t * 2.2) * 3 * s
    top += bob
    base_y += bob
    # cloak body
    cloak = [(cx - sh_w, top + 92 * s), (cx - hem_w * 0.92, base_y - 6 * s),
             (cx - hem_w, base_y), (cx + hem_w, base_y),
             (cx + hem_w * 0.92, base_y - 6 * s), (cx + sh_w, top + 92 * s)]
    draw.polygon(cloak, fill=CLOAK)
    # cloak folds
    for f in (-0.55, -0.18, 0.22, 0.58):
        x0 = cx + f * hem_w
        draw.line([cx + f * sh_w * 0.8, top + 100 * s, x0, base_y - 4 * s],
                  fill=(36, 28, 70), width=max(1, int(2 * s)))
    # hood: rounded peak + shoulders
    hood = [(cx, top - 6 * s),
            (cx - 46 * s, top + 52 * s), (cx - 40 * s, top + 96 * s),
            (cx + 40 * s, top + 96 * s), (cx + 46 * s, top + 52 * s)]
    draw.polygon(hood, fill=(30, 22, 62))
    draw.ellipse([cx - 44 * s, top + 6 * s, cx + 44 * s, top + 88 * s],
                 fill=(30, 22, 62))
    # face shadow
    fx0, fy0 = cx - 26 * s, top + 30 * s
    fx1, fy1 = cx + 26 * s, top + 76 * s
    draw.ellipse([fx0, fy0, fx1, fy1], fill=(8, 6, 20))
    if facing == "front":
        ey = top + 52 * s
        for ex in (cx - 10 * s, cx + 10 * s):
            draw.ellipse([ex - 3.5 * s, ey - 3.5 * s, ex + 3.5 * s, ey + 3.5 * s],
                         fill=GLOW_CYAN)
            glow.dot(ex, ey, 16 * s, GLOW_CYAN)
    # back emblem (facing away) or chest sigil (facing camera): the same
    # glowing mark, worn where the viewer can see it.
    sig_cy = top + 128 * s
    if facing == "back":
        draw.ellipse([cx - 18 * s, sig_cy - 18 * s, cx + 18 * s, sig_cy + 18 * s],
                     outline=GLOW_GOLD, width=max(2, int(2.5 * s)))
        for k in range(8):
            a = k * math.pi / 4
            x1 = cx + math.cos(a) * 18 * s
            y1 = sig_cy + math.sin(a) * 18 * s
            x0 = cx + math.cos(a) * 11 * s
            y0 = sig_cy + math.sin(a) * 11 * s
            draw.line([x0, y0, x1, y1], fill=GLOW_GOLD,
                      width=max(1, int(2 * s)))
        draw.ellipse([cx - 4 * s, sig_cy - 4 * s, cx + 4 * s, sig_cy + 4 * s],
                     fill=GLOW_GOLD)
    else:
        draw.ellipse([cx - 13 * s, sig_cy - 13 * s, cx + 13 * s, sig_cy + 13 * s],
                     outline=GLOW_GOLD, width=max(2, int(2.5 * s)))
        draw.line([cx - 8 * s, sig_cy, cx + 8 * s, sig_cy], fill=GLOW_GOLD,
                  width=max(1, int(2 * s)))
        draw.line([cx, sig_cy - 8 * s, cx, sig_cy + 8 * s], fill=GLOW_GOLD,
                  width=max(1, int(2 * s)))
    glow.dot(cx, sig_cy, 34 * s, GLOW_GOLD)
    # rim light, cyan on the left edge, magenta on the right
    draw.line([cx - sh_w, top + 92 * s, cx - hem_w * 0.92, base_y - 6 * s],
              fill=(120, 230, 255), width=max(1, int(2.5 * s)))
    draw.line([cx + sh_w, top + 92 * s, cx + hem_w * 0.92, base_y - 6 * s],
              fill=(255, 110, 200), width=max(1, int(2 * s)))
    draw.line([cx - 46 * s, top + 52 * s, cx - 40 * s, top + 96 * s],
              fill=(120, 230, 255), width=max(1, int(2 * s)))
    # raised arm (shot 3: reaching for the pyramid)
    hand = None
    if arm:
        ax0, ay0 = cx + 34 * s, top + 118 * s
        ax1, ay1 = cx + 118 * s, top + 62 * s
        draw.line([ax0, ay0, ax1, ay1], fill=CLOAK, width=max(6, int(16 * s)))
        draw.ellipse([ax1 - 9 * s, ay1 - 9 * s, ax1 + 9 * s, ay1 + 9 * s],
                     fill=(200, 180, 220))
        glow.dot(ax1, ay1, 30 * s, GLOW_CYAN)
        hand = (ax1, ay1)
    return top, hand


def grid_floor(draw, horizon, y_bottom, colour=(255, 90, 190), alpha=110):
    """80s perspective grid floor, converging to the horizon."""
    cx = W // 2
    for i in range(-9, 10):
        x_bot = cx + i * 130
        x_top = cx + i * 16
        draw.line([x_top, horizon, x_bot, y_bottom], fill=colour, width=2)
    y = horizon
    gap = 14
    while y < y_bottom:
        draw.line([0, y, W, y], fill=colour, width=2)
        y += gap
        gap = int(gap * 1.32) + 2

# ---------------------------------------------------------------- backgrounds
_STARS = {s: make_stars(OW, OH, 170, 1000 + s) for s in range(N_SHOTS)}


def base_sky(shot):
    top, mid, bot = SKY[shot]
    arr = vgrad(OW, OH, top, mid, bot)
    for (col, cx, cy, rad, st) in NEBULA[shot]:
        add_blob(arr, col, cx, cy, rad, st)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def build_bg(shot):
    """Static per-shot background at overscan size (sky + architecture)."""
    bg = base_sky(shot)
    d = ImageDraw.Draw(bg)
    if shot in (0, 7):
        # chrome ridge silhouette across the lower third
        pts = [(0, OH), (0, 1010), (90, 960), (190, 1000), (300, 930),
               (420, 985), (540, 940), (650, 995), (760, 955), (760, OH)]
        d.polygon(pts, fill=(12, 10, 34))
        for i in range(len(pts) - 2):
            d.line([pts[i + 1], pts[i + 2]], fill=(255, 90, 190), width=3)
    elif shot == 1:
        # dark ground + perspective grid
        ground = vgrad(OW, OH, (14, 10, 40), (10, 8, 30), (6, 4, 18))
        gimg = Image.fromarray(np.clip(ground, 0, 255).astype(np.uint8))
        bg.paste(gimg, (0, 640))
        d = ImageDraw.Draw(bg)
        grid_floor(d, 640, OH, colour=(255, 90, 190))
        # floating chrome monoliths
        chrome_poly(bg, [(30, 300), (190, 300), (110, 760)], "v")
        chrome_poly(bg, [(570, 340), (710, 340), (640, 700)], "v")
        chrome_poly(bg, [(540, 180), (620, 180), (580, 420)], "v")
    elif shot == 2:
        # giant floating chrome pyramid, centre
        chrome_poly(bg, [(380, 300), (180, 860), (580, 860)], "v")
        chrome_poly(bg, [(380, 300), (380, 860), (580, 860)], "v")
        d.line([380, 300, 180, 860], fill=CHROME_HI, width=4)
        d.line([380, 300, 580, 860], fill=CHROME_HI, width=4)
    elif shot == 3:
        # star-gate pillars + lintel
        chrome_poly(bg, [(150, 300), (210, 300), (210, 1080), (150, 1080)], "v")
        chrome_poly(bg, [(550, 300), (610, 300), (610, 1080), (550, 1080)], "v")
        d.arc([150, 180, 610, 560], 180, 360, fill=CHROME_HI, width=10)
        d.arc([150, 180, 610, 560], 180, 360, fill=CHROME_MID, width=22)
    elif shot == 4:
        # crystal garden: tall pastel triangles
        for (x, wdt, hgt, col) in [(90, 120, 520, (120, 230, 200)),
                                    (250, 150, 680, (150, 220, 255)),
                                    (470, 130, 580, (255, 200, 160)),
                                    (620, 110, 460, (200, 160, 255))]:
            d.polygon([(x, 1080), (x + wdt // 2, 1080 - hgt),
                       (x + wdt, 1080)], fill=col)
            d.line([(x + wdt // 2, 1080 - hgt), (x + wdt // 2, 1080)],
                   fill=(255, 255, 255), width=2)
    elif shot == 5:
        pass  # mandala is drawn per frame; sky only
    elif shot == 6:
        pass  # soft sky only; traveller + star carry it
    return bg


_BGS = {}


def get_bg(shot):
    if shot not in _BGS:
        _BGS[shot] = build_bg(shot)
    return _BGS[shot]


def camera(bg, u, z0=1.0, z1=1.05, dx0=-14, dx1=14, dy0=-20, dy1=20):
    """Slow push-in + drift: crop an overscan window, resize to frame."""
    z = lerp(z0, z1, u)
    ww, hh = W / z, H / z
    x = (OW - ww) / 2 + lerp(dx0, dx1, u)
    y = (OH - hh) / 2 + lerp(dy0, dy1, u)
    x = max(0, min(OW - ww, x))
    y = max(0, min(OH - hh, y))
    return bg.crop((int(x), int(y), int(x + ww), int(y + hh))).resize(
        (W, H), Image.LANCZOS)


def frame(shot, u, t):
    """One frame: u = 0..1 through the shot, t = global seconds."""
    bg = get_bg(7 if shot == 7 else shot)
    img = camera(bg, u)
    d = ImageDraw.Draw(img, "RGBA")
    glow = Glow()
    stars = _STARS[shot]
    # star field twinkle (skip where the ground/architecture sits: horizon cut)
    draw_stars(d, stars, t)
    if shot == 0:
        draw_planet(img, glow, 540, 250, 130, t)
        cx0, cy0 = 60, 420
        cx1 = lerp(60, 660, u)
        cy1 = lerp(420, 180, u)
        draw_comet(d, glow, cx0, cy0, cx1, cy1, t)
        draw_traveller(d, glow, 360, 1010, 1.08, t, facing="back")
        glow.dot(360, 760, 60, GLOW_CYAN)
    elif shot == 1:
        # floor sigils ignite as the traveller passes
        for i, fx in enumerate((180, 360, 540)):
            pulse = 0.5 + 0.5 * math.sin(t * 2.0 + i * 2.1)
            if pulse > 0.35:
                sigil(d, glow, fx, 1080, 52, t, GLOW_CYAN, spokes=8,
                      spin=t * 0.4 + i)
        bob = math.sin(t * 4.4) * 5
        draw_traveller(d, glow, 360 + int(40 * math.sin(t * 0.9)), 1080 + bob,
                       1.05, t, facing="back")
    elif shot == 2:
        # sigil ring spins around the pyramid; sparkles rise
        sigil(d, glow, 380, 620, 210, t, GLOW_GOLD, spokes=16, spin=t * 0.5)
        draw_traveller(d, glow, 200, 1080, 1.15, t, facing="back", arm=True)
        sr = random.Random(77)
        for i in range(26):
            sx = sr.uniform(180, 580)
            sy = sr.uniform(300, 1000)
            ph = sr.uniform(0, 6.28)
            b = 0.5 + 0.5 * math.sin(t * 3 + ph)
            if b > 0.4:
                d.ellipse([sx - 2, sy - 2, sx + 2, sy + 2],
                          fill=(255, 240, 190))
    elif shot == 3:
        # portal swirl inside the gate
        for k in range(5):
            rr = 150 - k * 24
            a0 = t * (0.9 - k * 0.12)
            a1 = a0 + 4.2
            d.arc([380 - rr, 640 - rr * 1.25, 380 + rr, 640 + rr * 1.25],
                  math.degrees(a0) % 360, math.degrees(a1) % 360,
                  fill=GLOW_CYAN if k % 2 == 0 else GLOW_GOLD, width=6)
        glow.dot(380, 640, 260, (90, 200, 230))
        draw_traveller(d, glow, 380, 1090, 0.85, t, facing="back")
    elif shot == 4:
        # floating orbs bob + glow; traveller walks the garden
        for i, (ox, oy, oc) in enumerate([(150, 420, GLOW_CYAN),
                                          (590, 360, GLOW_GOLD),
                                          (380, 300, GLOW_MAGENTA)]):
            yy = oy + math.sin(t * 1.3 + i * 2.0) * 18
            d.ellipse([ox - 20, yy - 20, ox + 20, yy + 20], fill=oc)
            d.ellipse([ox - 8, yy - 11, ox + 3, yy + 1], fill=(255, 255, 255))
            glow.dot(ox, yy, 46, oc)
        draw_traveller(d, glow, 360 + int(30 * math.sin(t * 0.8)), 1080,
                       0.75, t, facing="back")
        # crystal tip glints
        for (tx, ty) in [(150, 560), (325, 400), (535, 500), (675, 620)]:
            if math.sin(t * 2.5 + tx) > 0.3:
                glow.dot(tx, ty, 46, (255, 255, 255))
    elif shot == 5:
        # the great mandala: rotating outer glyph ring, pulsing inner rings
        cx, cy, r = 360, 430, 330
        glow.dot(cx, cy, r * 0.8, GLOW_GOLD)
        sigil(d, glow, cx, cy, r, t, GLOW_GOLD, spokes=24, spin=t * 0.25)
        sigil(d, glow, cx, cy, r * 0.55, t, GLOW_CYAN, spokes=12,
              spin=-t * 0.4)
        # light beams down to the traveller
        for bx in (300, 360, 420):
            d.line([bx, cy + r * 0.6, bx + 12, 1090],
                   fill=(255, 220, 140), width=5)
        _, hand = draw_traveller(d, glow, 360, 1090, 1.05, t,
                                 facing="back", arm=True)
        # a star descends from the mandala into the raised hand: the
        # palm-star of shot 7 is earned here, not conjured there.
        if hand:
            hx, hy = hand
            for a in range(0, 360, 90):
                ar = math.radians(a + t * 30)
                x1 = hx + math.cos(ar) * 34
                y1 = hy + math.sin(ar) * 34
                d.line([hx, hy, x1, y1], fill=(255, 240, 190), width=3)
            d.ellipse([hx - 12, hy - 12, hx + 12, hy + 12],
                      fill=(255, 250, 220))
            glow.dot(hx, hy, 80, (255, 230, 150))
    elif shot == 6:
        # medium close: the traveller, facing us, a star in the palm
        glow.dot(360, 480, 220, (150, 110, 255))
        draw_traveller(d, glow, 360, 1120, 1.85, t, facing="front")
        # open palm + star, lower right of frame
        px, py = 480, 980
        d.ellipse([px - 46, py - 20, px + 46, py + 20], fill=(220, 200, 240))
        for a in range(0, 360, 45):
            ar = math.radians(a + t * 20)
            x1 = px + math.cos(ar) * 66
            y1 = py + math.sin(ar) * 66
            d.line([px, py, x1, y1], fill=(255, 240, 190), width=4)
        d.ellipse([px - 26, py - 26, px + 26, py + 26], fill=(255, 250, 220))
        glow.dot(px, py, 90, (255, 230, 150))
    elif shot == 7:
        draw_planet(img, glow, 540, 250, 130, t)
        cx0, cy0 = 660, 420
        cx1 = lerp(660, 60, u)
        cy1 = lerp(420, 180, u)
        draw_comet(d, glow, cx0, cy0, cx1, cy1, t)
        draw_traveller(d, glow, 360, 1010, 1.08, t, facing="front")
        glow.dot(360, 760, 70, GLOW_GOLD)
    return glow.apply(img)

# ---------------------------------------------------------------- audio
SR = 44100
# One chord per shot (7.5 s each): Am9 Fmaj7 Cmaj7 G6 Em7 Dm9 Fmaj7 Am9
CHORDS = [
    [110.00, 130.81, 164.81, 196.00, 246.94],   # Am9
    [87.31, 110.00, 130.81, 164.81],           # Fmaj7
    [130.81, 164.81, 196.00, 246.94],          # Cmaj7
    [98.00, 123.47, 146.83, 164.81],           # G6
    [82.41, 98.00, 123.47, 146.83],            # Em7
    [146.83, 174.61, 220.00, 261.63, 329.63],  # Dm9
    [87.31, 110.00, 130.81, 164.81],           # Fmaj7
    [110.00, 130.81, 164.81, 196.00, 246.94],  # Am9
]
PENTA = [220.00, 261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33]


def _tone(freqs, n, gain=1.0):
    """Detuned pad tone: sine + soft harmonics, two oscillators +/-3 cents."""
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for f in freqs:
        for det in (1.0017, 0.9983):
            ph = 2 * np.pi * f * det * t
            sig += (np.sin(ph) + 0.30 * np.sin(2 * ph)
                    + 0.12 * np.sin(3 * ph))
    return sig * gain / max(1, len(freqs))


def _lowpass(x, alpha=0.06):
    y = np.zeros_like(x)
    acc = 0.0
    for i, v in enumerate(x):
        acc += alpha * (v - acc)
        y[i] = acc
    return y


def make_audio():
    n_total = int(DUR * SR)
    mix_l = np.zeros(n_total, dtype=np.float64)
    mix_r = np.zeros(n_total, dtype=np.float64)
    seg = int(SHOT_LEN * SR)
    # pads + sub bass, one chord per shot, 1.5 s crossfades
    for s, freqs in enumerate(CHORDS):
        start = s * seg
        end = min(n_total, start + seg + int(1.5 * SR))
        n = end - start
        pad = _tone(freqs, n, gain=0.16)
        pad = _lowpass(pad)
        env = np.ones(n)
        a = int(1.2 * SR)
        env[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
        r = int(1.5 * SR)
        env[-r:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(r) / r)
        mix_l[start:end] += pad * env
        mix_r[start:end] += pad * env
        sub = np.sin(2 * np.pi * (freqs[0] / 2) * np.arange(n) / SR) * 0.10
        mix_l[start:end] += sub * env
        mix_r[start:end] += sub * env
    # arpeggio plucks: pentatonic walk, alternating L/R, every 0.5 s
    arp_idx = 0
    step = 0
    while True:
        t0 = int(step * 0.5 * SR)
        if t0 >= n_total:
            break
        f = PENTA[arp_idx % len(PENTA)]
        arp_idx += 1 if step % 8 < 4 else -1
        arp_idx = max(0, min(len(PENTA) - 1, arp_idx))
        ln = int(0.55 * SR)
        tt = np.arange(ln, dtype=np.float64) / SR
        burst = (np.sin(2 * np.pi * f * tt)
                 + 0.4 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt / 0.16)
        burst *= 0.11
        e = min(ln, n_total - t0)
        if step % 2 == 0:
            mix_l[t0:t0 + e] += burst[:e]
        else:
            mix_r[t0:t0 + e] += burst[:e]
        step += 1
    # shimmer: high octave cluster, slow tremolo
    t = np.arange(n_total, dtype=np.float64) / SR
    shim = np.zeros(n_total)
    for f in (880.0, 1108.7, 1318.5):
        shim += np.sin(2 * np.pi * f * t)
    shim *= (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t)) * 0.012
    mix_l += shim
    mix_r += shim
    # master fade in/out + normalize
    fi = int(0.8 * SR)
    mix_l[:fi] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(fi) / fi)
    mix_r[:fi] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(fi) / fi)
    fo = int(1.5 * SR)
    mix_l[-fo:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(fo) / fo)
    mix_r[-fo:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(fo) / fo)
    peak = max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r)), 1e-6)
    mix_l *= 0.85 / peak
    mix_r *= 0.85 / peak
    stereo = np.stack([mix_l, mix_r], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(AUDIO, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print("audio:", AUDIO, os.path.getsize(AUDIO), "bytes")


# ---------------------------------------------------------------- render
def render_stills():
    """The 8 judge midpoints, for visual review before the full render."""
    for i in range(N_SHOTS):
        t_mid = (i + 0.5) * SHOT_LEN
        fr = int(t_mid * FPS)
        shot = fr // int(SHOT_LEN * FPS)
        u = (fr % int(SHOT_LEN * FPS)) / (SHOT_LEN * FPS)
        img = frame(shot, u, t_mid)
        p = os.path.join(OUT_DIR, "still-test-%d.png" % i)
        img.save(p)
        print("still", i, "t=%.2f" % t_mid, p)


def render_video():
    tmp = os.path.join(OUT_DIR, "video_only.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
           "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium", "-movflags", "+faststart", tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    per_shot = int(SHOT_LEN * FPS)
    for fr in range(N_FRAMES):
        shot = fr // per_shot
        u = (fr % per_shot) / per_shot
        t = fr / FPS
        img = frame(shot, u, t)
        proc.stdin.write(img.convert("RGB").tobytes())
        if fr % 180 == 0:
            print("frame %d/%d (shot %d)" % (fr, N_FRAMES, shot + 1),
                  flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit("ffmpeg video encode failed")
    # mux the synth soundtrack
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-i", AUDIO,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-shortest", VIDEO], check=True)
    os.remove(tmp)
    print("video:", VIDEO, os.path.getsize(VIDEO), "bytes")


def make_sheet():
    """Keyframes sheet with the EXACT commands from RULES.txt."""
    script = (
        'D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)\n'
        'for i in 0 1 2 3 4 5 6 7; do\n'
        '  T=$(awk -v i=$i -v d="$D" \'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }\')\n'
        '  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 '
        '-vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png\n'
        'done\n'
        'ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg\n'
    )
    subprocess.run(["bash", "-c", script], cwd=OUT_DIR, check=True)
    for i in range(8):
        os.remove(os.path.join(OUT_DIR, "still-%d.png" % i))
    im = Image.open(SHEET)
    print("sheet:", SHEET, im.size, os.path.getsize(SHEET), "bytes")
    if os.path.getsize(SHEET) > 1048576:
        raise SystemExit("keyframes.jpg over the 1 MiB gate cap")


def main():
    if "--stills" in sys.argv:
        render_stills()
        return
    make_audio()
    render_video()
    make_sheet()
    print(VIDEO)


if __name__ == "__main__":
    main()
