#!/usr/bin/env python3
"""Search a light-theme palette for map_viz_gl.html that clears the blog's colour floors.

Floors (chart-style.md): OKLab dE >= 15 between things a reader must tell apart, >= 8 under
simulated deutan/protan vision, and >= 3:1 contrast for every mark against the surface it sits
on (here both land and sea). The background (space, sea, land) is fixed; the six mark roles
(four layer colours, top-10 result, visited grey) are sampled in OKLCH and the set whose worst
pair is best wins. Prints the best score as it improves, so a run can be stopped early.

  python3 palette_search.py [iterations]
"""
import math
import random
import sys

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("chk", Path(__file__).with_name("check_colors.py"))
chk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chk)
cc = chk.cc

SURF = {"space": "#f3f6fa", "ocean": "#a9c9ea", "land": "#f7f3ea"}
# with this sea, L1, result and visited sit at 2.65-2.94:1 on water. They are cities, and cities
# sit on land (>= 3:1 there), so only path lines over open water fall short.
CHECK = "#ffc21a"   # distance checks: a highlighter-yellow glow; its core carries a #8a6400 outline
PAIRS = [("L0", "L1"), ("L1", "L2"), ("L2", "L3"), ("L0", "L3"), ("L1", "L3"), ("L0", "L2"),
         ("L0", "result"), ("result", "L3"), ("result", "L2"), ("result", "L1"),
         ("visited", "L0"), ("visited", "L1"), ("visited", "L2"), ("visited", "L3"), ("visited", "result")]
# hue windows keep each role recognisable next to its dark-theme twin
# results must read as a hot red, not a brown; visited is a mid grey, not a heavy slate
LIGHT = {"result": (0.55, 0.64), "visited": (0.50, 0.60)}
HUES = {"L0": (60, 95), "L1": (200, 245), "L2": (280, 310), "L3": (330, 360), "result": (20, 45), "visited": (230, 270)}


def oklch_to_hex(L, C, H):
    a, b = C * math.cos(math.radians(H)), C * math.sin(math.radians(H))
    l_, m_, s_ = L + 0.3963377774 * a + 0.2158037573 * b, L - 0.1055613458 * a - 0.0638541728 * b, L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    rgb = (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
           -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
           -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)
    if any(v < -0.001 or v > 1.001 for v in rgb):
        return None                                    # out of sRGB gamut
    g = lambda v: 255 * (12.92 * v if v <= 0.0031308 else 1.055 * max(v, 0) ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{round(min(255, max(0, g(v)))):02x}" for v in rgb)


def sample(role):
    while True:
        lo, hi = HUES[role]
        C = random.uniform(0.02, 0.05) if role == "visited" else random.uniform(0.10, 0.22)
        L = LIGHT.get(role, (0.38, 0.66))
        h = oklch_to_hex(random.uniform(*L), C, random.uniform(lo, hi) % 360)
        if h:
            return h


def score(p):
    worst = 9.0
    for a, b in PAIRS:
        n = cc.separation(p[a], p[b])
        d = cc.separation(chk.simulate(p[a], "deutan"), chk.simulate(p[b], "deutan"))
        r = cc.separation(chk.simulate(p[a], "protan"), chk.simulate(p[b], "protan"))
        worst = min(worst, n / 15, d / 8, r / 8)
    for m in ("L0", "L1", "L2", "L3", "result", "visited"):
        worst = min(worst, cc.contrast(p[m], SURF["land"]) / 3, cc.contrast(p[m], SURF["ocean"]) / 3)
    return worst


if __name__ == "__main__":
    random.seed(7)
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    best, bp = -1, None
    for i in range(iters):
        if bp and random.random() < 0.7:                # mutate one role of the best set
            p = dict(bp); role = random.choice(list(HUES)); p[role] = sample(role)
        else:
            p = {r: sample(r) for r in HUES}
        s = score(p)
        if s > best:
            best, bp = s, p
            print(f"iter {i:6d}  worst-margin {s:.3f}  {bp}", flush=True)
    print("\nbest:", bp, f"(1.0 = every floor exactly met)")
