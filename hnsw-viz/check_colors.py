#!/usr/bin/env python3
"""Measure the HNSW globe palette (map_viz_gl.html) instead of eyeballing it.

Reuses the blog's OKLab/contrast maths (~/projects/blog/scripts/color-check.py) and adds
Machado-2009 colour-blind simulation (deutan, protan at full severity).

Floors (from the blog's chart-style.md):
  separation  OKLab dE >= 15 between things a reader must tell apart (>= 8 under CVD)
  contrast    >= 3:1 for a mark against the surface it sits on

  python3 check_colors.py            # current palette
  python3 check_colors.py final      # the palette the page uses now
"""
import importlib.util
import itertools
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("cc", Path.home() / "projects/blog/scripts/color-check.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

# Machado et al. 2009, severity 1.0, applied in linear RGB
CVD = {
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
}


def _lin(c):
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c):
    c = min(1, max(0, c))
    return 255 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)


def simulate(hex_color, kind):
    h = hex_color.lstrip("#")
    rgb = [_lin(int(h[i:i + 2], 16)) for i in (0, 2, 4)]
    m = CVD[kind]
    out = [_gam(sum(m[r][c] * rgb[c] for c in range(3))) for r in range(3)]
    return "#" + "".join(f"{round(v):02x}" for v in out)


def blend(fg, bg, alpha):
    f, b = cc._hex_to_rgb(fg), cc._hex_to_rgb(bg)
    return "#" + "".join(f"{round(alpha * x + (1 - alpha) * y):02x}" for x, y in zip(f, b))


PALETTES = {
    "current": {
        "space": "#05070f", "ocean": "#070f20", "land": "#0e1830", "border": "#243a63", "city": blend("#33507f", "#0e1830", 0.5),
        "L0": "#FFE066", "L1": "#56CFE1", "L2": "#9D4EDD", "L3": "#52B788",
        "check": "#fff29a", "query": "#FFFFFF", "result": "#F36E4B", "visited": "#A7B0C0",
    },
    # final: pink entry layer (green/yellow merge under protan), white distance checks (yellow ones
    # matched layer 0 at dE 5.6). Space is black and the sea a saturated blue, so the globe's edge
    # shows (the old sea was 0.5 dE from space). Land/ocean sits at 12.2, under the 15 floor: the
    # coastline carries its own border line and land is covered in city dots.
    "final": {
        "space": "#000000", "ocean": "#0a1f44", "land": "#303f55", "border": "#55709f", "city": blend("#6b88bb", "#303f55", 0.5),
        "L0": "#F5C542", "L1": "#4CC9F0", "L2": "#A77BFF", "L3": "#FF6FB5",
        "check": "#FFFFFF", "query": "#FFFFFF", "result": "#FF5A36", "visited": "#7f8ba6",
    },
}

# pairs a reader must tell apart (things that appear together and mean different things)
PAIRS = [("L0", "L1"), ("L1", "L2"), ("L2", "L3"), ("L0", "L3"), ("L1", "L3"), ("L0", "L2"),
         ("L0", "check"), ("L0", "result"), ("result", "L2"), ("result", "check"), ("visited", "L1"),
         ("city", "visited"), ("land", "ocean"), ("ocean", "space")]
MARKS = ["L0", "L1", "L2", "L3", "check", "result", "visited", "city", "border"]


def report(name):
    p = PALETTES[name]
    print(f"== {name} palette ==")
    print(f"{'pair':<16}{'normal':>8}{'deutan':>8}{'protan':>8}")
    for a, b in PAIRS:
        n = cc.separation(p[a], p[b])
        d = cc.separation(simulate(p[a], "deutan"), simulate(p[b], "deutan"))
        r = cc.separation(simulate(p[a], "protan"), simulate(p[b], "protan"))
        flag = "  <-- under 15" if n < 15 else ("  <-- under 8 for CVD" if min(d, r) < 8 else "")
        print(f"{a + '/' + b:<16}{n:8.1f}{d:8.1f}{r:8.1f}{flag}", flush=True)
    print(f"\n{'mark':<10}{'vs land':>9}{'vs ocean':>10}")
    for m in MARKS:
        cl, co = cc.contrast(p[m], p["land"]), cc.contrast(p[m], p["ocean"])
        print(f"{m:<10}{cl:9.2f}{co:10.2f}{'  <-- under 3:1' if min(cl, co) < 3 else ''}")
    print()


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["current"]):
        report(n)
