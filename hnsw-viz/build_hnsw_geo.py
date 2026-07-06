#!/usr/bin/env python3
"""Build an HNSW index from real geographic coordinates (lat/lon) instead of
text embeddings.

Each city is encoded as a 3D unit vector on the sphere, so L2 nearest
neighbours equal great-circle nearest neighbours everywhere (no lat/lon
distortion near the poles, no antimeridian seam).

Row order is preserved, so the produced index stays aligned with the existing
`words_cities_geonames_8000.js` (names + geoCoords).

Usage:
  python build_hnsw_geo.py \
    --geo-json cities_geonames_8000.geo.json \
    --out hnsw_index_geo_8000.bin
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import hnswlib
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geo-json", default="cities_geonames_8000.geo.json",
                   help="JSON array of {lat, lon} (or null) per row")
    p.add_argument("--pred-json", default="",
                   help="pred_coords_*.json from predict_geo_coords.py — build the "
                        "index from the MODEL-PREDICTED positions (plat/plon) instead")
    p.add_argument("--out", default="hnsw_index_geo_8000.bin", help="Output index path")
    p.add_argument("--m", type=int, default=16, help="HNSW M (default: 16)")
    p.add_argument("--ef-construction", type=int, default=200)
    p.add_argument("--ef-search", type=int, default=64)
    return p.parse_args()


def latlon_to_unit_xyz(geo: list) -> np.ndarray:
    vecs = np.zeros((len(geo), 3), dtype=np.float32)
    for i, g in enumerate(geo):
        if not g:
            # missing coords -> leave at origin (won't match anything useful)
            continue
        lat = math.radians(float(g["lat"]))
        lon = math.radians(float(g["lon"]))
        vecs[i, 0] = math.cos(lat) * math.cos(lon)
        vecs[i, 1] = math.cos(lat) * math.sin(lon)
        vecs[i, 2] = math.sin(lat)
    return vecs


def main() -> None:
    args = parse_args()
    if args.pred_json:
        d = json.loads(Path(args.pred_json).read_text(encoding="utf-8"))
        geo = [{"lat": c["plat"], "lon": c["plon"]} for c in d["cities"]]
    else:
        geo = json.loads(Path(args.geo_json).read_text(encoding="utf-8"))
    vectors = latlon_to_unit_xyz(geo)
    n, dim = vectors.shape
    print(f"Building geo HNSW: {n} points, dim={dim}, M={args.m}, ef_construction={args.ef_construction}")

    index = hnswlib.Index(space="l2", dim=dim)
    index.init_index(max_elements=n, ef_construction=args.ef_construction, M=args.m)
    index.add_items(vectors)  # default labels 0..n-1 preserve row order
    index.set_ef(args.ef_search)
    index.save_index(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
