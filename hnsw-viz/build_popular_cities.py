#!/usr/bin/env python3
"""Build a "popular cities" dataset from GeoNames, ranked by population.

The existing `cities_geonames_*` sets are random/stratified samples of a
parquet with no population, so famous cities (Bangalore, etc.) are usually
absent. This builds a NEW dataset from GeoNames `cities15000` (every city with
population > 15,000), sorted by population descending, so the most popular
cities are guaranteed in — and appear first in the autocomplete.

Outputs (same format as the other datasets; nothing existing is modified):
  cities_popular_<N>.js     (export const mediaUrls / geoCoords)
  cities_popular_<N>.json   (texts)
  cities_popular_<N>.geo.json
  cities_popular_<N>.meta.json

Inputs (download once into ./geonames_src):
  https://download.geonames.org/export/dump/cities15000.zip  -> cities15000.txt
  https://download.geonames.org/export/dump/admin1CodesASCII.txt
  https://download.geonames.org/export/dump/countryInfo.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src-dir", default="geonames_src")
    p.add_argument("--limit", type=int, default=30000, help="Top-N by population (default 30000)")
    p.add_argument("--out-prefix", default="cities_popular")
    return p.parse_args()


def load_admin1(path: Path) -> dict[str, str]:
    # "IN.19\tKarnataka\tKarnataka\t1267701"  -> {"IN.19": "Karnataka"}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 2:
            out[cols[0]] = cols[1]
    return out


def load_countries(path: Path) -> dict[str, str]:
    # comment lines start with '#'; ISO code col 0, country name col 4
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) >= 5:
            out[cols[0]] = cols[4]
    return out


def main() -> None:
    args = parse_args()
    src = Path(args.src_dir)
    admin1 = load_admin1(src / "admin1CodesASCII.txt")
    countries = load_countries(src / "countryInfo.txt")

    rows = []
    seen = set()
    for line in (src / "cities15000.txt").read_text(encoding="utf-8").splitlines():
        c = line.split("\t")
        if len(c) < 19:
            continue
        name = c[1].strip()
        lat, lon = c[4], c[5]
        cc = c[8].strip()
        admin1_code = c[10].strip()
        try:
            pop = int(c[14])
        except ValueError:
            pop = 0
        if not name or not cc:
            continue
        country = countries.get(cc, cc)
        state = admin1.get(f"{cc}.{admin1_code}", "")
        key = (name.lower(), state.lower(), country.lower())
        if key in seen:
            continue
        seen.add(key)
        text = f"{name}, {state}, {country}" if state else f"{name}, {country}"
        try:
            rows.append((pop, text, {"lat": float(lat), "lon": float(lon)}))
        except ValueError:
            continue

    rows.sort(key=lambda r: r[0], reverse=True)
    rows = rows[: args.limit]
    n = len(rows)

    texts = [r[1] for r in rows]
    geo = [r[2] for r in rows]

    out_js = Path(f"{args.out_prefix}_{n}.js")
    out_json = Path(f"{args.out_prefix}_{n}.json")
    out_geo = Path(f"{args.out_prefix}_{n}.geo.json")
    out_meta = Path(f"{args.out_prefix}_{n}.meta.json")

    out_json.write_text(json.dumps(texts, ensure_ascii=False, indent=2), encoding="utf-8")
    out_geo.write_text(json.dumps(geo, ensure_ascii=False, indent=2), encoding="utf-8")
    out_js.write_text(
        "export const mediaUrls = " + json.dumps(texts, ensure_ascii=False)
        + "\n\nexport const geoCoords = " + json.dumps(geo, ensure_ascii=False)
        + "\n\nexport default mediaUrls\n",
        encoding="utf-8",
    )
    out_meta.write_text(json.dumps({
        "rows": n,
        "source": "geonames cities15000 (population > 15000), ranked by population",
        "min_population": rows[-1][0] if rows else 0,
        "max_population": rows[0][0] if rows else 0,
        "template": "city, state, country",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {n} rows -> {out_js.name}, {out_json.name}, {out_geo.name}, {out_meta.name}")
    print(f"  population range: {rows[-1][0]:,} .. {rows[0][0]:,}")
    print("  top 5:", [r[1] for r in rows[:5]])


if __name__ == "__main__":
    main()
