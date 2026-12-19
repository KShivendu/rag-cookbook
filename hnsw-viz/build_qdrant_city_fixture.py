"""Write qdrant_city_fixture.json: the 10k demo cities in id order, with population.

The Qdrant export test (test_city_filtered_export.rs in the qdrant worktree) reads this file,
upserts one point per city (vector = unit-sphere xyz of lat/lon) with payload
{country, population}, and builds the filtered HNSW graph the page replays.

Population comes from GeoNames cities15000.txt (column 14), joined on lat/lon rounded to
5 decimals. Every one of the 10,000 cities matches.

    python3 build_qdrant_city_fixture.py
"""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).parent


def main():
    names = json.loads(re.search(r"mediaUrls\s*=\s*(\[.*?\])\s*;?\s*\n", (HERE / "cities_geonames_10000.js").read_text(), re.S).group(1))
    coords = json.loads((HERE / "cities_geonames_10000.geo.json").read_text())
    assert len(names) == len(coords) == 10_000, (len(names), len(coords))

    pop = {}
    with open(HERE / "geonames_src" / "cities15000.txt", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            pop[(round(float(row[4]), 5), round(float(row[5]), 5))] = int(row[14] or 0)

    out, missing = [], []
    for i, (name, c) in enumerate(zip(names, coords)):
        p = pop.get((round(c["lat"], 5), round(c["lon"], 5)))
        if p is None:
            missing.append(name)
            p = 0
        out.append({"name": name, "lat": c["lat"], "lon": c["lon"], "population": p})
    assert not missing, missing[:5]

    (HERE / "qdrant_city_fixture.json").write_text(json.dumps(out))
    for t in (100_000, 500_000, 1_000_000, 5_000_000):
        print(f"population >= {t:>9,}: {sum(r['population'] >= t for r in out):>5} cities", flush=True)


if __name__ == "__main__":
    main()
