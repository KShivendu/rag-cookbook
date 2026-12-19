#!/usr/bin/env python3
"""Build faiss IndexIVFFlat indexes (parseable + searchable by feder) over the
same vectors as the HNSW indexes, for the IVF visualization.

Vector sources per (source, size):
  - geo   : lat/lon -> 3D unit sphere (from cities_geonames_<n>.geo.json)
  - mxbai : emb_<n>.npy if present, else reconstructed from the hnswlib
            embedding index hnsw_index_cities_geonames_<n>.bin
  - geoclip: geoclip_<n>.npy (optional)

nlist = round(sqrt(N)). Output: ivf_<source>_<n>.faiss (METRIC_L2, vectors
stored in the inverted lists so feder can read centroids + assignments).

  python build_faiss_ivf.py geo 8000
  python build_faiss_ivf.py mxbai 50000
  python build_faiss_ivf.py geo 10000     # the /lab/ivf default; also writes
                                          # ivf_geo_10000.expected.json (see below)

For geo indexes it also writes ivf_geo_<n>.expected.json: faiss's own top-11 for a
few queries at several nprobe values. check_ivf_parity.mjs replays the same
searches with ivf_search.js (the page's search) and must get the same cities.
"""
import json
import math
import sys
from pathlib import Path

import faiss
import numpy as np


def geo_vectors(n: int) -> np.ndarray:
    geo = json.loads(Path(f"cities_geonames_{n}.geo.json").read_text())
    v = np.zeros((len(geo), 3), dtype=np.float32)
    for i, g in enumerate(geo):
        if not g:
            continue
        la, lo = math.radians(g["lat"]), math.radians(g["lon"])
        v[i] = [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]
    return v


def mxbai_vectors(n: int) -> np.ndarray:
    npy = Path(f"emb_{n}.npy")
    if npy.exists():
        return np.load(npy).astype(np.float32)
    # reconstruct from the hnswlib embedding index
    import hnswlib
    binf = f"hnsw_index_cities_geonames_{n}.bin"
    idx = hnswlib.Index(space="l2", dim=1024)
    idx.load_index(binf)
    cnt = idx.get_current_count()
    return np.array(idx.get_items(list(range(cnt))), dtype=np.float32)


def geoclip_vectors(n: int) -> np.ndarray:
    return np.load(f"geoclip_{n}.npy").astype(np.float32)


def learned_vectors(n: int) -> np.ndarray:
    """PREDICTED positions from the trained geo model (R3 fair-map ckpt):
    pred_coords_full_<n>.json -> 3D unit sphere. Same space as `geo`, but the
    coordinates are what the model believes, not reality."""
    d = json.loads(Path(f"pred_coords_full_{n}.json").read_text())
    v = np.zeros((len(d["cities"]), 3), dtype=np.float32)
    for i, c in enumerate(d["cities"]):
        la, lo = math.radians(c["plat"]), math.radians(c["plon"])
        v[i] = [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]
    return v


SOURCES = {"geo": geo_vectors, "mxbai": mxbai_vectors, "geoclip": geoclip_vectors,
           "learned": learned_vectors}


# test searches for the parity check: cities by row id, and points that are not cities
EXPECT_IDS = [0, 48, 96, 110, 1515]                  # San Francisco, Berlin, Bengaluru, Tokyo, Rajpur Sonarpur (10k ids)
EXPECT_POINTS = [(0.0, 0.0), (-33.9, 18.4), (64.1, -21.9), (-54.8, -68.3)]
EXPECT_NPROBE = [1, 3, 8, 20]


def write_expected(index, vecs: np.ndarray, n: int, source: str) -> None:
    queries = [{"id": i, "vector": vecs[i].tolist()} for i in EXPECT_IDS if i < len(vecs)]
    for lat, lon in EXPECT_POINTS:
        la, lo = math.radians(lat), math.radians(lon)
        queries.append({"lat": lat, "lon": lon,
                        "vector": [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]})
    cases = []
    for q in queries:
        x = np.array([q["vector"]], dtype=np.float32)
        for nprobe in EXPECT_NPROBE:
            index.nprobe = nprobe
            dist, ids = index.search(x, 11)
            cases.append({**{k: v for k, v in q.items() if k != "vector"}, "vector": q["vector"], "nprobe": nprobe,
                          "ids": ids[0].tolist(), "dist": dist[0].tolist()})
            print(f"  expect {q.get('id', (q.get('lat'), q.get('lon')))} nprobe={nprobe}: {ids[0][:5].tolist()}", flush=True)
    out = f"ivf_{source}_{n}.expected.json"
    Path(out).write_text(json.dumps({"faiss_version": faiss.__version__, "k": 11, "cases": cases}))
    print(f"wrote {out} ({len(cases)} cases)")


def main() -> None:
    source = sys.argv[1]
    n = int(sys.argv[2])
    vecs = np.ascontiguousarray(SOURCES[source](n).astype(np.float32))
    N, d = vecs.shape
    nlist = max(2, round(math.sqrt(N)))
    print(f"build ivf: source={source} N={N} d={d} nlist={nlist}")

    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
    index.train(vecs)
    index.add(vecs)               # default ids 0..N-1 preserve row order
    index.nprobe = 8
    if source == "geo":
        write_expected(index, vecs, n, source)
        index.nprobe = 8
    out = f"ivf_{source}_{n}.faiss"
    faiss.write_index(index, out)
    print(f"wrote {out} ({Path(out).stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
