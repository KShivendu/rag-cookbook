#!/usr/bin/env python3
"""Build a "semantic map" of cities from their 1024-d embeddings.

Instead of real lat/long, each city is placed at the 2D UMAP projection of its
mxbai embedding (nearby == semantically similar). KMeans partitions the map
into coarse "countries"; each country is named with a short semantic label via
`claude -p`, using an MMR-diversified sample of its member cities so the label
reflects the whole cluster (not just the centroid neighbourhood).

Mirrors the token_map.html atlas pipeline (UMAP -> scale to lng/lat window ->
KMeans -> LLM labels), adapted for the geonames city-name embeddings.

Output (consumed by semantic_map.html):
  semantic_map_<N>.json = {
    "n": N, "countries": [{cid, label, color, lng, lat}],
    "cities": [{id, name, lng, lat, cid}],
    "palette": [...]
  }

Embeddings are read straight out of the existing HNSW index (no re-embedding).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", default="hnsw_index_cities_geonames_8000.bin")
    p.add_argument("--words", default="words_cities_geonames_8000.js")
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--out", default="semantic_map_8000.json")
    p.add_argument("--countries", type=int, default=16, help="KMeans clusters (default 16)")
    p.add_argument("--sample", type=int, default=40, help="MMR sample size per cluster for labeling")
    p.add_argument("--mmr-lambda", type=float, default=0.55, help="MMR relevance/diversity tradeoff")
    p.add_argument("--lng-w", type=float, default=150.0)
    p.add_argument("--lat-w", type=float, default=70.0)
    p.add_argument("--no-llm", action="store_true", help="Skip claude -p; use top city names as label")
    return p.parse_args()


def load_names(words_path: Path) -> list[str]:
    """Parse the mediaUrls JSON array out of words_*.js (robust to names with ]).."""
    import re
    text = words_path.read_text(encoding="utf-8")
    m = re.search(r"mediaUrls\s*=\s*", text)
    if not m:
        raise ValueError("mediaUrls not found in words file")
    start = text.index("[", m.end())
    # find matching bracket
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated mediaUrls array")


def extract_vectors(index_path: str, dim: int) -> np.ndarray:
    import hnswlib
    ix = hnswlib.Index(space="l2", dim=dim)
    ix.load_index(index_path)
    n = ix.get_current_count()
    vecs = np.array(ix.get_items(list(range(n))), dtype=np.float32)
    return vecs


def unit_normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return v / norm


def mmr_sample(vecs_unit: np.ndarray, member_idx: np.ndarray, centroid_unit: np.ndarray,
               k: int, lam: float) -> list[int]:
    """Maximal Marginal Relevance: pick k members balancing closeness to the
    cluster centroid (relevance) against dissimilarity to already-picked
    (diversity). Returns global indices."""
    if len(member_idx) <= k:
        return member_idx.tolist()
    sub = vecs_unit[member_idx]                       # (m, d) unit vectors
    rel = sub @ centroid_unit                         # cosine sim to centroid
    selected: list[int] = []
    selected_sims = np.full(len(member_idx), -1.0)    # max sim to any selected
    # seed with the most central
    first = int(np.argmax(rel))
    selected.append(first)
    selected_sims = np.maximum(selected_sims, sub @ sub[first])
    while len(selected) < k:
        score = lam * rel - (1 - lam) * selected_sims
        score[selected] = -np.inf
        nxt = int(np.argmax(score))
        selected.append(nxt)
        selected_sims = np.maximum(selected_sims, sub @ sub[nxt])
    return member_idx[selected].tolist()


def hsl_to_hex(h: float, s: float, l: float) -> str:
    s /= 100; l /= 100
    c = (1 - abs(2 * l - 1)) * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = l - c / 2
    if h < 60:    r, g, b = c, x, 0
    elif h < 120: r, g, b = x, c, 0
    elif h < 180: r, g, b = 0, c, x
    elif h < 240: r, g, b = 0, x, c
    elif h < 300: r, g, b = x, 0, c
    else:         r, g, b = c, 0, x
    return f"#{int((r+m)*255):02x}{int((g+m)*255):02x}{int((b+m)*255):02x}"


def _clean_label(text: str) -> str:
    """Pull a clean 2-4 word label out of a possibly chatty claude reply."""
    for raw in (text or "").splitlines():
        line = raw.strip().strip('"\'`* ').strip()
        low = line.lower()
        # strip preambles like "The label: X" / "Label: X"
        if low.startswith(("the label:", "label:", "answer:")):
            line = line.split(":", 1)[1].strip().strip('"\'` ')
            low = line.lower()
        if not line:
            continue
        # reject meta/sentence responses
        if low.rstrip(":") in ("the label", "label", "here", "here you go"):
            continue
        if low.startswith(("this is", "here", "sure", "i ", "the cities", "these ")):
            continue
        if "no skill" in low or line.endswith("."):
            continue
        if 1 <= len(line.split()) <= 6:
            return line
    return ""


def _country_fallback(sample_names: list[str]) -> str:
    from collections import Counter
    countries = [n.split(",")[-1].strip() for n in sample_names if "," in n]
    if not countries:
        return "unlabeled"
    top = Counter(countries).most_common(1)[0][0]
    return f"{top} region"


def llm_label(sample_names: list[str]) -> str:
    joined = ", ".join(sample_names)
    prompts = [
        ("Name the single shared theme of these cities in 2-4 words — a region, "
         "country, or language family. Output ONLY the label: no preamble, no "
         "punctuation, no explanation, do not restate the task. "
         f"Cities: {joined}"),
        ("Reply with ONLY a 2-3 word region/language-family name for these cities. "
         "No other words. "
         f"Cities: {joined}"),
    ]
    for prompt in prompts:
        try:
            r = subprocess.run(["claude", "-p", prompt], capture_output=True, text=True, timeout=120)
            lab = _clean_label(r.stdout or "")
            if lab:
                return lab
        except Exception as e:  # noqa: BLE001
            print(f"  [LLM error: {e}]")
    return _country_fallback(sample_names)


def main() -> None:
    args = parse_args()
    names = load_names(Path(args.words))
    vecs = extract_vectors(args.index, args.dim)
    n = len(vecs)
    assert len(names) == n, f"names {len(names)} != vectors {n}"
    print(f"Loaded {n} cities, dim={vecs.shape[1]}")

    vecs_unit = unit_normalize(vecs)

    # --- UMAP 2D on unit vectors (cosine) ---
    import umap
    print("Running UMAP (cosine, 2D)…")
    reducer = umap.UMAP(n_components=2, metric="cosine", n_neighbors=15,
                        min_dist=0.1, random_state=42)
    xy = reducer.fit_transform(vecs_unit).astype(np.float64)

    # Robust percentile scaling to the lng/lat window so a few UMAP outliers
    # don't squash the bulk of points into the centre.
    def robust(col, w):
        lo, hi = np.percentile(col, 1.0), np.percentile(col, 99.0)
        c = (lo + hi) / 2
        h = max((hi - lo) / 2, 1e-9)
        return np.clip((col - c) / h * w, -w, w)
    lng = robust(xy[:, 0], args.lng_w)
    lat = robust(xy[:, 1], args.lat_w)

    # --- KMeans countries on the 2D MAP coords ---
    # Clustering in the projected space yields contiguous, clean territories
    # (embedding-space clusters scatter across the map -> giant overlapping
    # hulls). 2D position is embedding-derived, so labels stay semantic.
    from sklearn.cluster import KMeans
    print(f"KMeans {args.countries} countries (2D map space)…")
    km = KMeans(n_clusters=args.countries, n_init=10, random_state=42)
    cids = km.fit_predict(np.stack([lng, lat], axis=1))

    palette = [hsl_to_hex(i * (360 / args.countries), 70, 60) for i in range(args.countries)]

    countries = []
    for cid in range(args.countries):
        members = np.where(cids == cid)[0]
        if len(members) == 0:
            countries.append({"cid": cid, "label": "—", "color": palette[cid],
                              "lng": 0.0, "lat": 0.0, "size": 0})
            continue
        centroid = unit_normalize(vecs_unit[members].mean(0, keepdims=True))[0]
        sample_idx = mmr_sample(vecs_unit, members, centroid, args.sample, args.mmr_lambda)
        sample_names = [names[i] for i in sample_idx]
        if args.no_llm:
            label = " / ".join(sample_names[:2])
        else:
            print(f"  country {cid} ({len(members)} cities) → labeling from {len(sample_names)} samples…", flush=True)
            label = llm_label(sample_names)
            print(f"    → '{label}'", flush=True)
        countries.append({
            "cid": int(cid), "label": label, "color": palette[cid],
            "lng": float(lng[members].mean()), "lat": float(lat[members].mean()),
            "size": int(len(members)),
        })

    cities = [{"id": i, "name": names[i], "lng": round(float(lng[i]), 4),
               "lat": round(float(lat[i]), 4), "cid": int(cids[i])} for i in range(n)]

    out = {"n": n, "countries": countries, "cities": cities, "palette": palette}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out}")
    for c in countries:
        print(f"  [{c['cid']:2d}] {c['size']:5d}  {c['label']}")


if __name__ == "__main__":
    main()
