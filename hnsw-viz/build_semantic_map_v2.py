#!/usr/bin/env python3
"""Semantic atlas v2 — measured-truthful layout + high-D clustering.

Differences from build_semantic_map.py (v1):
- Countries are clustered in the FULL 1024-d embedding space (semantically
  meaningful), not in the 2D projection.
- Several 2D layouts are computed and MEASURED against the high-D space;
  the most truthful one wins. Candidates:
    umap      global UMAP (cosine)
    pacmap    global PaCMAP
    hier      hierarchical: MDS on country-centroid cosine distances places
              countries; per-country local UMAP arranges members inside a
              disc sized by sqrt(cluster size) (contiguous, organic shapes).
- Fidelity metrics per layout (also embedded in the output JSON):
    trust     sklearn trustworthiness (k=10): are 2D neighbors real neighbors?
    knn10     mean 10-NN recall: |knn2D ∩ knn1024| / 10
    cent_rho  Spearman corr of pairwise country-centroid distances (2D vs 1024-d)
    purity2d  fraction of points whose 10 nearest 2D neighbors share their
              high-D country (territory contiguity)
- States: sub-KMeans within each country (high-D), labeled by dominant
  real-world country substring (cheap, no LLM). Country labels via claude -p
  (MMR-diverse sample), reusing v1's hardened labeler.

Output: semantic_map_v2_<N>.json
  { n, layout, metrics{...}, palette,
    cities:[{id,name,lng,lat,cid,sid}],
    countries:[{cid,label,color,lng,lat,size}],
    states:[{sid,cid,label,lng,lat,size}] }
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from build_semantic_map import (extract_vectors, load_names, llm_label,
                                mmr_sample, unit_normalize, hsl_to_hex)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", default="hnsw_index_cities_geonames_8000.bin")
    p.add_argument("--words", default="words_cities_geonames_8000.js")
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--out", default="semantic_map_v2_8000.json")
    p.add_argument("--countries", type=int, default=16)
    p.add_argument("--sample", type=int, default=40)
    p.add_argument("--mmr-lambda", type=float, default=0.55)
    p.add_argument("--lng-w", type=float, default=150.0)
    p.add_argument("--lat-w", type=float, default=70.0)
    p.add_argument("--layouts", default="umap,pacmap,hier",
                   help="comma list of layout candidates to score")
    p.add_argument("--force-layout", default="", help="skip scoring, use this layout")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--knn-sample", type=int, default=2000,
                   help="points sampled for kNN metrics (exact kNN is O(n^2))")
    return p.parse_args()


# ---------------------------------------------------------------- layouts --
def layout_umap(vecs_unit: np.ndarray) -> np.ndarray:
    import umap
    r = umap.UMAP(n_components=2, metric="cosine", n_neighbors=15,
                  min_dist=0.1, random_state=42)
    return np.asarray(r.fit_transform(vecs_unit), dtype=np.float64)


def layout_pacmap(vecs_unit: np.ndarray) -> np.ndarray:
    import pacmap
    r = pacmap.PaCMAP(n_components=2, n_neighbors=None, random_state=42)
    return np.asarray(r.fit_transform(vecs_unit), dtype=np.float64)


def layout_hier(vecs_unit: np.ndarray, cids: np.ndarray, k: int) -> np.ndarray:
    """MDS places country centroids; local UMAP lays out each country's
    members inside a disc of radius ~ sqrt(size). Discs are relaxed to remove
    overlap so territories stay separate and organic."""
    import umap
    from sklearn.manifold import MDS

    centroids = np.stack([unit_normalize(vecs_unit[cids == c].mean(0, keepdims=True))[0]
                          for c in range(k)])
    cos_d = 1.0 - centroids @ centroids.T
    np.fill_diagonal(cos_d, 0.0)
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42,
              normalized_stress="auto")
    centers = mds.fit_transform(cos_d)

    sizes = np.array([(cids == c).sum() for c in range(k)], dtype=np.float64)
    radii = np.sqrt(sizes); radii = radii / radii.max()

    # scale centers so discs roughly fit, then relax overlaps (circle packing)
    span = np.abs(centers).max() or 1.0
    centers = centers / span * 2.6
    for _ in range(200):
        moved = False
        for i in range(k):
            for j in range(i + 1, k):
                d = centers[j] - centers[i]
                dist = np.hypot(*d) or 1e-9
                need = (radii[i] + radii[j]) * 0.62
                if dist < need:
                    push = (need - dist) / 2 * d / dist
                    centers[i] -= push; centers[j] += push
                    moved = True
        if not moved:
            break

    pts = np.zeros((len(cids), 2))
    for c in range(k):
        idx = np.where(cids == c)[0]
        sub = vecs_unit[idx]
        if len(idx) >= 8:
            local = umap.UMAP(n_components=2, metric="cosine",
                              n_neighbors=min(15, len(idx) - 1), min_dist=0.15,
                              random_state=42).fit_transform(sub)
            local = np.asarray(local, dtype=np.float64)
        else:
            local = np.random.default_rng(42).normal(size=(len(idx), 2))
        local -= local.mean(0)
        r = np.linalg.norm(local, axis=1)
        local /= (np.percentile(r, 98) or 1.0)          # unit-ish disc
        local *= radii[c] * 0.58
        pts[idx] = centers[c] + local
    return pts


# ---------------------------------------------------------------- metrics --
def fidelity_metrics(vecs_unit: np.ndarray, xy: np.ndarray, cids: np.ndarray,
                     k_countries: int, sample: int, rng) -> dict:
    from scipy.stats import spearmanr
    from sklearn.manifold import trustworthiness

    n = len(vecs_unit)
    sel = rng.choice(n, size=min(sample, n), replace=False)
    Vs, Xs, Cs = vecs_unit[sel], xy[sel], cids[sel]

    trust = float(trustworthiness(Vs, Xs, n_neighbors=10, metric="cosine"))

    # exact 10-NN in both spaces on the sample
    simH = Vs @ Vs.T
    np.fill_diagonal(simH, -np.inf)
    knnH = np.argsort(-simH, axis=1)[:, :10]
    d2 = ((Xs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    knn2 = np.argsort(d2, axis=1)[:, :10]
    knn10 = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(knnH, knn2)]))

    purity = float(np.mean([np.mean(Cs[knn2[i]] == Cs[i]) for i in range(len(sel))]))

    centH = np.stack([unit_normalize(vecs_unit[cids == c].mean(0, keepdims=True))[0]
                      for c in range(k_countries)])
    cent2 = np.stack([xy[cids == c].mean(0) for c in range(k_countries)])
    dH = (1 - centH @ centH.T)[np.triu_indices(k_countries, 1)]
    d2c = np.sqrt(((cent2[:, None] - cent2[None]) ** 2).sum(-1))[np.triu_indices(k_countries, 1)]
    rho = float(spearmanr(dH, d2c).statistic)

    return {"trust": round(trust, 4), "knn10": round(knn10, 4),
            "purity2d": round(purity, 4), "cent_rho": round(rho, 4)}


def score(m: dict) -> float:
    # blend: local truthfulness + neighborhood recall + territory contiguity
    # + global country geometry
    return 0.35 * m["trust"] + 0.25 * m["knn10"] + 0.25 * m["purity2d"] + 0.15 * m["cent_rho"]


# ------------------------------------------------------------------- main --
def main() -> None:
    args = parse_args()
    names = load_names(Path(args.words))
    vecs = extract_vectors(args.index, args.dim)
    n = len(vecs)
    assert len(names) == n
    vecs_unit = unit_normalize(vecs)
    rng = np.random.default_rng(42)
    print(f"Loaded {n} cities, dim={vecs.shape[1]}")

    # -- countries: high-D KMeans (semantically meaningful) --
    from sklearn.cluster import KMeans
    print(f"KMeans {args.countries} countries in 1024-d…")
    km = KMeans(n_clusters=args.countries, n_init=10, random_state=42)
    cids = km.fit_predict(vecs_unit)

    # -- layouts + measurement --
    layout_fns = {"umap": lambda: layout_umap(vecs_unit),
                  "pacmap": lambda: layout_pacmap(vecs_unit),
                  "hier": lambda: layout_hier(vecs_unit, cids, args.countries)}
    candidates = ([args.force_layout] if args.force_layout
                  else [s.strip() for s in args.layouts.split(",") if s.strip()])
    results = {}
    for name in candidates:
        print(f"Layout '{name}'…", flush=True)
        xy = layout_fns[name]()
        m = fidelity_metrics(vecs_unit, xy, cids, args.countries, args.knn_sample, rng)
        m["score"] = round(score(m), 4)
        results[name] = (xy, m)
        print(f"  {name}: {m}", flush=True)

    best = max(results, key=lambda k: results[k][1]["score"])
    xy, metrics = results[best]
    print(f"WINNER: {best}  {metrics}")

    # -- scale to lng/lat window (robust percentiles) --
    def robust(col, w):
        lo, hi = np.percentile(col, 0.5), np.percentile(col, 99.5)
        c, h = (lo + hi) / 2, max((hi - lo) / 2, 1e-9)
        return np.clip((col - c) / h * w, -w * 1.05, w * 1.05)
    lng = robust(xy[:, 0], args.lng_w)
    lat = robust(xy[:, 1], args.lat_w)

    # -- states: sub-KMeans per country in high-D --
    print("Sub-clustering states…")
    sids = np.full(n, -1)
    states = []
    sid_next = 0
    for c in range(args.countries):
        idx = np.where(cids == c)[0]
        ks = int(np.clip(round(len(idx) / 130), 1, 8))
        if ks == 1 or len(idx) < 24:
            sub_labels = np.zeros(len(idx), dtype=int)
            ks = 1
        else:
            sub_labels = KMeans(n_clusters=ks, n_init=4, random_state=42).fit_predict(vecs_unit[idx])
        for s in range(ks):
            m_idx = idx[sub_labels == s]
            if len(m_idx) == 0:
                continue
            sids[m_idx] = sid_next
            # cheap label: dominant real-world country token
            ctys = Counter(names[i].split(",")[-1].strip() for i in m_idx)
            top, cnt = ctys.most_common(1)[0]
            label = top if cnt / len(m_idx) >= 0.5 else " / ".join(t for t, _ in ctys.most_common(2))
            states.append({"sid": sid_next, "cid": int(c), "label": label,
                           "lng": float(lng[m_idx].mean()), "lat": float(lat[m_idx].mean()),
                           "size": int(len(m_idx))})
            sid_next += 1

    # -- country labels (LLM) --
    palette = [hsl_to_hex((i * 360 / args.countries + 15) % 360, 55, 62) for i in range(args.countries)]
    countries = []
    for c in range(args.countries):
        members = np.where(cids == c)[0]
        centroid = unit_normalize(vecs_unit[members].mean(0, keepdims=True))[0]
        sample_idx = mmr_sample(vecs_unit, members, centroid, args.sample, args.mmr_lambda)
        sample_names = [names[i] for i in sample_idx]
        if args.no_llm:
            label = " / ".join(sample_names[:2])
        else:
            print(f"  country {c} ({len(members)}) → labeling…", flush=True)
            label = llm_label(sample_names)
            print(f"    → '{label}'", flush=True)
        countries.append({"cid": int(c), "label": label, "color": palette[c],
                          "lng": float(lng[members].mean()), "lat": float(lat[members].mean()),
                          "size": int(len(members))})

    cities = [{"id": i, "name": names[i], "lng": round(float(lng[i]), 4),
               "lat": round(float(lat[i]), 4), "cid": int(cids[i]), "sid": int(sids[i])}
              for i in range(n)]
    out = {"n": n, "layout": best,
           "metrics": {k: v[1] for k, v in results.items()},
           "palette": palette, "countries": countries, "states": states, "cities": cities}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out}  (layout={best})")
    for c in countries:
        print(f"  [{c['cid']:2d}] {c['size']:5d}  {c['label']}")


if __name__ == "__main__":
    main()
