#!/usr/bin/env python3
"""Offline evaluation of geo-model runs (geo_model_runs/*.json).

Adds the partial-map "earth-likeness" metrics that work even when the model
was trained on few points, plus proxies that need no polygon data:

  country_acc   nearest-true-city country == target country (gazetteer-free
                containment proxy; uses all ~165k cities as reference)
  land_frac     % of predictions within 150 km of ANY real city (ocean-collapse
                guardrail; cities densely blanket land)
  cent_rho      Spearman rho of pairwise country-centroid distances
                (predicted vs true) over countries with >=5 val points —
                rotation/scale-tolerant "is the world laid out right"
  knn10         10-NN overlap between predicted-coord space and true space
  procrustes    disparity after optimal rotation/scale alignment of predicted
                3D coords to true (shape-correctness even if displaced)

Usage: python eval_geo_model.py geo_model_runs/smoke_full_8000.json [...]
Prints a table and appends a markdown row per run to FINDINGS.md if --append.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from train_geo_model import latlon_to_xyz, haversine_km


def load_reference(parquet="geo_dataset.parquet"):
    import pandas as pd
    df = pd.read_parquet(parquet)
    df = df.dropna(subset=["lat", "lon"])
    xyz = latlon_to_xyz(df["lat"].to_numpy(float), df["lon"].to_numpy(float))
    return xyz, df["country"].astype(str).str.strip().tolist()


def evaluate(run: dict, ref_xyz, ref_country) -> dict:
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr
    from scipy.spatial import procrustes

    names = run["val_names"]
    t_lat, t_lon = np.array(run["val_lat"]), np.array(run["val_lon"])
    p_lat, p_lon = np.array(run["pred_lat"]), np.array(run["pred_lon"])
    t_xyz, p_xyz = latlon_to_xyz(t_lat, t_lon), latlon_to_xyz(p_lat, p_lon)
    tgt_country = [n.split(",")[-1].strip() for n in names]

    tree = cKDTree(ref_xyz)
    d, idx = tree.query(p_xyz, k=1)
    # chord -> great-circle km
    near_km = 2 * 6371.0 * np.arcsin(np.clip(d / 2, 0, 1))
    country_acc = float(np.mean([ref_country[j] == c for j, c in zip(idx, tgt_country)]))
    land_frac = float((near_km <= 150).mean())

    # centroid rho over countries with >=5 val points
    by = defaultdict(list)
    for i, c in enumerate(tgt_country):
        by[c].append(i)
    keys = [c for c, ii in by.items() if len(ii) >= 5]
    rho = None
    if len(keys) >= 4:
        tc = np.stack([t_xyz[by[c]].mean(0) for c in keys])
        pc = np.stack([p_xyz[by[c]].mean(0) for c in keys])
        iu = np.triu_indices(len(keys), 1)
        dt = np.linalg.norm(tc[:, None] - tc[None], axis=-1)[iu]
        dp = np.linalg.norm(pc[:, None] - pc[None], axis=-1)[iu]
        rho = float(spearmanr(dt, dp).statistic)

    # 10-NN preservation on a sample
    m = min(1500, len(t_xyz))
    sel = np.random.default_rng(0).choice(len(t_xyz), m, replace=False)
    def knn(x):
        dd = np.linalg.norm(x[sel][:, None] - x[sel][None], axis=-1)
        np.fill_diagonal(dd, np.inf)
        return np.argsort(dd, 1)[:, :10]
    kt, kp = knn(t_xyz), knn(p_xyz)
    knn10 = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(kt, kp)]))

    _, _, disparity = procrustes(t_xyz, p_xyz)

    out = {"median_km": round(float(np.median(haversine_km(p_lat, p_lon, t_lat, t_lon))), 1),
           "acc500": round(float((haversine_km(p_lat, p_lon, t_lat, t_lon) <= 500).mean()), 4),
           "country_acc": round(country_acc, 4), "land_frac": round(land_frac, 4),
           "cent_rho": round(rho, 4) if rho is not None else None,
           "knn10": round(knn10, 4), "procrustes": round(float(disparity), 5),
           "n_val": len(names)}

    # by-country-TRAIN-frequency buckets (global-split runs only): the only
    # way to see whether balanced sampling helped the tail vs just moving the
    # median. Buckets by # training cities of the val city's country.
    if run.get("loss"):
        from collections import Counter
        from train_geo_model import load_rows
        full_texts, _, tr_countries, _, _ = load_rows("geo_dataset.parquet", None)
        n_va_g = int(len(full_texts) * 0.10)
        pool_c = tr_countries[n_va_g:][:run["rows"]]
        cnt = Counter(pool_c)
        km_all = haversine_km(p_lat, p_lon, t_lat, t_lon)
        buckets = {"<20": [], "20-100": [], "100-1k": [], ">1k": []}
        for i, c in enumerate(tgt_country):
            k = cnt.get(c, 0)
            b = "<20" if k < 20 else "20-100" if k < 100 else "100-1k" if k < 1000 else ">1k"
            buckets[b].append(km_all[i])
        out["by_train_freq"] = {b: {"n": len(v), "median_km": round(float(np.median(v)), 1)}
                                for b, v in buckets.items() if v}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--append", action="store_true", help="append rows to FINDINGS.md")
    args = p.parse_args()

    ref_xyz, ref_country = load_reference()
    rows = []
    for path in args.runs:
        run = json.loads(Path(path).read_text())
        m = evaluate(run, ref_xyz, ref_country)
        b1 = run.get("baselines", {}).get("B1_country_centroid", {})
        rows.append((run["tag"], run["format"], run["rows"], m, b1))
        print(f"{run['tag']:>24}  median {m['median_km']:>7} km · acc500 {m['acc500']:.3f} "
              f"· country {m['country_acc']:.3f} · land {m['land_frac']:.3f} "
              f"· ρ {m['cent_rho']} · knn10 {m['knn10']} · procrustes {m['procrustes']} "
              f"| B1 median {b1.get('median_km', float('nan')):.0f} km")

    if args.append:
        lines = ["", "| run | fmt | rows | median km | acc500 | country | land | cent ρ | knn10 | procrustes | B1 median km |",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
        for tag, fmt, n, m, b1 in rows:
            lines.append(f"| {tag} | {fmt} | {n} | {m['median_km']} | {m['acc500']} | "
                         f"{m['country_acc']} | {m['land_frac']} | {m['cent_rho']} | "
                         f"{m['knn10']} | {m['procrustes']} | {round(b1.get('median_km', 0))} |")
        with open("FINDINGS.md", "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("appended to FINDINGS.md")


if __name__ == "__main__":
    main()
