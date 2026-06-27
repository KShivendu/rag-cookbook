#!/usr/bin/env python3
"""
Sample GeoNames cities for HNSW visualization datasets.

Design goals:
- Keep global coverage (country-stratified base).
- Inject ambiguous/hard examples (duplicate city names across regions).
- Keep deterministic outputs via random seed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build trimmed GeoNames city sets for HNSW viz.")
    parser.add_argument(
        "--input-parquet",
        required=True,
        help="Path to geo_dataset.parquet",
    )
    parser.add_argument(
        "--sizes",
        default="3000,8000,15000",
        help="Comma-separated output sizes (default: 3000,8000,15000)",
    )
    parser.add_argument(
        "--out-dir",
        default=".",
        help="Output directory (default: current dir)",
    )
    parser.add_argument(
        "--prefix",
        default="cities_geonames",
        help="Output file prefix (default: cities_geonames)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


def clean(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def build_corpus(df: pd.DataFrame) -> pd.DataFrame:
    required = ["city", "state", "country", "lat", "lon"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work = df[required].copy()
    for col in required:
        work[col] = work[col].map(clean)
    work = work[(work["city"] != "") & (work["country"] != "")]

    work["city_l"] = work["city"].str.lower()
    work["state_l"] = work["state"].str.lower()
    work["country_l"] = work["country"].str.lower()
    work["dedupe_key"] = (
        work["city_l"] + "|" + work["state_l"] + "|" + work["country_l"]
    )
    work = work.drop_duplicates("dedupe_key").reset_index(drop=True)

    work["city_name_count"] = work.groupby("city_l")["city_l"].transform("count")
    work["is_ambiguous"] = work["city_name_count"] > 1
    work["text"] = work.apply(
        lambda r: f"{r['city']}, {r['state']}, {r['country']}"
        if r["state"]
        else f"{r['city']}, {r['country']}",
        axis=1,
    )
    work["lat"] = pd.to_numeric(work["lat"], errors="coerce")
    work["lon"] = pd.to_numeric(work["lon"], errors="coerce")
    return work


def sample_for_size(work: pd.DataFrame, target: int, rng: np.random.Generator) -> pd.DataFrame:
    if target >= len(work):
        return work.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))

    # 65%: country-stratified base coverage.
    base_target = int(target * 0.65)
    country_counts = work["country_l"].value_counts()
    weights = np.sqrt(country_counts.values.astype(float))
    weights = weights / weights.sum()
    quotas = np.maximum(1, np.floor(weights * base_target).astype(int))

    # Fix rounding so sum(quotas) == base_target.
    quota_diff = int(base_target - quotas.sum())
    if quota_diff > 0:
        add_idx = np.argsort(-weights)[:quota_diff]
        quotas[add_idx] += 1
    elif quota_diff < 0:
        sub_idx = np.argsort(weights)
        for idx in sub_idx:
            if quota_diff == 0:
                break
            if quotas[idx] > 1:
                quotas[idx] -= 1
                quota_diff += 1

    selected_indices: set[int] = set()
    for (country, quota) in zip(country_counts.index.tolist(), quotas.tolist()):
        group = work[work["country_l"] == country]
        take = min(quota, len(group))
        if take <= 0:
            continue
        chosen = group.sample(n=take, random_state=int(rng.integers(0, 1_000_000)))
        selected_indices.update(chosen.index.tolist())

    selected = work.loc[list(selected_indices)]
    remaining = work.drop(index=list(selected_indices), errors="ignore")

    # 25%: ambiguous city names to stress nearest-neighbor ambiguity.
    amb_target = int(target * 0.25)
    amb_pool = remaining[remaining["is_ambiguous"]]
    if amb_target > 0 and len(amb_pool) > 0:
        amb_take = min(amb_target, len(amb_pool))
        amb = amb_pool.sample(n=amb_take, random_state=int(rng.integers(0, 1_000_000)))
        selected = pd.concat([selected, amb], ignore_index=False)
        remaining = remaining.drop(index=amb.index)

    # Rest: fill from tail/random remaining.
    need = target - len(selected)
    if need > 0 and len(remaining) > 0:
        filler = remaining.sample(
            n=min(need, len(remaining)),
            random_state=int(rng.integers(0, 1_000_000)),
        )
        selected = pd.concat([selected, filler], ignore_index=False)

    selected = selected.drop_duplicates("dedupe_key")
    if len(selected) > target:
        selected = selected.sample(n=target, random_state=int(rng.integers(0, 1_000_000)))
    return selected


def write_outputs(df: pd.DataFrame, out_dir: Path, prefix: str, size: int) -> tuple[Path, Path, Path, Path]:
    out_json = out_dir / f"{prefix}_{size}.json"
    out_js = out_dir / f"{prefix}_{size}.js"
    out_meta = out_dir / f"{prefix}_{size}.meta.json"
    out_geo = out_dir / f"{prefix}_{size}.geo.json"

    texts = df["text"].tolist()
    geo_coords: list[dict[str, float] | None] = []
    for _, row in df.iterrows():
        lat = row.get("lat")
        lon = row.get("lon")
        if pd.notna(lat) and pd.notna(lon):
            geo_coords.append({"lat": float(lat), "lon": float(lon)})
        else:
            geo_coords.append(None)

    out_json.write_text(json.dumps(texts, ensure_ascii=False, indent=2), encoding="utf-8")
    out_geo.write_text(json.dumps(geo_coords, ensure_ascii=False, indent=2), encoding="utf-8")
    out_js.write_text(
        "export const mediaUrls = "
        + json.dumps(texts, ensure_ascii=False)
        + "\n\nexport const geoCoords = "
        + json.dumps(geo_coords, ensure_ascii=False)
        + "\n\nexport default mediaUrls\n",
        encoding="utf-8",
    )
    meta = {
        "rows": len(df),
        "countries": int(df["country_l"].nunique()),
        "ambiguous_city_rows": int(df["is_ambiguous"].sum()),
        "ambiguous_city_ratio": round(float(df["is_ambiguous"].mean()), 4),
        "template": "city, state, country",
    }
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_json, out_js, out_meta, out_geo


def main() -> None:
    args = parse_args()
    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_parquet(Path(args.input_parquet).resolve())
    work = build_corpus(raw_df)
    rng = np.random.default_rng(args.seed)

    print(
        f"Loaded {len(raw_df)} rows -> {len(work)} unique city/state/country rows across "
        f"{work['country_l'].nunique()} countries."
    )

    for size in sizes:
        sampled = sample_for_size(work, size, rng)
        out_json, out_js, out_meta, out_geo = write_outputs(sampled, out_dir, args.prefix, size)
        print(
            f"[{size}] wrote {len(sampled)} rows | countries={sampled['country_l'].nunique()} | "
            f"ambiguous={sampled['is_ambiguous'].mean():.2%}\n"
            f"  - {out_json}\n  - {out_js}\n  - {out_meta}\n"
            f"  - {out_geo}"
        )


if __name__ == "__main__":
    main()
