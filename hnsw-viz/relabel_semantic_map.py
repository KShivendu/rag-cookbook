#!/usr/bin/env python3
"""Relabel the countries of an existing semantic_map JSON via claude -p,
in place — without recomputing layouts/metrics. Members and MMR sampling are
reconstructed from the JSON + the embedding index.

Usage: python relabel_semantic_map.py --json semantic_map_v2_8000.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from build_semantic_map import extract_vectors, llm_label, mmr_sample, unit_normalize


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", default="semantic_map_v2_8000.json")
    p.add_argument("--index", default="hnsw_index_cities_geonames_8000.bin")
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--sample", type=int, default=40)
    p.add_argument("--mmr-lambda", type=float, default=0.55)
    args = p.parse_args()

    path = Path(args.json)
    data = json.loads(path.read_text(encoding="utf-8"))
    vecs_unit = unit_normalize(extract_vectors(args.index, args.dim))
    names = [c["name"] for c in data["cities"]]
    cids = np.array([c["cid"] for c in data["cities"]])

    for country in data["countries"]:
        cid = country["cid"]
        members = np.where(cids == cid)[0]
        if len(members) == 0:
            continue
        centroid = unit_normalize(vecs_unit[members].mean(0, keepdims=True))[0]
        sample_idx = mmr_sample(vecs_unit, members, centroid, args.sample, args.mmr_lambda)
        print(f"country {cid} ({len(members)}) → labeling…", flush=True)
        label = llm_label([names[i] for i in sample_idx])
        print(f"  → '{label}'", flush=True)
        country["label"] = label

    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Relabeled {len(data['countries'])} countries in {path}")


if __name__ == "__main__":
    main()
