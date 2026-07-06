#!/usr/bin/env python3
"""Run a trained geo-model checkpoint over a viz dataset's city strings and
emit predicted coordinates + errors for map_viz_pred.html.

Output JSON: { stats{...}, cities:[{id, name, plat, plon, tlat, tlon, km, seen}] }
  seen = 1 if the exact string was in the model's training split.

Usage:
  python predict_geo_coords.py --ckpt geo_model_runs/smoke_full_8000.pt \
    --words words_cities_geonames_8000.js --geo cities_geonames_8000.geo.json \
    --out pred_coords_smoke_8000.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from build_semantic_map import load_names
from train_geo_model import (MODEL_NAME, SEED, haversine_km, load_rows,
                             xyz_to_latlon)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="geo_model_runs/smoke_full_8000.pt")
    p.add_argument("--words", default="words_cities_geonames_8000.js")
    p.add_argument("--geo", default="cities_geonames_8000.geo.json")
    p.add_argument("--parquet", default="geo_dataset.parquet")
    p.add_argument("--train-rows", type=int, default=8000,
                   help="row limit the ckpt was trained with (for seen-flag)")
    p.add_argument("--split", choices=["v1", "global"], default="v1",
                   help="v1 = pre-global-split ckpts (the first smoke); global = new ckpts")
    p.add_argument("--out", default="pred_coords_smoke_8000.json")
    args = p.parse_args()

    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    names = load_names(Path(args.words))
    geo = json.loads(Path(args.geo).read_text(encoding="utf-8"))
    assert len(names) == len(geo)

    # reconstruct the model's training split for the seen-in-training flag
    if args.split == "v1":
        full_texts, _, _, _, _ = load_rows(args.parquet, args.train_rows, seed=SEED)
        n_va = max(30, int(len(full_texts) * 0.10))
        train_set = set(full_texts[n_va:])
    else:  # global split (see train_geo_model.py main)
        full_texts, _, _, _, _ = load_rows(args.parquet, None, seed=SEED)
        n_va = int(len(full_texts) * 0.10)
        pool = full_texts[n_va:]
        train_set = set(pool[:args.train_rows] if args.train_rows else pool)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    class GeoHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(MODEL_NAME)
            self.head = nn.Linear(384, 3)
        def forward(self, ids, mask):
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            v = self.head(pooled)
            return v / v.norm(dim=1, keepdim=True).clamp(min=1e-9)

    model = GeoHead()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, len(names), 128):
            b = tok(names[i:i + 128], padding=True, truncation=True, max_length=48,
                    return_tensors="pt")
            v = model(b["input_ids"], b["attention_mask"])
            preds.append(v.numpy())
            if (i // 128) % 10 == 0:
                print(f"{i}/{len(names)}", flush=True)
    plat, plon = xyz_to_latlon(np.concatenate(preds))

    cities, kms, seen_kms, unseen_kms = [], [], [], []
    for i, name in enumerate(names):
        g = geo[i] or {}
        tlat, tlon = g.get("lat"), g.get("lon")
        km = float(haversine_km(np.array([plat[i]]), np.array([plon[i]]),
                                np.array([tlat]), np.array([tlon]))[0]) if tlat is not None else None
        seen = 1 if name in train_set else 0
        if km is not None:
            kms.append(km); (seen_kms if seen else unseen_kms).append(km)
        cities.append({"id": i, "name": name, "plat": round(float(plat[i]), 4),
                       "plon": round(float(plon[i]), 4),
                       "tlat": tlat, "tlon": tlon,
                       "km": round(km, 1) if km is not None else None, "seen": seen})

    def s(a):
        a = np.array(a)
        return {"n": len(a), "median_km": round(float(np.median(a)), 1),
                "mean_km": round(float(a.mean()), 1),
                "acc100": round(float((a <= 100).mean()), 4),
                "acc500": round(float((a <= 500).mean()), 4),
                "acc1000": round(float((a <= 1000).mean()), 4)}
    stats = {"overall": s(kms), "seen_in_train": s(seen_kms) if seen_kms else None,
             "unseen": s(unseen_kms) if unseen_kms else None,
             "ckpt": args.ckpt}
    Path(args.out).write_text(json.dumps({"stats": stats, "cities": cities},
                                         ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
