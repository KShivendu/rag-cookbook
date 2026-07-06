#!/usr/bin/env python3
"""Train a text encoder to predict (lat, lon) from a city name — on Modal.

Model: sentence-transformers/all-MiniLM-L6-v2 (22M) + mean pooling + Linear
head to a 3D unit vector on the sphere (loss = 1 − cosine). Decoding to
(lat, lon) via asin/atan2 — no antimeridian/pole issues.

Input formats trained (both, per experiment plan):
  full  "City, State, Country"   (viz parity; includes gazetteer tokens)
  name  "City"                   (pure toponymy — no country giveaway)

Stages:
  --wiring   free local CPU pass over ~300 rows / 30 steps (catches deps,
             shapes, serialization before any GPU money is spent)
  --smoke    Modal A10G, 8k rows, 3 epochs (~2 min)
  --full     Modal A10G, all ~165k rows, 4 epochs (~30-45 min)

Baselines computed locally (no GPU): B0 global training centroid,
B1 country-token centroid lookup.

Outputs per run -> geo_model_runs/<run_id>.json:
  config, per-epoch val metrics (median/mean km, acc@100/500/1000),
  baselines, and val predictions (id, pred lat/lon) for offline analysis
  (country containment, centroid rho, Procrustes, land fraction, viz).
Checkpoints -> Modal Volume "geo-model-ckpts".
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path

import numpy as np

SEED = 42
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
R_EARTH = 6371.0


# ------------------------------------------------------------------ data --
def load_rows(parquet: str, limit: int | None, seed: int = SEED):
    import pandas as pd
    df = pd.read_parquet(parquet)
    for c in ("city", "state", "country"):
        df[c] = df[c].astype(str).str.strip()
    df = df[(df["city"] != "") & (df["country"] != "")]
    df["full"] = df.apply(
        lambda r: f"{r['city']}, {r['state']}, {r['country']}" if r["state"] and r["state"].lower() != "nan"
        else f"{r['city']}, {r['country']}", axis=1)
    df = df.drop_duplicates("full").reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle
    if limit:
        df = df.head(limit)
    lat = df["lat"].astype(float).to_numpy()
    lon = df["lon"].astype(float).to_numpy()
    return (df["full"].tolist(), df["city"].tolist(), df["country"].tolist(), lat, lon)


def latlon_to_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1).astype(np.float32)


def xyz_to_latlon(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)
    lat = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def km_metrics(pred_lat, pred_lon, lat, lon) -> dict:
    km = haversine_km(pred_lat, pred_lon, lat, lon)
    return {"median_km": float(np.median(km)), "mean_km": float(km.mean()),
            "p90_km": float(np.percentile(km, 90)),
            "acc100": float((km <= 100).mean()), "acc500": float((km <= 500).mean()),
            "acc1000": float((km <= 1000).mean())}


def baselines(tr_country, tr_lat, tr_lon, va_country, va_lat, va_lon) -> dict:
    # B0: global centroid of training points (on sphere)
    g = latlon_to_xyz(tr_lat, tr_lon).mean(0, keepdims=True)
    g_lat, g_lon = xyz_to_latlon(g)
    b0 = km_metrics(np.full_like(va_lat, g_lat[0]), np.full_like(va_lon, g_lon[0]), va_lat, va_lon)
    # B1: country-token centroid lookup (fallback to global)
    cent: dict[str, np.ndarray] = {}
    tr_xyz = latlon_to_xyz(tr_lat, tr_lon)
    for c in set(tr_country):
        m = [i for i, x in enumerate(tr_country) if x == c]
        cent[c] = tr_xyz[m].mean(0)
    pv = np.stack([cent.get(c, g[0]) for c in va_country])
    p_lat, p_lon = xyz_to_latlon(pv)
    b1 = km_metrics(p_lat, p_lon, va_lat, va_lon)
    return {"B0_global_centroid": b0, "B1_country_centroid": b1}


# ------------------------------------------------------------- training --
def train_eval(texts_tr, xyz_tr, texts_va, xyz_va, la_va, lo_va,
               epochs: int, batch: int, lr: float, device: str, max_len: int = 48,
               loss_kind: str = "geodesic", sample_w=None, train_seed: int = SEED) -> dict:
    """Runs locally (wiring) or inside the Modal container. Returns metrics +
    val predictions; everything JSON-native."""
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(train_seed)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    enc = AutoModel.from_pretrained(MODEL_NAME)

    class GeoHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = enc
            self.head = nn.Linear(384, 3)
        def forward(self, ids, mask):
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            v = self.head(pooled)
            return v / v.norm(dim=1, keepdim=True).clamp(min=1e-9)

    model = GeoHead().to(device)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": lr},
        {"params": model.head.parameters(), "lr": lr * 20}])
    y_tr = torch.tensor(np.ascontiguousarray(xyz_tr))
    n = len(texts_tr)
    steps_per_epoch = math.ceil(n / batch)
    # cosine decay with 5% warmup
    total_steps = max(1, steps_per_epoch * epochs)
    warm = max(1, int(total_steps * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    if sample_w is not None:
        sample_w = np.asarray(sample_w, dtype=np.float64)
        sample_w = sample_w / sample_w.sum()

    def encode(txts):
        return tok(txts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")

    @torch.no_grad()
    def predict(txts, bs=512):
        model.eval()
        out = []
        for i in range(0, len(txts), bs):
            b = encode(txts[i:i + bs])
            v = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            out.append(v.float().cpu().numpy())
        model.train()
        return np.concatenate(out)

    history = []
    t0 = time.time()
    rng = np.random.default_rng(train_seed)
    for ep in range(epochs):
        # balanced mode: bootstrap-resample by weight; else plain permutation
        order = (rng.choice(n, size=n, replace=True, p=sample_w)
                 if sample_w is not None else rng.permutation(n))
        tot = 0.0
        for s in range(steps_per_epoch):
            idx = order[s * batch:(s + 1) * batch]
            b = encode([texts_tr[i] for i in idx])
            ids, mask = b["input_ids"].to(device), b["attention_mask"].to(device)
            y = y_tr[idx].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                v = model(ids, mask)
            # loss in fp32 OUTSIDE autocast: bf16 eps (~8e-3) makes clamp(±1∓1e-6)
            # a no-op and arccos'(±1)=inf → NaN. atan2(‖v×y‖, v·y) is the
            # numerically-standard central angle, stable everywhere.
            v32, y32 = v.float(), y.float()
            d = (v32 * y32).sum(1)
            if loss_kind == "geodesic":
                loss = torch.atan2(torch.cross(v32, y32, dim=1).norm(dim=1), d).mean()
            else:  # "cos"
                loss = (1.0 - d).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        pv = predict(texts_va)
        pl, pg = xyz_to_latlon(pv)
        m = km_metrics(pl, pg, la_va, lo_va)
        m.update({"epoch": ep + 1, "train_loss": round(tot / steps_per_epoch, 5),
                  "elapsed_s": round(time.time() - t0, 1)})
        history.append(m)
        print(f"ep{ep+1} loss={m['train_loss']} median={m['median_km']:.0f}km "
              f"acc500={m['acc500']:.3f} ({m['elapsed_s']}s)", flush=True)

    pv = predict(texts_va)
    pl, pg = xyz_to_latlon(pv)
    # model weights for checkpointing
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return {"history": history, "final": km_metrics(pl, pg, la_va, lo_va),
            "pred_lat": [round(float(x), 4) for x in pl],
            "pred_lon": [round(float(x), 4) for x in pg],
            "elapsed_s": round(time.time() - t0, 1)}, buf.getvalue()


# --------------------------------------------------------------- modal ---
try:
    import modal

    _app = modal.App("geo-model-train")
    _vol = modal.Volume.from_name("geo-model-ckpts", create_if_missing=True)
    _img = (modal.Image.debian_slim(python_version="3.11")
            .pip_install("torch==2.4.1", "transformers==4.44.2", "numpy"))

    @_app.function(gpu="A10G", image=_img, timeout=5400, volumes={"/ckpt": _vol})
    def _train_remote(payload: bytes, epochs: int, batch: int, lr: float, tag: str,
                      loss_kind: str = "geodesic", train_seed: int = SEED):
        z = np.load(io.BytesIO(payload), allow_pickle=True)
        sw = z["sample_w"] if "sample_w" in z.files else None
        res, weights = train_eval(
            list(z["texts_tr"]), z["xyz_tr"], list(z["texts_va"]),
            z["xyz_va"], z["la_va"], z["lo_va"],
            epochs=epochs, batch=batch, lr=lr, device="cuda",
            loss_kind=loss_kind, sample_w=sw, train_seed=train_seed)
        Path(f"/ckpt/{tag}.pt").write_bytes(weights)
        _vol.commit()
        return res

    _HAS_MODAL = True
except ImportError:
    _HAS_MODAL = False


# ---------------------------------------------------------------- main ---
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", default="geo_dataset.parquet")
    p.add_argument("--wiring", action="store_true", help="free local CPU pass")
    p.add_argument("--smoke", action="store_true", help="Modal, 8k rows")
    p.add_argument("--full", action="store_true", help="Modal, all rows")
    p.add_argument("--formats", default="full,name")
    p.add_argument("--epochs", type=int, default=0, help="override")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--loss", choices=["geodesic", "cos"], default="geodesic")
    p.add_argument("--balance", action="store_true",
                   help="sample training batches with weight 1/sqrt(country_count)")
    p.add_argument("--limit", type=int, default=0, help="override train-pool size (dev curve)")
    p.add_argument("--train-seed", type=int, default=SEED,
                   help="training randomness only; the data split stays at SEED=42")
    p.add_argument("--out-dir", default="geo_model_runs")
    args = p.parse_args()

    if args.wiring:
        limit, epochs, batch, remote, stage = 300, 1, 64, False, "wiring"
    elif args.smoke:
        limit, epochs, batch, remote, stage = 8000, 3, args.batch, True, "smoke"
    elif args.full:
        limit, epochs, batch, remote, stage = None, 8, args.batch, True, "full"
    else:
        raise SystemExit("pick one of --wiring / --smoke / --full")
    if args.limit:
        limit = args.limit
    if args.epochs:
        epochs = args.epochs

    # GLOBAL split: val = first 10% of the FULL shuffled parquet, fixed across
    # all stages/sizes so every run (smoke, dev-curve, full) is directly
    # comparable. Training samples come from the remaining pool.
    full_texts, names, countries, lat, lon = load_rows(args.parquet, None)
    full_texts = np.array(full_texts, dtype=object)
    names = np.array(names, dtype=object)
    countries = np.array(countries, dtype=object)
    N = len(full_texts)
    n_va = int(N * 0.10)
    tr_pool = np.arange(n_va, N)
    tr_idx = tr_pool if limit is None else tr_pool[:limit]
    va_idx = np.arange(0, n_va)
    if args.wiring:
        va_idx = va_idx[:60]
    xyz = latlon_to_xyz(lat, lon)
    sl_va, sl_tr = va_idx, tr_idx  # numpy fancy-index "slices"
    print(f"stage={stage} train={len(tr_idx)} val={len(va_idx)} (global val of {n_va}) epochs={epochs}")
    # name-only leakage: dedup is on the FULL string, so bare city names can
    # repeat across the split. Report the overlap so R4 is read honestly.
    name_overlap = float(np.mean([x in set(names[sl_tr]) for x in names[sl_va]]))
    print(f"bare-name val↔train overlap: {name_overlap:.3f}")

    base = baselines(countries[sl_tr], lat[sl_tr], lon[sl_tr],
                     countries[sl_va], lat[sl_va], lon[sl_va])
    print("baselines:", json.dumps(base, indent=None))

    # optional country-balanced sampling weights (over the train subset)
    sample_w = None
    if args.balance:
        from collections import Counter
        cnt = Counter(countries[sl_tr])
        sample_w = np.array([1.0 / math.sqrt(cnt[c]) for c in countries[sl_tr]])

    out_dir = Path(args.out_dir); out_dir.mkdir(exist_ok=True)
    for fmt in [f.strip() for f in args.formats.split(",") if f.strip()]:
        texts = full_texts if fmt == "full" else names
        tag = (f"{stage}_{fmt}_{len(tr_idx)}_{args.loss}" + ("_bal" if args.balance else "")
               + (f"_s{args.train_seed}" if args.train_seed != SEED else ""))
        print(f"--- run {tag} ---", flush=True)
        if remote:
            if not _HAS_MODAL:
                raise SystemExit("pip install modal")
            buf = io.BytesIO()
            kw = dict(texts_tr=np.array(texts[sl_tr], dtype=object),
                      xyz_tr=xyz[sl_tr], texts_va=np.array(texts[sl_va], dtype=object),
                      xyz_va=xyz[sl_va], la_va=lat[sl_va], lo_va=lon[sl_va])
            if sample_w is not None:
                kw["sample_w"] = sample_w
            np.savez_compressed(buf, **kw)
            with modal.enable_output(), _app.run():
                res = _train_remote.remote(buf.getvalue(), epochs, batch, args.lr, tag, args.loss, args.train_seed)
        else:
            res, _w = train_eval(list(texts[sl_tr]), xyz[sl_tr], list(texts[sl_va]), xyz[sl_va],
                                 lat[sl_va], lon[sl_va], epochs=epochs, batch=batch,
                                 lr=args.lr, device="cpu", loss_kind=args.loss, sample_w=sample_w,
                                 train_seed=args.train_seed)
        record = {"tag": tag, "stage": stage, "format": fmt, "model": MODEL_NAME,
                  "rows": len(tr_idx), "epochs": epochs, "batch": batch, "lr": args.lr,
                  "loss": args.loss, "balance": bool(args.balance),
                  "name_overlap": round(name_overlap, 4),
                  "seed": SEED, "train_seed": args.train_seed, "baselines": base,
                  # NOTE: val_names stays the FULL string even for fmt=name —
                  # eval_geo_model.py parses country from it. Do not "fix".
                  "val_names": list(full_texts[sl_va]), "val_lat": [float(x) for x in lat[sl_va]],
                  "val_lon": [float(x) for x in lon[sl_va]], **res}
        out = out_dir / f"{tag}.json"
        out.write_text(json.dumps(record), encoding="utf-8")
        print(f"saved {out}  final={res['final']}")


if __name__ == "__main__":
    main()
