#!/usr/bin/env python3
"""B2 baseline: frozen mxbai-embed-large + ridge probe → (lat,lon).

Tests whether a general-purpose text embedding already encodes geography
LINEARLY, under the exact same global split/val as the trained runs.
Embeds all ~165k strings on a Modal GPU (fastembed, same model as the viz),
fits closed-form ridge (1024+1 → 3 unit-sphere xyz) in-container, returns
only the val predictions. Writes geo_model_runs/B2_probe.json in the same
record shape as train_geo_model.py so eval_geo_model.py works on it.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

import modal

app = modal.App("geo-b2-probe")
img = (modal.Image.from_registry(
        "nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04", add_python="3.11")
       .pip_install("onnxruntime-gpu==1.22.0", "fastembed-gpu", "numpy"))


@app.function(gpu="A10G", image=img, timeout=5400, memory=32768)
def embed_and_probe(payload: bytes, lam: float = 1.0):
    from fastembed import TextEmbedding
    import numpy as np
    z = np.load(io.BytesIO(payload), allow_pickle=True)
    texts_tr, texts_va = list(z["texts_tr"]), list(z["texts_va"])
    Y = np.asarray(z["xyz_tr"], dtype=np.float32)

    m = TextEmbedding(model_name="mixedbread-ai/mxbai-embed-large-v1", cuda=True)
    def emb(ts):
        return np.array(list(m.embed(ts, batch_size=256)), dtype=np.float32)
    print(f"embedding train {len(texts_tr)}…", flush=True)
    Etr = emb(texts_tr)
    print(f"embedding val {len(texts_va)}…", flush=True)
    Eva = emb(texts_va)

    X = np.hstack([Etr, np.ones((len(Etr), 1), dtype=np.float32)])
    A = X.T @ X + lam * np.eye(X.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, X.T @ Y)
    P = np.hstack([Eva, np.ones((len(Eva), 1), dtype=np.float32)]) @ W
    return P.astype(np.float32).tobytes(), int(P.shape[0])


def main() -> None:
    # lazy: this module is imported inside the Modal container, which doesn't
    # have train_geo_model (or pandas) — only the remote fn's deps.
    from train_geo_model import (SEED, km_metrics, latlon_to_xyz, load_rows,
                                 xyz_to_latlon)
    full_texts, _, _, lat, lon = load_rows("geo_dataset.parquet", None)
    full_texts = np.array(full_texts, dtype=object)
    N = len(full_texts)
    n_va = int(N * 0.10)
    va, tr = np.arange(0, n_va), np.arange(n_va, N)
    xyz = latlon_to_xyz(lat, lon)

    buf = io.BytesIO()
    np.savez_compressed(buf, texts_tr=full_texts[tr], texts_va=full_texts[va],
                        xyz_tr=xyz[tr])
    with modal.enable_output(), app.run():
        pbytes, npred = embed_and_probe.remote(buf.getvalue())
    P = np.frombuffer(pbytes, dtype=np.float32).reshape(npred, 3)
    pl, pg = xyz_to_latlon(P)
    final = km_metrics(pl, pg, lat[va], lon[va])
    rec = {"tag": "B2_probe_mxbai_ridge", "stage": "baseline", "format": "full",
           "model": "frozen mxbai-embed-large-v1 + ridge", "rows": len(tr),
           "loss": "probe", "seed": SEED, "final": final,
           "val_names": list(full_texts[va]),
           "val_lat": [float(x) for x in lat[va]], "val_lon": [float(x) for x in lon[va]],
           "pred_lat": [round(float(x), 4) for x in pl],
           "pred_lon": [round(float(x), 4) for x in pg]}
    Path("geo_model_runs/B2_probe.json").write_text(json.dumps(rec), encoding="utf-8")
    print("B2 final:", json.dumps(final))


if __name__ == "__main__":
    main()
