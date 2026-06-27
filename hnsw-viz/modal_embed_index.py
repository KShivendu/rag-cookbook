"""Embed dataset cities on Modal and persist embeddings to a Modal Volume.
Two modes:
  - text   : city name strings -> mxbai-embed-large-v1 (1024-d), GPU.
  - geoclip: city (lat,lon)     -> GeoCLIP location encoder (512-d), CPU.

The HNSW index is built locally afterwards (build_index_from_npy.py) — hnswlib
doesn't belong on the worker.

Smoke (cheap; validates the path):
  modal run modal_embed_index.py --mode text    --smoke
  modal run modal_embed_index.py --mode geoclip  --inp cities_geonames_8000.geo.json --out-name geoclip_8000.npy

Full (detached so a session drop can't kill it):
  modal run --detach modal_embed_index.py --mode text    --inp cities_geonames_50000.json     --out-name emb_50000.npy
  modal run --detach modal_embed_index.py --mode geoclip --inp cities_geonames_50000.geo.json --out-name geoclip_50000.npy

Then download + build the index locally:
  modal volume get hnsw-emb <out_name> .
  .venv/bin/python build_index_from_npy.py <out_name> <index.bin>
"""
import modal

app = modal.App("hnsw-embed-cities")
vol = modal.Volume.from_name("hnsw-emb", create_if_missing=True)

# torch wheels bundle their own CUDA/cuDNN (avoids the onnxruntime-gpu vs
# system-CUDA matching trap). One image serves both modes.
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "sentence-transformers", "geoclip", "torch", "numpy"
)


@app.function(image=image, gpu="a10g", timeout=1800, volumes={"/data": vol})
def embed_text(texts: list, out_name: str):
    """mxbai text embeddings (matches the local fastembed pipeline: CLS + L2 norm)."""
    import time
    import numpy as np
    import torch

    assert torch.cuda.is_available(), "CUDA not available on this worker"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1", device="cuda")
    t0 = time.perf_counter()
    vecs = model.encode(
        texts, batch_size=256, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    ).astype(np.float32)
    dt = time.perf_counter() - t0
    np.save(f"/data/{out_name}", vecs)
    vol.commit()
    print(f"[text] saved /data/{out_name} shape={tuple(vecs.shape)} in {dt:.1f}s "
          f"(gpu={torch.cuda.get_device_name(0)})")
    return list(vecs.shape), round(dt, 1)


@app.function(image=image, timeout=1800, volumes={"/data": vol})
def embed_geoclip(coords: list, out_name: str):
    """GeoCLIP location encoder: GPS [lat,lon] -> 512-d (CLIP-aligned), L2-normed.
    Tiny MLP, so CPU is plenty."""
    import time
    import numpy as np
    import torch
    import torch.nn.functional as F
    from geoclip import LocationEncoder

    enc = LocationEncoder().eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        t = torch.tensor(coords, dtype=torch.float32)  # [N, 2] = [lat, lon]
        vecs = F.normalize(enc(t), dim=1).cpu().numpy().astype(np.float32)
    dt = time.perf_counter() - t0
    np.save(f"/data/{out_name}", vecs)
    vol.commit()
    print(f"[geoclip] saved /data/{out_name} shape={tuple(vecs.shape)} in {dt:.1f}s")
    return list(vecs.shape), round(dt, 1)


@app.local_entrypoint()
def main(mode: str = "text",
         inp: str = "cities_geonames_50000.json",
         out_name: str = "emb_50000.npy",
         smoke: bool = False):
    import json
    data = json.load(open(inp))

    if mode == "geoclip":
        # inp is a *.geo.json array of {lat,lon}|null; preserve order, null -> [0,0]
        coords = [[g["lat"], g["lon"]] if g else [0.0, 0.0] for g in data]
        if smoke:
            coords = coords[:8]
            out_name = "geoclip_smoke.npy"
        shape, dt = embed_geoclip.remote(coords, out_name)
    else:
        texts = data
        if smoke:
            texts = texts[:8]
            out_name = "emb_smoke.npy"
        shape, dt = embed_text.remote(texts, out_name)

    print(f"done: mode={mode} shape={shape} embed={dt}s -> volume hnsw-emb/{out_name}")
    print(f"next: modal volume get hnsw-emb {out_name} .")
