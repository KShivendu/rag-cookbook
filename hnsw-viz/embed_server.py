#!/usr/bin/env python3
"""
Tiny local server for hnsw-viz query mode (two models, one process).

Endpoints:
- GET  /health
- POST /embed   {"text":"..."} or {"texts":[...]}            -> mxbai text -> 1024-d
- POST /encode  {"lat":..,"lon":..} or {"coords":[[lat,lon]]} -> GeoCLIP -> 512-d
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from fastembed import TextEmbedding


DEFAULT_MODEL = "mixedbread-ai/mxbai-embed-large-v1"


def load_geoclip_location_encoder():
    """Load ONLY GeoCLIP's LocationEncoder (pure torch) without importing the
    geoclip package __init__, which pulls in the CLIP image side -> transformers
    -> torchvision (broken in this venv). Returns an .encode(coords)->list fn,
    or None if torch/geoclip are unavailable."""
    try:
        import torch
        import torch.nn.functional as F
        spec = importlib.util.find_spec("geoclip")
        if spec is None:
            return None
        pkg = spec.submodule_search_locations[0]
        for name, path in [("geoclip", pkg), ("geoclip.model", os.path.join(pkg, "model"))]:
            if name not in sys.modules:
                m = types.ModuleType(name)
                m.__path__ = [path]
                m.__package__ = name
                sys.modules[name] = m
        le = importlib.import_module("geoclip.model.location_encoder")
        enc = le.LocationEncoder().eval()

        def encode(coords: list) -> list:
            with torch.no_grad():
                t = torch.tensor(coords, dtype=torch.float32)  # [N,2] = [lat,lon]
                v = F.normalize(enc(t), dim=1)
            return v.cpu().tolist()

        return encode
    except Exception as exc:  # noqa: BLE001
        print(f"[geoclip] /encode unavailable: {exc}")
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local query embedding server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Embedding model (default: {DEFAULT_MODEL})")
    parser.add_argument("--cache-dir", default=None, help="Optional FastEmbed cache directory")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Inference threads (default: CPU cores - 1, min 1)",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Embed batch size (default: 64)")
    return parser.parse_args()


def extract_model_tokens(model: TextEmbedding, text: str) -> list[str]:
    # Use FastEmbed's underlying tokenizer for the exact embedding model in use.
    encoded = model.model.tokenize([text])[0]
    return [
        token
        for token, is_special in zip(encoded.tokens, encoded.special_tokens_mask)
        if not is_special
    ]


def build_model(args: argparse.Namespace) -> TextEmbedding:
    threads = args.threads
    if threads is None:
        cpu_count = os.cpu_count() or 1
        threads = max(1, cpu_count - 1)
    kwargs: dict[str, Any] = {"model_name": args.model, "threads": threads}
    if args.cache_dir:
        kwargs["cache_dir"] = args.cache_dir
    print(f"Loading model={args.model}, threads={threads}, batch_size={args.batch_size}")
    return TextEmbedding(**kwargs)




GEO_CKPT = "geo_model_runs/full_full_149165_geodesic_bal.pt"
_geo_model = None

def geo_predict(text: str):
    """Trained geo model (MiniLM + 3D head): text -> (lat, lon). Lazy-loaded."""
    global _geo_model
    if _geo_model is None:
        import numpy as np
        import torch
        from torch import nn
        from transformers import AutoModel, AutoTokenizer
        name = "sentence-transformers/all-MiniLM-L6-v2"
        tok = AutoTokenizer.from_pretrained(name)

        class GeoHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = AutoModel.from_pretrained(name)
                self.head = nn.Linear(384, 3)
            def forward(self, ids, mask):
                h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
                m = mask.unsqueeze(-1).float()
                pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
                v = self.head(pooled)
                return v / v.norm(dim=1, keepdim=True).clamp(min=1e-9)

        mdl = GeoHead()
        mdl.load_state_dict(torch.load(GEO_CKPT, map_location="cpu", weights_only=True))
        mdl.eval()
        _geo_model = (tok, mdl, torch, np)
    tok, mdl, torch, np = _geo_model
    with torch.no_grad():
        b = tok([text], padding=True, truncation=True, max_length=48, return_tensors="pt")
        v = mdl(b["input_ids"], b["attention_mask"]).numpy()[0]
    lat = float(np.degrees(np.arcsin(np.clip(v[2], -1, 1))))
    lon = float(np.degrees(np.arctan2(v[1], v[0])))
    return lat, lon, [float(x) for x in v]

def make_handler(model: TextEmbedding, model_name: str, batch_size: int, geoclip_encode=None):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)


        def _handle_geo(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                text = str(payload.get("text", "")).strip()
                if not text:
                    raise ValueError('missing "text"')
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            try:
                lat, lon, xyz = geo_predict(text)
                self._send_json(200, {"ok": True, "model": "geo-minilm-r3",
                                      "lat": lat, "lon": lon, "xyz": xyz})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"geo model: {exc}"})

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"ok": True, "model": model_name, "geoclip": geoclip_encode is not None, "geo_model": True})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/encode":
                self._handle_encode()
                return
            if self.path == "/geo":
                self._handle_geo()
                return
            if self.path != "/embed":
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"ok": False, "error": "Invalid JSON"})
                return

            texts: list[str]
            if isinstance(payload, dict) and "texts" in payload and isinstance(payload["texts"], list):
                texts = [str(x).strip() for x in payload["texts"] if str(x).strip()]
            elif isinstance(payload, dict) and "text" in payload:
                text = str(payload["text"]).strip()
                texts = [text] if text else []
            else:
                self._send_json(400, {"ok": False, "error": 'Body must include "text" or "texts"'})
                return

            if not texts:
                self._send_json(400, {"ok": False, "error": "No non-empty text to embed"})
                return

            t0 = time.perf_counter()
            vectors = [vec.tolist() for vec in model.embed(texts, batch_size=batch_size)]
            embed_ms = (time.perf_counter() - t0) * 1000.0
            tokens_per_text = [extract_model_tokens(model, text) for text in texts]
            self._send_json(
                200,
                {
                    "ok": True,
                    "model": model_name,
                    "count": len(vectors),
                    "dim": len(vectors[0]) if vectors else 0,
                    "embeddings": vectors,
                    "embed_ms": round(embed_ms, 2),
                    "tokens": tokens_per_text,
                    "query_tokens": tokens_per_text[0] if len(tokens_per_text) == 1 else None,
                },
            )

        def _handle_encode(self) -> None:
            if geoclip_encode is None:
                self._send_json(503, {"ok": False, "error": "GeoCLIP encoder not available"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"ok": False, "error": "Invalid JSON"})
                return
            if isinstance(payload, dict) and isinstance(payload.get("coords"), list):
                coords = [[float(c[0]), float(c[1])] for c in payload["coords"]]
            elif isinstance(payload, dict) and "lat" in payload and "lon" in payload:
                coords = [[float(payload["lat"]), float(payload["lon"])]]
            else:
                self._send_json(400, {"ok": False, "error": 'Body must include "lat"+"lon" or "coords"'})
                return
            t0 = time.perf_counter()
            vectors = geoclip_encode(coords)
            self._send_json(200, {
                "ok": True, "model": "geoclip-location-encoder",
                "count": len(vectors), "dim": len(vectors[0]) if vectors else 0,
                "embeddings": vectors, "vector": vectors[0] if vectors else None,
                "encode_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    args = parse_args()
    model = build_model(args)
    print("Loading GeoCLIP location encoder for /encode…")
    geoclip_encode = load_geoclip_location_encoder()
    print(f"  /encode {'ready' if geoclip_encode else 'DISABLED'}")
    handler = make_handler(
        model=model,
        model_name=args.model,
        batch_size=args.batch_size,
        geoclip_encode=geoclip_encode,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Server listening at http://{args.host}:{args.port}  (/embed mxbai, /encode geoclip)")
    server.serve_forever()


if __name__ == "__main__":
    main()

