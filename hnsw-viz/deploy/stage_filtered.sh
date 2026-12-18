#!/usr/bin/env bash
# Stage the filtered HNSW prototype as /lab/hnsw-filtered without deploying it.
set -euo pipefail

cd "$(dirname "$0")/.."
SRC="$(pwd)"
STAGE="${STAGE:-/tmp/lab-stage/lab/hnsw-filtered}"

rm -rf "$STAGE"
mkdir -p "$STAGE/vendor"

cp "$SRC/map_viz_filtered.html" "$STAGE/index.html"
cp "$SRC/cities_geonames_10000.js" "$STAGE/"
cp "$SRC/qdrant_filtered_graph.json" "$STAGE/"
cp "$SRC/qdrant_filtered_search.js" "$STAGE/"
cp "$SRC/vendor/maplibre-gl.js" "$STAGE/vendor/"
cp "$SRC/vendor/maplibre-gl.css" "$STAGE/vendor/"
cp "$SRC/vendor/topojson-client.min.js" "$STAGE/vendor/"
cp "$SRC/vendor/countries-110m.json" "$STAGE/vendor/"

echo "Staged /lab/hnsw-filtered at: $STAGE"
echo "No files were uploaded."
