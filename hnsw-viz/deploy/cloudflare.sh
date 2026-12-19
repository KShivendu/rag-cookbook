#!/usr/bin/env bash
# Deploy the HNSW + IVF map viz to Cloudflare (Worker "lab-viz" + R2 bucket "lab-viz").
# Public URL: https://www.kshivendu.dev/lab/{hnsw,ivf} (the blog rewrites these paths to the
# Worker); direct: https://lab-viz.kshivendu1.workers.dev/lab/{hnsw,ivf}.
#
#   ./deploy/cloudflare.sh            # stage, upload big indexes to R2, deploy the Worker
#
# Stages exactly like deploy.sh (same ASSETS + transform.py), then:
#   - page goes to <t>.html with <base href="/lab/<t>/">, so relative URLs work at /lab/<t>
#     with no trailing slash (Next.js strips it on the blog)
#   - files > 20 MB are packed as int8 (.q8, ~4x smaller; deploy/q8pack.py), go to R2, and the
#     page loads them by absolute Worker URL (skips Vercel). q8unpack.js, injected before the
#     page scripts, rebuilds the original float32 file in the browser, so feder is unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."                     # -> hnsw-viz/
SRC="$(pwd)"
ACCOUNT=1b13922554a7c7d856be61ad16cfb513    # personal account; overrides any CLOUDFLARE_ACCOUNT_ID in the shell
ORIGIN=https://lab-viz.kshivendu1.workers.dev
DIST="$SRC/.cf-dist"
BIG_LIMIT=$((20 * 1024 * 1024))
TARGETS=(hnsw ivf)
declare -A SRCFILE=( [hnsw]=map_viz_gl.html [ivf]=map_viz_ivf.html )
declare -A ASSETS=(
  [hnsw]="words_cities_geonames_8000.js hnsw_index_cities_geonames_8000.bin hnsw_index_geo_8000.bin cities_geonames_10000.js hnsw_index_geo_10000.bin qdrant_filtered_graph.json qdrant_filtered_search.js"
  [ivf]="cities_geonames_10000.js ivf_geo_10000.faiss ivf_search.js words_cities_geonames_8000.js ivf_geo_8000.faiss ivf_mxbai_8000.faiss"
)
WR=(npx --yes wrangler@latest)
export CLOUDFLARE_ACCOUNT_ID=$ACCOUNT

rm -rf "$DIST"; mkdir -p "$DIST/lab"
BIGS=()
for t in "${TARGETS[@]}"; do
  st="$DIST/lab/$t"; mkdir -p "$st"
  cp -r "$SRC/vendor" "$st/"
  page="$DIST/lab/$t.html"
  cp "$SRC/${SRCFILE[$t]}" "$page"
  python3 "$SRC/deploy/transform.py" "$t" "$page"
  sed -i "0,/<head>/s##<head>\n  <base href=\"/lab/$t/\">\n  <script src=\"q8unpack.js\"></script>#" "$page"
  cp "$SRC/deploy/cloudflare/q8unpack.js" "$st/"
  for a in ${ASSETS[$t]}; do
    if [ "$(stat -Lc %s "$SRC/$a")" -gt $BIG_LIMIT ]; then
      mkdir -p "$SRC/.q8"
      uv run --no-project --with faiss-cpu --with numpy python "$SRC/deploy/q8pack.py" "$SRC/$a" "$SRC/.q8/$a.q8" --verify
      BIGS+=("lab/$t/$a.q8|$SRC/.q8/$a.q8")
      sed -i "s#'$a'#'$ORIGIN/lab/$t/$a.q8'#g" "$page"   # absolute URL -> fetched from the Worker directly
      echo "  $t: $a ($(du -hL "$SRC/$a" | cut -f1)) -> int8 $(du -h "$SRC/.q8/$a.q8" | cut -f1) -> R2"
    else
      cp -L "$SRC/$a" "$st/"
    fi
  done
  echo "== staged $t: $(du -sh "$st" | cut -f1) assets + $(basename "$page")"
done
cat > "$DIST/index.html" <<'HTML'
<!doctype html><meta charset="utf-8"><title>lab</title>
<meta http-equiv="refresh" content="0; url=/lab/hnsw"><a href="/lab/hnsw">HNSW</a> · <a href="/lab/ivf">IVF</a>
HTML

"${WR[@]}" r2 bucket list 2>/dev/null | grep -q "name:.*lab-viz" || "${WR[@]}" r2 bucket create lab-viz
for b in "${BIGS[@]}"; do
  key="${b%%|*}"; file="${b#*|}"
  echo "== R2 put $key"
  "${WR[@]}" r2 object put "lab-viz/$key" --file "$file" --content-type application/octet-stream --remote 2>&1 | tail -1
done

echo "== deploy Worker"
(cd deploy/cloudflare && "${WR[@]}" deploy 2>&1 | grep -E "https://|Version ID|rror")

for p in /lab/hnsw /lab/ivf; do
  printf "== live %-10s -> HTTP %s\n" "$p" "$(curl -s -o /dev/null -w '%{http_code}' "$ORIGIN$p")"
done
echo "done."
