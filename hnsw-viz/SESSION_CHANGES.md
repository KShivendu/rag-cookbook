# Session Changes (hnsw-viz)

This file captures what was changed in recent agent sessions so you don't have to reconstruct history from memory.

## Important clarification

- The large bundled library file `vendor/feder-local.js` was updated by copying a fresh local build from `../feder/dist/index.js` (not edited manually).
- A copy of that bundle was made into `feder-fork/dist/feder-local.js` as a baseline snapshot.
- Most behavior changes were implemented in `index_server.html` (app wrapper/UI layer), and later a small Feder TS change was also made (`onSearchProgress` hook) and rebuilt.

## Files added

- `prepare_coco_sentences_2017.py`
  - Builds a clean 5k sentence set from COCO-style captions JSON.
  - Writes:
    - `sentences_coco_2017_5k.json`
    - `sentences_coco_2017_5k.js`
    - `sentences_coco_2017_5k.meta.json`

- `embed_server.py`
  - Tiny local HTTP server for query-time embedding generation.
  - Endpoints:
    - `GET /health`
    - `POST /embed`

- `dataset_scripts/`
  - `download_coco2017_annotations_direct.py`
  - `download_coco2017_captions_hf.py`
  - `README.md`

- `feder-fork/` (nested git repo)
  - `.gitignore`
  - `README.md`
  - `scripts/sync-to-hnsw-viz.sh`
  - `dist/feder-local.js` (copied snapshot of current bundle)

## Main file updated

- `index_server.html`
  - Switched default dataset/index to COCO 2017 5k sentence assets:
    - `sentences_coco_2017_5k.js`
    - `hnsw_index_coco_2017_5k.bin`
  - Renamed UI wording from words-focused to query/results-focused.
  - Added embedding server controls and free-text query mode:
    - If server connected: arbitrary query embedding + vector search.
    - If server unavailable: indexed-only behavior remains.
  - Added mouse camera controls:
    - wheel zoom at cursor
    - click-drag panning (hand tool style)
    - reset camera on "Reset Zoom"
  - Existing button zoom remains available.

## Generated assets

- `annotations/captions_train2017.json`
- `sentences_coco_2017_5k.json`
- `sentences_coco_2017_5k.js`
- `sentences_coco_2017_5k.meta.json`
- `hnsw_index_coco_2017_5k.bin`

## Runtime note

- Embedding server was started on:
  - `http://127.0.0.1:8765`

## Session update (latest)

- `feder` library was changed in TS source and rebuilt locally:
  - `../feder/federjs/Types/visData/visDataHnswDefault.ts`
    - added `THnswSearchProgress`
    - added optional `onSearchProgress` callback in HNSW view params
  - `../feder/federjs/FederView/hnswView/HnswSearchView/index.ts`
    - emits timer progress (`t`, `p`, `duration`) through `onSearchProgress`
  - rebuilt artifact: `../feder/dist/index.js`
- `hnsw-viz` now uses local feder build:
  - `vendor/feder-local.js` copied from `../feder/dist/index.js`
  - `index_server.html` imports `./vendor/feder-local.js` (not unpkg)
- UI/features in `index_server.html`:
  - start-word picker + autocomplete from `words.js`
  - random start on load
  - zoom controls and full-viewport sizing fixes
  - Top-K side panel that updates during traversal using feder progress callback
- word list split:
  - `words.js` now exports:
    - `export const mediaUrls = [...]`
    - `export default mediaUrls`
- local index generation utility added:
  - `build_hnsw_mixedbread.py`
  - supports local FastEmbed model (`mixedbread-ai/mxbai-embed-large-v1`) + HNSW build
  - supports input sources: `words.js`, `.txt`, `.csv`, `.json`

## Session update (latest - UMAP + dataset upgrades)

- Feder TS source updates (rebuilt into `../feder/dist/index.js`, then copied to `vendor/feder-local.js`):
  - `../feder/federjs/Types/searchRecords/searchRecordsHnsw.ts`
    - added `visitedVectors` and `targetVector` to HNSW search records.
  - `../feder/federjs/FederIndex/searchHandler/hnswSearch/index.ts`
    - returns visited vectors + query target vector with search records.
  - `../feder/federjs/Types/visData/visDataHnswDefault.ts`
    - added HNSW layout options: `projectMethod`, `projectParams`.
  - `../feder/federjs/FederLayout/visDataHandler/hnsw/defaultLayoutParamsHnsw.ts`
    - added projection defaults (force fallback, seeded UMAP params).
  - `../feder/federjs/FederLayout/visDataHandler/hnsw/search/index.ts`
    - added optional UMAP projection path for HNSW search layout.
    - fixed target-node projection alignment for UMAP (white target now mapped in same projected space).
    - force-layout fallback retained for reliability.
  - `../feder/federjs/FederView/hnswView/HnswSearchView/updateStaticPanel.ts`
    - redesigned stats panel with richer per-level traversal diagnostics:
      - entry -> best node
      - node/link coverage + percentages
      - distance avg/range
      - node-role and edge-type mixes
      - corrected `ef_construction` label typo.
  - `../feder/federjs/FederView/hnswView/defaultViewParamsHnsw.ts`
    - minor visual tuning (panel width, layer/link/node styling tweaks).

- `index_server.html` updates:
  - added index file picker + highlighted selected filename badge.
  - added projection dropdown (`UMAP` / `Force`) and live rerun on switch.
  - added index-aware vocabulary guard:
    - start-word autocomplete is now derived from currently loaded index size.
    - out-of-range words show clear status instead of crashing.
  - current defaults switched to kids/common dataset:
    - words: `words_kids_common_5k.js`
    - index: `hnsw_index_kids_common_5k.bin`

- New generated datasets/artifacts:
  - `popular_words_focus.json`
  - `words_popular_3k.js`
  - `hnsw_index_popular_3k.bin`
  - `kids_common_words_5k.json`
  - `words_kids_common_5k.js`
  - `hnsw_index_kids_common_5k.bin`

- Notes:
  - 3k build (`hnsw_index_popular_3k.bin`) succeeded using local cache (`--cache-dir ./fastembed_cache`).
  - 5k build (`hnsw_index_kids_common_5k.bin`) succeeded; `dog/cat/house` queries verified in UI.

## Session update (latest - Top-K + hop distance tooltip)

- Feder library files were **not** changed in this session:
  - no edits to `vendor/feder-local.js`
  - no edits to feder TS source files
- `index_server.html` updates:
  - fixed Top-K panel values showing `-1` by ignoring invalid placeholder distances in progressive trace records.
  - made Top-K score rendering defensive (`dis`/`distance`/`score` fallback, `n/a` for missing).
  - added hover tooltip for hop edges in HNSW search view.
  - tooltip now shows both:
    - `l2`: Euclidean distance computed from original vectors (`visitedVectors`)
    - `2d`: projected on-canvas distance between the rendered hop endpoints
  - added nearest-visible-edge detection so tooltip appears only when cursor is near a rendered hop.
- Verification artifacts captured:
  - `hnsw-viz-topk-fixed-1.png`
  - `hnsw-viz-topk-fixed-2.png`
  - `hnsw-viz-hop-distance-tooltip.png`
  - `hnsw-viz-hop-tooltip-l2-and-2d.png`

## Session update (latest - index-matched labels + all-layer-points overlay)

- `index_server.html`:
  - file picker now loads the words/labels module that matches the selected
    `.bin` (derived as `words_<key>.js` / `sentences_<key>.js`, explicit map for
    known datasets) instead of always using `words_cities_geonames_8000.js`;
    warns in the status bar when no matching list is found.
  - added a **"Show all layer points"** toggle: projects and draws every node
    present on layers L1+ (not just traversed nodes) as a faint background
    overlay. UMAP projection only. Wired via `setSearchParams({ includeAllLevelNodes })`.
    Background nodes are slate-grey (`#A7B0C0`) and are hoverable/clickable
    (label tooltip) like traversal nodes.
  - **cache fix**: the feder bundle is now loaded via a cache-busting dynamic
    import (`import('./vendor/feder-local.js?ts=' + Date.now())`) so a rebuilt
    bundle is always picked up. Serve the dir with the no-cache static server
    (`scratchpad/nocache_server.py`) during development.

- Feder TS source changed and rebuilt (`npm run build` → `dist/index.js` → copied to `vendor/feder-local.js`):
  - `Types/index.ts`: `TSearchParams.includeAllLevelNodes`.
  - `Types/searchRecords/searchRecordsHnsw.ts`: `TSearchRecordsHnsw.levelNodes`.
  - `Types/visData/visDataHnswDefault.ts`: `TVisDataHnswNode.isBackground`,
    `TVisDataHnswSearchView.backgroundNodesLevels`, and
    `backgroundNode{Fill,Opacity,R}` view params.
  - `FederIndex/searchHandler/hnswSearch/index.ts`: emits `levelNodes` (per-level
    full membership via `linkLists_levels[i].length`) when `includeAllLevelNodes`.
  - `FederLayout/visDataHandler/hnsw/search/index.ts`: projects visited + all
    level-node vectors together (same UMAP space); builds `backgroundNodesLevels`
    (excludes L0 and already-drawn traversal nodes).
  - `FederView/hnswView/HnswSearchView/renderBackgroundNodes.ts` (new) + hooked
    into `transitionSearchView.ts` (drawn behind links/traversal nodes); stored in
    `HnswSearchView`. `mouse2node` (in `HnswSearchView/index.ts`) now hit-tests
    background nodes too so they are hoverable/clickable.
  - `FederView/hnswView/defaultViewParamsHnsw.ts`: background-node style defaults.

- Verification artifacts:
  - `hnsw-viz-run-check.png` (default view)
  - `.playwright-mcp/all-points-on.png` (overlay enabled)

## Session update (latest - world-map traversal viz)

- New standalone page `map_viz.html` (geonames 8k only): animates the HNSW
  search trajectory on a 2D world map.
  - Search via feder index only (`new Feder({source:'hnswlib'})` →
    `federIndex.getSearchRecords`); reuses the `buildSearchStepEvents` trace.
  - Greedy best-path (entry + each `update_best`) drawn as animated great-circle
    arcs (`d3.geoInterpolate`, antimeridian handled by `geoPath`); faint
    dataset backdrop (all 8k cities) + visited highlights + query-target marker
    + Top-K stars. Shows how semantic neighbors converge geographically.
  - d3.geoEquirectangular + pan/zoom; play/pause/scrub/speed controls.
  - Free-text queries via the embed server (port 8766); city queries by
    name/random use the real lat/lon from `geoCoords`.
  - Self-stopping rAF loop (idles when paused).
  - greedy arcs colored per HNSW level (L0..L3) with a matching legend.
- Vendored offline assets in `vendor/`: `d3.v7.min.js`,
  `topojson-client.min.js`, `countries-110m.json` (world-atlas).
- Verification: `.playwright-mcp/map-viz-final.png`, `.playwright-mcp/map-viz-levels.png`.

## Session update (latest - maplibre globe/flat variant)

- New `map_viz_gl.html`: same traversal viz built fully on **maplibre-gl@5**
  (modeled on axiom-labs `token_map.html`).
  - minimal style (no external tiles): ocean background + country fill/line
    from local `countries-110m.json` (via topojson-client). Real lng/lat, so
    `geoCoords` map natively.
  - **2D/3D toggle**: `map.setProjection({type:'mercator'|'globe'})` — flat map
    or spinnable Earth; same great-circle arc geometry renders on both.
  - traversal as maplibre GeoJSON sources/layers: visited circles, per-level
    colored arc lines (`line-color: ['get','color']`), head circle; query
    target + Top-K as DOM markers. Reuses the same search/trace/greedy logic.
  - great-circle arcs computed via spherical slerp with longitude unwrap for
    clean antimeridian crossings (renderWorldCopies handles the wrap).
- Vendored: `vendor/maplibre-gl.js`, `vendor/maplibre-gl.css` (v5).
- Note: maplibre globe keeps a render loop, so headless screenshots need the
  camera to settle first.
- Verification: `.playwright-mcp/map-gl-flat.png`, `.playwright-mcp/map-gl-globe.png`.

## Session update (latest - geographic HNSW source)

- `build_hnsw_geo.py` (new): builds an HNSW index from real lat/long instead of
  embeddings. Each city -> 3D unit-sphere vector, so L2 nearest neighbours equal
  great-circle nearest neighbours globally (no pole distortion / antimeridian
  seam). Row order preserved -> stays aligned with `words_cities_geonames_8000.js`.
  Output: `hnsw_index_geo_8000.bin` (M=16, ef_construction=200, dim=3).
- Both map viz pages get a **Source** dropdown:
  - Embedding (mxbai) -> `hnsw_index_cities_geonames_8000.bin`
  - Geographic (lat/long) -> `hnsw_index_geo_8000.bin`
  Switching re-inits feder and replays the last query (direct contrast).
  Free-text queries are disabled for the geographic source (no text->3D).
- Verification: `.playwright-mcp/map-gl-geo-source.png` — geo source returns
  truly nearby cities (Top-K within a few hundred km).

## Session update (latest - lat/lon + click + hover)

- `map_viz_gl.html`: in geographic mode you can search from an arbitrary point
  by typing "lat, lon" or clicking the map/globe (`e.lngLat` works on both
  projections); the clicked point becomes the query target.
- hover any city dot to see a tooltip with its name + top HNSW level (in the
  active index). Backed by a new feder API `federIndex.getHnswNodeLevels()`
  (label -> top level from `linkLists_levels`), rebuilt into the bundle.
  City point features (backdrop/visited/head) carry `id` + `level`.

## Session update (latest - larger 50k cities dataset)

- Integrated a much larger cities dataset (default), keeping 8k as an option.
  - Source: full `geo_dataset.parquet` (167,991 rows / 165,738 unique cities).
  - `dataset_scripts/sample_geonames_for_hnsw.py --sizes 50000` ->
    `cities_geonames_50000.{js,json,geo.json,meta.json}` (50k rows, 245
    countries, ~35% ambiguous names).
  - geo index: `build_hnsw_geo.py` -> `hnsw_index_geo_50000.bin`.
  - embedding index (50k): generated on **Modal GPU** (the local CPU build is
    ~30 min and dies on session teardown). `modal_embed_index.py` embeds on an
    A10G with torch + sentence-transformers `mixedbread-ai/mxbai-embed-large-v1`
    (`normalize_embeddings=True`, matches fastembed's CLS+norm), persists
    `emb_50000.npy` to a Modal Volume (`hnsw-emb`). 50k embedded in ~13s.
    Then `modal volume get hnsw-emb emb_50000.npy .` and
    `build_index_from_npy.py emb_50000.npy hnsw_index_cities_geonames_50000.bin`
    (local hnswlib, M=16, efc=32). Layers: L0:50000 L1:3043 L2:168 L3:9.
    Modal notes: don't build hnswlib on the GPU image (compiler trips); don't
    use fastembed-gpu/onnxruntime-gpu (CUDA-version mismatch) — torch wheels
    bundle their own CUDA. Run `--detach` so a session drop can't kill it.
  - (legacy local path still exists: `build_hnsw_mixedbread.py --input <.json>`,
    CPU; the `.js` regex parser trips on city names containing `]`, so use `.json`.)
- `map_viz_gl.html`: added a **Dataset** dropdown (Geonames 50k default, 8k
  kept). Words/geoCoords are imported dynamically per dataset; the index is
  `DATASETS[dataset][embed|geo]`. Missing indexes (e.g. still building) are
  detected via a HEAD pre-check and reported cleanly.
- Convention: large embedding `.bin` files stay local/regenerable (not
  committed); small geo `.bin`, dataset scripts, and source parquet are tracked.
- Always-on **L2/L3 hubs**: a dedicated `hubs` maplibre layer draws every L2
  (purple) and L3 (green) node colored by level, independent of the dataset
  backdrop toggle and the traversal animation (`circle-sort-key` puts L3 on
  top; hover hit-tests hubs too). Rebuilt per index in `rebuildAllCities`.

## Session update (latest - GeoCLIP source + click-to-query)

- Added a **third Source: GeoCLIP (learned location)**. GeoCLIP's location
  encoder maps `(lat,lon)` -> 512-d in a CLIP-aligned "what a place looks like"
  space (neighbors group by terrain/biome, not pure proximity or name).
  - Embedded on Modal (CPU; tiny MLP) via `modal_embed_index.py --mode geoclip`,
    normalized, persisted to the `hnsw-emb` Volume.
  - Indexes built locally (`build_index_from_npy.py`): `hnsw_index_geoclip_{8000,50000}.bin`
    (512-d). `DATASETS[ds].geoclip` in the viz; Source dropdown entry added.
  - GeoCLIP queries: indexed city / random / click-snap (no free-text/coords —
    would need a GeoCLIP server).
- **Click-to-query in all modes**: geo -> exact clicked coord; embed/geoclip ->
  snap to nearest indexed city by great-circle distance (`nearestCityId`) and
  query that city's stored (full-location) vector. Crosshair cursor everywhere.
- **Bug fixed**: the on-disk `hnsw_index_cities_geonames_50000.bin` was corrupt
  (interrupted write) -> garbage neighbors. The npy was fine; rebuilt from
  `emb_50000.npy` and integrity-checked. Lesson: after `build_index_from_npy.py`,
  verify a self-query returns the city itself at dist 0.
- Query UI: the resolved **full** "City, State, Country" now shows in the panel
  ("Query: …"), the target marker, and the query text box (synced on click/random).
- **Mobile / LinkedIn responsive layout**: `@media` rules shrink the chrome,
  turn the panel into a compact bottom sheet, and make controls a slim
  horizontally-scrollable bar on phones. Verified on a 390x844 viewport:
  tap-to-snap-query, animation advancing, hubs, and both globe/flat all work.
- **Index download progress bar**: `loadIndex` now streams the `.bin` itself
  (ReadableStream + Content-Length), shows a top progress bar
  ("downloading index… 71% (144/202 MB)"), then hands the in-memory blob to
  feder via a blob URL (revoked after load). Big help for the larger indexes.
- **Default dataset is now 8k** (50k embed is ~203MB — too heavy to auto-load).
- **Free-text (mxbai) over the network**: the embed-server URL now defaults to
  `http://<page-host>:8766` (was hardcoded 127.0.0.1, which broke for tailscale
  viewers). Run the server with `--host 0.0.0.0`. Verified: "tropical beach
  resort" -> Cayman/Aruba/Panama beach places.
- **Mobile panel collapses by default** with a "tap to expand" hint (a slim
  bottom bar); tap toggles. Desktop unchanged (always open, toggle hidden).
- **Caching fix (`serve.py`)**: the old dev server sent `no-store` on
  everything, so every refresh re-downloaded the whole index (33MB / 203MB).
  New `serve.py` caches assets (`.bin/.npy/.js/.json/.css/vendor`,
  `max-age=86400`) and only `no-store`s `*.html` (so edits still show). The
  feder bundle stays fresh via its `?ts=` cache-buster. Verified: index now
  served from browser cache on refresh (transferSize 0). Run it with
  `python serve.py 8000 0.0.0.0` (binds 0.0.0.0 for tailnet).

## Session update (latest - IVF visualization)

- New **`map_viz_ivf.html`**: IVF (inverted-file) viz on the same globe/datasets,
  a counterpart to the HNSW page (linked both ways: "IVF →" / "← HNSW").
  - Index: **faiss `IndexIVFFlat`** built by `build_faiss_ivf.py` over the SAME
    vectors (geo 3D-sphere, mxbai; geoclip later). `nlist=round(sqrt(N))`
    (8k=89, 50k=224). Output `ivf_<source>_<n>.faiss`.
  - Engine: **feder parses + searches faiss** (`source:'faiss'`); no new engine.
    Static cluster coloring read from the parsed structure
    (`index.invlists` -> per-city cell, `index.childIndex.vectors` -> centroids);
    query via `getSearchRecords(target,{nprobe,k})` ->
    `{coarseSearchRecords, nprobeClusterIds, fineSearchRecords, topKVectorIds}`.
  - Viz: every city colored by its **cell** (golden-angle hue). Geo source ->
    contiguous Voronoi regions + centroid markers; embedding -> scattered
    semantic cells. Query animates **coarse -> fine**: probe the nprobe nearest
    cells (highlight, with query->centroid lines on geo), scan their candidates,
    then top-K. nprobe slider re-runs. Reuses globe, datasets, click-to-query,
    download progress bar, mobile collapse.
- Note: only hnswlib lacks IVF; faiss provides it and feder already supports it.
- Large mxbai `.faiss` stay local; small geo `.faiss` + scripts tracked.

## Session update (latest - Random embeddings source)

- HNSW viz gets a 4th Source: **Random (1024-d noise)** — `build_random_index.py`
  builds an HNSW index over Gaussian unit vectors (mxbai-shaped, seed 42, no
  structure). Demonstrates high-dim **distance concentration**: nearest neighbors
  sit at ~equal distance, the greedy walk wanders, and top-K scatter worldwide
  (verified: same city -> mxbai gives coherent local neighbors at dist 0.7-0.8;
  random gives Russia/Ethiopia/Guatemala at ~1.33 each). Query = city / random /
  click-snap (no text/coords). Large `.bin` stays local; script tracked.
- Framing (see todo.md "Random-embedding experiments"): HNSW's construction
  randomness only dominates when the distance gradient flattens — i.e. as
  intrinsic dim rises. geo (~2) and GeoCLIP (~2) are low-dim controls; random is
  worst-case. (Items 2-3: seed-toggle + control framing still TODO.)

## Session update (latest - GeoCLIP coordinate queries + consolidated server)

- `embed_server.py` now serves BOTH models in one process: `/embed` (mxbai text
  -> 1024-d, fastembed) and **`/encode`** (GeoCLIP location -> 512-d). The encoder
  is loaded standalone (bypasses `geoclip/__init__`, which imports the CLIP image
  side -> transformers -> a broken torchvision in this venv); verified it matches
  the built geoclip index exactly (cos=1.0). Run: `--host 0.0.0.0 --port 8766`.
  (Aside: Modal never hit this because its image was a clean compatible install.)
- GeoCLIP mode now queries **arbitrary coordinates directly** (click or typed
  "lat, lon") via `/encode` — no more snapping to the nearest city. Verified:
  click in the Sahara -> GeoCLIP neighbors are Saharan towns (Fada/Zouar/Agadez).
  Falls back to nearest-city snap if `/encode` is unavailable. (embed/random
  clicks still snap to nearest city; geo uses the exact coord as before.)
- Removed the throwaway separate `geoclip_server.py` (folded into embed_server).
- Local deps added for the encoder: torch (CPU) + geoclip; pinned transformers<5.


## Session update (latest - popular-cities dataset)

- Problem: the `cities_geonames_*` sets are random/stratified samples of a
  parquet with no population, so famous cities (Bangalore, etc.) were usually
  absent (only ~1 "Bengaluru" row in 168k -> rarely sampled).
- Fix (new data only, nothing existing changed): `build_popular_cities.py`
  builds from GeoNames `cities15000` (every city with population > 15,000),
  ranked by population. Lookups: `admin1CodesASCII.txt` (state), `countryInfo.txt`
  (country). Downloads cached in `geonames_src/`.
  - Output: `cities_popular_30000.{js,json,geo.json,meta.json}` (top 30k by pop;
    population range ~17.6k .. 24.9M). Shanghai/Beijing/Mumbai/Delhi/Tokyo/
    London/Bengaluru all present and first in the autocomplete.
  - Indexes: `hnsw_index_geo_popular_30000.bin` (geo) and
    `hnsw_index_cities_popular_30000.bin` (embedding, mxbai).
- `map_viz_gl.html`: added "Popular 30k (by population)" as a Dataset option and
  made it the default; 8k/50k kept. (geoclip/random indexes not built for this
  dataset -> report "not available" cleanly.)
- Convention unchanged: large embedding `.bin` + large dataset `.js/.json` stay
  local/regenerable; the small geo `.bin`, scripts, and meta are tracked.

## Session update (latest - Modal GPU embedding)

- `build_hnsw_mixedbread.py` extended with a `--modal [--gpu A10G]` path: runs
  the embedding on a Modal GPU (FastEmbed-gpu, same model/library as the local
  path and the query-time embed_server, so index/query vectors stay consistent),
  returns the vectors, and builds the HNSW index locally.
  - Image: `nvidia/cuda:12.3.2-cudnn9-runtime` + `onnxruntime-gpu==1.22.0`
    (newer ORT needs CUDA 13) + `fastembed-gpu`. hnswlib is NOT installed in the
    image (it compiles from source) — index build happens locally.
  - Heavy imports (hnswlib/fastembed/tqdm) are lazy so the module imports
    cleanly when Modal loads it inside the GPU container.
  - Used it to build `hnsw_index_cities_popular_30000.bin` (30k×1024) in ~3 min
    vs ~20 min locally. Run: `python build_hnsw_mixedbread.py --input
    cities_popular_30000.json --output-index hnsw_index_cities_popular_30000.bin --modal`.
- `map_viz_gl.html`: `fetchIndexWithProgress` now cache-busts the index fetch
  (`?ts=` + `no-store`) so a 404 cached while an index was still building is
  never reused.
- Verified: default (Popular 30k + Embedding) — "Bengaluru" -> Udupi/Kolkata/
  Manipal etc.; geographic source -> true nearby cities.

## Session update (latest - semantic atlas + traversal)

- New "semantic map" mode: cities placed by the 2D UMAP projection of their
  1024-d mxbai embeddings (not geography), clustered into 16 "countries" and
  LLM-labeled — a mixture of token_map.html (atlas) and map_viz_gl.html
  (search + HNSW traversal).
- `build_semantic_map.py` (new): extracts embeddings from
  hnsw_index_cities_geonames_8000.bin, UMAP (cosine) → robust-scaled lng/lat
  window, KMeans(16) in the 2D map space (contiguous territories), MMR-samples
  ~40 diverse cities/cluster and names each via `claude -p` (hardened parse +
  retry + dominant-country fallback). Output: semantic_map_8000.json.
- `semantic_map.html` (new): maplibre blank style; Voronoi mosaic filled per
  country (fill-antialias off → solid territories) + turf-dissolved country
  borders + DOM country labels (zoom LOD). City search (autocomplete + free
  text via embed server) and click-to-traverse run the HNSW greedy walk across
  the semantic space (per-level colored arcs, visited/head/target/top-K).
  Globe default + flat toggle. Vendored vendor/turf.min.js. Linked from
  map_viz_gl.html ("Semantic atlas →").
- 16 labels e.g.: Latin America, Anglophone countries, Iberian & Lusophone,
  Central/Eastern Europe, Middle East / South Asia, Nordic, China, Japan.

## Session update (latest - semantic atlas v2: measured + beautiful)

- v1 semantic_map.html judged ugly; v2 rebuilds it with measured truthfulness.
- `build_semantic_map_v2.py`:
  - countries clustered in the FULL 1024-d space (semantic, not 2D-cosmetic);
    states = sub-KMeans per country (high-D), cheap dominant-country labels.
  - three 2D layouts scored against high-D: global UMAP, global PaCMAP, and
    hierarchical (MDS on country-centroid cosine distances + per-country local
    UMAP inside sqrt(size) discs with overlap relaxation).
  - fidelity metrics (in JSON + shown in viz): sklearn trustworthiness, 10-NN
    recall, territory purity (2D neighbors share high-D country), Spearman rho
    of centroid distances. Results (8k):
      umap  trust .983 knn .494 purity .894 rho .459 -> .760
      pacmap trust .979 knn .456 purity .892 rho .672 -> .780
      hier  trust .977 knn .486 purity .998 rho .810 -> .835  (winner)
    i.e. hierarchical layout costs ~nothing locally and is far more truthful
    globally — and gives contiguous organic territories.
- `relabel_semantic_map.py`: in-place claude -p country relabel (keeps metrics).
- `semantic_map_v2.html`: map_viz_gl shell (controls/panel/mobile) + beauty:
  turf concave→buffer organic country hulls with glow borders, dashed state
  hulls, token_map-style label LOD (country fade 3.2–5.4, states band 3–7.6),
  metrics chip, hover shows city + country + state, click-to-traverse, search
  (autocomplete + free text), globe default. Geo map nav now points to v2.
- Verified: "cherry blossom temple town" -> Tokyo/Sakurai(Nara)/Saijō;
  Chiapas query -> all-Chiapas Top-K inside its territory.
