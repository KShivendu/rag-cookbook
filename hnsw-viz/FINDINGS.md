# Findings & Decisions Log — hnsw-viz

Running log of measured findings and the decisions they drove. Newest at the
bottom. Every claim here should trace to a script + artifact in this repo.

---

## 1. Semantic atlas (v1 → v2)

### Context
Goal: a map where cities are placed by their 1024-d mxbai embedding (not
geography), partitioned into LLM-labeled "countries"/"states", with the HNSW
greedy walk animated on top.

### Findings

**F1. Clustering in 2D is cosmetic; clustering in 1024-d is semantic.**
v1 clustered in the UMAP plane → territories looked fine but their membership
was an artifact of the projection. v2 clusters in the full embedding space and
lays out the map around those clusters. Decision: always cluster in high-D.

**F2. Global UMAP is locally truthful but lies about global structure.**
Measured on 8k cities (2k-point exact-kNN sample), `build_semantic_map_v2.py`:

| layout | trustworthiness | 10-NN recall | territory purity | centroid ρ | blended score |
|---|---|---|---|---|---|
| global UMAP | 0.983 | 0.494 | 0.894 | **0.459** | 0.760 |
| global PaCMAP | 0.979 | 0.456 | 0.892 | 0.672 | 0.780 |
| **hierarchical** | 0.977 | 0.486 | **0.998** | **0.810** | **0.835** |

Hierarchical = MDS on country-centroid cosine distances (global placement) +
per-country local UMAP inside sqrt(size) discs with overlap relaxation.
It costs ~nothing locally (trust 0.977 vs 0.983) and is far more truthful
globally (centroid ρ 0.810 vs 0.459) — and contiguous territories come free.
Decision: hierarchical layout is the default for semantic atlases.

**F3. PaCMAP > UMAP for global structure** (ρ 0.672 vs 0.459) at equal local
quality — consistent with its design. Kept as a scored alternative.

**F4. `claude -p` labeling needs a hardened parser.** ~12% of raw labels were
preamble/meta text ("The label:", task commentary). Fix: strict line filter +
retry prompt + dominant-country fallback (`build_semantic_map.py:llm_label`).
0/16 bad labels after hardening. MMR (λ=0.55, 40 samples) over cluster members
gives the labeler diverse evidence; labels came out region/language-family
level exactly as hoped (e.g. "Germanic language regions", "Former Soviet
Union", "Tropical island regions").

**F5. Organic borders**: turf concave hull (maxEdge 26°) → buffer 2.4° reads
as a hand-drawn atlas; raw Voronoi mosaics read as "GIS demo". States drawn as
dashed inner hulls (maxEdge 16°, buffer 0.9°).

### Modal lessons (from the GPU embedding work)
- Don't install hnswlib in the GPU image (compiles from source) — embed on
  GPU, build the index locally.
- Modal imports your module remotely → heavy imports must be lazy.
- onnxruntime-gpu ≥1.27 needs CUDA 13; pin 1.22.0 on cuda:12.x images.
- `modal.enable_output()` or you debug image builds blind.

---

## 2. Geo-coordinate model (name → lat/long) — experiment log

Design doc: see EXPERIMENT plan in this section; per-run results appended as
they land.

### Hypothesis
A small text encoder fine-tuned on "City, State, Country" strings can learn a
continuous map of Earth: median haversine error on *held-out cities* far below
the country-centroid-lookup baseline, and its emergent map (few training
points) can be compared to the real globe with rotation-tolerant metrics even
before it's dense enough to "look like Earth".

### Output parametrization (decided)
Predict a 3D unit vector on the sphere (x,y,z), loss = 1 − cosine; decode to
(lat,lon) via atan2/asin. Avoids antimeridian wrap and pole distortion —
same trick as `build_hnsw_geo.py`.

### Baselines (decided)
- **B0 global centroid**: predict the training-set mean point. (sanity floor)
- **B1 country-centroid lookup**: parse the country token, predict that
  country's training centroid. The *real* bar — beats any model that only
  memorizes countries.
- **B2 frozen mxbai + MLP probe**: our existing 1024-d embeddings + small MLP.
  Near-free to train; tests whether general-purpose embeddings already encode
  geography linearly.

### Metrics (decided; measured at every stage/size)
Primary: **median haversine km on held-out cities** (unseen names, seen world).
Secondary:
- acc@100km / @500km / @1000km (region/country/continent bands)
- country containment: predicted point inside true country polygon
  (countries-110m geojson)
- **partial-map "earth-likeness"** (works with few points, rotation-tolerant):
  - Spearman ρ of pairwise country-centroid distances (predicted vs real) —
    same metric as the atlas
  - 10-NN preservation between predicted space and true space
  - Procrustes-aligned RMSE (shape-correct even if absolutely misplaced)
- land fraction: % of predictions on land (guardrail vs ocean collapse)
- map development curve: all of the above vs training-set size
  (1k → 8k → 30k → 150k)

### Runs
(appended as they complete)

| run | fmt | rows | median km | acc500 | country | land | cent ρ | knn10 | procrustes | B1 median km |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke_full_8000 | full | 8000 | 788.7 | 0.2787 | 0.525 | 0.8438 | 0.9842 | 0.2694 | 0.06776 | 321 |
| smoke_name_8000 | name | 8000 | 3152.7 | 0.0238 | 0.0775 | 0.7063 | 0.5407 | 0.0314 | 0.75282 | 321 |

**F6 (smoke). Global shape emerges before local precision.** With only 7.2k
training cities and 3 epochs, the full-string model's *emergent world map is
already earth-shaped*: centroid ρ **0.984**, Procrustes disparity **0.068** —
while per-city median error is still 789 km (vs B1 lookup 321 km). This is the
"smart comparison with fewer points" working as designed: rotation-tolerant
structure metrics saturate long before absolute accuracy. Loss was still
falling steeply at epoch 3 → the full run should use more epochs, not just
more data.

**F7 (smoke). Gazetteer tokens carry most of the signal at this scale.**
name-only: median 3153 km, ρ 0.54, Procrustes 0.75. So ~2360 km of median
error is explained by the state/country tokens; but name morphology ALONE
still beats the global-centroid floor (5310 km) and recovers coarse
continental structure (ρ 0.54) — toponymy is weakly geographic even at 7k
samples. Expect this gap to shrink with 165k training names.

Smoke cost: ~8 s A10G training compute per run (+79 s one-time image build).

**F8 (smoke, full-8k inference over the viz set — map_viz_pred.html).**
Ran the smoke checkpoint over all 8,000 viz cities (predict_geo_coords.py) and
rendered them at predicted positions on the real basemap:
- overall median 930 km · acc@1000 53.7% · seen 837 vs unseen 935 km — the
  tiny gap (n_seen=352) means it generalizes from admin tokens, not rote.
- **What's right**: continents form in the right places; country hulls built
  from predicted points (per-country 12%-trim → concave → buffer, the atlas
  recipe) have centroid shift **Ukraine 13 km, Italy 22, Switzerland 34,
  India 67** — well-represented countries are already map-accurate at the
  *border* level even though city-level acc@100 is only 1.3%.
- **What's wrong**: (1) big-country collapse — spread ratio pred/true:
  Russia 0.26, Indonesia 0.45, Australia 0.51 (cities pile at the centroid);
  typical countries over-smear (median ratio 1.83). (2) Under-represented
  countries misplaced wholesale: Madagascar 5,570 km, El Salvador 4,880,
  Senegal 4,193 (≈30 train cities/country on average; tails get ~5).
  (3) Remote Pacific is near-antipodal: French Polynesia/Vanuatu ~17,000 km
  (0.8% of cities >10,000 km). (4) 16% of predictions fall in ocean.
- Map-from-points quality (116 countries with ≥15 cities): hull-centroid
  shift median 952 km, ≤500 km for 22%, >2,000 km for 19%.
Artifacts: map_viz_pred.html (dots by error, error-lines, predicted-borders
toggle), pred_coords_smoke_8000.json.

### Protocol amendments before the full run (adversarial review, 2 rounds)
An independent reviewer attacked the plan; accepted findings:
- **Launch-blocking bug**: geodesic `arccos(clamp(d, ±1∓1e-6))` computed under
  bf16 autocast — bf16 eps ≈ 8e-3 rounds the clamp bounds to exactly ±1, so
  arccos'(±1)=∞ → NaN risk. Fixed: loss in fp32 outside autocast using the
  numerically-standard central angle `atan2(‖v×y‖, v·y)`; + grad-clip 1.0.
- Warmup off-by-one (first step at lr=0) fixed with (s+1)/warm.
- Global fixed val (10% of parquet) confirmed; dev-curve subsets are nested.
- fmt=name leaks duplicate bare names across the split (dedup is full-string):
  logged as `name_overlap` per run; R4 to be read with it.
- eval_geo_model.py now buckets val error by the country's TRAIN frequency
  (<20 / 20-100 / 100-1k / >1k) — required to judge whether balancing helps
  the tail vs just moving the median.
- Deferred to decision time (not launch-blocking): B2 frozen-mxbai probe on
  the global val; 2 extra seeds for the winning config before any headline.
- Rejected as over-engineering: vMF / country-classification head, state-token
  dropout, label smoothing.
- R1-vs-smoke is scale+schedule (not pure scale); R1-vs-R2 is the clean loss
  ablation.

| run | fmt | rows | median km | acc500 | country | land | cent ρ | knn10 | procrustes | B1 median km |
|---|---|---|---|---|---|---|---|---|---|---|
| full_full_149165_cos | full | 149165 | 153.7 | 0.9452 | 0.9187 | 0.9893 | 0.9994 | 0.5712 | 0.00282 | 313 |
| full_full_149165_geodesic | full | 149165 | 111.8 | 0.9645 | 0.9515 | 0.9921 | 0.9995 | 0.6434 | 0.00232 | 313 |
| full_full_149165_geodesic_bal | full | 149165 | 122.7 | 0.9604 | 0.9604 | 0.9917 | 0.9998 | 0.6135 | 0.00295 | 313 |
| full_name_149165_geodesic | name | 149165 | 1240.6 | 0.2419 | 0.3079 | 0.9064 | 0.6813 | 0.0391 | 0.59947 | 313 |
| full_full_1000_geodesic | full | 1000 | 2128.8 | 0.0672 | 0.1376 | 0.76 | 0.6008 | 0.0515 | 0.5379 | 350 |
| full_full_8000_geodesic | full | 8000 | 316.3 | 0.6935 | 0.8307 | 0.9506 | 0.9539 | 0.3379 | 0.02741 | 319 |
| full_full_30000_geodesic | full | 30000 | 185.8 | 0.869 | 0.8971 | 0.9758 | 0.9938 | 0.4955 | 0.01124 | 315 |

| run | fmt | rows | median km | acc500 | country | land | cent ρ | knn10 | procrustes | B1 median km |
|---|---|---|---|---|---|---|---|---|---|---|
| full_full_149165_geodesic_s43 | full | 149165 | 112.5 | 0.9628 | 0.948 | 0.9909 | 0.9995 | 0.6411 | 0.00238 | 313 |
| full_full_149165_geodesic_s44 | full | 149165 | 110.0 | 0.9654 | 0.9478 | 0.9922 | 0.9994 | 0.6467 | 0.00239 | 313 |
| B2_probe_mxbai_ridge | full | 149165 | 830.2 | 0.2351 | 0.4213 | 0.8239 | 0.9369 | 0.1425 | 0.05557 | 0 |

**F9 (full runs). The model learns sub-country geography — decisively.**
150k train / fixed 16.5k val of unseen city names: geodesic full-string
median **111.8 km** vs B1 country-lookup **313 km** (2.8×), acc@1000 99.3%.
Seed-robust: 111.8 / 112.5 / 110.0 km (seeds 42/43/44 → 111.4 ± 1.3).
Dev curve (same recipe): 1k → 2129 km · 8k → 316 · 30k → 186 · 150k → 112;
~4× data ≈ half the error; earth-likeness saturates early (ρ 0.95 at 8k,
0.9995 at 150k; Procrustes 0.0023; land 99.2%).

**F10. Geodesic loss > 1−cos at scale: 154 → 112 km (−27%), acc@100 28→45%.**
The antipodal-plateau diagnosis was right (and the review saved the run from
a bf16 NaN in the original implementation). At 8k the recipe fixes alone were
worth 789 → 316 km.

**F11. Balanced sampling flattens the world.** Same-run buckets by the
country's training count (geodesic vs geodesic+balance):
  <20 cities:  386 → 131 km · 20-100: 212 → 134 · 100-1k: 144 → 131 ·
  >1k: 103 → 120.
Balance trades 17 km at the head for 255 km at the tail — median-worse
(112→123) but uniformly accurate; best country-acc (0.960) and ρ (0.9998).
Decision: R2 (geodesic) is the headline model; R3 (+balance) is the "fair
map" and the checkpoint used for the Predicted Earth viz.

**F12. Ablations bracketing the signal.** Name-only converges at 1241 km
(ρ 0.68; read with 16.1% bare-name val↔train overlap) — toponymy alone is
continent-level. B2 frozen mxbai + ridge probe: 830 km, country-acc 0.42 —
general-purpose embeddings encode geography only coarsely-linearly; even B1
lookup beats the probe. Fine-tuning is where the 7.4× comes from.

**Predicted Earth (viz 8k, R3 ckpt): 122 km median (smoke was 930), unseen
122.9, acc@1000 99.2%. Antipodal Pacific failures gone; residual worst are
genuinely ambiguous (Christmas Island 14.7k km; Soviet-named Far-East towns
pulled toward western Russia). map_viz_pred.html?d=full.**

Series cost: ~11 Modal A10G runs ≈ $2.

**Shipped: the trained model as a viz source.** "Learned (trained geo model)"
is now a Source in both map_viz_gl.html (HNSW; all three datasets) and
map_viz_ivf.html (IVF; 8k/50k) — 3D-sphere indexes built from the R3
checkpoint's PREDICTED positions (build_hnsw_geo --pred-json /
build_faiss_ivf learned). Behaves like `geo` (lat/lon, map click) plus free
text via a new embed_server `/geo` endpoint (the model itself geocodes the
query). Cross-dataset medians: viz-8k 122 km · popular-30k 147 · 50k 123.
Caveat measured: off-format inputs ("Koramangala, Bengaluru, India" — city in
the state slot) or non-gazetteer text degrade to ~500-3000 km; it's a
format-faithful geocoder, not a general one.
