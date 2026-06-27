# hnsw-viz — TODO / improvement ideas

Potential improvements across the HNSW and IVF visualizations.
(★ = recommended high-impact)

## Recommended next 3 (most bang for buck)
1. ★ Spherical Voronoi cells (geo) + mxbai anchors at member-mean — make both sources' partitions legible.
2. ★ Focus+context dimming + neutral/rainbow toggle — fix highlight harshness and rainbow noise.
3. ★ Shared-query HNSW⇄IVF + recall/candidates readout + missed-NN marker — turn the two pages into a real teaching comparison.

## Centroids (the anchors)
- [ ] ★ Spherical Voronoi cell boundaries (geo): draw actual cell polygons (d3-geo-voronoi over centroid lng/lats) instead of just colored dots; probed cells = filled regions lighting up.
- [ ] Size centroids by population (radius ∝ √#cities) — shows dense anchors + exposes IVF imbalanced-lists.
- [ ] mxbai anchors: place each cluster's anchor at the geographic mean of its member cities (embedding source currently has no on-map anchors); reveals geographic spread of semantic clusters.
- [ ] Legend note: "centroid = cluster anchor (not a real place)".

## Clusters
- [ ] Focus + context: on query, dim non-probed cities instead of brightening probed hard (less harsh).
- [ ] "neutral vs rainbow" toggle: full rainbow partition (structure view) vs neutral grey + probed highlight (query view).
- [ ] Cluster-size histogram in the panel — teaches that IVF lists are uneven.
- [ ] Better palette: 89–224 hues collide; use perceptually-spaced or property-driven coloring.

## Comparisons (HNSW ⇄ IVF) — highest teaching value
- [ ] ★ Shared query across both pages (encode query in URL) so "IVF →" runs the same city/coord.
- [ ] ★ Recall@k + candidates-scanned readout vs exact brute force (HNSW visited N nodes vs IVF scanned M).
- [ ] ★ "Missed nearest-neighbor" marker: flag the true NN if it's in a non-probed cell (IVF failure mode at low nprobe; disappears as nprobe rises).

## Traversal / animation (IVF)
- [ ] Make the coarse step explicit: animate query → distances to all centroids, then collapse to the nprobe nearest.
- [ ] Distance-ranked candidate reveal within probed cells, then top-K emerge.
- [ ] nprobe → recall curve: tiny inline chart as nprobe is dragged.

## Random-embedding experiments (understanding HNSW randomness)
Concept: HNSW's construction randomness (level assignment, insertion order) only
dominates when the data lacks a distance gradient. What matters is INTRINSIC dim,
not ambient dim. geo (~2) and GeoCLIP (~2, smooth fn of lat/lon) are low-dim
controls; mxbai is moderate; pure noise is worst-case (distance concentration).
- [x] 1. Random source = Gaussian-noise 1024-d (mxbai-shaped) vectors -> HNSW
      walk wanders, distances concentrate, top-K scatter worldwide & flip by seed.
- [ ] 2. Second seed / insertion-order toggle per index -> "same data, different
      graph": structured data keeps top-K stable, random data flips top-K.
- [ ] 3. Keep geo + GeoCLIP as low-dim controls; frame the contrast: randomness
      hurts ANN only as intrinsic dim rises and the distance gradient flattens.

## Cross-cutting / polish
- [ ] Globe auto-rotate / record mode for clean LinkedIn capture.
- [ ] GeoCLIP as an IVF source (build ivf_geoclip_*.faiss from geoclip_*.npy + dropdown option).
