# Qdrant filtered HNSW visualization

`map_viz_filtered.html` shows a filtered search over 10,000 GeoNames cities. The default query is San Francisco with `country = Japan`.

## What is real

Qdrant built the graph in `qdrant_filtered_graph.json`. The file records the build and search inputs. It also contains the ordered graph links and the default query's trace.

The browser replays Qdrant's non-ACORN filtered search for one indexed keyword condition. It matches Qdrant's entry selection and batched filter partitioning. It also matches the upper-level descent, level-0 queue, and link limits.

The default query starts at Tokyo on L0. Qdrant's payload-block graphs add links on L0, so this query does not descend through upper layers. A green edge is present in the payload-aware graph and absent from a same-seed graph built with `payload_m = 0`.

The demo sets `full_scan_threshold = 0` to force graph search. With Qdrant's default planner, a filter matching 470 three-dimensional vectors is small enough for an exact scan.

## Verification

Run the parity check from `hnsw-viz`:

```bash
node check_qdrant_filtered_parity.mjs
```

It compares 5 browser result sets with Qdrant. It also compares every event in the San Francisco to Japan traversal.

## Run locally

```bash
python3 serve.py 8000
```

Open <http://127.0.0.1:8000/map_viz_filtered.html>.

## Stage the route

This command prepares `/lab/hnsw-filtered` in `/tmp`. It does not deploy anything.

```bash
bash deploy/stage_filtered.sh
```

Set `STAGE` to change the output directory:

```bash
STAGE=/tmp/site/lab/hnsw-filtered bash deploy/stage_filtered.sh
```
