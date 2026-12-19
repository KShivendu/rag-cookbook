# Qdrant filtered HNSW visualization

The Filter dropdown on `/lab/hnsw` (`map_viz_gl.html`) runs a filtered search over 10,000 GeoNames cities. A filter is either `country = X` or `population >= N` (100k, 500k, 1M or 5M). `map_viz_filtered.html` is the earlier standalone prototype.

## What is real

Qdrant built the graph in `qdrant_filtered_graph.json`. The file holds the build inputs, the ordered graph links and each city's population. It also holds Qdrant's start-point lists and one traced search, San Francisco with Japan only.

The build indexes two payload fields with `enable_hnsw`: `country` (keyword) and `population` (integer range). `full_scan_threshold` is 2 KB. With 12-byte vectors, 2 KB is 170 points. So only the 13 countries with 170 or more cities, and the population ranges of about 170 cities each, get extra payload links. The page's planner uses the same 170. As in Qdrant, a filter that matches fewer cities is a full scan.

The browser replays Qdrant's non-ACORN filtered search in `qdrant_filtered_search.js`. It matches Qdrant's entry selection, batched filter partitioning, upper-level descent, level-0 queue and link limits.

A filtered search starts at the first city in Qdrant's start-point list that passes the filter. The list has 104 cities. The first is the main graph's top city, Rajpur Sonarpur in India, on layer 3. Each payload block adds the city it inserted first. Block graphs are flat, so those cities are all on layer 0. For `country = Japan`, the start is Tokyo, number 7 in the list. For `population >= 1M`, it is Jakarta, number 3, which starts Indonesia's block.

The population links also change country searches. A Japanese city has 13.9 layer-0 links on average, 10.2 of them to other Japanese cities. With country links alone it had 5.9 and 5.7. San Francisco to Japan now takes 251 traced events instead of 140, and it finds the same top 5.

## Verification

Run the parity check from `hnsw-viz`:

```bash
node check_qdrant_filtered_parity.mjs
```

It compares 10 browser result sets with Qdrant: 5 country filters and 5 population filters. Below 170 matching cities it compares the exact scan, because that is what Qdrant runs there. It also compares all 251 events of the San Francisco to Japan traversal.

## Rebuild the graph

1. `python3 build_qdrant_city_fixture.py` writes `qdrant_city_fixture.json`: name, lat, lon and population per city. Population is joined from `geonames_src/cities15000.txt`.
2. In a Qdrant checkout at commit 622b763, apply `qdrant_export/trace_hooks.patch`. Then copy `qdrant_export/test_city_filtered_export.rs` to `lib/segment/src/index/hnsw_index/tests/`.
3. Run the export test:

```bash
QDRANT_CITY_FIXTURE=$PWD/qdrant_city_fixture.json \
QDRANT_GRAPH_OUTPUT=$PWD/qdrant_filtered_graph.json \
QDRANT_SOURCE_COMMIT=$(git -C <qdrant> rev-parse HEAD) \
cargo test -p segment --lib export_city_filtered_graph -- --ignored --nocapture
```

4. Bump `QDRANT_FILES_V` in `map_viz_gl.html`, so browsers don't pair the new page with a cached old graph.

## Run locally

```bash
python3 serve.py 8123 127.0.0.1
```

Open <http://127.0.0.1:8123/map_viz_gl.html>.
