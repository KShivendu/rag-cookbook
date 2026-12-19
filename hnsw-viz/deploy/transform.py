#!/usr/bin/env python3
"""Deploy-time transform for the map viz pages.

Keeps the source .html dev-friendly (cache-busters on for local iteration, all
datasets/sources present) and produces a production index.html per target:
  - strips ?ts=Date.now() cache-busters (so the browser can cache the index)
  - trims the dataset + source <select> to the deployed options
  - replaces the nav links with the deployed cross-links

Robust by construction: rebuilds whole <select> blocks and the navlink set rather
than matching individual options, so it survives edits to the source pages. Warns
(does not fail) if a block is absent, so a page without a given control is fine.

Usage: transform.py <target> <path-to-index.html>
"""
import re
import sys

# target -> {dataset: [(value,label),...] or None, source: [...] or None,
#            navlinks: [(text, href), ...]}   (first dataset/source option is selected)
CFG = {
    "hnsw": {
        "dataset": [("demo10000", "10k world cities"), ("8000", "8k world cities")],
        "source": [("geo", "Geographic (lat/long)"), ("embed", "Name embedding (mxbai)")],
        "navlinks": [("IVF →", "../ivf/"), ("← Lab", "/lab")],
    },
    "ivf": {
        "dataset": [("demo10000", "10k world cities"), ("8000", "8k world cities")],
        "source": [("geo", "Geographic (lat/long)"), ("mxbai", "Embedding (mxbai)")],
        "navlinks": [("← HNSW", "../hnsw/"), ("← Lab", "/lab")],
    },
    "slime": {
        "dataset": None,     # slime has no dataset/source dropdowns
        "source": None,
        "navlinks": [("← HNSW", "../hnsw/"), ("IVF →", "../ivf/")],
    },
    "hnsw-traj": {
        # trajectory plot: no map-viz dropdowns; reuses the /hnsw dir's vendor +
        # indexes + names instead of shipping duplicates (see reuse_base).
        "dataset": None,
        "source": None,
        "navlinks": [],
        "reuse_base": "../hnsw/",
        "reuse_assets": ["./vendor/", "./words_cities_geonames_8000.js",
                         "hnsw_index_geo_8000.bin", "hnsw_index_cities_geonames_8000.bin"],
    },
}


def rewrite_reused_assets(s, base, assets):
    """Point shared asset URLs at a sibling deployed dir (e.g. ../hnsw/) so this
    target ships only its HTML instead of duplicating vendor/indexes."""
    for tok in assets:
        s = s.replace(tok, base + tok.lstrip("./"))
    return s


def strip_cache_busters(s):
    n = 0
    # import cache-busters:  `?ts=${Date.now()}`  in template literals
    s, k = re.subn(r"\?ts=\$\{Date\.now\(\)\}", "", s); n += k
    # map_viz_gl fetch buster: two lines building `bust` + no-store fetch
    s, k = re.subn(
        r"const bust = url \+ \(url\.includes\('\?'\) \? '&' : '\?'\) \+ 'ts=' \+ Date\.now\(\)\s*\n\s*const resp = await fetch\(bust, \{ cache: 'no-store' \}\)",
        "const resp = await fetch(url)", s); n += k
    return s, n


def rebuild_select(s, select_id, options):
    """Replace the inner options of <select id=select_id ...>...</select>."""
    opts = "\n".join(
        f'          <option value="{v}"{" selected" if i == 0 else ""}>{l}</option>'
        for i, (v, l) in enumerate(options))
    pat = re.compile(r'(<select id="' + re.escape(select_id) + r'"[^>]*>).*?(</select>)', re.S)
    if not pat.search(s):
        print(f"  warn: <select id={select_id}> not found (skipped)")
        return s
    return pat.sub(lambda m: m.group(1) + "\n" + opts + "\n        " + m.group(2), s, count=1)


def replace_navlinks(s, navlinks):
    # drop all existing navlinks, then insert the configured set at the end of
    # <nav id="navlinks"> (the hnsw header) or right after <div id="controls">
    s = re.sub(r'\s*<a class="navlink"[^>]*>.*?</a>', "", s, flags=re.S)
    links = "".join(f'\n        <a class="navlink" href="{href}">{txt}</a>' for txt, href in navlinks)
    s2, k = re.subn(r'(<nav id="navlinks">.*?)(\s*</nav>)', lambda m: m.group(1) + links + m.group(2), s, count=1, flags=re.S)
    if not k:
        s2, k = re.subn(r'(<div id="controls">)', lambda m: m.group(1) + links, s, count=1)
    if not k:
        print("  warn: no <nav id=navlinks> or <div id=controls> (navlinks not inserted)")
    return s2


def main():
    target, path = sys.argv[1], sys.argv[2]
    cfg = CFG[target]
    s = open(path).read()
    s, nb = strip_cache_busters(s)
    print(f"  stripped {nb} cache-buster(s)")
    if cfg["dataset"]:
        s = rebuild_select(s, "dataset-select", cfg["dataset"])
    if cfg["source"]:
        s = rebuild_select(s, "source-select", cfg["source"])
    if cfg.get("reuse_base"):
        s = rewrite_reused_assets(s, cfg["reuse_base"], cfg["reuse_assets"])
        print(f"  reused {len(cfg['reuse_assets'])} asset path(s) from {cfg['reuse_base']}")
    s = replace_navlinks(s, cfg["navlinks"])
    open(path, "w").write(s)
    # sanity: no busters left
    assert "Date.now()" not in s or "?ts=" not in s, "cache-buster survived"
    print(f"  transformed {path} for '{target}'")


if __name__ == "__main__":
    main()
