// IVF-Flat search, step by step, as faiss's IndexIVFFlat runs it (L2 metric).
//
// Step 1 compares the query with every cluster centre (the coarse quantizer is a flat
// index, so that is one check per centre, in centre order) and keeps the nprobe closest.
// Step 2 scans every vector in those clusters, closest cluster first, each list in the
// order it is stored, and keeps the k closest. A city in a cluster that was not probed is
// never checked, however close it is.
//
// `index` is the faiss index as feder parses it: index.childIndex.vectors are the centres,
// index.invlists.data[c] = { ids, vectors } is cluster c. check_ivf_parity.mjs compares
// the results with faiss's own (ivf_geo_10000.expected.json).

const l2 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d } return s }

export function searchIvf({ index, query, nprobe = 3, k = 10 }) {
  const q = Float32Array.from(query)
  const centres = index.childIndex.vectors, lists = index.invlists.data
  const events = []

  // step 1: every centre, in order
  const coarse = centres.map((c, cluster) => {
    const d = l2(c, q)
    events.push({ step: 1, cluster, d })
    return { cluster, d }
  })
  const probed = coarse.slice().sort((a, b) => a.d - b.d || a.cluster - b.cluster)
    .slice(0, Math.min(nprobe, centres.length)).map(c => c.cluster)

  // step 2: every city in the probed clusters
  const found = []
  probed.forEach((cluster, rank) => {
    const { ids = [], vectors = [] } = lists[cluster] || {}
    ids.forEach((id, j) => {
      const d = l2(vectors[j], q)
      events.push({ step: 2, cluster, rank, id, d })
      found.push({ id, d, cluster })
    })
  })
  found.sort((a, b) => a.d - b.d || a.id - b.id)
  return { events, coarse, probed, results: found.slice(0, k), checked: found.length }
}
