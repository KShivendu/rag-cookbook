// Does the page's IVF search (ivf_search.js) return what faiss returns?
// Reads the faiss index the page loads, replays each case in ivf_geo_10000.expected.json
// (written by build_faiss_ivf.py from faiss's own search), and compares the result ids.
//
//   node check_ivf_parity.mjs
import { readFileSync } from 'node:fs'
import { FederIndex } from './vendor/feder-local.js'
import { searchIvf } from './ivf_search.js'

const N = process.env.N || '10000'
const buf = readFileSync(`./ivf_geo_${N}.faiss`)
const fi = new FederIndex('faiss', buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))
const exp = JSON.parse(readFileSync(`./ivf_geo_${N}.expected.json`, 'utf8'))
const nlist = fi.index.nlist
console.log(`index: ${fi.index.ntotal} vectors, ${nlist} clusters (faiss ${exp.faiss_version})`)

let bad = 0
for (const c of exp.cases) {
  const r = searchIvf({ index: fi.index, query: c.vector, nprobe: c.nprobe, k: exp.k })
  const want = c.ids.filter(id => id >= 0), got = r.results.map(x => x.id)
  // equal distances may come back in either order: compare as sets plus the distances
  const sameSet = want.length === got.length && want.every(id => got.includes(id))
  const maxDd = Math.max(0, ...r.results.map((x, i) => Math.abs(x.d - c.dist[i])))
  const ok = sameSet && maxDd < 1e-5
  if (!ok) bad++
  const q = c.id != null ? `id ${c.id}` : `(${c.lat}, ${c.lon})`
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${q.padEnd(16)} nprobe ${String(c.nprobe).padStart(2)}: ${got.length} results, ` +
    `${r.checked} cities checked + ${nlist} centres${ok ? '' : `\n     faiss ${want}\n     page  ${got}`}`)
}
console.log(bad ? `${bad} of ${exp.cases.length} cases differ from faiss` : `Matched faiss on all ${exp.cases.length} cases`)

// recall@10 per nprobe, every city as a query (its own match left out), against an exact scan
if (process.env.SWEEP) {
  const vecs = []; fi.index.invlists.data.forEach(l => (l.ids || []).forEach((id, j) => { vecs[id] = l.vectors[j] }))
  const l2 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d } return s }
  const names = (await import('./cities_geonames_10000.js')).mediaUrls
  for (const nprobe of [1, 2, 3, 5, 8, 16]) {
    const rec = [], checks = []; let worst = null
    for (let q = 0; q < vecs.length; q++) {
      const exact = vecs.map((v, id) => [l2(v, vecs[q]), id]).filter(x => x[1] !== q).sort((a, b) => a[0] - b[0]).slice(0, 10).map(x => x[1])
      const r = searchIvf({ index: fi.index, query: vecs[q], nprobe, k: 11 })
      const got = new Set(r.results.map(x => x.id).filter(id => id !== q).slice(0, 10))
      const hit = exact.filter(id => got.has(id)).length
      rec.push(hit / 10); checks.push(r.checked + nlist)
      if (!worst || hit < worst.hit) worst = { q, hit, missed: exact.filter(id => !got.has(id)) }
    }
    const sorted = (a) => a.slice().sort((x, y) => x - y), pct = (a, p) => sorted(a)[Math.floor(p * (a.length - 1))]
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length
    console.log(`nprobe ${String(nprobe).padStart(2)}: recall@10 mean ${mean(rec).toFixed(3)} p25 ${pct(rec, .25).toFixed(1)} p50 ${pct(rec, .5).toFixed(1)}` +
      `, all 10 found ${(100 * rec.filter(x => x === 1).length / rec.length).toFixed(0)}%, checks p50 ${pct(checks, .5)}` +
      `  | worst: ${names[worst.q]} found ${worst.hit}/10, missed e.g. ${names[worst.missed[0]]}`)
  }
}
process.exit(bad ? 1 : 0)
