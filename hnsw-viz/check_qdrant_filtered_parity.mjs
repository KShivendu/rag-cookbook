import { readFile } from 'node:fs/promises'
import { mediaUrls } from './cities_geonames_10000.js'
import { exactFiltered, searchQdrantFiltered } from './qdrant_filtered_search.js'

// GRAPH=other.json node check_qdrant_filtered_parity.mjs checks another export
const graph = JSON.parse(await readFile(new URL(process.env.GRAPH || './qdrant_filtered_graph.json', import.meta.url)))
const threshold = graph.config.full_scan_threshold || 0
const coords = JSON.parse(await readFile(new URL('./cities_geonames_10000.geo.json', import.meta.url)))
const countries = mediaUrls.map(name => name.slice(name.lastIndexOf(', ') + 2))
const xyz = ({ lat, lon }) => {
  const a = lat * Math.PI / 180
  const o = lon * Math.PI / 180
  return [Math.fround(Math.cos(a) * Math.cos(o)), Math.fround(Math.cos(a) * Math.sin(o)), Math.fround(Math.sin(a))]
}
const vectors = coords.map(xyz)
const queryCoords = new Map([
  ['San Francisco', { lat: 37.77493, lon: -122.41942 }],
  ['London', { lat: 51.50853, lon: -0.12574 }],
  ['Tokyo', { lat: 35.6895, lon: 139.69171 }],
])

let failures = 0
for (const expected of graph.expected_cases) {
  const query = xyz(queryCoords.get(expected.query))
  const gte = expected.population_gte
  const label = gte != null ? `population >= ${gte.toLocaleString('en-US')}` : expected.country
  const matches = gte != null ? id => graph.populations[id] >= gte : id => countries[id] === expected.country
  const count = vectors.reduce((n, _, id) => n + (matches(id) ? 1 : 0), 0)
  // Qdrant runs a full scan below the threshold, so its "approximate" result is the exact one
  const plan = count < threshold ? 'scan' : 'graph'
  const actual = plan === 'scan'
    ? { results: exactFiltered({ vectors, matches, query }) }
    : searchQdrantFiltered({ graph, vectors, matches, query })
  const actualIds = actual.results.map(point => point.id)
  const expectedIds = expected.approximate.map(point => point.idx)
  console.log(`${expected.query} → ${label}: ${count} cities, ${plan}, ${JSON.stringify(actualIds) === JSON.stringify(expectedIds) ? 'match' : 'MISMATCH'}`)
  if (JSON.stringify(actualIds) !== JSON.stringify(expectedIds)) {
    failures++
    console.error(`${expected.query} → ${label}: ${plan} mismatch`)
    console.error('Qdrant', expectedIds)
    console.error('JS    ', actualIds)
  }

  const exactIds = exactFiltered({ vectors, matches, query }).map(point => point.id)
  const expectedExactIds = expected.exact.map(point => point.idx)
  if (JSON.stringify(exactIds) !== JSON.stringify(expectedExactIds)) {
    failures++
    console.error(`${expected.query} → ${label}: exact mismatch`)
    console.error('Qdrant', expectedExactIds)
    console.error('JS    ', exactIds)
  }
}

const sf = xyz(queryCoords.get('San Francisco'))
const replay = searchQdrantFiltered({ graph, vectors, countries, query: sf, country: 'Japan' })
const actualTrace = replay.events.map(({ source, target, level }) => ({ source, target, level }))
const expectedTrace = graph.sf_japan_trace.map(({ source, target, level }) => ({ source, target, level }))
if (JSON.stringify(actualTrace) !== JSON.stringify(expectedTrace)) {
  failures++
  const length = Math.max(actualTrace.length, expectedTrace.length)
  let mismatch = 0
  while (mismatch < length && JSON.stringify(actualTrace[mismatch]) === JSON.stringify(expectedTrace[mismatch])) mismatch++
  console.error(`SF → Japan trace mismatch at event ${mismatch}`)
  console.error('Qdrant', expectedTrace[mismatch])
  console.error('JS    ', actualTrace[mismatch])
  console.error(`Qdrant events: ${expectedTrace.length}; JS events: ${actualTrace.length}`)
}

if (failures) process.exit(1)
console.log(`Matched Qdrant on ${graph.expected_cases.length} result cases and all ${expectedTrace.length} SF → Japan traversal events.`)
