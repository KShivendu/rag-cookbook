const f32 = Math.fround

function scoreEuclid(query, vector) {
  const dx = f32(query[0] - vector[0])
  const dy = f32(query[1] - vector[1])
  const dz = f32(query[2] - vector[2])
  const xy = f32(f32(dx * dx) + f32(dy * dy))
  return f32(-f32(xy + f32(dz * dz)))
}

function decodedLinks(graph, pointId, level) {
  const encoded = graph.levels[pointId]?.[level] || []
  return encoded.map(value => value >= 0
    ? { id: value, payload: false }
    : { id: -value - 1, payload: true })
}

function pointLevel(graph, pointId) {
  return Math.max(0, (graph.levels[pointId]?.length || 1) - 1)
}

function selectEntry(graph, matches, filteredIds, query, vectors, ef, top) {
  const main = graph.main_entry_points.find(entry => matches(entry.point_id))
  if (main) return { type: 'point', point: main }

  let extra = null
  for (const entry of graph.extra_entry_points) {
    if (!matches(entry.point_id)) continue
    if (!extra || entry.level >= extra.level) extra = entry
  }
  if (extra) return { type: 'point', point: extra }

  const count = 2 * Math.max(ef, top)
  const seeds = filteredIds.slice(0, count).map(id => ({ id, score: scoreEuclid(query, vectors[id]) }))
  return seeds.length ? { type: 'seeds', seeds } : null
}

function addCandidate(state, candidate) {
  let added = false
  if (state.nearest.length < state.ef) {
    state.nearest.push(candidate)
    added = true
  } else {
    let worstIndex = 0
    for (let i = 1; i < state.nearest.length; i++) {
      if (state.nearest[i].score < state.nearest[worstIndex].score) worstIndex = i
    }
    if (candidate.score > state.nearest[worstIndex].score) {
      state.nearest[worstIndex] = candidate
      added = true
    }
  }
  if (added) state.candidates.push(candidate)
}

function popBest(candidates) {
  let bestIndex = 0
  for (let i = 1; i < candidates.length; i++) {
    if (candidates[i].score > candidates[bestIndex].score) bestIndex = i
  }
  return candidates.splice(bestIndex, 1)[0]
}

function lowerBound(nearest) {
  let worst = nearest[0].score
  for (let i = 1; i < nearest.length; i++) worst = Math.min(worst, nearest[i].score)
  return worst
}

// Qdrant's keyword index uses Partitioner for batched filter checks. It does not preserve
// input order: rejected items pull unread values from the end of the link list.
function partitionMatches(items, matches) {
  const data = items.slice()
  let leftEnd = 0
  let unreadStart = 0
  let rightStart = data.length
  while (unreadStart < rightStart) {
    const value = data[unreadStart]
    unreadStart++
    if (matches(value.id)) {
      data[leftEnd] = value
      leftEnd++
    } else if (unreadStart < rightStart) {
      const lastUnread = data[rightStart - 1]
      data[unreadStart - 1] = lastUnread
      unreadStart--
      data[rightStart - 1] = value
      rightStart--
    } else {
      data[unreadStart - 1] = value
      unreadStart--
      rightStart--
    }
  }
  return data.slice(0, leftEnd)
}

function scoredNeighbors({ graph, vectors, query, matches, source, level, limit, visited }) {
  const unchecked = decodedLinks(graph, source, level).filter(link => !visited?.has(link.id))
  return partitionMatches(unchecked, matches)
    .slice(0, limit || undefined)
    .map(link => ({ ...link, score: scoreEuclid(query, vectors[link.id]) }))
}

// `matches(id)` is the filter (country = X, population >= N, ...). The older
// `countries` + `country` pair still works and means country = X.
export function searchQdrantFiltered({ graph, vectors, countries, query, country, matches, top = 5 }) {
  const ef = graph.config.hnsw_ef
  matches ||= id => countries[id] === country
  const filteredIds = []
  for (let id = 0; id < vectors.length; id++) if (matches(id)) filteredIds.push(id)

  const entry = selectEntry(graph, matches, filteredIds, query, vectors, ef, top)
  if (!entry) return { events: [], entryId: null, results: [], vectorScores: 0, filteredCount: 0 }

  const events = []
  let levelEntries
  let entryId = null

  if (entry.type === 'point') {
    entryId = entry.point.point_id
    let current = { id: entryId, score: scoreEuclid(query, vectors[entryId]) }
    events.push({ source: null, target: entryId, level: entry.point.level, score: current.score, kind: 'entry' })

    for (let level = entry.point.level; level > 0; level--) {
      let changed = true
      while (changed) {
        changed = false
        const source = current.id
        const neighbors = scoredNeighbors({
          graph, vectors, query, matches, source, level,
          limit: graph.config.m,
        })
        for (const neighbor of neighbors) {
          const moved = neighbor.score > current.score
          events.push({
            source, target: neighbor.id, level, score: neighbor.score,
            kind: neighbor.payload ? 'payload-edge' : 'graph-edge', moved,
          })
          if (moved) {
            current = { id: neighbor.id, score: neighbor.score }
            changed = true
          }
        }
      }
    }
    levelEntries = [current]
  } else {
    levelEntries = entry.seeds
    entryId = entry.seeds[0]?.id ?? null
    for (const seed of entry.seeds) {
      events.push({ source: null, target: seed.id, level: 0, score: seed.score, kind: 'seed' })
    }
  }

  const state = { ef: Math.max(ef, top), nearest: [], candidates: [] }
  const visited = new Set()
  for (const item of levelEntries) {
    if (visited.has(item.id)) continue
    visited.add(item.id)
    addCandidate(state, item)
  }

  while (state.candidates.length) {
    const candidate = popBest(state.candidates)
    if (candidate.score < lowerBound(state.nearest)) break

    const neighbors = scoredNeighbors({
      graph, vectors, query, matches, source: candidate.id, level: 0,
      limit: graph.config.m0,
      visited,
    })
    for (const neighbor of neighbors) {
      events.push({
        source: candidate.id, target: neighbor.id, level: 0, score: neighbor.score,
        kind: neighbor.payload ? 'payload-edge' : 'graph-edge', moved: false,
      })
      addCandidate(state, { id: neighbor.id, score: neighbor.score })
      visited.add(neighbor.id)
    }
  }

  const results = state.nearest
    .slice()
    .sort((a, b) => b.score - a.score)
    .slice(0, top)
    .map(point => ({ ...point, distance: Math.sqrt(Math.max(0, -point.score)) }))

  return {
    events,
    entryId,
    results,
    vectorScores: events.length,
    filteredCount: filteredIds.length,
  }
}

export function exactFiltered({ vectors, countries, query, country, matches, top = 5 }) {
  matches ||= id => countries[id] === country
  const results = []
  for (let id = 0; id < vectors.length; id++) {
    if (!matches(id)) continue
    results.push({ id, score: scoreEuclid(query, vectors[id]) })
  }
  results.sort((a, b) => b.score - a.score)
  return results.slice(0, top)
}

export { scoreEuclid, pointLevel }
