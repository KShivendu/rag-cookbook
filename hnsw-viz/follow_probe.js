// Follow-camera probe for map_viz_gl.html. Paste into the page (devtools or a Playwright
// evaluate) as an async function and call it with a query: it runs that search at 1x and, on
// every animation frame, measures where the traveller (the "head" dot) sits relative to the
// centre of the visible map (the map minus the panel/player padding).
//
//   offPct      % of frames where the traveller is outside the visible map
//   worstRun    longest run of consecutive off-screen frames (and its length in seconds)
//   maxPx       farthest the traveller got from the visible centre, in px
//   hops        the 3 longest hops: km and the real seconds each one took at 1x
async (query) => {
  const map = window.__map, $ = (s) => document.querySelector(s)
  const qi = $('#query-input'); qi.value = query; $('#run-btn').click()
  await new Promise(r => setTimeout(r, 300))
  const hav = (a, b) => { const R = 6371, r = (d) => d * Math.PI / 180, dLa = r(b[1] - a[1]), dLo = r(b[0] - a[0])
    const s = Math.sin(dLa / 2) ** 2 + Math.cos(r(a[1])) * Math.cos(r(b[1])) * Math.sin(dLo / 2) ** 2; return 2 * R * Math.asin(Math.sqrt(s)) }
  const frames = []
  const t0 = performance.now()
  await new Promise((done) => {
    const f = () => {
      const src = map.getSource('head'), d = src && src.serialize().data
      const c = d && d.features && d.features[0] && d.features[0].geometry.coordinates
      if (c) {
        const p = map.getPadding(), el = map.getContainer(), W = el.clientWidth, H = el.clientHeight
        const vx0 = p.left, vx1 = W - p.right, vy0 = p.top, vy1 = H - p.bottom
        const pt = map.project(c), cx = (vx0 + vx1) / 2, cy = (vy0 + vy1) / 2
        const off = !(pt.x >= vx0 && pt.x <= vx1 && pt.y >= vy0 && pt.y <= vy1) || !isFinite(pt.x)
        frames.push({ t: performance.now() - t0, off, dist: Math.hypot(pt.x - cx, pt.y - cy) })
      }
      if ($('#play-btn').getAttribute('aria-label') === 'Replay' || performance.now() - t0 > 90000) done()
      else requestAnimationFrame(f)
    }
    requestAnimationFrame(f)
  })
  let run = 0, worst = 0, worstT = 0, runStart = 0
  frames.forEach((fr, i) => { if (fr.off) { if (!run) runStart = fr.t; run++; if (run > worst) { worst = run; worstT = fr.t - runStart } } else run = 0 })
  const tr = window.__trace, g = tr.greedy, cum = tr.cum
  const dur = Math.max(10, tr.events.length / 10)
  const hops = []
  for (let k = 1; k < g.length; k++) {
    const e = g[k].eventIndex, a = tr.events && null
    const km = hav(lonlatOf(g[k - 1].id), lonlatOf(g[k].id))
    hops.push({ km: Math.round(km), level: g[k].level, secs: +((cum[e + 1] - cum[e]) * dur).toFixed(2) })
  }
  function lonlatOf(id) { const f = map.getSource('all-cities').serialize().data.features.find(x => String(x.properties.id) === String(id)); return f.geometry.coordinates }
  hops.sort((a, b) => b.km - a.km)
  return { query: qi.value, frames: frames.length, secs: +(frames.at(-1).t / 1000).toFixed(1),
    offPct: +(100 * frames.filter(f => f.off).length / frames.length).toFixed(1),
    worstRun: `${worst} frames / ${(worstT / 1000).toFixed(2)} s`, maxPx: Math.round(Math.max(...frames.map(f => f.dist))),
    hops: hops.slice(0, 3) }
}
