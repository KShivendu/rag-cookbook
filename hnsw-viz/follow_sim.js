// Follow-camera simulator for map_viz_gl.html. Paste into the page as an async function and
// call it after a search has loaded (it reads window.__trace). It replays that search at a
// fixed 60 fps, independent of the browser's real frame rate, and reports how far the camera
// is from the traveller (the moving head of the best-so-far path).
//
//   model 'chase'  the old camera: each frame it moves 1 - exp(-7.7 dt) of the gap toward the
//                  traveller (lng/lat and zoom); layer-0 best changes snap, upper layers fly
//   model 'page'   whatever the page does now: its own clock (window.__advance, which reads the
//                  page's speed buttons), traveller (window.__headAt) and camera
//                  (window.__camPose). S comes from the real map, so resize the browser to test
//                  a phone.
//
// view = { S: short side of the visible map in px, zoomOffset: 0 desktop / -0.6 phone }
// A frame is "off" when the traveller is farther from the camera centre than half of S.
// maxGroundPxPerSec is how fast the map slides under the camera at its fastest moment, and
// longHops lists the real seconds the 3 longest hops take on screen.
(opts) => {
  let { model = 'chase', speed = 1, S = 600, zoomOffset = 0 } = opts || {}
  const tr = window.__trace, ev = tr.events, g = tr.greedy, cum = tr.cum, total = ev.length
  const R = 6371, rad = (d) => d * Math.PI / 180, deg = (x) => x * 180 / Math.PI
  const hav = (a, b) => { const dLa = rad(b[1] - a[1]), dLo = rad(b[0] - a[0])
    const s = Math.sin(dLa / 2) ** 2 + Math.cos(rad(a[1])) * Math.cos(rad(b[1])) * Math.sin(dLo / 2) ** 2
    return 2 * R * Math.asin(Math.sqrt(Math.min(1, s))) }
  const slerp = (a, b, t) => {
    const [o1, l1, o2, l2] = [rad(a[0]), rad(a[1]), rad(b[0]), rad(b[1])]
    const p = [Math.cos(l1) * Math.cos(o1), Math.cos(l1) * Math.sin(o1), Math.sin(l1)]
    const q = [Math.cos(l2) * Math.cos(o2), Math.cos(l2) * Math.sin(o2), Math.sin(l2)]
    const w = Math.acos(Math.max(-1, Math.min(1, p[0] * q[0] + p[1] * q[1] + p[2] * q[2]))), sw = Math.sin(w)
    if (sw < 1e-9) return a
    const A = Math.sin((1 - t) * w) / sw, B = Math.sin(t * w) / sw, v = p.map((x, i) => A * x + B * q[i])
    return [deg(Math.atan2(v[1], v[0])), deg(Math.atan2(v[2], Math.hypot(v[0], v[1])))]
  }
  const ease = (t) => t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2
  const feats = window.__map.getSource('all-cities').serialize().data.features
  const ll = {}; feats.forEach(f => { ll[f.properties.id] = f.geometry.coordinates })
  const pos = (id) => ll[id]
  const zoomForLevel = (l) => Math.max(2.7, Math.min(4.7, 4.7 - 0.75 * l)) + zoomOffset
  const kmPerPx = (z, lat) => 40075 * Math.cos(rad(lat)) / (512 * 2 ** z)
  const eIdxAt = (T) => { let lo = 0, hi = total; while (lo < hi) { const m = (lo + hi) >> 1; if (cum[m] <= T) lo = m + 1; else hi = m }
    const e = Math.max(0, lo - 1), d = cum[e + 1] - cum[e]; return e + (d > 0 ? (T - cum[e]) / d : 0) }
  // the traveller, exactly as the page draws it (old rule: only layer >= 1 hops fly)
  const headAt = (x) => {
    let last = 0
    for (let k = 1; k < g.length; k++) {
      const rf = Math.max(0, Math.min(1, x - g[k].eventIndex))
      if (rf >= 1) { last = k; continue }
      if (rf > 0) {
        const flies = window.__headFlies ? window.__headFlies(k) : g[k].level >= 1
        if (flies) return slerp(pos(g[k - 1].id), pos(g[k].id), ease(rf))
        last = k
      }
      break
    }
    return pos(g[last].id)
  }
  const levelAt = (x) => { let l = g[0].level; for (let k = 1; k < g.length; k++) { if (x - g[k].eventIndex > 0) l = g[k].level; else break } return l }
  const dur = Math.max(10, total / 10), dt = 1 / 60
  const page = model === 'page'
  if (page) {
    const b = document.querySelector(`[data-s="${speed}"]`); if (b) b.click()
    const m = window.__map, p = m.getPadding(), el = m.getContainer()
    opts = { ...opts, S: Math.min(el.clientWidth - p.left - p.right, el.clientHeight - p.top - p.bottom) }
  }
  const Sv = page ? opts.S : S
  const hopT = {}
  let maxAt = null, T = 0, cam = null, z = null, n = 0, off = 0, run = 0, worstRun = 0, maxLag = 0, maxLagPx = 0, maxGround = 0, prevCam = null
  while (T < 1) {
    T = page ? window.__advance(T, dt) : Math.min(1, T + dt * speed / dur)
    const x = eIdxAt(T), head = page ? window.__headAt(x) : headAt(x)
    const e = Math.floor(x); if (g.some(n => n.eventIndex === e && n.level >= 1)) hopT[e] = (hopT[e] || 0) + dt
    if (model === 'chase') {
      const k = 1 - Math.exp(-7.7 * dt), zt = zoomForLevel(levelAt(x))
      if (!cam) { cam = head.slice(); z = zt }
      let tl = head[0]; while (tl - cam[0] > 180) tl -= 360; while (tl - cam[0] < -180) tl += 360
      cam = [cam[0] + (tl - cam[0]) * k, cam[1] + (head[1] - cam[1]) * k]; z = z + (zt - z) * k
    } else {
      const p = window.__camPose(x); cam = p.center; z = p.zoom
    }
    const lag = hav(cam, head), half = (Sv / 2) * kmPerPx(z, cam[1]), lagPx = lag / kmPerPx(z, cam[1])
    if (prevCam) { const v = hav(prevCam, cam) / kmPerPx(z, cam[1]) / dt
      if (v > maxGround) { maxGround = v; const ei = Math.floor(x); maxAt = { event: ei, type: ev[ei].eventType, level: ev[ei].level, zoom: +z.toFixed(2) } } }
    prevCam = cam
    n++; maxLag = Math.max(maxLag, lag); maxLagPx = Math.max(maxLagPx, lagPx)
    if (lag > half) { off++; run++; worstRun = Math.max(worstRun, run) } else run = 0
  }
  const longHops = g.slice(1).map((n, i) => ({ km: Math.round(hav(pos(g[i].id), pos(n.id))), secs: +(hopT[n.eventIndex] || 0).toFixed(2) }))
    .filter((h, i) => g[i + 1].level >= 1).sort((a, b) => b.km - a.km).slice(0, 3)
  return { model, speed, S: Sv, secs: +(n * dt).toFixed(1), longHops, frames: n, offPct: +(100 * off / n).toFixed(1), worstOffSec: +(worstRun * dt).toFixed(2),
    maxLagKm: Math.round(maxLag), maxLagPx: Math.round(maxLagPx), maxGroundPxPerSec: Math.round(maxGround), maxAt }
}
