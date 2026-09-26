// q8unpack.js — rebuild a float32 index file from its int8 ".q8" wire format (deploy/q8pack.py).
// Injected before the page scripts at deploy time. It wraps fetch(): any URL ending in .q8
// is downloaded, rebuilt in memory and returned as a normal Response with the ORIGINAL bytes,
// so the page and feder see exactly the file layout they expect.
(function () {
  function q8unpack(buf) {
    const dv = new DataView(buf), u8 = new Uint8Array(buf)
    if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== 'Q8PK') throw new Error('not a Q8PK file')
    const dim = dv.getUint32(8, true), nr = dv.getUint32(12, true)
    const olen = Number(dv.getBigUint64(16, true)), slen = Number(dv.getBigUint64(24, true))
    let p = 32
    const runs = []
    for (let i = 0; i < nr; i++, p += 12) runs.push([Number(dv.getBigUint64(p, true)), dv.getUint32(p + 8, true)])
    const scale = new Float32Array(buf.slice(p, p + dim * 4)); p += dim * 4
    const skel = u8.subarray(p, p + slen); p += slen
    const codes = new Int8Array(buf, p)
    const out = new ArrayBuffer(olen), o8 = new Uint8Array(out)
    let sp = 0, last = 0, c = 0
    for (const [off, n] of runs) {
      o8.set(skel.subarray(sp, sp + (off - last)), last); sp += off - last
      const f = new Float32Array(n * dim)
      for (let i = 0; i < n * dim; i++) f[i] = codes[c + i] * scale[i % dim]
      o8.set(new Uint8Array(f.buffer), off)
      c += n * dim; last = off + n * dim * 4
    }
    o8.set(skel.subarray(sp), last)
    return out
  }
  const g = typeof window !== 'undefined' ? window : globalThis
  g.q8unpack = q8unpack
  if (typeof g.fetch !== 'function') return
  const realFetch = g.fetch.bind(g)
  g.fetch = async (input, init) => {
    const url = typeof input === 'string' ? input : input.url
    if (!/\.q8(\?|$)/.test(url)) return realFetch(input, init)
    const resp = await realFetch(input, init)
    if (!resp.ok) return resp
    const out = q8unpack(await resp.arrayBuffer())
    return new Response(out, { status: 200, headers: { 'content-type': 'application/octet-stream', 'content-length': String(out.byteLength) } })
  }
})()
