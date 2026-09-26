// lab-viz: HNSW + IVF map viz at /lab/hnsw and /lab/ivf.
// Small files are static assets. The two ~32 MB indexes exceed the 25 MiB asset limit,
// so they live in R2 (as int8 .q8 packs, rebuilt in the browser by q8unpack.js) (bucket lab-viz, key = path without the leading slash) and are
// served here with CORS, because the page (proxied at kshivendu.dev/lab/*) fetches
// them straight from this Worker instead of through Vercel.
const BIG = /^\/lab\/(hnsw|ivf)\/[\w.-]+\.(bin|faiss|q8)$/;
const CORS = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS', 'Access-Control-Allow-Headers': '*' };

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (!BIG.test(url.pathname)) return env.ASSETS.fetch(request);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: CORS });

    const cache = caches.default;
    const key = new Request(url.origin + url.pathname); // ignore ?ts= cache-busters
    const hit = await cache.match(key);
    if (hit) return hit;

    const obj = await env.BIG.get(url.pathname.slice(1));
    if (!obj) return env.ASSETS.fetch(request); // small .bin files are regular assets
    const headers = new Headers(CORS);
    obj.writeHttpMetadata(headers);
    headers.set('Content-Type', 'application/octet-stream');
    headers.set('Content-Length', String(obj.size));
    headers.set('ETag', obj.httpEtag);
    headers.set('Cache-Control', 'public, max-age=86400');
    const res = new Response(obj.body, { headers });
    ctx.waitUntil(cache.put(key, res.clone()));
    return res;
  },
};
