// Pipeline Monitor service worker (installable PWA on a phone; docs/PIPELINE_MONITOR.md "Linux, phone and remote access").
// Cache-first ONLY for the shell's static files (css, js, icons, manifest). Everything else is network-only, and in
// particular: index.html / "/" (it carries the per-instance token), /api/* (live data, cookie-guarded) and media.
// The cache name is versioned by the static revision the page registers with (sw.js?v=<static_rev>): a UI update
// registers a new worker, which drops the older caches when it activates.
const REV = new URL(self.location.href).searchParams.get("v") || "0";
const CACHE = `dcm-shell-v1-${REV}`;
const PRECACHE = [
  "style.css", "farm.css", "app.js", "api.js", "util.js",
  "components/status.js", "components/progress.js", "components/dialog.js", "components/defrag.js",
  "components/stepmap.js", "views/farm.js", "views/analysis.js",
  "icon.svg", "icon-192.png", "icon-512.png", "icon-maskable-512.png", "manifest.webmanifest",
];
const SHELL_EXT = /\.(css|js|mjs|svg|png|ico|webmanifest)$/i;

function isShell(url) {
  if (url.origin !== self.location.origin) return false;
  const p = url.pathname;
  if (p === "/" || p.endsWith(".html") || p.startsWith("/api/") || p === "/sw.js") return false;
  if (url.search) return false;   // query strings are API-ish or cache busters: never cached
  return SHELL_EXT.test(p);
}

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // one missing file must not keep the worker from installing: cache what answers
    await Promise.all(PRECACHE.map((f) => cache.add(new Request(f, { cache: "reload" })).catch(() => null)));
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    for (const k of await caches.keys()) if (k.startsWith("dcm-shell-") && k !== CACHE) await caches.delete(k);
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;               // network-only
  const url = new URL(req.url);
  if (!isShell(url)) return;                      // network-only: no respondWith, the browser fetches it
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(req, { ignoreVary: true });
    if (hit) return hit;
    const resp = await fetch(req);
    if (resp.ok && resp.type === "basic") cache.put(req, resp.clone()).catch(() => null);
    return resp;
  })());
});
