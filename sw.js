const CACHE = 'forge-v3'
const ASSETS = [
  './', './index.html', './manifest.webmanifest', './css/app.css', './css/screens.css',
  './js/app.js', './js/lib.js', './js/store.js', './js/demo.js', './js/ui.js', './js/charts.js', './js/vendor/preact-htm.js',
  './js/screens/workout.js', './js/screens/workout-sheets.js', './js/screens/progress.js', './js/screens/body.js',
  './js/screens/settings.js', './icons/icon-180.png', './icons/icon-192.png', './icons/icon-512.png',
]

self.addEventListener('install', event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(ASSETS)).then(() => self.skipWaiting()))
})

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(key => key !== CACHE).map(key => caches.delete(key))))
      .then(() => self.clients.claim()),
  )
})

self.addEventListener('fetch', event => {
  const { request } = event
  if (request.method !== 'GET' || new URL(request.url).origin !== self.location.origin) return
  event.respondWith(
    caches.open(CACHE).then(async cache => {
      const cached = await cache.match(request, { ignoreSearch: true })
      const network = fetch(request)
        .then(response => {
          if (response.ok) cache.put(request, response.clone())
          return response
        })
        .catch(() => cached)
      return cached || network
    }),
  )
})
