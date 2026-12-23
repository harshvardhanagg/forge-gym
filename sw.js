const CACHE = 'forge-v4'
const GUIDES = 'forge-guides-30b89fed' // set by tools/content.py whenever a guide changes
const ASSETS = [
  './', './index.html', './manifest.webmanifest', './css/app.css', './css/screens.css',
  './js/app.js', './js/lib.js', './js/bmi.js', './js/store.js', './js/demo.js', './js/ui.js', './js/charts.js', './js/guides.js', './js/guide-names.js',
  './js/vendor/preact-htm.js', './js/screens/workout.js', './js/screens/workout-sheets.js', './js/screens/progress.js', './js/screens/body.js',
  './js/screens/settings.js', './icons/icon-180.png', './icons/icon-192.png', './icons/icon-512.png',
  './icons/muscles/chest.webp', './icons/muscles/back.webp', './icons/muscles/shoulders.webp', './icons/muscles/arms.webp', './icons/muscles/legs.webp',
  './icons/muscles/glutes.webp', './icons/muscles/core.webp', './icons/muscles/cardio.webp', './icons/muscles/fullBody.webp',
  './form/form.css', './form/guide.js', './form/viewer.js', './form/gear.js', './form/materials.js', './form/model.js', './form/motion.js', './form/overlay.js',
  './form/anatomy.js', './form/files.json',
]
// Large files that only change together with GUIDES: the 3D library, the lifter, and every guide.
const HEAVY = /\/form\/(data|content)\/|\/js\/vendor\/three\.js$/

self.addEventListener('install', event => {
  const fresh = ASSETS.map(url => new Request(url, { cache: 'reload' }))
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(fresh)).then(() => self.skipWaiting()))
})

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(key => key !== CACHE && key !== GUIDES).map(key => caches.delete(key))))
      .then(() => self.clients.claim()),
  )
})

self.addEventListener('fetch', event => {
  const { request } = event
  const url = new URL(request.url)
  if (request.method !== 'GET' || url.origin !== self.location.origin) return
  event.respondWith(HEAVY.test(url.pathname) ? keep(request) : refresh(request))
})

/** Saved once, then always served from the phone. */
async function keep(request) {
  const cache = await caches.open(GUIDES)
  const saved = await cache.match(request, { ignoreSearch: true })
  if (saved) return saved
  const response = await fetch(request, { cache: 'no-cache' })
  if (response.ok) cache.put(request, response.clone())
  return response
}

/** Served from the phone at once, and refreshed in the background for next time. */
async function refresh(request) {
  const cache = await caches.open(CACHE)
  const saved = await cache.match(request, { ignoreSearch: true })
  const network = fetch(request)
    .then(response => {
      if (response.ok) cache.put(request, response.clone())
      return response
    })
    .catch(() => saved)
  return saved || network
}
