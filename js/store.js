import { LIBRARY_VERSION, newState, dayKey } from './lib.js'
import { addNewExercises } from './guides.js'
import { buildDemoState } from './demo.js'

const STORAGE_KEY = 'forge.state.v1'
const REST_KEY = 'forge.rest.v1'

export const params = new URLSearchParams(location.search)
export const isDemo = params.has('demo')

const listeners = new Set()
let saveTimer = null
let state = isDemo ? buildDemoState(dayKey()) : load()

const ui = {
  tab: params.get('tab') || 'workout',
  sheet: null,
  toast: null,
  detail: null,
  guide: null,
  rest: isDemo ? null : loadRest(),
}

function load() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) return migrate(JSON.parse(raw))
  } catch (error) {
    console.warn('Could not read saved data', error)
  }
  const fresh = newState()
  persist(fresh)
  return fresh
}

export function migrate(saved) {
  const base = newState()
  const own = saved.exercises && Object.keys(saved.exercises).length ? saved.exercises : null
  return {
    v: 1,
    library: LIBRARY_VERSION,
    settings: { ...base.settings, ...(saved.settings || {}) },
    exercises: own ? ((saved.library || 1) < LIBRARY_VERSION ? addNewExercises({ ...own }) : own) : base.exercises,
    days: saved.days || {},
    weights: saved.weights || {},
  }
}

function persist(value) {
  if (isDemo) return
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(value))
  } catch (error) {
    console.warn('Could not save data', error)
  }
}

function loadRest() {
  try {
    const rest = JSON.parse(localStorage.getItem(REST_KEY) || 'null')
    return rest && rest.end > Date.now() ? rest : null
  } catch {
    return null
  }
}

function notify() {
  listeners.forEach(fn => fn())
}

export const getState = () => state
export const getUI = () => ui

export function subscribe(fn) {
  listeners.add(fn)
  return () => listeners.delete(fn)
}

export function update(mutator) {
  mutator(state)
  clearTimeout(saveTimer)
  saveTimer = setTimeout(() => persist(state), 150)
  notify()
}

export function replaceState(next) {
  state = migrate(next)
  persist(state)
  notify()
}

export function setUI(patch) {
  Object.assign(ui, patch)
  if ('rest' in patch && !isDemo) {
    if (patch.rest) localStorage.setItem(REST_KEY, JSON.stringify(patch.rest))
    else localStorage.removeItem(REST_KEY)
  }
  notify()
}

export const openSheet = (type, props = {}) => setUI({ sheet: { type, props, id: Date.now() } })
export const closeSheet = () => setUI({ sheet: null })
export const openDetail = id => setUI({ detail: id })
export const openGuide = (id, mode = '') => setUI({ guide: { id, mode } })
export const startRest = seconds => setUI({ rest: { end: Date.now() + seconds * 1000, total: seconds } })

export function showToast(toast) {
  const id = Date.now()
  setUI({ toast: { ...toast, id } })
  setTimeout(() => {
    if (ui.toast?.id === id) setUI({ toast: null })
  }, 3400)
}

export function flush() {
  clearTimeout(saveTimer)
  persist(state)
}

window.addEventListener('pagehide', flush)
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') flush()
  else notify()
})

if (!isDemo) navigator.storage?.persist?.().catch(() => {})
