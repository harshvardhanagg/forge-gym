import { ADDED_EXERCISES, uid } from './lib.js'
import { GUIDE_NAMES } from './guide-names.js'

const SAME = {
  db: 'dumbbell', bb: 'barbell', kb: 'kettlebell', ohp: 'overhead press', rdl: 'romanian deadlift', flye: 'fly', flyes: 'fly', flys: 'fly', extention: 'extension',
  extentions: 'extension', pullup: 'pull up', pullups: 'pull up', chinup: 'chin up', chinups: 'chin up', pushup: 'push up', pushups: 'push up', situp: 'sit up', situps: 'sit up',
  pulldown: 'pull down', pulldowns: 'pull down', pushdown: 'push down', pushdowns: 'push down', stepup: 'step up', stepups: 'step up', kickback: 'kick back', kickbacks: 'kick back',
}

/** "Waiter curls" and "waiter curl", "DB Row" and "Dumbbell Row" all come out the same. */
function words(name) {
  return name.toLowerCase().replace(/['’]/g, '').replace(/[^a-z0-9]+/g, ' ').trim().split(' ').flatMap(word => {
    const plain = SAME[word] ?? (word.length > 4 && word.endsWith('ies') ? `${word.slice(0, -3)}y` : /(ch|sh|ss|x)es$/.test(word) ? word.slice(0, -2)
      : word.endsWith('s') && !word.endsWith('ss') ? word.slice(0, -1) : word)
    return plain.split(' ')
  }).filter(Boolean)
}

const inOrder = new Map()
const anyOrder = new Map()
for (const [id, names] of Object.entries(GUIDE_NAMES)) {
  names.forEach((name, i) => {
    const w = words(name)
    // An exercise's own name always wins over another exercise's nickname.
    if (i === 0 || !inOrder.has(w.join(''))) inOrder.set(w.join(''), id)
    const loose = w.sort().join('')
    if (i === 0 || !anyOrder.has(loose)) anyOrder.set(loose, id)
  })
}

/** The form guide for an exercise name, whoever added it, or null. */
export function guideFor(name) {
  const w = words(name || '')
  return inOrder.get(w.join('')) || anyOrder.get(w.sort().join('')) || null
}

/** Quietly saves every guide on the phone, one file at a time, so they work without a signal. Carries on next time if interrupted. */
export async function saveGuides() {
  if (!('caches' in window) || navigator.onLine === false || navigator.connection?.saveData) return
  try {
    const { cache: name, files } = await (await fetch('form/files.json')).json()
    if (localStorage.getItem('forge.guides') === name) return
    localStorage.removeItem('forge.guides')
    const cache = await caches.open(name)
    for (const file of files) {
      if (!(await cache.match(file))) await cache.add(new Request(file, { cache: 'no-cache' }))
    }
    localStorage.setItem('forge.guides', name)
  } catch (error) {
    console.warn('Guides will finish saving later', error)
  }
}

/** Adds exercises that are new in this version, unless the person already has their own version of one. */
export function addNewExercises(exercises) {
  const have = new Set(Object.values(exercises).map(e => guideFor(e.name) || words(e.name).join('')))
  for (const [name, muscle, kind] of ADDED_EXERCISES) {
    if (have.has(guideFor(name) || words(name).join(''))) continue
    const id = uid()
    exercises[id] = { id, name, muscle, kind }
  }
  return exercises
}
