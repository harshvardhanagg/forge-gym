import { addDays, bestsBefore, cloneEntries, newState, templateFor, uid } from './lib.js'

const PLANS = [
  { title: 'Push Day', offset: 0, items: [
    ['Bench Press', 4, 62.5, 77.5, [6, 8], 2.5],
    ['Overhead Press', 3, 37.5, 47.5, [6, 8], 2.5],
    ['Incline Dumbbell Press', 3, 22, 30, [8, 10], 2],
    ['Lateral Raise', 3, 8, 12, [12, 15], 1],
    ['Tricep Pushdown', 3, 25, 35, [10, 12], 2.5],
    ['Dips', 3, 8, 14, [0, 0], 1],
  ] },
  { title: 'Pull Day', offset: 1, items: [
    ['Deadlift', 3, 110, 140, [4, 5], 5],
    ['Pull-Up', 3, 6, 11, [0, 0], 1],
    ['Barbell Row', 3, 55, 70, [8, 8], 2.5],
    ['Face Pull', 3, 20, 27.5, [15, 15], 2.5],
    ['Bicep Curl', 3, 12, 17, [10, 12], 1],
  ] },
  { title: 'Leg Day', offset: 3, items: [
    ['Squat', 4, 85, 110, [5, 6], 2.5],
    ['Romanian Deadlift', 3, 70, 95, [8, 8], 2.5],
    ['Leg Press', 3, 150, 200, [10, 10], 10],
    ['Leg Curl', 3, 35, 47.5, [12, 12], 2.5],
    ['Calf Raise', 3, 60, 80, [15, 15], 5],
    ['Plank', 3, 60, 110, [0, 0], 5],
  ] },
  { title: 'Conditioning', offset: 5, items: [
    ['Treadmill Run', 1, 3.2, 5.0, [0, 0], 0.1],
    ["Farmer's Carry", 3, 24, 32, [45, 60], 2],
    ['Hanging Leg Raise', 3, 8, 15, [0, 0], 1],
    ['Jump Rope', 3, 90, 150, [0, 0], 5],
  ] },
]

const SKIPPED = new Set(['3-Leg Day', '6-Conditioning', '8-Pull Day', '2-Conditioning'])

function seeded(seed) {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}

function makeSet(kind, item, index, progress, rand) {
  const [, , start, end, reps, step] = item
  const raw = start + (end - start) * progress + (rand() * 1.2 - 0.6) * step
  const stepped = Math.max(step, Math.round(raw / step) * step)
  const set = { weight: 0, reps: 0, duration: 0, distance: 0 }
  switch (kind) {
    case 'weightReps':
      set.weight = stepped
      set.reps = Math.max(reps[0], reps[1] - (index >= 2 ? Math.floor(rand() * 3) : 0))
      break
    case 'reps':
      set.reps = Math.max(1, Math.round(stepped) - (index >= 1 ? Math.floor(rand() * 3) : 0))
      break
    case 'duration':
      set.duration = Math.max(20, stepped - index * 5)
      break
    case 'weightDuration':
      set.weight = stepped
      set.duration = Math.floor((reps[0] + rand() * (reps[1] - reps[0])) / 5) * 5
      break
    case 'distanceDuration': {
      set.distance = Math.round(raw * 10) / 10
      set.duration = Math.round(set.distance * (372 - 52 * progress + (rand() * 12 - 6)))
      break
    }
  }
  return set
}

export function buildDemoState(todayKey, base = newState()) {
  const state = base
  const byName = Object.fromEntries(Object.values(state.exercises).map(e => [e.name, e]))
  const rand = seeded(20261219)
  const weeks = 10

  for (let weeksAgo = weeks; weeksAgo >= 1; weeksAgo--) {
    const progress = (weeks - weeksAgo) / (weeks - 1)
    for (const plan of PLANS) {
      const key = addDays(todayKey, -7 * weeksAgo + plan.offset)
      if (SKIPPED.has(`${weeksAgo}-${plan.title}`) || key >= todayKey) continue
      const entries = []
      for (const item of plan.items) {
        const exercise = byName[item[0]]
        if (!exercise) continue
        const sets = Array.from({ length: item[1] }, (_, i) => ({
          id: uid(), ...makeSet(exercise.kind, item, i, progress, rand), done: true, doneAt: null,
        }))
        entries.push({ id: uid(), ex: exercise.id, sets })
      }
      state.days[key] = { title: plan.title, entries }
    }
  }

  const template = templateFor(state, todayKey)
  if (template) {
    const entries = cloneEntries(state.days[template])
    const best = entries[0] ? bestsBefore(state, entries[0].ex, todayKey).weight : 0
    entries.slice(0, 2).forEach((entry, position) => {
      entry.sets.forEach((set, i) => {
        if (position === 0 && i < 2) set.weight = Math.max(set.weight, best) + 2.5
        set.done = true
        set.doneAt = Date.now()
      })
    })
    state.days[todayKey] = { title: state.days[template].title, entries }
  }

  for (let daysAgo = 119; daysAgo >= 0; daysAgo--) {
    if (daysAgo !== 0 && rand() < 0.16) continue
    const trend = 83.4 - (4.6 * (119 - daysAgo)) / 119
    const wave = Math.sin(daysAgo / 5.5) * 0.35
    const noise = rand() * 0.6 - 0.3
    state.weights[addDays(todayKey, -daysAgo)] = Math.round((trend + wave + noise) * 10) / 10
  }
  state.settings.goalKg = 76
  state.settings.heightCm ||= 180
  return state
}
