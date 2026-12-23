export const KINDS = {
  weightReps: { title: 'Weight × Reps', example: 'Bench press, squats, curls', fields: ['weight', 'reps'] },
  reps: { title: 'Reps only', example: 'Pull-ups, push-ups, dips', fields: ['reps'] },
  duration: { title: 'Time', example: 'Plank, wall sit, dead hang', fields: ['duration'] },
  weightDuration: { title: 'Weight × Time', example: "Farmer's carry, weighted plank", fields: ['weight', 'duration'] },
  distanceDuration: { title: 'Distance + Time', example: 'Running, rowing, cycling', fields: ['distance', 'duration'] },
}
export const KIND_ORDER = Object.keys(KINDS)

export const MUSCLES = {
  chest: { title: 'Chest', color: '#C4A46C' },
  back: { title: 'Back', color: '#E4DED2' },
  shoulders: { title: 'Shoulders', color: '#8C7550' },
  arms: { title: 'Arms', color: '#A39D90' },
  legs: { title: 'Legs', color: '#DCC594' },
  glutes: { title: 'Glutes', color: '#6F6A61' },
  core: { title: 'Core', color: '#6A5738' },
  cardio: { title: 'Cardio', color: '#C9C3B6' },
  fullBody: { title: 'Full Body', color: '#4C463C' },
}
export const MUSCLE_ORDER = Object.keys(MUSCLES)

export const DEFAULT_EXERCISES = [
  ['Bench Press', 'chest', 'weightReps'], ['Incline Bench Press', 'chest', 'weightReps'],
  ['Incline Dumbbell Press', 'chest', 'weightReps'], ['Dumbbell Fly', 'chest', 'weightReps'],
  ['Cable Crossover', 'chest', 'weightReps'], ['Chest Press Machine', 'chest', 'weightReps'],
  ['Push-Up', 'chest', 'reps'], ['Dips', 'chest', 'reps'],
  ['Deadlift', 'back', 'weightReps'], ['Pull-Up', 'back', 'reps'], ['Chin-Up', 'back', 'reps'],
  ['Lat Pulldown', 'back', 'weightReps'], ['Barbell Row', 'back', 'weightReps'],
  ['Seated Cable Row', 'back', 'weightReps'], ['Dumbbell Row', 'back', 'weightReps'], ['T-Bar Row', 'back', 'weightReps'],
  ['Overhead Press', 'shoulders', 'weightReps'], ['Dumbbell Shoulder Press', 'shoulders', 'weightReps'],
  ['Lateral Raise', 'shoulders', 'weightReps'], ['Rear Delt Fly', 'shoulders', 'weightReps'],
  ['Face Pull', 'shoulders', 'weightReps'], ['Shrug', 'shoulders', 'weightReps'],
  ['Bicep Curl', 'arms', 'weightReps'], ['Hammer Curl', 'arms', 'weightReps'], ['Preacher Curl', 'arms', 'weightReps'],
  ['Tricep Pushdown', 'arms', 'weightReps'], ['Skull Crusher', 'arms', 'weightReps'],
  ['Overhead Tricep Extension', 'arms', 'weightReps'],
  ['Squat', 'legs', 'weightReps'], ['Front Squat', 'legs', 'weightReps'], ['Leg Press', 'legs', 'weightReps'],
  ['Romanian Deadlift', 'legs', 'weightReps'], ['Bulgarian Split Squat', 'legs', 'weightReps'],
  ['Walking Lunge', 'legs', 'weightReps'], ['Leg Extension', 'legs', 'weightReps'], ['Leg Curl', 'legs', 'weightReps'],
  ['Calf Raise', 'legs', 'weightReps'],
  ['Hip Thrust', 'glutes', 'weightReps'], ['Glute Bridge', 'glutes', 'weightReps'], ['Cable Kickback', 'glutes', 'weightReps'],
  ['Plank', 'core', 'duration'], ['Side Plank', 'core', 'duration'], ['Hanging Leg Raise', 'core', 'reps'],
  ['Cable Crunch', 'core', 'weightReps'], ['Ab Wheel Rollout', 'core', 'reps'],
  ['Treadmill Run', 'cardio', 'distanceDuration'], ['Cycling', 'cardio', 'distanceDuration'],
  ['Rowing Machine', 'cardio', 'distanceDuration'], ['Stair Climber', 'cardio', 'duration'], ['Jump Rope', 'cardio', 'duration'],
  ["Farmer's Carry", 'fullBody', 'weightDuration'], ['Kettlebell Swing', 'fullBody', 'weightReps'], ['Burpees', 'fullBody', 'reps'],
]

// Added in library version 2. Existing libraries get these once, see addNewExercises in guides.js.
export const LIBRARY_VERSION = 2
export const ADDED_EXERCISES = [
  ['Dumbbell Bench Press', 'chest', 'weightReps'], ['Decline Bench Press', 'chest', 'weightReps'], ['Pec Deck', 'chest', 'weightReps'],
  ['Dumbbell Pullover', 'chest', 'weightReps'],
  ['Back Extension', 'back', 'reps'], ['Seated Row Machine', 'back', 'weightReps'], ['Chest-Supported Row', 'back', 'weightReps'],
  ['Inverted Row', 'back', 'reps'], ['Close-Grip Lat Pulldown', 'back', 'weightReps'], ['Straight-Arm Pulldown', 'back', 'weightReps'],
  ['Assisted Pull-Up', 'back', 'reps'], ['Dead Hang', 'back', 'duration'],
  ['Arnold Press', 'shoulders', 'weightReps'], ['Shoulder Press Machine', 'shoulders', 'weightReps'], ['Front Raise', 'shoulders', 'weightReps'],
  ['Cable Lateral Raise', 'shoulders', 'weightReps'], ['Reverse Pec Deck', 'shoulders', 'weightReps'], ['Upright Row', 'shoulders', 'weightReps'],
  ['Waiter Curl', 'arms', 'weightReps'], ['Barbell Curl', 'arms', 'weightReps'], ['Cable Curl', 'arms', 'weightReps'],
  ['Incline Dumbbell Curl', 'arms', 'weightReps'], ['Concentration Curl', 'arms', 'weightReps'], ['Reverse Curl', 'arms', 'weightReps'],
  ['Wrist Curl', 'arms', 'weightReps'], ['Rope Pushdown', 'arms', 'weightReps'], ['Tricep Kickback', 'arms', 'weightReps'],
  ['Close-Grip Bench Press', 'arms', 'weightReps'], ['Bench Dips', 'arms', 'reps'],
  ['Goblet Squat', 'legs', 'weightReps'], ['Hack Squat', 'legs', 'weightReps'], ['Smith Machine Squat', 'legs', 'weightReps'],
  ['Reverse Lunge', 'legs', 'weightReps'], ['Step-Up', 'legs', 'weightReps'], ['Sumo Deadlift', 'legs', 'weightReps'], ['Good Morning', 'legs', 'weightReps'],
  ['Seated Leg Curl', 'legs', 'weightReps'], ['Seated Calf Raise', 'legs', 'weightReps'], ['Hip Adduction', 'legs', 'weightReps'], ['Wall Sit', 'legs', 'duration'],
  ['Hip Abduction', 'glutes', 'weightReps'], ['Cable Pull-Through', 'glutes', 'weightReps'],
  ['Crunch', 'core', 'reps'], ['Sit-Up', 'core', 'reps'], ['Bicycle Crunch', 'core', 'reps'], ['Lying Leg Raise', 'core', 'reps'], ['Dead Bug', 'core', 'reps'],
  ['Russian Twist', 'core', 'weightReps'], ['Mountain Climbers', 'core', 'duration'], ['Pallof Press', 'core', 'weightReps'],
  ['Incline Walk', 'cardio', 'distanceDuration'], ['Elliptical', 'cardio', 'duration'],
  ['Box Jump', 'fullBody', 'reps'], ['Thruster', 'fullBody', 'weightReps'],
]

export function uid() {
  return Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4)
}

export function newState() {
  const exercises = {}
  for (const [name, muscle, kind] of [...DEFAULT_EXERCISES, ...ADDED_EXERCISES]) {
    const id = uid()
    exercises[id] = { id, name, muscle, kind }
  }
  return {
    v: 1,
    library: LIBRARY_VERSION,
    settings: { unit: 'metric', mondayFirst: true, restOn: true, restSec: 90, goalKg: 0 },
    exercises,
    days: {},
    weights: {},
  }
}

// Dates are local calendar days stored as "YYYY-MM-DD" keys.

export function dayKey(date = new Date()) {
  const m = String(date.getMonth() + 1).padStart(2, '0')
  const d = String(date.getDate()).padStart(2, '0')
  return `${date.getFullYear()}-${m}-${d}`
}

export function keyToDate(key) {
  const [y, m, d] = key.split('-').map(Number)
  return new Date(y, m - 1, d)
}

export function addDays(key, n) {
  const date = keyToDate(key)
  date.setDate(date.getDate() + n)
  return dayKey(date)
}

export function diffDays(from, to) {
  return Math.round((keyToDate(to) - keyToDate(from)) / 86400000)
}

export const weekday = key => keyToDate(key).getDay()

export function weekStart(key, mondayFirst) {
  const wd = weekday(key)
  return addDays(key, -(mondayFirst ? (wd + 6) % 7 : wd))
}

export function weekDays(key, mondayFirst) {
  const start = weekStart(key, mondayFirst)
  return Array.from({ length: 7 }, (_, i) => addDays(start, i))
}

export function fmtDate(key, options) {
  return keyToDate(key).toLocaleDateString(undefined, options)
}

// Units. Weights are stored in kg and distances in km.

export const LB_PER_KG = 2.20462262
export const MI_PER_KM = 0.621371192

export const units = unit => (unit === 'imperial' ? { w: 'lb', d: 'mi' } : { w: 'kg', d: 'km' })
export const dispW = (kg, unit) => (unit === 'imperial' ? kg * LB_PER_KG : kg)
export const storeW = (value, unit) => (unit === 'imperial' ? value / LB_PER_KG : value)
export const dispD = (km, unit) => (unit === 'imperial' ? km * MI_PER_KM : km)
export const storeD = (value, unit) => (unit === 'imperial' ? value / MI_PER_KM : value)
export const weightStep = unit => (unit === 'imperial' ? 5 : 2.5)

const formatters = new Map()
export function fmtNum(value, maxFrac = 1) {
  if (!formatters.has(maxFrac)) {
    formatters.set(maxFrac, new Intl.NumberFormat(undefined, { maximumFractionDigits: maxFrac }))
  }
  return formatters.get(maxFrac).format(value)
}

export const fmtPlain = (value, maxFrac = 2) => String(Number(value.toFixed(maxFrac)))

export function fmtDuration(seconds) {
  const total = Math.round(seconds)
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = String(total % 60).padStart(2, '0')
  return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`
}

export function fmtCompact(kg, unit) {
  const v = dispW(kg, unit)
  if (v >= 1e6) return `${fmtNum(v / 1e6)}M`
  if (v >= 1e4) return `${fmtNum(v / 1000, 0)}k`
  if (v >= 1000) return `${fmtNum(v / 1000)}k`
  return fmtNum(v, 0)
}

export const fmtWeight = (kg, unit) => `${fmtNum(dispW(kg, unit))} ${units(unit).w}`

export function setSummary(set, kind, unit) {
  const w = fmtNum(dispW(set.weight, unit))
  switch (kind) {
    case 'weightReps': return `${w} × ${set.reps}`
    case 'reps': return `${set.reps} reps`
    case 'duration': return fmtDuration(set.duration)
    case 'weightDuration': return `${w} × ${fmtDuration(set.duration)}`
    case 'distanceDuration': return `${fmtNum(dispD(set.distance, unit), 2)} ${units(unit).d} · ${fmtDuration(set.duration)}`
    default: return ''
  }
}

// Stats

export function e1rm(weight, reps) {
  if (!(weight > 0) || !(reps > 0)) return 0
  return reps === 1 ? weight : weight * (1 + Math.min(reps, 30) / 30)
}

export const hasValues = s => s.weight > 0 || s.reps > 0 || s.duration > 0 || s.distance > 0

export function sessionsFor(state, exId, beforeKey) {
  const out = []
  for (const [key, day] of Object.entries(state.days)) {
    if (beforeKey && key >= beforeKey) continue
    for (const entry of day.entries) {
      if (entry.ex !== exId) continue
      const sets = entry.sets.filter(s => s.done && hasValues(s))
      if (sets.length) out.push({ key, entry, sets })
    }
  }
  return out.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0))
}

export function lastSession(state, exId, beforeKey) {
  const list = sessionsFor(state, exId, beforeKey)
  return list.length ? list[list.length - 1] : null
}

export const emptyBests = () => ({ e1rm: 0, weight: 0, reps: 0, duration: 0, distance: 0, has: false })

export function absorb(bests, set) {
  bests.has = true
  bests.e1rm = Math.max(bests.e1rm, e1rm(set.weight, set.reps))
  bests.weight = Math.max(bests.weight, set.weight)
  bests.reps = Math.max(bests.reps, set.reps)
  bests.duration = Math.max(bests.duration, set.duration)
  bests.distance = Math.max(bests.distance, set.distance)
}

export function bestsBefore(state, exId, key) {
  const bests = emptyBests()
  for (const session of sessionsFor(state, exId, key)) session.sets.forEach(s => absorb(bests, s))
  return bests
}

export function isRecord(bests, set, kind) {
  if (!bests.has || !set.done || !hasValues(set)) return false
  switch (kind) {
    case 'weightReps': return set.weight > bests.weight + 1e-3 || e1rm(set.weight, set.reps) > bests.e1rm + 1e-3
    case 'reps': return set.reps > bests.reps
    case 'duration': return set.duration > bests.duration + 0.5
    case 'weightDuration': return set.weight > bests.weight + 1e-3 || set.duration > bests.duration + 0.5
    case 'distanceDuration': return set.distance > bests.distance + 1e-3
    default: return false
  }
}

const sum = (list, f) => list.reduce((acc, x) => acc + f(x), 0)
const maxOf = (list, f) => list.reduce((acc, x) => Math.max(acc, f(x)), 0)

export const METRICS = {
  estimatedMax: { title: 'Est. 1RM', type: 'weight', value: sets => maxOf(sets, s => e1rm(s.weight, s.reps)) },
  heaviest: { title: 'Heaviest', type: 'weight', value: sets => maxOf(sets, s => s.weight) },
  volume: { title: 'Volume', type: 'weight', value: sets => sum(sets, s => s.weight * s.reps) },
  bestReps: { title: 'Best Reps', type: 'count', value: sets => maxOf(sets, s => s.reps) },
  totalReps: { title: 'Total Reps', type: 'count', value: sets => sum(sets, s => s.reps) },
  longest: { title: 'Longest', type: 'duration', value: sets => maxOf(sets, s => s.duration) },
  totalTime: { title: 'Total Time', type: 'duration', value: sets => sum(sets, s => s.duration) },
  distance: { title: 'Distance', type: 'distance', value: sets => sum(sets, s => s.distance) },
  pace: {
    title: 'Pace', type: 'pace', lowerIsBetter: true,
    value: sets => {
      const km = sum(sets, s => s.distance)
      const time = sum(sets, s => s.duration)
      return km > 0 && time > 0 ? time / km : 0
    },
  },
}

export const METRIC_OPTIONS = {
  weightReps: ['estimatedMax', 'heaviest', 'volume', 'bestReps'],
  reps: ['bestReps', 'totalReps'],
  duration: ['longest', 'totalTime'],
  weightDuration: ['heaviest', 'longest', 'totalTime'],
  distanceDuration: ['distance', 'totalTime', 'pace'],
}

export function metricValue(id, sets) {
  if (!sets.length) return null
  const v = METRICS[id].value(sets)
  return v > 0 ? v : null
}

export function metricDisplay(id, value, unit) {
  switch (METRICS[id].type) {
    case 'weight': return dispW(value, unit)
    case 'distance': return dispD(value, unit)
    case 'pace': return unit === 'imperial' ? value / MI_PER_KM : value
    default: return value
  }
}

export function metricFormat(id, value, unit) {
  const u = units(unit)
  switch (METRICS[id].type) {
    case 'weight': return `${fmtNum(value)} ${u.w}`
    case 'count': return `${Math.round(value)} reps`
    case 'duration': return fmtDuration(value)
    case 'distance': return `${fmtNum(value, 2)} ${u.d}`
    case 'pace': return `${fmtDuration(value)} /${u.d}`
    default: return fmtNum(value)
  }
}

export function metricAxis(id, value) {
  switch (METRICS[id].type) {
    case 'duration':
    case 'pace': return fmtDuration(value)
    case 'count': return String(Math.round(value))
    default: return value >= 10000 ? `${fmtNum(value / 1000)}k` : fmtNum(value)
  }
}

export function series(state, exId, metricId, sinceKey, unit) {
  return sessionsFor(state, exId)
    .filter(s => !sinceKey || s.key >= sinceKey)
    .map(s => ({ key: s.key, raw: metricValue(metricId, s.sets) }))
    .filter(p => p.raw !== null)
    .map(p => ({ key: p.key, value: metricDisplay(metricId, p.raw, unit) }))
}

export function recordSessionCount(state, exId, sinceKey) {
  const kind = state.exercises[exId]?.kind
  const bests = emptyBests()
  let count = 0
  for (const session of sessionsFor(state, exId)) {
    if (session.key >= sinceKey && session.sets.some(s => isRecord(bests, s, kind))) count++
    session.sets.forEach(s => absorb(bests, s))
  }
  return count
}

// Days

export function dayCounts(day) {
  let total = 0
  let done = 0
  for (const entry of day?.entries ?? []) {
    for (const set of entry.sets) {
      total++
      if (set.done) done++
    }
  }
  return { total, done, progress: total ? done / total : 0 }
}

export const dayStarted = day => dayCounts(day).done > 0
export const dayFinished = day => {
  const c = dayCounts(day)
  return c.total > 0 && c.done === c.total
}
export const entryComplete = entry => entry.sets.length > 0 && entry.sets.every(s => s.done)

export function dayVolume(state, day) {
  let volume = 0
  for (const entry of day?.entries ?? []) {
    if (state.exercises[entry.ex]?.kind !== 'weightReps') continue
    for (const set of entry.sets) if (set.done) volume += set.weight * set.reps
  }
  return volume
}

export function dayTitle(state, day) {
  if (day?.title?.trim()) return day.title.trim()
  const muscles = [...new Set((day?.entries ?? []).map(e => state.exercises[e.ex]?.muscle).filter(Boolean))]
  if (!muscles.length) return 'Workout'
  return muscles.sort().slice(0, 2).map(m => MUSCLES[m].title).join(' & ')
}

export function weeklyMuscleStats(state, weeks, mondayFirst, todayKey) {
  const thisWeek = weekStart(todayKey, mondayFirst)
  const first = addDays(thisWeek, -7 * (weeks - 1))
  const buckets = new Map()
  for (let i = 0; i < weeks; i++) buckets.set(addDays(first, 7 * i), {})
  for (const [key, day] of Object.entries(state.days)) {
    if (key < first) continue
    const bucket = buckets.get(weekStart(key, mondayFirst))
    if (!bucket) continue
    for (const entry of day.entries) {
      const ex = state.exercises[entry.ex]
      if (!ex) continue
      const done = entry.sets.filter(s => s.done)
      if (!done.length) continue
      const slot = (bucket[ex.muscle] ??= { volume: 0, sets: 0 })
      if (ex.kind === 'weightReps') slot.volume += sum(done, s => s.weight * s.reps)
      slot.sets += done.length
    }
  }
  return [...buckets.entries()].map(([week, muscles]) => ({ week, muscles }))
}

export function weekStreak(state, mondayFirst, todayKey) {
  const trained = new Set(
    Object.entries(state.days).filter(([, d]) => dayStarted(d)).map(([k]) => weekStart(k, mondayFirst)),
  )
  let week = weekStart(todayKey, mondayFirst)
  if (!trained.has(week)) week = addDays(week, -7)
  let streak = 0
  while (trained.has(week)) {
    streak++
    week = addDays(week, -7)
  }
  return streak
}

export function movingAverage(points, days = 7) {
  return points.map(point => {
    const start = addDays(point.key, -(days - 1))
    const window = points.filter(p => p.key >= start && p.key <= point.key)
    return { key: point.key, value: sum(window, p => p.value) / window.length }
  })
}

export function weeklyRate(points) {
  if (points.length < 3) return null
  const first = points[0].key
  const xs = points.map(p => diffDays(first, p.key) / 7)
  const ys = points.map(p => p.value)
  const mx = sum(xs, x => x) / xs.length
  const my = sum(ys, y => y) / ys.length
  let num = 0
  let den = 0
  xs.forEach((x, i) => {
    num += (x - mx) * (ys[i] - my)
    den += (x - mx) ** 2
  })
  return den > 0 ? num / den : null
}

// Planning: each weekday repeats the most recent earlier workout on that weekday.

export function templateFor(state, key) {
  const wd = weekday(key)
  let best = null
  for (const [k, day] of Object.entries(state.days)) {
    if (k < key && day.entries.length && weekday(k) === wd && (!best || k > best)) best = k
  }
  return best
}

export function cloneEntries(day) {
  return day.entries.map(entry => ({
    id: uid(),
    ex: entry.ex,
    sets: entry.sets.map(s => ({
      id: uid(), weight: s.weight, reps: s.reps, duration: s.duration, distance: s.distance, done: false, doneAt: null,
    })),
  }))
}

export function recentDistinct(state, beforeKey, limit = 12, excludeKey = null) {
  const seen = new Set()
  const out = []
  const keys = Object.keys(state.days)
    .filter(k => k < beforeKey && k !== excludeKey && state.days[k].entries.length)
    .sort()
    .reverse()
  for (const key of keys) {
    const signature = state.days[key].entries.map(e => e.ex).join(',')
    if (seen.has(signature)) continue
    seen.add(signature)
    out.push(key)
    if (out.length === limit) break
  }
  return out
}

export const blankSet = () => ({ id: uid(), weight: 0, reps: 0, duration: 0, distance: 0, done: false, doneAt: null })

export function freshSets(state, exId, key) {
  const last = lastSession(state, exId, key)
  if (last) {
    return last.sets.map(s => ({ ...blankSet(), weight: s.weight, reps: s.reps, duration: s.duration, distance: s.distance }))
  }
  const count = state.exercises[exId]?.kind === 'distanceDuration' ? 1 : 3
  return Array.from({ length: count }, blankSet)
}
