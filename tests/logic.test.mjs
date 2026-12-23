import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as L from '../js/lib.js'
import * as B from '../js/bmi.js'
import { buildDemoState } from '../js/demo.js'

const TODAY = '2026-12-19'

function stateWith() {
  const s = { v: 1, settings: { unit: 'metric', mondayFirst: true }, exercises: {}, days: {}, weights: {} }
  const add = (id, kind, muscle = 'chest') => (s.exercises[id] = { id, name: id, kind, muscle })
  const log = (exId, daysAgo, sets) => {
    const key = L.addDays(TODAY, -daysAgo)
    const day = (s.days[key] ??= { title: '', entries: [] })
    day.entries.push({
      id: L.uid(), ex: exId,
      sets: sets.map(([weight, reps, done, duration = 0, distance = 0]) => ({ id: L.uid(), weight, reps, duration, distance, done, doneAt: null })),
    })
    return key
  }
  return { s, add, log }
}

test('formatting', () => {
  assert.equal(L.fmtDuration(65), '1:05')
  assert.equal(L.fmtDuration(3725), '1:02:05')
  assert.equal(L.fmtPlain(82.5), '82.5')
  assert.equal(L.fmtPlain(1000), '1000')
  assert.equal(L.fmtPlain(0.1 + 0.2), '0.3')
  assert.equal(L.fmtCompact(12345, 'metric'), '12k')
  assert.equal(L.fmtCompact(1500, 'metric'), '1.5k')
  assert.equal(L.fmtCompact(950, 'metric'), '950')
  assert.equal(L.fmtWeight(61.2349, 'imperial'), '135 lb')
})

test('dates', () => {
  assert.equal(L.weekStart(TODAY, true), '2026-12-14')
  assert.equal(L.weekStart(TODAY, false), '2026-12-13')
  assert.equal(L.weekDays(TODAY, true).length, 7)
  assert.equal(L.addDays('2026-03-08', 1), '2026-03-09')
  assert.equal(L.addDays('2026-12-31', 1), '2027-01-01')
  assert.equal(L.diffDays('2026-03-01', '2026-04-01'), 31)
})

test('e1rm', () => {
  assert.ok(Math.abs(L.e1rm(100, 5) - 116.667) < 0.01)
  assert.equal(L.e1rm(100, 1), 100)
  assert.equal(L.e1rm(0, 5), 0)
})

test('sessions, bests and records', () => {
  const { s, add, log } = stateWith()
  add('bench', 'weightReps')
  log('bench', 14, [[80, 8, true], [80, 8, true]])
  log('bench', 7, [[82.5, 8, true], [82.5, 7, true], [90, 1, false]])
  const todayKey = log('bench', 0, [[85, 6, true], [80, 5, true], [82.5, 9, true]])
  const sessions = L.sessionsFor(s, 'bench')
  assert.equal(sessions.length, 3)
  assert.equal(sessions[0].key, L.addDays(TODAY, -14))
  assert.equal(sessions[1].sets.length, 2, 'unticked sets are excluded')
  const bests = L.bestsBefore(s, 'bench', todayKey)
  assert.equal(bests.weight, 82.5)
  assert.ok(Math.abs(bests.e1rm - 104.5) < 1e-9)
  const [a, b, c] = s.days[todayKey].entries[0].sets
  assert.ok(L.isRecord(bests, a, 'weightReps'), '85x6 heavier')
  assert.ok(!L.isRecord(bests, b, 'weightReps'), '80x5 not a PR')
  assert.ok(L.isRecord(bests, c, 'weightReps'), '82.5x9 higher e1RM')
  assert.ok(!L.isRecord(L.emptyBests(), a, 'weightReps'), 'first session never a PR')
  assert.equal(L.lastSession(s, 'bench', todayKey).sets[0].weight, 82.5)
  assert.deepEqual(L.series(s, 'bench', 'heaviest', null, 'metric').map(p => p.value), [80, 82.5, 85])
  assert.equal(L.recordSessionCount(s, 'bench', L.addDays(TODAY, -30)), 2)
})

test('time and cardio', () => {
  const { s, add, log } = stateWith()
  add('plank', 'duration', 'core')
  add('run', 'distanceDuration', 'cardio')
  log('plank', 7, [[0, 0, true, 60]])
  const k = log('plank', 0, [[0, 0, true, 75]])
  assert.ok(L.isRecord(L.bestsBefore(s, 'plank', k), s.days[k].entries[0].sets[0], 'duration'))
  log('run', 1, [[0, 0, true, 1500, 5]])
  const sets = L.sessionsFor(s, 'run')[0].sets
  assert.equal(L.metricValue('pace', sets), 300)
  assert.equal(L.metricFormat('pace', L.metricDisplay('pace', 300, 'metric'), 'metric'), '5:00 /km')
  assert.equal(L.setSummary(sets[0], 'distanceDuration', 'metric'), '5 km · 25:00')
})

test('streaks, weekly stats, averages', () => {
  const { s, add, log } = stateWith()
  add('squat', 'weightReps', 'legs')
  ;[0, 7, 14, 28].forEach(d => log('squat', d, [[100, 5, true]]))
  assert.equal(L.weekStreak(s, true, TODAY), 3)
  const weeks = L.weeklyMuscleStats(s, 10, true, TODAY)
  assert.equal(weeks.length, 10)
  assert.equal(weeks.filter(w => w.muscles.legs).length, 4)
  assert.ok(weeks.every(w => !w.muscles.legs || (w.muscles.legs.volume === 500 && w.muscles.legs.sets === 1)))
  const ramp = Array.from({ length: 10 }, (_, i) => ({ key: L.addDays(TODAY, i), value: i }))
  assert.equal(L.movingAverage(ramp).at(-1).value, 6)
  assert.ok(Math.abs(L.weeklyRate(ramp) - 7) < 1e-9)
})

test('planner repeats the same weekday', () => {
  const { s, add, log } = stateWith()
  add('bench', 'weightReps')
  add('row', 'weightReps', 'back')
  log('bench', 14, [[80, 8, true]])
  log('row', 8, [[60, 8, true]])
  const lastWeek = log('bench', 7, [[82.5, 8, true], [82.5, 8, false]])
  assert.equal(L.templateFor(s, TODAY), lastWeek)
  const clone = L.cloneEntries(s.days[lastWeek])
  assert.equal(clone[0].sets.length, 2)
  assert.ok(clone[0].sets.every(x => !x.done && x.weight === 82.5))
  assert.notEqual(clone[0].id, s.days[lastWeek].entries[0].id)
  assert.equal(L.freshSets(s, 'row', TODAY)[0].weight, 60)
  assert.equal(L.freshSets(s, 'missing', TODAY).length, 3)
  assert.deepEqual(L.recentDistinct(s, TODAY), [lastWeek, L.addDays(TODAY, -8)])
})

test('bmi and its bands', () => {
  assert.equal(B.bmi(80, 180), 24.7)
  for (const [kg, cm] of [[0, 180], [80, 0], [undefined, 180], [80, undefined]]) assert.equal(B.bmi(kg, cm), null)
  const bands = [[12, 'Underweight'], [18.4, 'Underweight'], [18.5, 'Healthy weight'], [24.9, 'Healthy weight'],
    [25, 'Overweight'], [29.9, 'Overweight'], [30, 'Obesity'], [55, 'Obesity']]
  for (const [value, title] of bands) assert.equal(B.bandOf(value).title, title, `BMI ${value}`)

  // The CDC's own examples: 5 ft 9 in at each edge of its table, and 5 ft 8 in at 200 lb.
  const atCdc = lb => B.bandOf(B.bmi(L.storeW(lb, 'imperial'), B.storeH(69, 'imperial'))).title
  assert.deepEqual([124, 125, 168, 169, 202, 203].map(atCdc),
    ['Underweight', 'Healthy weight', 'Healthy weight', 'Overweight', 'Overweight', 'Obesity'])
  assert.equal(B.bmi(L.storeW(200, 'imperial'), B.storeH(68, 'imperial')), 30.4)
})

test('bmi marker stays on the scale', () => {
  assert.equal(B.scalePos(12), 0)
  assert.equal(B.scalePos(26), 0.5)
  assert.equal(B.scalePos(40), 1)
  assert.equal(B.scalePos(7), 0)
  assert.equal(B.scalePos(95), 1)
})

test('healthy weight range agrees with the band shown', () => {
  assert.deepEqual(B.healthyRange(180, 'metric'), [59.8, 80.8])
  assert.deepEqual(B.healthyRange(B.storeH(69, 'imperial'), 'imperial'), [125, 168.9])
  assert.equal(B.offRange(70, 180, 'metric'), 0)
  assert.equal(B.offRange(87.5, 180, 'metric'), 6.7)
  assert.equal(B.offRange(55, 180, 'metric'), -4.8)
  assert.equal(B.offRange(L.storeW(200, 'imperial'), B.storeH(69, 'imperial'), 'imperial'), 31.1)
  for (const unit of ['metric', 'imperial']) {
    for (let cm = 100; cm <= 250; cm += 0.5) {
      const [low, high] = B.healthyRange(cm, unit)
      const band = shown => B.bandOf(B.bmi(L.storeW(shown, unit), cm)).title
      const off = shown => Math.sign(B.offRange(L.storeW(shown, unit), cm, unit))
      assert.deepEqual([low - 0.1, low, high, high + 0.1].map(band),
        ['Underweight', 'Healthy weight', 'Healthy weight', 'Overweight'], `${cm} cm ${unit}`)
      assert.deepEqual([low - 0.1, low, high, high + 0.1].map(off), [-1, 0, 0, 1], `${cm} cm ${unit}`)
    }
  }
})

test('height entry', () => {
  assert.deepEqual(B.heightFields(178, 'metric'), ['178'])
  assert.deepEqual(B.heightFields(178, 'imperial'), ['5', '10'])
  assert.deepEqual(B.heightFields(182.5, 'imperial'), ['6', '0'], 'never 5 ft 12 in')
  assert.deepEqual(B.heightFields(0, 'metric'), [''])
  assert.deepEqual(B.heightFields(0, 'imperial'), ['', ''])
  assert.equal(B.heightLabel(178, 'metric'), '178 cm')
  assert.equal(B.heightLabel(179.07, 'imperial'), '5 ft 10.5 in')

  const metric = [['178', 178], ['178.5', 178.5], ['178,5', 178.5], [' 178 ', 178], ['1.78', 178], ['1,78', 178], ['100', 100], ['250', 250],
    ['', 0], ['0', 0], ['1', null], ['17', null], ['2', null], ['99', null], ['251', null], ['.', null], ['1.7.8', null], ['-178', null], ['tall', null]]
  for (const [text, cm] of metric) assert.equal(B.readHeight([text], 'metric'), cm, `"${text}" cm`)
  const imperial = [['5', '10', 177.8], ['5', '', 152.4], ['5', '10.5', 179.07], ['5', '10,5', 179.07], ['5', '14', 187.96], ['', '70', 177.8],
    ['', '', 0], ['0', '0', 0], ['', '10', null], ['2', '11', null], ['9', '0', null], ['178', '', null], ['5', '.', null]]
  for (const [ft, inches, cm] of imperial) assert.equal(B.readHeight([ft, inches], 'imperial'), cm, `${ft} ft ${inches} in`)
})

test('height survives switching units', () => {
  for (let half = 80; half <= 196; half++) {
    const typed = B.heightFields(B.storeH(half / 2, 'imperial'), 'imperial')
    let cm = B.readHeight(typed, 'imperial')
    for (let i = 0; i < 20; i++) cm = B.readHeight(B.heightFields(cm, 'imperial'), 'imperial')
    assert.equal(cm, B.storeH(half / 2, 'imperial'), `${half / 2} in`)
    assert.deepEqual(B.heightFields(B.readHeight(B.heightFields(cm, 'metric'), 'metric'), 'imperial'), typed, 'through centimetres')
  }
  for (let cm = 100; cm <= 250; cm += 0.5) assert.equal(B.readHeight(B.heightFields(cm, 'metric'), 'metric'), cm)
})

test('saved data without a usable height', () => {
  assert.equal(B.savedHeight({ unit: 'metric' }), 0)
  assert.equal(B.savedHeight(L.newState().settings), 0)
  for (const heightCm of [0, null, '', 'tall', -178, 17, 999, NaN]) assert.equal(B.savedHeight({ heightCm }), 0, String(heightCm))
  assert.equal(B.savedHeight({ heightCm: 178 }), 178)
})

test('demo data is realistic', () => {
  const s = buildDemoState(TODAY)
  const today = s.days[TODAY]
  assert.ok(today, 'today has a workout')
  assert.equal(today.title, 'Push Day')
  const counts = L.dayCounts(today)
  assert.ok(counts.done > 0 && counts.done < counts.total)
  const bench = Object.values(s.exercises).find(e => e.name === 'Bench Press')
  const bests = L.bestsBefore(s, bench.id, TODAY)
  assert.ok(today.entries[0].sets.slice(0, 2).some(x => L.isRecord(bests, x, 'weightReps')), 'today shows a bench PR')
  assert.ok(Object.keys(s.weights).length > 80)
  assert.ok(L.weekStreak(s, true, TODAY) >= 9)
  assert.equal(B.bandOf(B.bmi(s.weights[TODAY], B.savedHeight(s.settings))).title, 'Healthy weight')
  const own = L.newState()
  own.settings.heightCm = 171
  assert.equal(buildDemoState(TODAY, own).settings.heightCm, 171, 'sample data keeps a height already entered')
})
