import assert from 'node:assert/strict'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { test } from 'node:test'
import { gunzipSync } from 'node:zlib'
import { addNewExercises, guideFor } from '../js/guides.js'
import { ADDED_EXERCISES, DEFAULT_EXERCISES, KINDS, MUSCLES } from '../js/lib.js'

const root = new URL('..', import.meta.url)
const motion = id => {
  const data = gunzipSync(readFileSync(new URL(`form/data/moves/${id}.bin`, root)))
  return JSON.parse(data.subarray(8, 8 + data.readUInt32LE(4)))
}
const library = [...DEFAULT_EXERCISES, ...ADDED_EXERCISES]

test('every library exercise has a guide, and its files exist', () => {
  for (const [name, muscle, kind] of library) {
    const id = guideFor(name)
    assert.ok(id, `${name} has no guide`)
    assert.ok(MUSCLES[muscle] && KINDS[kind], name)
    for (const file of [`form/content/${id}.json`, `form/data/moves/${id}.bin`]) assert.ok(existsSync(new URL(file, root)), file)
  }
  assert.equal(new Set(library.map(([name]) => guideFor(name))).size, library.length, 'two exercises share a guide')
})

test('every app file is on the offline list', () => {
  const worker = readFileSync(new URL('sw.js', root), 'utf8')
  const listed = new Set([...worker.matchAll(/'\.\/([^']+)'/g)].map(m => m[1]))
  const files = ['js', 'js/screens', 'js/vendor', 'css', 'form', 'icons/muscles'].flatMap(dir => (existsSync(new URL(dir, root)) ? readdirSync(new URL(dir, root)) : []).map(f => `${dir}/${f}`))
    .filter(f => /\.(js|css|webp|svg)$/.test(f) && f !== 'js/vendor/three.js')
  for (const f of files) assert.ok(listed.has(f), `${f} is missing from sw.js`)
  for (const f of listed) assert.ok(existsSync(new URL(f, root)), `${f} is listed in sw.js but does not exist`)
  const saved = JSON.parse(readFileSync(new URL('form/files.json', root)))
  assert.match(worker, new RegExp(`GUIDES = '${saved.cache}'`))
  for (const f of saved.files) assert.ok(existsSync(new URL(f, root)), f)
})

test('names people type find the right guide', () => {
  const same = {
    'back extensions': 'back-extension', 'Back Extension': 'back-extension', Hyperextensions: 'back-extension', 'waiter curls': 'waiter-curl', 'Waiters curl': 'waiter-curl',
    'seated row machine': 'seated-row-machine', 'Machine Seated Row': 'seated-row-machine', 'Seated cable row': 'seated-cable-row', 'lat pull down': 'lat-pulldown',
    Pullups: 'pull-up', 'DB row': 'dumbbell-row', 'Triceps push-down': 'tricep-pushdown', "farmers' carry": 'farmers-carry', 'Calf raises': 'calf-raise', RDL: 'romanian-deadlift',
  }
  for (const [typed, id] of Object.entries(same)) assert.equal(guideFor(typed), id, typed)
  assert.equal(guideFor('Yoga'), null)
  assert.equal(guideFor(''), null)
})

test('updating keeps what is there and never doubles an exercise', () => {
  const own = {
    a1: { id: 'a1', name: 'Bench Press', muscle: 'chest', kind: 'weightReps' },
    b2: { id: 'b2', name: 'Back extension', muscle: 'legs', kind: 'weightReps' },
    c3: { id: 'c3', name: 'My odd lift', muscle: 'arms', kind: 'reps' },
  }
  const after = addNewExercises(structuredClone(own))
  for (const id of Object.keys(own)) assert.deepEqual(after[id], own[id])
  assert.equal(Object.values(after).filter(e => guideFor(e.name) === 'back-extension').length, 1)
  assert.equal(Object.keys(after).length, 3 + ADDED_EXERCISES.length - 1)
})

test('every caption, step and mistake has its moment in the animation', () => {
  for (const [name] of library) {
    const id = guideFor(name)
    const guide = JSON.parse(readFileSync(new URL(`form/content/${id}.json`, root)))
    const move = motion(id)
    const phases = move.phases.map(([key]) => key)
    assert.deepEqual(phases, Object.keys(guide.captions), `${id}: phases`)
    for (const step of guide.steps) assert.ok(!step.phase || phases.includes(step.phase), `${id}: step ${step.title}`)
    assert.deepEqual(Object.keys(move.takes).filter(t => t !== 'good').sort(), guide.mistakes.map(m => m.id).sort(), `${id}: mistakes`)
    for (const m of guide.mistakes) assert.ok(move.mistakes[m.id].mark.length, `${id}: ${m.id} marks no joint`)
    assert.ok(move.numbers.length >= 3, `${id}: numbers`)
    assert.ok(move.guides.length, `${id}: guides`)
  }
})

test('guide text fits the screen and names real muscles', () => {
  const anatomy = readFileSync(new URL('form/anatomy.js', root), 'utf8')
  for (const [name] of library) {
    const guide = JSON.parse(readFileSync(new URL(`form/content/${guideFor(name)}.json`, root)))
    assert.ok(guide.steps.length >= 5 && guide.mistakes.length >= 3 && guide.sources.length >= 2, name)
    for (const [id] of [...guide.muscles.main, ...guide.muscles.support]) assert.match(anatomy, new RegExp(`\\n  ${id}: \\[`), `${name}: ${id}`)
  }
})
