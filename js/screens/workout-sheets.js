import { html, useEffect, useRef, useState } from '../vendor/preact-htm.js'
import {
  KINDS, KIND_ORDER, MUSCLES, MUSCLE_ORDER, addDays, dayCounts, dayKey, dayTitle, dayVolume, fmtCompact, fmtDate,
  fmtDuration, lastSession, recentDistinct, uid, units,
} from '../lib.js'
import { guideFor } from '../guides.js'
import { closeSheet, getState, openGuide, update } from '../store.js'
import { Badge, Empty, Icon, Ring, Seg, Sheet, haptic } from '../ui.js'
import { addExercisesToDay, copyWorkoutInto } from './workout.js'

const KIND_ICONS = { weightReps: 'dumbbell', reps: 'repeat', duration: 'stopwatch', weightDuration: 'scale', distanceDuration: 'chart' }

export function NewExerciseForm({ initialName = '', onCreate }) {
  const [name, setName] = useState(initialName)
  const [muscle, setMuscle] = useState('chest')
  const [kind, setKind] = useState('weightReps')
  const input = useRef(null)
  useEffect(() => { if (!initialName) setTimeout(() => input.current?.focus(), 350) }, [])
  const save = () => {
    const trimmed = name.trim()
    if (!trimmed) return
    const id = uid()
    update(s => { s.exercises[id] = { id, name: trimmed, muscle, kind } })
    haptic()
    onCreate(id)
  }
  return html`
    <div class="label">Name</div>
    <input ref=${input} class="field" value=${name} placeholder="e.g. Cable Lateral Raise" enterkeyhint="done"
      onInput=${e => setName(e.target.value)} onKeyDown=${e => e.key === 'Enter' && e.target.blur()} />
    <div class="label">Muscle group</div>
    <div class="muscle-grid">${MUSCLE_ORDER.map(m => html`<button key=${m} class=${`chip press ${muscle === m ? 'on' : ''}`}
      style=${`--c:${MUSCLES[m].color}`} onClick=${() => { haptic(); setMuscle(m) }}>${MUSCLES[m].title}</button>`)}</div>
    <div class="label">Tracking</div>
    <div class="stack" style="gap:8px">${KIND_ORDER.map(k => html`<button key=${k} class=${`kind-row press ${kind === k ? 'on' : ''}`}
      onClick=${() => { haptic(); setKind(k) }}>
      <span class="kind-icon"><${Icon} n=${KIND_ICONS[k]} s=${19} /></span>
      <span class="grow"><div class="pick-name">${KINDS[k].title}</div><div class="pick-sub">${KINDS[k].example}</div></span>
      <span style=${`color:${kind === k ? 'var(--volt)' : 'var(--text3)'}`}><${Icon} n=${kind === k ? 'sealOn' : 'seal'} s=${24} w=${1.8} /></span>
    </button>`)}</div>
    <button class="btn primary press" disabled=${!name.trim()} style=${name.trim() ? '' : 'opacity:.4'} onClick=${save}>
      <${Icon} n="plus" s=${18} w=${2.6} />Create Exercise
    </button>`
}

export function NewExerciseSheet() {
  return html`<${Sheet} tall title="New Exercise" onClose=${closeSheet}
    body=${close => html`<${NewExerciseForm} onCreate=${() => close()} />`} />`
}

export function ExercisePicker({ day }) {
  const state = getState()
  const [query, setQuery] = useState('')
  const [muscle, setMuscle] = useState(null)
  const [picked, setPicked] = useState([])
  const [creating, setCreating] = useState(false)
  const q = query.trim().toLowerCase()
  const all = Object.values(state.exercises).sort((a, b) => a.name.localeCompare(b.name))
  const list = all.filter(e => (!muscle || e.muscle === muscle) && (!q || e.name.toLowerCase().includes(q)))
  const groups = MUSCLE_ORDER.map(m => [m, list.filter(e => e.muscle === m)]).filter(([, items]) => items.length)
  const exact = all.some(e => e.name.toLowerCase() === q)
  const toggle = id => {
    haptic()
    setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id]))
  }
  const detail = ex => {
    const last = lastSession(state, ex.id, addDays(dayKey(), 1))
    return last ? `${KINDS[ex.kind].title} · last ${fmtDate(last.key, { month: 'short', day: 'numeric' })}` : KINDS[ex.kind].title
  }

  return html`<${Sheet} tall title=${creating ? 'New Exercise' : 'Add Exercises'} onClose=${closeSheet}
    right=${() => html`<button class="link" onClick=${() => setCreating(!creating)}>${creating ? 'Back' : 'New'}</button>`}
    body=${() => creating ? html`<${NewExerciseForm} initialName=${query} onCreate=${id => {
      setPicked(p => [...p, id])
      setQuery('')
      setCreating(false)
    }} />` : html`
      <input class="field" type="search" placeholder="Search exercises" value=${query} enterkeyhint="search"
        onInput=${e => setQuery(e.target.value)} onKeyDown=${e => e.key === 'Enter' && e.target.blur()} />
      <div class="chips">
        <button class=${`chip press ${muscle ? '' : 'on'}`} onClick=${() => setMuscle(null)}>All</button>
        ${MUSCLE_ORDER.map(m => html`<button key=${m} class=${`chip press ${muscle === m ? 'on' : ''}`} style=${`--c:${MUSCLES[m].color}`}
          onClick=${() => setMuscle(muscle === m ? null : m)}>${MUSCLES[m].title}</button>`)}
      </div>
      ${q && !exact ? html`<button class="card tint row press" style="--tint:#c4a46c;padding:12px;text-align:left" onClick=${() => setCreating(true)}>
        <span class="kind-icon" style="background:var(--grad-accent);color:#000"><${Icon} n="plus" s=${20} w=${2.8} /></span>
        <span class="grow"><div class="pick-name">Create “${query.trim()}”</div><div class="pick-sub">Add it to your exercise library</div></span>
      </button>` : null}
      ${groups.map(([m, items]) => html`<div key=${m} class="stack" style="gap:8px">
        <div class="group-title" style=${`--c:${MUSCLES[m].color}`}>${MUSCLES[m].title}</div>
        <div class="card flush" style="border-radius:20px">${items.map(ex => {
          const position = picked.indexOf(ex.id)
          const guide = guideFor(ex.name)
          return html`<div key=${ex.id} class="pick-line">
            <button class="pick-row" onClick=${() => toggle(ex.id)}>
              <${Badge} muscle=${ex.muscle} sm />
              <span class="grow"><div class="pick-name">${ex.name}</div><div class="pick-sub">${detail(ex)}</div></span>
              <span class=${`pick-mark ${position >= 0 ? 'on' : ''}`}>${position >= 0 ? position + 1 : ''}</span>
            </button>
            ${guide ? html`<button class="pick-form press" aria-label=${`How to do ${ex.name}`} onClick=${() => openGuide(guide)}><${Icon} n="form" s=${19} w=${1.8} /></button>` : null}
          </div>`
        })}</div>
      </div>`)}
      ${!groups.length && !q ? html`<${Empty} icon="search" title="No exercises" text="Create one with the New button." />` : null}
    `}
    foot=${picked.length && !creating ? close => html`<button class="btn primary press" onClick=${() => { addExercisesToDay(day, picked); haptic(); close() }}>
      <${Icon} n="plus" s=${18} w=${2.6} />Add ${picked.length} Exercise${picked.length === 1 ? '' : 's'}
    </button>` : null} />`
}

export function CopyWorkoutSheet({ day }) {
  const state = getState()
  const unit = state.settings.unit
  const keys = recentDistinct(state, addDays(dayKey(), 1), 12, day)
  return html`<${Sheet} tall title="Copy a Workout" onClose=${closeSheet} body=${close => html`
    ${keys.length ? null : html`<div style="padding-top:60px"><${Empty} icon="layers" title="No workouts yet"
      text="Once you've logged a workout you can repeat it here in one tap." /></div>`}
    ${keys.map(key => {
      const source = state.days[key]
      const names = source.entries.map(e => state.exercises[e.ex]?.name).filter(Boolean)
      const muscles = [...new Set(source.entries.map(e => state.exercises[e.ex]?.muscle).filter(Boolean))]
      const volume = dayVolume(state, source)
      return html`<button key=${key} class="card press stack" style="gap:10px;text-align:left"
        onClick=${() => { copyWorkoutInto(day, key); haptic(); close() }}>
        <div class="row">
          <div class="grow"><div class="card-title">${dayTitle(state, source)}</div>
            <div class="small muted">${fmtDate(key, { weekday: 'long', month: 'short', day: 'numeric' })}</div></div>
          <div class="row" style="gap:0">${muscles.slice(0, 4).map(m => html`<span key=${m} style=${`width:16px;height:16px;border-radius:50%;margin-left:-5px;border:2px solid var(--sheet);background:${MUSCLES[m].color}`} />`)}</div>
        </div>
        <div class="small muted" style="line-height:1.4">${names.join(' · ')}</div>
        <div class="row tiny" style="color:var(--volt);gap:14px">
          <span>${source.entries.length} exercises</span><span>${dayCounts(source).total} sets</span>
          ${volume ? html`<span>${fmtCompact(volume, unit)} ${units(unit).w}</span>` : null}
        </div>
      </button>`
    })}`} />`
}

export function DurationSheet({ name, initial = 0, target, onSave }) {
  const [mode, setMode] = useState('stopwatch')
  const [startedAt, setStartedAt] = useState(null)
  const [accumulated, setAccumulated] = useState(0)
  const [now, setNow] = useState(Date.now())
  const [minutes, setMinutes] = useState(Math.floor(initial / 60))
  const [seconds, setSeconds] = useState(Math.round(initial) % 60)
  const beatRef = useRef(false)
  const goal = target > 0 ? target : initial > 0 ? initial : null

  useEffect(() => {
    if (!startedAt) return
    const timer = setInterval(() => setNow(Date.now()), 50)
    return () => clearInterval(timer)
  }, [startedAt])

  const elapsed = accumulated + (startedAt ? (now - startedAt) / 1000 : 0)
  const beat = goal !== null && elapsed >= goal
  if (beat && !beatRef.current) {
    beatRef.current = true
    haptic()
  }
  const tenths = Math.floor(elapsed * 10)
  const display = `${Math.floor(tenths / 600)}:${String(Math.floor(tenths / 10) % 60).padStart(2, '0')}.${tenths % 10}`
  const toggle = () => {
    haptic()
    if (startedAt) {
      setAccumulated(accumulated + (Date.now() - startedAt) / 1000)
      setStartedAt(null)
    } else {
      setNow(Date.now())
      setStartedAt(Date.now())
    }
  }
  const idle = !startedAt && accumulated === 0

  return html`<${Sheet} title=${name} onClose=${closeSheet}
    right=${close => mode === 'manual' ? html`<button class="link" onClick=${() => { onSave(minutes * 60 + seconds, false); close() }}>Save</button>` : html`<span class="link" />`}
    body=${close => html`
      <${Seg} items=${[['stopwatch', 'Stopwatch'], ['manual', 'Enter Time']]} value=${mode} onChange=${setMode} />
      ${mode === 'stopwatch' ? html`<div class="stopwatch">
        <${Ring} p=${goal ? Math.min(elapsed / goal, 1) : 0} size=${220} w=${7} colors=${beat ? ['#c4a46c', '#c4a46c'] : ['#ece7dc', '#ece7dc']}>
          <span class="sw-time">${display}</span>
          ${goal ? html`<span class=${`sw-sub ${beat ? 'beat' : ''}`}>${beat ? 'New best' : `Last time ${fmtDuration(goal)}`}</span>` : null}
        <//>
        <div class="sw-controls">
          <button class="round-btn press" disabled=${idle} onClick=${() => { setStartedAt(null); setAccumulated(0); beatRef.current = false }}>
            <${Icon} n="reset" s=${22} />
          </button>
          <button class="round-btn main press" onClick=${toggle}><${Icon} n=${startedAt ? 'pause' : 'play'} s=${30} /></button>
          <button class="round-btn press" style="color:var(--volt)" disabled=${idle}
            onClick=${() => { onSave(Math.round(elapsed), elapsed >= 1); close() }}><${Icon} n="check" s=${24} w=${3} /></button>
        </div>
      </div>` : html`<div class="wheel-row">
        <select value=${minutes} onChange=${e => setMinutes(Number(e.target.value))}>
          ${Array.from({ length: 181 }, (_, i) => html`<option key=${i} value=${i}>${i} min</option>`)}
        </select>
        <select value=${seconds} onChange=${e => setSeconds(Number(e.target.value))}>
          ${Array.from({ length: 60 }, (_, i) => html`<option key=${i} value=${i}>${i} sec</option>`)}
        </select>
      </div>`}
    `} />`
}
