import { html, useEffect, useRef, useState } from '../vendor/preact-htm.js'
import {
  KINDS, MUSCLES, addDays, bestsBefore, cloneEntries, dayCounts, dayFinished, dayKey, dayTitle, dayVolume, diffDays,
  dispD, dispW, e1rm, entryComplete, fmtCompact, fmtDate, fmtDuration, fmtNum, fmtPlain, isRecord, lastSession,
  setSummary, storeD, storeW, templateFor, units, weekDays, weekStart, weekStreak, blankSet, freshSets, uid,
} from '../lib.js'
import { guideFor } from '../guides.js'
import { getState, getUI, isDemo, openDetail, openGuide, openSheet, params, setUI, showToast, startRest, update } from '../store.js'
import { Badge, Empty, Icon, Ring, Trend, haptic } from '../ui.js'

const FIELD_W = { weight: '64px', reps: '52px', duration: '70px', distance: '62px' }
const columns = kind => `34px minmax(0,1fr) ${KINDS[kind].fields.map(f => FIELD_W[f]).join(' ')} 40px`
const parseNum = text => {
  const v = parseFloat(String(text).replace(',', '.'))
  return Number.isFinite(v) && v > 0 ? v : 0
}
const formatNum = (v, decimal) => (v > 0 ? (decimal ? fmtPlain(v) : String(Math.round(v))) : '')

function findSet(key, entryId, setId) {
  const day = getState().days[key]
  const entry = day?.entries.find(e => e.id === entryId)
  return { day, entry, set: entry?.sets.find(s => s.id === setId) }
}

function completeSet(key, entryId, setId, completing) {
  const state = getState()
  const { day, entry, set } = findSet(key, entryId, setId)
  if (!set) return
  const exercise = state.exercises[entry.ex]
  const bests = bestsBefore(state, entry.ex, key)
  document.activeElement?.blur?.()
  update(() => {
    set.done = completing
    set.doneAt = completing ? Date.now() : null
  })
  haptic()
  if (!completing) return
  if (exercise && isRecord(bests, set, exercise.kind)) {
    const unit = state.settings.unit
    const summary = setSummary(set, exercise.kind, unit)
    showToast({
      title: `New PR · ${exercise.name}`,
      detail: exercise.kind === 'weightReps' ? `${summary} ${units(unit).w} · e1RM ${fmtNum(dispW(e1rm(set.weight, set.reps), unit))}` : summary,
    })
    setTimeout(haptic, 160)
  }
  if (dayFinished(day)) setUI({ rest: null })
  else if (state.settings.restOn) startRest(state.settings.restSec)
}

function NumInput({ value, onChange, decimal }) {
  const [text, setText] = useState(formatNum(value, decimal))
  const focused = useRef(false)
  useEffect(() => {
    if (!focused.current && parseNum(text) !== value) setText(formatNum(value, decimal))
  }, [value])
  return html`<input class="num" type="text" inputmode=${decimal ? 'decimal' : 'numeric'} enterkeyhint="done"
    placeholder="0" value=${text} autocomplete="off"
    onFocus=${e => { focused.current = true; const el = e.target; setTimeout(() => el.setSelectionRange(0, el.value.length), 0) }}
    onBlur=${() => { focused.current = false; setText(formatNum(value, decimal)) }}
    onInput=${e => { const raw = e.target.value.replace(/[^0-9.,]/g, ''); setText(raw); onChange(parseNum(raw)) }}
    onKeyDown=${e => e.key === 'Enter' && e.target.blur()} />`
}

function SetRow({ dayKeyStr, entry, set, index, kind, unit, previous, record, exerciseName }) {
  const edit = patch => update(() => Object.assign(set, patch))
  const field = f => {
    switch (f) {
      case 'weight':
        return html`<${NumInput} decimal value=${Number(dispW(set.weight, unit).toFixed(1))} onChange=${v => edit({ weight: storeW(v, unit) })} />`
      case 'reps':
        return html`<${NumInput} value=${set.reps} onChange=${v => edit({ reps: Math.round(v) })} />`
      case 'distance':
        return html`<${NumInput} decimal value=${Number(dispD(set.distance, unit).toFixed(2))} onChange=${v => edit({ distance: storeD(v, unit) })} />`
      default:
        return html`<button class=${`time-btn press ${set.duration ? '' : 'empty'}`} onClick=${() => openSheet('duration', {
          name: exerciseName, initial: set.duration, target: previous?.duration,
          onSave: (seconds, complete) => {
            update(() => { set.duration = seconds })
            if (complete && !set.done) completeSet(dayKeyStr, entry.id, set.id, true)
          },
        })}><${Icon} n="stopwatch" s=${12} w=${2.6} />${fmtDuration(set.duration)}</button>`
    }
  }
  return html`<div class=${`set-row ${set.done ? 'done' : ''}`} style=${`grid-template-columns:${columns(kind)}`}>
    <div class=${`set-no ${record ? 'pr' : ''}`}>${record ? html`<${Icon} n="trophy" s=${15} />` : index + 1}</div>
    <div class="prev">${previous ? setSummary(previous, kind, unit) : '—'}</div>
    ${KINDS[kind].fields.map(f => html`<div key=${f}>${field(f)}</div>`)}
    <button class=${`check ${set.done ? 'on' : ''}`} aria-label="Complete set"
      onClick=${() => completeSet(dayKeyStr, entry.id, set.id, !set.done)}>
      <${Icon} n="check" s=${17} w=${3.2} />
    </button>
  </div>`
}

function ExerciseCard({ dayKeyStr, day, entry, position, unit }) {
  const state = getState()
  const exercise = state.exercises[entry.ex]
  if (!exercise) return null
  const kind = exercise.kind
  const guide = guideFor(exercise.name)
  const bests = bestsBefore(state, entry.ex, dayKeyStr)
  const previous = lastSession(state, entry.ex, dayKeyStr)?.sets ?? []
  const complete = entryComplete(entry)
  const best = previous.reduce((b, s) => (!b || rank(s, kind) > rank(b, kind) ? s : b), null)
  const count = entry.sets.length
  const subtitle = `${count} set${count === 1 ? '' : 's'} · ${best ? `Last best ${setSummary(best, kind, unit)}` : MUSCLES[exercise.muscle].title}`
  const u = units(unit)
  const fieldTitle = { weight: u.w.toUpperCase(), reps: 'REPS', duration: 'TIME', distance: u.d.toUpperCase() }

  const addSet = () => {
    haptic()
    update(() => {
      const last = entry.sets.at(-1)
      entry.sets.push(last ? { ...blankSet(), weight: last.weight, reps: last.reps, duration: last.duration, distance: last.distance } : blankSet())
    })
  }
  const move = offset => update(() => {
    const i = day.entries.indexOf(entry)
    const j = i + offset
    if (j < 0 || j >= day.entries.length) return
    ;[day.entries[i], day.entries[j]] = [day.entries[j], day.entries[i]]
  })
  const menu = () => openSheet('actions', {
    title: exercise.name,
    actions: [
      { label: 'Add Set', icon: 'plus', run: addSet },
      { label: 'View Progress', icon: 'chart', run: () => openDetail(exercise.id) },
      ...(guide ? [{ label: 'Form Guide', icon: 'form', run: () => openGuide(guide) }, { label: 'Muscles Worked', icon: 'layers', run: () => openGuide(guide, 'muscles') }] : []),
      ...(position > 0 ? [{ label: 'Move Up', icon: 'up', run: () => move(-1) }] : []),
      ...(position < day.entries.length - 1 ? [{ label: 'Move Down', icon: 'down', run: () => move(1) }] : []),
      ...(count > 1 ? [{ label: 'Remove Last Set', icon: 'minus', run: () => update(() => entry.sets.pop()) }] : []),
      { label: 'Remove Exercise', icon: 'trash', danger: true, run: () => update(() => day.entries.splice(day.entries.indexOf(entry), 1)) },
    ],
  })
  const toggleAll = () => {
    const completing = !complete
    document.activeElement?.blur?.()
    update(() => entry.sets.forEach(s => {
      if (s.done !== completing) {
        s.done = completing
        s.doneAt = completing ? Date.now() : null
      }
    }))
    haptic()
  }

  return html`<div class=${`card ${complete ? 'tint done-card' : ''}`} style="padding:14px">
    <div class="ex-head">
      ${guide ? html`<button class="badge-btn press" aria-label="Muscles worked" onClick=${() => openGuide(guide, 'muscles')}><${Badge} muscle=${exercise.muscle} /></button>`
        : html`<${Badge} muscle=${exercise.muscle} />`}
      <div class="grow">
        <button class="ex-name press" onClick=${() => openDetail(exercise.id)}>
          <span>${exercise.name}</span><span class="faint"><${Icon} n="chevR" s=${12} w=${3} /></span>
        </button>
        <div class="ex-sub">${subtitle}</div>
      </div>
      <button class=${`seal press ${complete ? 'on' : ''}`} onClick=${toggleAll} aria-label="Complete exercise">
        <${Icon} n=${complete ? 'sealOn' : 'seal'} s=${28} w=${1.8} />
      </button>
      <button class="icon-btn press" onClick=${menu} aria-label="Exercise options"><${Icon} n="dots" s=${18} /></button>
    </div>
    <div class="cols" style=${`grid-template-columns:${columns(kind)}`}>
      <span>SET</span><span>PREVIOUS</span>
      ${KINDS[kind].fields.map(f => html`<span key=${f}>${fieldTitle[f]}</span>`)}
      <span><${Icon} n="check" s=${11} w=${3.4} /></span>
    </div>
    <div class="sets">
      ${entry.sets.map((set, i) => html`<${SetRow} key=${set.id} dayKeyStr=${dayKeyStr} entry=${entry} set=${set} index=${i}
        kind=${kind} unit=${unit} previous=${previous[i]} record=${isRecord(bests, set, kind)} exerciseName=${exercise.name} />`)}
    </div>
    <div class="ex-foot">
      <button class="add-set press" onClick=${addSet}><${Icon} n="plus" s=${15} w=${2.6} />Add Set</button>
      ${guide ? html`<button class="add-set press" onClick=${() => openGuide(guide)}><${Icon} n="form" s=${16} w=${1.9} />Form</button>` : null}
    </div>
  </div>`
}

function rank(set, kind) {
  switch (kind) {
    case 'weightReps': return e1rm(set.weight, set.reps)
    case 'reps': return set.reps
    case 'duration': return set.duration
    case 'weightDuration': return set.weight * 1000 + set.duration
    default: return set.distance
  }
}

function WeekStrip({ selected, today, mondayFirst }) {
  const state = getState()
  const days = weekDays(selected, mondayFirst)
  const start = days[0]
  const thisWeek = weekStart(today, mondayFirst)
  const offset = diffDays(thisWeek, start) / 7
  const title = offset === 0 ? 'This week' : offset === -1 ? 'Last week' : offset === 1 ? 'Next week'
    : `${fmtDate(start, { month: 'short', day: 'numeric' })} – ${fmtDate(days[6], { month: 'short', day: 'numeric' })}`
  const [direction, setDirection] = useState('')
  const touch = useRef(null)

  const select = key => {
    if (key === selected) return
    haptic()
    setDirection(weekStart(key, mondayFirst) === start ? '' : key > selected ? 'from-right' : 'from-left')
    setUI({ day: key === today ? null : key })
  }
  const shift = weeks => select(addDays(selected, weeks * 7))

  return html`<div class="card week"
    onTouchStart=${e => { touch.current = [e.touches[0].clientX, e.touches[0].clientY] }}
    onTouchEnd=${e => {
      if (!touch.current) return
      const dx = e.changedTouches[0].clientX - touch.current[0]
      const dy = e.changedTouches[0].clientY - touch.current[1]
      touch.current = null
      if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.5) shift(dx < 0 ? 1 : -1)
    }}>
    <div class="week-head">
      <div class="week-title">${title}</div>
      ${selected !== today ? html`<button class="pill-btn press" onClick=${() => select(today)}>Today</button>` : null}
      <button class="chev press" onClick=${() => shift(-1)} aria-label="Previous week"><${Icon} n="chevL" s=${14} w=${3} /></button>
      <button class="chev press" onClick=${() => shift(1)} aria-label="Next week"><${Icon} n="chevR" s=${14} w=${3} /></button>
    </div>
    <div key=${start} class=${`week-days ${direction}`} style=${`--i:${days.indexOf(selected)}`}>
      <div class="day-ind" />
      ${days.map(key => {
        const day = state.days[key]
        const counts = dayCounts(day)
        const on = key === selected
        return html`<button key=${key} class=${`day press ${on ? 'on' : ''} ${key === today ? 'today' : ''}`} onClick=${() => select(key)}>
          <span class="day-letter">${fmtDate(key, { weekday: 'narrow' })}</span>
          <span class="day-num">
            ${counts.total ? html`<${Ring} p=${counts.progress} size=${34} w=${2} glow=${false}
              colors=${on ? ['#c4a46c', '#c4a46c'] : ['#c4a46c', '#c4a46c']} />` : null}
            <span style="position:relative">${Number(key.slice(8))}</span>
          </span>
          <span class="day-dot" style=${`background:${dayFinished(day) ? 'var(--accent)' : 'transparent'}`} />
        </button>`
      })}
    </div>
  </div>`
}

function DaySummary({ dayKeyStr, day, unit }) {
  const state = getState()
  const counts = dayCounts(day)
  const volume = dayVolume(state, day)
  const templateKey = templateFor(state, dayKeyStr)
  const previousVolume = templateKey ? dayVolume(state, state.days[templateKey]) : 0
  const finished = dayFinished(day)
  const delta = previousVolume > 0 ? (volume - previousVolume) / previousVolume : 0
  return html`<div class="card big tint summary" style="--tint:#c4a46c">
    <${Ring} p=${counts.progress} size=${88} w=${6}>
      <span class="ring-pct">${Math.round(counts.progress * 100)}%</span>
      <span class="ring-sub" style=${finished ? 'color:var(--volt)' : ''}>${finished ? 'crushed' : 'done'}</span>
    <//>
    <div class="grow">
      <input class="title-input" value=${day.title} placeholder=${dayTitle(state, { ...day, title: '' })} enterkeyhint="done"
        onInput=${e => update(() => { day.title = e.target.value })} onKeyDown=${e => e.key === 'Enter' && e.target.blur()} />
      <div class="metrics">
        <div class="metric"><b>${counts.done}/${counts.total}</b><span>sets</span></div>
        <div class="metric"><b>${fmtCompact(volume, unit)}</b><span>${units(unit).w} lifted</span></div>
        <div class="metric"><b>${day.entries.filter(entryComplete).length}/${day.entries.length}</b><span>exercises</span></div>
      </div>
      ${previousVolume > 0 ? html`<div class="compare">
        ${finished && volume > 0 ? html`<${Trend} text=${`${delta >= 0 ? '+' : ''}${Math.round(delta * 100)}%`} good=${delta >= 0} up=${delta >= 0} />` : null}
        <span>${finished ? 'vs' : 'Last time'} ${fmtCompact(previousVolume, unit)} ${units(unit).w} on ${fmtDate(templateKey, { month: 'short', day: 'numeric' })}</span>
      </div>` : null}
    </div>
  </div>`
}

function EmptyDay({ dayKeyStr, today, unit }) {
  const state = getState()
  const templateKey = templateFor(state, dayKeyStr)
  const template = templateKey && state.days[templateKey]
  const weekdayName = fmtDate(dayKeyStr, { weekday: 'long' })
  const future = dayKeyStr > today
  const exists = Boolean(state.days[dayKeyStr])
  const logTemplate = () => {
    haptic()
    update(s => { s.days[dayKeyStr] = { title: template.title, entries: cloneEntries(template) } })
  }
  let body
  if (template && future) {
    body = html`<${Empty} icon="calendar" title=${dayTitle(state, template)}
      text=${`Planned from ${fmtDate(templateKey, { month: 'short', day: 'numeric' })}. It'll be ready on ${weekdayName} with your last numbers pre-filled.`} />
      <div class="stack" style="gap:8px">${template.entries.slice(0, 8).map(entry => {
        const ex = state.exercises[entry.ex]
        return ex ? html`<div class="plan-row" key=${entry.id}><${Badge} muscle=${ex.muscle} sm />${ex.name}
          <span>${entry.sets.length} × ${entry.sets[0] ? setSummary(entry.sets[0], ex.kind, unit) : ''}</span></div>` : null
      })}</div>`
  } else if (template) {
    body = html`<${Empty} icon="history" title=${exists ? 'Rest day' : 'Nothing logged'}
      text=${`On ${weekdayName}s you usually do ${dayTitle(state, template)}.`} />
      <button class="btn primary press" onClick=${logTemplate}><${Icon} n="download" s=${18} w=${2.6} />Log ${dayTitle(state, template)}</button>`
  } else {
    body = html`<${Empty} icon=${future ? 'moon' : 'dumbbell'} title=${future ? 'Rest day' : `Build your ${weekdayName}`}
      text=${future ? `Nothing planned yet. Whatever you log on a ${weekdayName} repeats here the following week.`
        : `Add the exercises you do on ${weekdayName}s. Next week they'll be waiting for you with today's numbers pre-filled.`} />`
  }
  return html`<div class="card big stack" style="gap:18px;padding:22px">
    ${body}
    <div class="row">
      <button class="btn soft press" onClick=${() => openSheet('picker', { day: dayKeyStr })}><${Icon} n="plus" s=${16} w=${2.6} />Add Exercises</button>
      <button class="btn soft press" onClick=${() => openSheet('copy', { day: dayKeyStr })}><${Icon} n="repeat" s=${16} />Copy Workout</button>
    </div>
  </div>`
}

function InstallHint() {
  const standalone = window.matchMedia('(display-mode: standalone)').matches || navigator.standalone
  const [hidden, setHidden] = useState(() => localStorage.getItem('forge.installHint') === 'hidden')
  if (standalone || hidden || (isDemo && !params.has('install'))) return null
  return html`<div class="install glass">
    <span style="color:var(--volt)"><${Icon} n="share" s=${24} /></span>
    <div class="grow">Install Forge first: tap <b>Share</b>, then <b>Add to Home Screen</b>, and log your workouts in the app. Each browser and the installed app keep their own separate data.</div>
    <button class="icon-btn press" onClick=${() => { localStorage.setItem('forge.installHint', 'hidden'); setHidden(true) }}><${Icon} n="x" s=${14} w=${2.8} /></button>
  </div>`
}

export function WorkoutScreen() {
  const state = getState()
  const ui = getUI()
  const today = dayKey()
  const selected = ui.day || today
  const unit = state.settings.unit
  const mondayFirst = state.settings.mondayFirst
  const day = state.days[selected]
  const streak = weekStreak(state, mondayFirst, today)
  const offset = diffDays(today, selected)
  const title = offset === 0 ? 'Today' : offset === -1 ? 'Yesterday' : offset === 1 ? 'Tomorrow' : fmtDate(selected, { weekday: 'long' })

  useEffect(() => {
    if (selected !== today || state.days[today]) return
    const templateKey = templateFor(state, today)
    if (templateKey) {
      update(s => { s.days[today] = { title: s.days[templateKey].title, entries: cloneEntries(s.days[templateKey]) } })
    }
  })

  const menu = () => openSheet('actions', {
    title: fmtDate(selected, { weekday: 'long', month: 'long', day: 'numeric' }),
    actions: [
      { label: 'Add Exercises', icon: 'plus', run: () => openSheet('picker', { day: selected }) },
      { label: 'Copy a Previous Workout', icon: 'repeat', run: () => openSheet('copy', { day: selected }) },
      ...(day?.entries.length ? [{
        label: 'Clear This Day', icon: 'trash', danger: true,
        run: () => openSheet('confirm', {
          title: 'Clear this day?',
          message: 'Removes every exercise and set logged on this day. It stays marked as a rest day.',
          confirm: 'Clear Workout',
          onConfirm: () => { setUI({ rest: null }); update(() => { day.entries = [] }) },
        }),
      }] : []),
    ],
  })

  return html`<main class="page">
    <header class="head">
      <div class="head-text">
        <div class="eyebrow">${fmtDate(selected, { weekday: 'long', month: 'long', day: 'numeric' })}</div>
        <h1 class="title">${title}</h1>
      </div>
      ${streak > 0 ? html`<div class="streak glass"><span style="color:var(--ember)"><${Icon} n="flame" s=${17} /></span>${streak}<small>wk</small></div>` : null}
      <button class="glass glass-circle press" onClick=${menu} aria-label="Day options"><${Icon} n="dots" s=${20} /></button>
    </header>
    <${InstallHint} />
    <${WeekStrip} selected=${selected} today=${today} mondayFirst=${mondayFirst} />
    ${day?.entries.length ? html`
      <${DaySummary} dayKeyStr=${selected} day=${day} unit=${unit} />
      ${day.entries.map((entry, i) => html`<${ExerciseCard} key=${entry.id} dayKeyStr=${selected} day=${day} entry=${entry} position=${i} unit=${unit} />`)}
      <button class="add-ex press" onClick=${() => openSheet('picker', { day: selected })}><${Icon} n="plus" s=${20} w=${2.6} />Add Exercise</button>
      ${dayFinished(day) ? html`<div class="card tint finish" style="--tint:#c4a46c">
        <span style="color:var(--ember)"><${Icon} n="sparkles" s=${30} /></span>
        <div><b>Workout complete!</b><span>${dayCounts(day).done} sets · ${fmtCompact(dayVolume(state, day), unit)} ${units(unit).w} lifted. Same time next week.</span></div>
      </div>` : null}
    ` : html`<${EmptyDay} key=${selected} dayKeyStr=${selected} today=${today} unit=${unit} />`}
  </main>`
}

export function addExercisesToDay(key, exerciseIds) {
  update(s => {
    const day = (s.days[key] ??= { title: '', entries: [] })
    for (const id of exerciseIds) day.entries.push({ id: uid(), ex: id, sets: freshSets(s, id, key) })
  })
}

export function copyWorkoutInto(key, sourceKey) {
  update(s => {
    const source = s.days[sourceKey]
    const day = (s.days[key] ??= { title: source.title, entries: [] })
    if (!day.title) day.title = source.title
    day.entries.push(...cloneEntries(source))
  })
}
