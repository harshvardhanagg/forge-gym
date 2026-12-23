import { html, useEffect, useState } from '../vendor/preact-htm.js'
import {
  KINDS, METRICS, METRIC_OPTIONS, MUSCLES, MUSCLE_ORDER, absorb, addDays, dayKey, dayStarted, dayVolume, dispW,
  emptyBests, fmtCompact, fmtDate, fmtNum, isRecord, metricAxis, metricDisplay, metricFormat, metricValue,
  recordSessionCount, series, sessionsFor, setSummary, units, weekStart, weekStreak, weeklyMuscleStats,
} from '../lib.js'
import { guideFor } from '../guides.js'
import { getState, openDetail, openGuide, setUI } from '../store.js'
import { Badge, Icon, Seg, SectionTitle, StatTile, Trend, Empty } from '../ui.js'
import { LineChart, Sparkline, StackedBars } from '../charts.js'

const RANGES = [['1M', 30], ['3M', 91], ['6M', 182], ['1Y', 365], ['All', 0]]
const pct = (change) => `${Math.abs(Math.round(change * 100))}%`

function Summary({ state, today }) {
  const mondayFirst = state.settings.mondayFirst
  const unit = state.settings.unit
  const thisWeek = weekStart(today, mondayFirst)
  const lastWeek = addDays(thisWeek, -7)
  const started = Object.entries(state.days).filter(([, d]) => dayStarted(d))
  const thisDays = started.filter(([k]) => k >= thisWeek && k <= today)
  const lastDays = started.filter(([k]) => k >= lastWeek && k <= addDays(today, -7))
  const thisVolume = thisDays.reduce((acc, [, d]) => acc + dayVolume(state, d), 0)
  const lastVolume = lastDays.reduce((acc, [, d]) => acc + dayVolume(state, d), 0)
  const streak = weekStreak(state, mondayFirst, today)
  const records = Object.keys(state.exercises).reduce((acc, id) => acc + recordSessionCount(state, id, addDays(today, -30)), 0)
  const delta = lastVolume > 0 ? (thisVolume - lastVolume) / lastVolume : null
  return html`<div class="grid2">
    <${StatTile} label="Workouts this week" value=${thisDays.length} icon="dumbbell" tint="#c4a46c" foot=${`${lastDays.length} by this day last week`} />
    <${StatTile} label="Volume this week" value=${fmtCompact(thisVolume, unit)} unit=${units(unit).w} icon="layers" tint="#c4a46c"
      foot=${delta === null ? 'so far' : `${delta >= 0 ? '▲' : '▼'} ${pct(delta)} vs last week`}
      footColor=${delta === null ? '' : delta >= 0 ? 'var(--accent)' : 'var(--text3)'} />
    <${StatTile} label="Week streak" value=${streak} unit=${streak === 1 ? 'week' : 'weeks'} icon="flame" tint="#c4a46c"
      foot=${streak ? 'Keep it going' : 'Start one today'} />
    <${StatTile} label="PR sessions" value=${records} icon="trophy" tint="#c4a46c" foot="last 30 days" />
  </div>`
}

function WeeklyCard({ state, today }) {
  const [mode, setMode] = useState('volume')
  const unit = state.settings.unit
  const weeks = weeklyMuscleStats(state, 10, state.settings.mondayFirst, today)
  const used = MUSCLE_ORDER.filter(m => weeks.some(w => w.muscles[m]))
  const data = weeks.map(w => ({
    key: w.week,
    segments: used.filter(m => w.muscles[m]).map(m => ({
      label: m, color: MUSCLES[m].color, value: mode === 'volume' ? dispW(w.muscles[m].volume, unit) : w.muscles[m].sets,
    })),
  }))
  return html`<div class="card stack" style="gap:14px">
    <div class="row">
      <div class="grow">
        <div class="card-title">Weekly Training</div>
        <div class="small muted">${mode === 'volume' ? `By muscle group · ${units(unit).w}` : 'Sets by muscle group'}</div>
      </div>
      <div style="width:150px"><${Seg} items=${[['volume', 'Volume'], ['sets', 'Sets']]} value=${mode} onChange=${setMode} tint="#c4a46c" /></div>
    </div>
    ${used.length ? html`
      <${StackedBars} key=${mode} weeks=${data} formatY=${v => (v >= 1000 ? `${fmtNum(v / 1000)}k` : fmtNum(v, 0))} />
      <div class="legend">${used.map(m => html`<span key=${m} style=${`--c:${MUSCLES[m].color}`}><i />${MUSCLES[m].title}</span>`)}</div>
    ` : html`<p class="muted small" style="text-align:center;padding:40px 0;margin:0">Complete a few sets to see your weekly breakdown.</p>`}
  </div>`
}

function ConsistencyCard({ state, today }) {
  const weeks = 18
  const first = addDays(weekStart(today, state.settings.mondayFirst), -7 * (weeks - 1))
  const cells = Array.from({ length: weeks * 7 }, (_, i) => addDays(first, i))
  const active = cells.filter(k => k <= today && dayStarted(state.days[k])).length
  const color = key => {
    if (key > today) return 'rgba(255,255,255,0.025)'
    const day = state.days[key]
    if (!day || !dayStarted(day)) return 'var(--surface-hi)'
    const total = day.entries.reduce((a, e) => a + e.sets.length, 0)
    const done = day.entries.reduce((a, e) => a + e.sets.filter(s => s.done).length, 0)
    return `rgba(196,164,108,${0.25 + 0.75 * (done / total)})`
  }
  return html`<div class="card stack">
    <div class="row"><div class="grow card-title">Consistency</div>
      <span class="small muted">${active} workouts · ${weeks} weeks</span></div>
    <div class="heat">${cells.map(k => html`<i key=${k} style=${`background:${color(k)}`} />`)}</div>
    <div class="heat-legend">Less${[0, 0.35, 0.7, 1].map(l => html`<i key=${l} style=${`background:${l ? `rgba(196,164,108,${0.25 + 0.75 * l})` : 'var(--surface-hi)'}`} />`)}More</div>
  </div>`
}

function ExerciseRows({ state }) {
  const unit = state.settings.unit
  const rows = Object.values(state.exercises).map(ex => {
    const metric = METRIC_OPTIONS[ex.kind][0]
    const points = series(state, ex.id, metric, null, unit)
    return { ex, metric, points }
  }).filter(r => r.points.length).sort((a, b) => (a.points.at(-1).key < b.points.at(-1).key ? 1 : -1))
  return html`<div class="stack">
    <${SectionTitle} title="Exercises" aside=${`${rows.length} tracked`} />
    ${rows.length ? null : html`<div class="card big"><${Empty} icon="chart" title="No data yet"
      text="Tick off your sets in the Workout tab and your progress charts will appear here." /></div>`}
    ${rows.map(({ ex, metric, points }) => {
      const recent = points.slice(-12)
      const first = recent[0].value
      const last = recent.at(-1).value
      const change = first > 0 ? (last - first) / first : 0
      const lower = METRICS[metric].lowerIsBetter
      const good = Math.abs(change) < 0.005 ? null : lower ? change <= 0 : change >= 0
      return html`<button key=${ex.id} class="card trend-row press" onClick=${() => openDetail(ex.id)}>
        <${Badge} muscle=${ex.muscle} />
        <div class="grow">
          <div class="card-title" style="font-size:16px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${ex.name}</div>
          <div class="small muted" style="margin-top:2px">${METRICS[metric].title} ${metricFormat(metric, last, unit)}</div>
        </div>
        ${recent.length > 1 ? html`<${Sparkline} values=${recent.map(p => p.value)} color="rgba(236,231,220,0.7)" />
          <div style="min-width:58px;text-align:right"><${Trend} text=${pct(change)} good=${good} up=${change >= 0} /></div>` : null}
      </button>`
    })}
  </div>`
}

export function ProgressScreen() {
  const state = getState()
  const today = dayKey()
  return html`<main class="page">
    <header class="head"><div class="head-text">
      <div class="eyebrow" style="--c:var(--ember)">Your journey</div>
      <h1 class="title">Progress</h1>
    </div></header>
    <${Summary} state=${state} today=${today} />
    <${WeeklyCard} state=${state} today=${today} />
    <${ConsistencyCard} state=${state} today=${today} />
    <${ExerciseRows} state=${state} />
  </main>`
}

const inWords = list => (list.length < 2 ? list.join('') : `${list.slice(0, -1).join(', ')} and ${list.at(-1)}`)

/** What the exercise works, with a way into its 3D guide. */
function FormCard({ guide }) {
  const [works, setWorks] = useState('')
  useEffect(() => {
    Promise.all([fetch(`form/content/${guide}.json`).then(r => r.json()), import('../../form/anatomy.js')])
      .then(([content, { MUSCLES: names }]) => setWorks(inWords(content.muscles.main.map(([id]) => names[id][0].toLowerCase()))))
      .catch(() => {})
  }, [guide])
  return html`<div class="card form-card">
    <p>${works ? `Works your ${works}.` : '\u00a0'}</p>
    <div class="row">
      <button class="btn soft press" onClick=${() => openGuide(guide)}><${Icon} n="form" s=${17} w=${1.9} />Form guide</button>
      <button class="btn soft press" onClick=${() => openGuide(guide, 'muscles')}><${Icon} n="layers" s=${16} />Muscles</button>
    </div>
  </div>`
}

export function ExerciseDetail({ exercise }) {
  const state = getState()
  const unit = state.settings.unit
  const options = METRIC_OPTIONS[exercise.kind]
  const [metric, setMetric] = useState(options[0])
  const [range, setRange] = useState('3M')
  const [selected, setSelected] = useState(null)
  const color = '#c4a46c'
  const guide = guideFor(exercise.name)
  const days = RANGES.find(r => r[0] === range)[1]
  const since = days ? addDays(dayKey(), -days) : null
  const points = series(state, exercise.id, metric, since, unit)
  const sessions = sessionsFor(state, exercise.id)
  const shown = (selected && points.find(p => p.key === selected)) || points.at(-1)
  const first = points[0]?.value ?? 0
  const last = points.at(-1)?.value ?? 0
  const change = first > 0 ? (last - first) / first : 0
  const good = Math.abs(change) < 0.005 ? null : METRICS[metric].lowerIsBetter ? change <= 0 : change >= 0

  const bests = emptyBests()
  const prSessions = new Set()
  for (const s of sessions) {
    if (s.sets.some(set => isRecord(bests, set, exercise.kind))) prSessions.add(s.key)
    s.sets.forEach(set => absorb(bests, set))
  }
  const records = options.map(id => {
    let best = null
    for (const s of sessions) {
      const v = metricValue(id, s.sets)
      if (v === null) continue
      if (!best || (METRICS[id].lowerIsBetter ? v < best.v : v > best.v)) best = { v, key: s.key }
    }
    return best && { id, value: metricDisplay(id, best.v, unit), key: best.key }
  }).filter(Boolean)

  return html`<main class="page pushed">
    <div class="row"><button class="back press" onClick=${() => setUI({ detail: null })}><${Icon} n="chevL" s=${22} w=${2.6} />Back</button></div>
    <div class="stack" style="gap:8px">
      <div class="row" style="gap:8px"><${Badge} muscle=${exercise.muscle} sm />
        <span class="eyebrow" style=${`--c:${color}`}>${MUSCLES[exercise.muscle].title} · ${KINDS[exercise.kind].title}</span></div>
      <h1 class="title" style="font-size:30px">${exercise.name}</h1>
      ${shown ? html`
        <div class="hero-value">${metricFormat(metric, shown.value, unit)}</div>
        <div class="row" style="gap:8px">
          <span class="muted" style="font-size:15px;font-weight:600">${selected ? fmtDate(shown.key, { weekday: 'short', month: 'short', day: 'numeric', year: 'numeric' }) : `${METRICS[metric].title} · latest`}</span>
          ${!selected && points.length > 1 ? html`<${Trend} text=${`${pct(change)} in ${range === 'All' ? 'total' : range}`} good=${good} up=${change >= 0} />` : null}
        </div>` : html`<p class="muted" style="margin:0">Complete sets of ${exercise.name} to start tracking.</p>`}
    </div>
    ${guide ? html`<${FormCard} guide=${guide} />` : null}
    ${options.length > 1 ? html`<${Seg} items=${options.map(id => [id, METRICS[id].title])} value=${metric} onChange=${v => { setMetric(v); setSelected(null) }} tint=${color} />` : null}
    <div class="card stack" style="gap:14px">
      ${points.length ? html`<${LineChart} line=${points} color=${color} color2="#c4a46c" animKey=${`${metric}${range}`}
        formatY=${v => metricAxis(metric, v)} selected=${selected} onSelect=${setSelected} floorZero=${true} />`
        : html`<p class="muted small" style="text-align:center;padding:90px 0;margin:0">No sessions in this range</p>`}
      <${Seg} items=${RANGES.map(([r]) => [r, r])} value=${range} onChange=${v => { setRange(v); setSelected(null) }} tint=${color} />
    </div>
    ${records.length ? html`<${SectionTitle} title="Personal Records" />
      <div class="grid2">${records.map(r => html`<div key=${r.id} class="card tint pr-tile" style="--tint:#c4a46c">
        <div class="pr-title"><span style="color:var(--gold)"><${Icon} n="trophy" s=${13} /></span>${METRICS[r.id].title}</div>
        <b>${metricFormat(r.id, r.value, unit)}</b>
        <div class="tiny faint">${fmtDate(r.key, { month: 'short', day: 'numeric', year: 'numeric' })}</div>
      </div>`)}</div>` : null}
    <${SectionTitle} title="History" aside=${`${sessions.length} sessions`} />
    ${sessions.slice().reverse().slice(0, 30).map(s => {
      const v = metricValue(metric, s.sets)
      return html`<div key=${s.key} class="card stack" style="gap:10px;padding:14px">
        <div class="row">
          <b style="font-size:15px">${fmtDate(s.key, { weekday: 'long', month: 'short', day: 'numeric' })}</b>
          ${prSessions.has(s.key) ? html`<span class="pr-badge"><${Icon} n="trophy" s=${10} />PR</span>` : null}
          <span class="grow" />
          ${v !== null ? html`<span class="tiny" style=${`color:${color}`}>${metricFormat(metric, metricDisplay(metric, v, unit), unit)}</span>` : null}
        </div>
        <div class="set-chips">${s.sets.map(set => html`<span key=${set.id}>${setSummary(set, exercise.kind, unit)}</span>`)}</div>
      </div>`
    })}
  </main>`
}
