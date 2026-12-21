import { html, useEffect, useLayoutEffect, useRef, useState } from '../vendor/preact-htm.js'
import { addDays, dayKey, dispW, fmtDate, fmtNum, movingAverage, storeW, units, weeklyRate } from '../lib.js'
import { closeSheet, getState, openSheet, update } from '../store.js'
import { Icon, Ring, Seg, SectionTitle, Sheet, Trend, haptic } from '../ui.js'
import { LineChart } from '../charts.js'

const RANGES = [['1M', 30], ['3M', 91], ['6M', 182], ['1Y', 365], ['All', 0]]
const round1 = v => Math.round(v * 10) / 10

function allPoints(state) {
  const unit = state.settings.unit
  return Object.keys(state.weights).sort().map(key => ({ key, value: dispW(state.weights[key], unit) }))
}

function trendGood(state, points, change) {
  const goal = state.settings.goalKg
  if (Math.abs(change) < 0.05 || !goal || !points.length) return null
  return dispW(goal, state.settings.unit) < points[0].value ? change < 0 : change > 0
}

export function BodyScreen() {
  const state = getState()
  const unit = state.settings.unit
  const u = units(unit)
  const today = dayKey()
  const [range, setRange] = useState('3M')
  const [selected, setSelected] = useState(null)
  const all = allPoints(state)
  const days = RANGES.find(r => r[0] === range)[1]
  const points = days ? all.filter(p => p.key >= addDays(today, -days)) : all
  const average = movingAverage(points)
  const goal = state.settings.goalKg ? dispW(state.settings.goalKg, unit) : null
  const latest = all.at(-1)
  const shown = (selected && points.find(p => p.key === selected)) || latest
  const baseline = all.filter(p => p.key <= addDays(today, -30)).at(-1) || all[0]
  const change = latest && baseline ? latest.value - baseline.value : 0
  const hasToday = Boolean(state.weights[today])
  const values = points.map(p => p.value)
  const rate = weeklyRate(points)

  let goalRing = null
  if (goal !== null && latest) {
    const start = all[0].value
    const total = Math.abs(start - goal)
    const movingRight = (goal < start && latest.value <= start) || (goal > start && latest.value >= start)
    const progress = total > 0 && movingRight ? Math.min(Math.abs(start - latest.value) / total, 1) : 0
    goalRing = html`<${Ring} p=${progress} size=${84} w=${6} colors=${['#c4a46c', '#c4a46c']}>
      <span style="font:800 17px var(--round)">${fmtNum(Math.abs(latest.value - goal))}</span>
      <span style="font-size:9px;font-weight:600;letter-spacing:.5px;color:var(--text3)">${u.w} to go</span>
    <//>`
  }

  return html`<main class="page">
    <header class="head"><div class="head-text">
      <div class="eyebrow" style="--c:var(--sky)">Body weight</div>
      <h1 class="title">Body</h1>
    </div></header>

    <div class="card big tint row" style="--tint:#c4a46c;gap:16px">
      <div class="grow stack" style="gap:6px">
        ${shown ? html`
          <div class="hero-value" style="font-size:52px">${fmtNum(shown.value)}<small>${u.w}</small></div>
          <div class="muted" style="font-size:15px;font-weight:600">${!selected && shown.key === today ? 'Today'
            : fmtDate(shown.key, { weekday: 'short', month: 'short', day: 'numeric' })}</div>
          ${!selected && all.length > 1 ? html`<div><${Trend} text=${`${change >= 0 ? '+' : '−'}${fmtNum(Math.abs(change))} ${u.w} · 30 days`}
            good=${trendGood(state, all, change)} up=${change >= 0} /></div>` : null}
        ` : html`<div class="card-title" style="font-size:22px">No weigh-ins yet</div>
          <div class="muted small">Log your weight daily to see your trend.</div>`}
      </div>
      ${goalRing}
    </div>

    <button class="btn body press" onClick=${() => openSheet('weight', { entryKey: hasToday ? today : null })}>
      <${Icon} n=${hasToday ? 'pencil' : 'plus'} s=${18} w=${2.6} />${hasToday ? "Update Today's Weight" : "Log Today's Weight"}
    </button>

    <div class="card stack" style="gap:14px">
      <div class="row">
        <div class="grow card-title">Trend</div>
        <div class="legend"><span style="--c:rgba(236,231,220,.45)"><i />Daily</span><span style="--c:#c4a46c"><i />7-day avg</span></div>
      </div>
      ${points.length ? html`<${LineChart} line=${average} dots=${points} color="#c4a46c" color2="#c4a46c" goal=${goal} dotColor="rgba(236,231,220,0.5)"
        animKey=${range} formatY=${v => fmtNum(v, 0)} floorZero=${false} selected=${selected} onSelect=${setSelected} />`
        : html`<p class="muted small" style="text-align:center;padding:90px 0;margin:0">No weigh-ins in this range</p>`}
      <${Seg} items=${RANGES.map(([r]) => [r, r])} value=${range} onChange=${v => { setRange(v); setSelected(null) }} tint="#c4a46c" />
    </div>

    <div class="card flush stat-row">
      <div><b>${values.length ? fmtNum(Math.min(...values)) : '–'}</b><span>Lowest</span></div>
      <div><b>${values.length ? fmtNum(values.reduce((a, b) => a + b, 0) / values.length) : '–'}</b><span>Average</span></div>
      <div><b>${values.length ? fmtNum(Math.max(...values)) : '–'}</b><span>Highest</span></div>
      <div><b>${rate === null ? '–' : `${rate >= 0 ? '+' : '−'}${fmtNum(Math.abs(rate), 2)}`}</b><span>Per week</span></div>
    </div>

    <${SectionTitle} title="History" aside=${`${all.length} entries`} />
    ${all.length ? html`<div class="card flush">${all.slice(-21).reverse().map((p, i, list) => {
      const prev = list[i + 1]
      const delta = prev ? p.value - prev.value : 0
      const good = trendGood(state, all, delta)
      return html`<button key=${p.key} class="weight-row press" onClick=${() => openSheet('weight', { entryKey: p.key })}>
        <div class="grow"><div style="font-size:15px;font-weight:600">${fmtDate(p.key, { weekday: 'long' })}</div>
          <div class="small muted">${fmtDate(p.key, { month: 'short', day: 'numeric', year: 'numeric' })}</div></div>
        ${prev && Math.abs(delta) >= 0.05 ? html`<span class="tiny" style=${`color:${good === true ? 'var(--positive)' : good === false ? 'var(--text2)' : 'var(--text2)'}`}>
          ${delta > 0 ? '+' : '−'}${fmtNum(Math.abs(delta))}</span>` : null}
        <b class="num-font" style="min-width:84px;text-align:right;font-size:17px">${fmtNum(p.value)} ${u.w}</b>
      </button>`
    })}</div>` : null}
  </main>`
}

function Ruler({ value, onChange, min, max }) {
  const ref = useRef(null)
  const [width, setWidth] = useState(0)
  const fromScroll = useRef(false)
  const snapTimer = useRef(null)
  const spacing = 10
  const count = Math.round((max - min) * 10)

  useLayoutEffect(() => setWidth(ref.current.clientWidth), [])
  useLayoutEffect(() => {
    if (width) ref.current.scrollLeft = (value - min) * 100
  }, [width])
  useEffect(() => {
    if (fromScroll.current) {
      fromScroll.current = false
      return
    }
    if (width) ref.current.scrollTo({ left: (value - min) * 100, behavior: 'smooth' })
  }, [value])

  const onScroll = () => {
    const el = ref.current
    const v = round1(min + Math.round(el.scrollLeft / spacing) / 10)
    if (v !== value && v >= min && v <= max) {
      fromScroll.current = true
      onChange(v)
    }
    clearTimeout(snapTimer.current)
    snapTimer.current = setTimeout(() => {
      el.scrollTo({ left: Math.round(el.scrollLeft / spacing) * spacing, behavior: 'smooth' })
    }, 140)
  }

  return html`<div class="ruler-wrap">
    <div class="ruler" ref=${ref} onScroll=${onScroll}>
      <div class="ruler-track" style=${`width:${count * spacing + width}px`}>
        <div class="ruler-ticks" style=${`left:${width / 2 - 1}px;width:${count * spacing + 3}px`} />
        ${width ? Array.from({ length: max - min + 1 }, (_, i) => html`<span key=${i} class="ruler-label"
          style=${`left:${width / 2 + i * 100}px`}>${min + i}</span>`) : null}
      </div>
    </div>
    <div class="needle" />
  </div>`
}

export function LogWeightSheet({ entryKey }) {
  const state = getState()
  const unit = state.settings.unit
  const today = dayKey()
  const existing = entryKey && state.weights[entryKey] !== undefined
  const latestKey = Object.keys(state.weights).sort().at(-1)
  const initialKg = existing ? state.weights[entryKey] : latestKey ? state.weights[latestKey] : 75
  const initial = round1(dispW(initialKg, unit))
  const [date, setDate] = useState(existing ? entryKey : today)
  const [value, setValue] = useState(initial)
  const [min, max] = unit === 'imperial' ? [66, 550] : [30, 250]
  const delta = round1(value - initial)

  const nudge = d => {
    haptic()
    setValue(v => Math.min(max, Math.max(min, round1(v + d))))
  }
  const save = close => {
    update(s => {
      if (existing && entryKey !== date) delete s.weights[entryKey]
      s.weights[date] = storeW(value, unit)
    })
    haptic()
    close()
  }

  return html`<${Sheet} title=${existing ? 'Edit Weight' : 'Log Weight'} onClose=${closeSheet}
    right=${close => existing ? html`<button class="link" style="color:var(--danger)" onClick=${() => {
      update(s => { delete s.weights[entryKey] })
      close()
    }}>Delete</button>` : html`<span class="link" />`}
    body=${() => html`
      <label class="date-field">Date
        <input type="date" value=${date} max=${today} onChange=${e => e.target.value && setDate(e.target.value)} />
      </label>
      <div class="stack" style="gap:6px;align-items:center;padding:10px 0 4px">
        <div class="big-weight">${fmtNum(value)}<small>${units(unit).w}</small></div>
        <div class="small muted" style="font-weight:600">${Math.abs(delta) < 0.05 ? 'Slide the ruler to adjust'
          : `${delta > 0 ? '+' : '−'}${fmtNum(Math.abs(delta))} ${units(unit).w} from ${existing ? 'before' : 'last time'}`}</div>
      </div>
      <div class="row" style="gap:12px">
        <button class="nudge press" onClick=${() => nudge(-0.1)}><${Icon} n="minus" s=${18} w=${2.8} /></button>
        <${Ruler} value=${value} onChange=${setValue} min=${min} max=${max} />
        <button class="nudge press" onClick=${() => nudge(0.1)}><${Icon} n="plus" s=${18} w=${2.8} /></button>
      </div>`}
    foot=${close => html`<button class="btn body press" onClick=${() => save(close)}>
      <${Icon} n="check" s=${18} w=${3} />${existing ? 'Update Weight' : 'Save Weight'}
    </button>`} />`
}
