import { html, useEffect, useLayoutEffect, useRef, useState } from '../vendor/preact-htm.js'
import { addDays, dayKey, dispW, fmtDate, fmtNum, movingAverage, storeW, units, weeklyRate } from '../lib.js'
import {
  BANDS, HEIGHT_CM, SCALE, bandOf, bmi, dispH, healthyRange, heightFields, heightLabel, heightLimits, offRange, readHeight,
  savedHeight, scalePos, storeH,
} from '../bmi.js'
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
  const [editHeight, setEditHeight] = useState(false)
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

    <${BmiCard} cm=${savedHeight(state.settings)} kg=${latest && state.weights[latest.key]} unit=${unit} onHeight=${() => setEditHeight(true)} />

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
  </main>
  ${editHeight ? html`<${HeightSheet} onClose=${() => setEditHeight(false)} />` : null}`
}

const fmt1 = v => v.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 })

function BmiScale({ value }) {
  const ends = [SCALE[0], ...BANDS.slice(1).map(b => b.from), SCALE[1]]
  const current = value && bandOf(value)
  return html`<div class="bmi-scale">
    ${BANDS.map((band, i) => html`<div key=${band.title} class=${`bmi-band ${band === current ? 'on' : ''}`} style=${`flex-grow:${ends[i + 1] - ends[i]}`}>
      <span>${band.short}</span><i />${i ? html`<b>${fmtNum(band.from)}</b>` : null}
    </div>`)}
    ${value ? html`<div class="bmi-pin" style=${`transform:translateX(${scalePos(value) * 100}%)`} />` : null}
  </div>`
}

function BmiCard({ cm, kg, unit, onHeight }) {
  if (!cm) {
    return html`<div class="card stack" style="gap:14px">
      <div><div class="card-title">BMI</div>
        <div class="small muted" style="margin-top:3px">Add your height to see your BMI and healthy range.</div></div>
      <button class="btn soft press" onClick=${onHeight}><${Icon} n="plus" s=${16} w=${2.6} />Add Height</button>
    </div>`
  }
  const u = units(unit)
  const value = bmi(kg, cm)
  const [low, high] = healthyRange(cm, unit)
  const off = value ? offRange(kg, cm, unit) : 0
  return html`<div class="card stack" style="gap:16px">
    <div class="row">
      <div class="grow card-title">BMI</div>
      <button class="height-btn press" onClick=${onHeight} aria-label=${`Edit height, ${heightLabel(cm, unit)}`}>
        ${heightLabel(cm, unit)}<${Icon} n="pencil" s=${13} />
      </button>
    </div>
    <div class="row" style="align-items:flex-end">
      <div class="grow">${value ? html`
        <div class="hero-value">${fmt1(value)}</div>
        <div class="muted" style="font-size:15px;font-weight:600;margin-top:4px">${bandOf(value).title}</div>`
        : html`<div class="small muted" style="line-height:1.45">Log your weight<br />to see your BMI.</div>`}</div>
      <div class="bmi-range">Healthy range<b>${fmtNum(low)} to ${fmtNum(high)} ${u.w}</b>
        ${off ? html`<span class="muted">${fmtNum(Math.abs(off))} ${u.w} ${off > 0 ? 'above' : 'below'}</span>` : null}</div>
    </div>
    <${BmiScale} value=${value} />
    ${value ? html`<div class="bmi-note">BMI cannot tell muscle from fat, so it can read high if you lift. The bands are for adults 20 and over. For people of Asian descent, some health bodies start overweight at 23 and obesity at 27.5.
      <a href="https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html" target="_blank" rel="noopener">CDC adult BMI categories<${Icon} n="up" s=${12} w=${2.6} /></a></div>` : null}
  </div>`
}

// Ticks are 10px apart and worth `step` each. Every `per` ticks one is labelled, counting from `first`.
function Ruler({ value, onChange, min, max, step = 0.1, per = 10, first = min, label = v => v }) {
  const ref = useRef(null)
  const [width, setWidth] = useState(0)
  const fromScroll = useRef(false)
  const target = useRef(null)
  const snapTimer = useRef(null)
  const spacing = 10
  const count = Math.round((max - min) / step)
  const place = v => ((v - min) / step) * spacing
  const travel = behavior => {
    target.current = place(value)
    ref.current.scrollTo({ left: target.current, behavior })
  }

  useLayoutEffect(() => setWidth(ref.current.clientWidth), [])
  useLayoutEffect(() => {
    if (width) travel('auto')
  }, [width])
  useLayoutEffect(() => {
    if (fromScroll.current) {
      fromScroll.current = false
      return
    }
    if (width) travel('smooth')
  }, [value])

  // On its way to a value set elsewhere the ruler must not report the values it passes, unless a finger takes over.
  const release = () => { target.current = null }
  const onScroll = () => {
    const el = ref.current
    if (target.current !== null) {
      if (Math.abs(el.scrollLeft - target.current) < 1) release()
      return
    }
    const v = round1(min + Math.round(el.scrollLeft / spacing) * step)
    if (Math.abs(v - value) > 1e-6 && v >= min && v <= max) {
      fromScroll.current = true
      onChange(v)
    }
    clearTimeout(snapTimer.current)
    snapTimer.current = setTimeout(() => {
      el.scrollTo({ left: Math.round(el.scrollLeft / spacing) * spacing, behavior: 'smooth' })
    }, 140)
  }

  return html`<div class="ruler-wrap">
    <div class="ruler" ref=${ref} onScroll=${onScroll} onPointerDown=${release} onWheel=${release}>
      <div class="ruler-track" style=${`width:${count * spacing + width}px`}>
        <div class="ruler-ticks" style=${`left:${width / 2 - 1}px;width:${count * spacing + 3}px;--major:${per * spacing}px;--shift:${place(first)}px`} />
        ${width ? Array.from({ length: Math.floor((max - first) / (per * step)) + 1 }, (_, i) => html`<span key=${i} class="ruler-label"
          style=${`left:${width / 2 + place(first) + i * per * spacing}px`}>${label(first + i * per * step)}</span>`) : null}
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

// One box for centimetres, or two for feet and inches. Reports centimetres, 0 when emptied, null when it cannot be a height.
export function HeightInput({ cm, unit, onChange, empty = '–' }) {
  const [text, setText] = useState(heightFields(cm, unit))
  const inches = useRef(null)
  const names = unit === 'imperial' ? ['ft', 'in'] : ['cm']
  useEffect(() => {
    if (readHeight(text, unit) !== cm) setText(heightFields(cm, unit))
  }, [cm])

  const type = (i, e) => {
    const raw = e.target.value.replace(/[^0-9.,]/g, '')
    if (raw !== e.target.value) e.target.value = raw
    if (raw === text[i]) return
    const next = text.map((t, j) => (j === i ? raw : t))
    setText(next)
    onChange(readHeight(next, unit))
    if (names[i] === 'ft' && /^[3-8]$/.test(raw)) setTimeout(() => inches.current?.focus(), 0)
  }
  const tidy = () => setText(t => (readHeight(t, unit) ? heightFields(readHeight(t, unit), unit) : t))

  return names.map((name, i) => html`<label key=${name} class="height-box">
    <span class="fit" data-text=${text[i]}><input type="text" inputmode=${name === 'ft' ? 'numeric' : 'decimal'} enterkeyhint="done"
      autocomplete="off" size="1" maxlength="5" placeholder=${names.length > 1 ? '–' : empty} aria-label=${`Height, ${name}`} value=${text[i]} ref=${name === 'in' ? inches : null}
      onFocus=${e => { const el = e.target; setTimeout(() => el.setSelectionRange(0, el.value.length), 0) }}
      onBlur=${tidy} onInput=${e => type(i, e)} onKeyDown=${e => e.key === 'Enter' && e.target.blur()} /></span><small>${name}</small>
  </label>`)
}

function HeightSheet({ onClose }) {
  const settings = getState().settings
  const unit = settings.unit
  const imperial = unit === 'imperial'
  const saved = savedHeight(settings)
  const [cm, setCm] = useState(saved || 175)
  const [valid, setValid] = useState(true)
  const [min, max] = imperial ? [40, 98] : HEIGHT_CM

  const change = v => {
    setValid(Boolean(v))
    if (v) setCm(v)
  }
  // Steps to the next whole tick from the number shown, so 5 ft 10.5 in goes to 11 or 10.
  const nudge = d => {
    const parts = imperial ? 2 : 10
    const shown = Math.round(dispH(cm, unit) * parts) / parts
    const next = storeH(Math.min(max, Math.max(min, d > 0 ? Math.floor(shown) + 1 : Math.ceil(shown) - 1)), unit)
    haptic()
    if (next !== cm) change(next)
  }
  const store = (v, close) => {
    update(s => { s.settings.heightCm = v })
    haptic()
    close()
  }

  return html`<${Sheet} title=${saved ? 'Edit Height' : 'Add Height'} onClose=${onClose}
    right=${close => saved ? html`<button class="link" style="color:var(--danger)" onClick=${() => store(0, close)}>Remove</button>`
      : html`<span class="link" />`}
    body=${() => html`
      <div class="stack" style="gap:6px;align-items:center;padding:10px 0 4px">
        <div class="big-weight height-big"><${HeightInput} cm=${cm} unit=${unit} onChange=${change} /></div>
        <div class="small muted" style="font-weight:600">${!valid ? `Between ${heightLimits(unit)}`
          : cm === (saved || 175) ? 'Slide the ruler or tap to type' : `That is ${heightLabel(cm, imperial ? 'metric' : 'imperial')}`}</div>
      </div>
      <div class="row" style="gap:12px">
        <button class="nudge press" aria-label="Less" onClick=${() => nudge(-1)}><${Icon} n="minus" s=${18} w=${2.8} /></button>
        <${Ruler} value=${dispH(cm, unit)} onChange=${v => change(storeH(v, unit))} min=${min} max=${max} step=${1}
          per=${imperial ? 12 : 10} first=${imperial ? 48 : 100} label=${v => (imperial ? `${v / 12} ft` : v)} />
        <button class="nudge press" aria-label="More" onClick=${() => nudge(1)}><${Icon} n="plus" s=${18} w=${2.8} /></button>
      </div>`}
    foot=${close => html`<button class="btn body press" disabled=${!valid} style=${valid ? '' : 'opacity:.4'} onClick=${() => store(cm, close)}>
      <${Icon} n="check" s=${18} w=${3} />${saved ? 'Update Height' : 'Save Height'}
    </button>`} />`
}
