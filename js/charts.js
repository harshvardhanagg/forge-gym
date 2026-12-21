import { html, useMemo } from './vendor/preact-htm.js'
import { fmtDate, fmtNum, keyToDate } from './lib.js'
import { useWidth } from './ui.js'

let chartCounter = 0

export function monotonePath(pts) {
  const n = pts.length
  if (!n) return ''
  if (n === 1) return `M${pts[0][0]},${pts[0][1]}`
  const dx = []
  const slope = []
  for (let i = 0; i < n - 1; i++) {
    dx[i] = pts[i + 1][0] - pts[i][0]
    slope[i] = dx[i] === 0 ? 0 : (pts[i + 1][1] - pts[i][1]) / dx[i]
  }
  const t = [slope[0]]
  for (let i = 1; i < n - 1; i++) t[i] = slope[i - 1] * slope[i] <= 0 ? 0 : (slope[i - 1] + slope[i]) / 2
  t[n - 1] = slope[n - 2]
  for (let i = 0; i < n - 1; i++) {
    if (slope[i] === 0) {
      t[i] = 0
      t[i + 1] = 0
      continue
    }
    const a = t[i] / slope[i]
    const b = t[i + 1] / slope[i]
    const s = a * a + b * b
    if (s > 9) {
      const k = 3 / Math.sqrt(s)
      t[i] = k * a * slope[i]
      t[i + 1] = k * b * slope[i]
    }
  }
  let d = `M${pts[0][0]},${pts[0][1]}`
  for (let i = 0; i < n - 1; i++) {
    const h = dx[i] / 3
    d += `C${pts[i][0] + h},${pts[i][1] + t[i] * h} ${pts[i + 1][0] - h},${pts[i + 1][1] - t[i + 1] * h} ${pts[i + 1][0]},${pts[i + 1][1]}`
  }
  return d
}

export function niceTicks(lo, hi, count = 4) {
  const span = hi - lo
  if (!(span > 0)) return [lo]
  const raw = span / count
  const mag = 10 ** Math.floor(Math.log10(raw))
  const norm = raw / mag
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag
  const ticks = []
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) ticks.push(Number(v.toFixed(10)))
  return ticks
}

const shortDate = key => fmtDate(key, { month: 'short', day: 'numeric' })

export function LineChart({
  line, dots = line, height = 230, color = '#c4a46c', color2 = '#c4a46c', dotColor = null, area = true, goal = null,
  formatY = v => fmtNum(v), floorZero = true, selected = null, onSelect = () => {}, animKey = '',
}) {
  const [ref, width] = useWidth()
  const ids = useMemo(() => ({ area: `ca${++chartCounter}`, stroke: `cs${chartCounter}` }), [])
  const padL = 42
  const padR = 12
  const padT = 14
  const padB = 26
  const all = [...line, ...dots]
  const values = [...all.map(p => p.value), ...(goal !== null ? [goal] : [])]
  let lo = values.length ? Math.min(...values) : 0
  let hi = values.length ? Math.max(...values) : 1
  const pad = Math.max((hi - lo) * 0.18, Math.abs(hi) * 0.02, 0.5)
  lo -= pad
  hi += pad
  if (floorZero && lo < 0) lo = 0
  const ticks = niceTicks(lo, hi, 4).filter(v => v >= lo && v <= hi)

  const times = all.map(p => keyToDate(p.key).getTime())
  const t0 = Math.min(...times)
  const t1 = Math.max(...times)
  const plotW = Math.max(1, width - padL - padR)
  const plotH = height - padT - padB
  const xOf = key => padL + (t1 === t0 ? plotW / 2 : ((keyToDate(key).getTime() - t0) / (t1 - t0)) * plotW)
  const yOf = v => padT + (1 - (v - lo) / (hi - lo)) * plotH

  const linePts = line.map(p => [xOf(p.key), yOf(p.value)])
  const path = monotonePath(linePts)
  const base = padT + plotH
  const areaPath = linePts.length > 1 ? `${path}L${linePts.at(-1)[0]},${base}L${linePts[0][0]},${base}Z` : ''

  const labelCount = t1 === t0 ? 1 : 4
  const xLabels = Array.from({ length: labelCount }, (_, i) => {
    const t = labelCount === 1 ? t0 : t0 + ((t1 - t0) * i) / (labelCount - 1)
    const date = new Date(t)
    return { x: padL + (labelCount === 1 ? plotW / 2 : (plotW * i) / (labelCount - 1)), text: date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' }) }
  })

  const pick = e => {
    if (!all.length) return
    const rect = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - rect.left
    let best = null
    for (const p of dots) {
      const d = Math.abs(xOf(p.key) - px)
      if (!best || d < best.d) best = { d, key: p.key }
    }
    if (best && best.key !== selected) onSelect(best.key)
  }
  const release = () => onSelect(null)
  const sel = selected ? dots.find(p => p.key === selected) || line.find(p => p.key === selected) : null

  return html`<div class="chart" ref=${ref} style=${`height:${height}px`}>
    ${width > 0 && html`<svg width=${width} height=${height}>
      <defs>
        <linearGradient id=${ids.area} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color=${color} stop-opacity="0.38" /><stop offset="1" stop-color=${color} stop-opacity="0" />
        </linearGradient>
        <linearGradient id=${ids.stroke} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stop-color=${color} /><stop offset="1" stop-color=${color2} />
        </linearGradient>
      </defs>
      ${ticks.map(v => html`<g key=${`t${v}`}>
        <line class="grid" x1=${padL} x2=${width - padR} y1=${yOf(v)} y2=${yOf(v)} />
        <text x=${padL - 8} y=${yOf(v) + 3.5} text-anchor="end">${formatY(v)}</text>
      </g>`)}
      ${area && areaPath ? html`<path key=${`a${animKey}`} class="fade-in" d=${areaPath} fill=${`url(#${ids.area})`} />` : null}
      ${linePts.length > 1 ? html`<path key=${`l${animKey}`} class="draw" pathLength="1" d=${path} fill="none"
        stroke=${`url(#${ids.stroke})`} stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />` : null}
      ${goal !== null ? html`<g>
        <line x1=${padL} x2=${width - padR} y1=${yOf(goal)} y2=${yOf(goal)} stroke="rgba(236,231,220,0.45)" stroke-width="1" stroke-dasharray="4 4" />
        <text x=${width - padR} y=${yOf(goal) - 6} text-anchor="end" style="fill:rgba(236,231,220,0.62);font-weight:600">Goal ${formatY(goal)}</text>
      </g>` : null}
      ${dots.map(p => html`<circle key=${p.key} cx=${xOf(p.key)} cy=${yOf(p.value)} r=${p.key === selected ? 6 : dots === line ? 3 : 2.4}
        fill=${p.key === selected ? '#ece7dc' : dotColor || color} fill-opacity=${p.key === selected || dots === line ? 1 : 0.55}
        stroke=${p.key === selected ? color : 'none'} stroke-width="3" />`)}
      ${sel ? html`<line x1=${xOf(sel.key)} x2=${xOf(sel.key)} y1=${padT} y2=${base} stroke="rgba(255,255,255,0.4)" stroke-dasharray="4 4" />` : null}
      ${xLabels.map((l, i) => html`<text key=${`x${i}`} x=${l.x} y=${height - 6}
        text-anchor=${labelCount === 1 ? 'middle' : i === 0 ? 'start' : i === labelCount - 1 ? 'end' : 'middle'}>${l.text}</text>`)}
      <rect x=${padL} y="0" width=${plotW} height=${height} fill="transparent"
        onPointerDown=${pick} onPointerMove=${e => (e.pointerType === 'mouse' || e.buttons) && pick(e)}
        onPointerUp=${release} onPointerLeave=${release} onPointerCancel=${release} />
    </svg>`}
  </div>`
}

export function StackedBars({ weeks, height = 210, formatY = v => fmtNum(v, 0) }) {
  const [ref, width] = useWidth()
  const ids = useMemo(() => `cb${++chartCounter}`, [])
  const padL = 36
  const padB = 24
  const padT = 8
  const totals = weeks.map(w => w.segments.reduce((sum, s) => sum + s.value, 0))
  const max = Math.max(...totals, 1)
  const ticks = niceTicks(0, max * 1.1, 4)
  const top = Math.max(ticks.at(-1), max)
  const plotH = height - padT - padB
  const slot = (width - padL) / Math.max(weeks.length, 1)
  const barW = Math.min(22, slot * 0.58)
  const yOf = v => padT + (1 - v / top) * plotH

  return html`<div class="chart" ref=${ref} style=${`height:${height}px`}>
    ${width > 0 && html`<svg width=${width} height=${height}>
      ${ticks.map(v => html`<g key=${`t${v}`}>
        <line class="grid" x1=${padL} x2=${width} y1=${yOf(v)} y2=${yOf(v)} />
        <text x=${padL - 8} y=${yOf(v) + 3.5} text-anchor="end">${formatY(v)}</text>
      </g>`)}
      ${weeks.map((week, i) => {
        const x = padL + slot * i + (slot - barW) / 2
        let acc = 0
        const total = totals[i]
        return html`<g key=${week.key}>
          ${total > 0 ? html`<g class="bar" style=${`animation-delay:${i * 45}ms`} clip-path=${`url(#${ids}-${i})`}>
            <clipPath id=${`${ids}-${i}`}><rect x=${x} y=${yOf(total)} width=${barW} height=${yOf(0) - yOf(total)} rx="5" /></clipPath>
            ${week.segments.map(s => {
              const y0 = yOf(acc)
              acc += s.value
              const y1 = yOf(acc)
              return html`<rect key=${s.label} x=${x} y=${y1} width=${barW} height=${Math.max(0, y0 - y1)} fill=${s.color} />`
            })}
          </g>` : null}
          ${i % 2 === weeks.length % 2 ? null : html`<text x=${x + barW / 2} y=${height - 6} text-anchor="middle">${shortDate(week.key)}</text>`}
        </g>`
      })}
    </svg>`}
  </div>`
}

export function Sparkline({ values, color, width = 74, height = 34 }) {
  const ids = useMemo(() => `sp${++chartCounter}`, [])
  if (values.length < 2) return html`<div style=${`width:${width}px;height:${height}px`} />`
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const pad = Math.max((hi - lo) * 0.15, 0.5)
  const pts = values.map((v, i) => [2 + (i / (values.length - 1)) * (width - 4), 3 + (1 - (v - lo + pad) / (hi - lo + 2 * pad)) * (height - 6)])
  const path = monotonePath(pts)
  return html`<svg width=${width} height=${height}>
    <defs><linearGradient id=${ids} x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color=${color} stop-opacity="0.35" /><stop offset="1" stop-color=${color} stop-opacity="0" />
    </linearGradient></defs>
    <path d=${`${path}L${pts.at(-1)[0]},${height}L${pts[0][0]},${height}Z`} fill=${`url(#${ids})`} />
    <path d=${path} fill="none" stroke=${color} stroke-width="2" stroke-linecap="round" />
  </svg>`
}
