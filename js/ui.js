import { html, useEffect, useLayoutEffect, useMemo, useRef, useState } from './vendor/preact-htm.js'
import { MUSCLES } from './lib.js'

const PATHS = {
  check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
  chevL: '<path d="M15 5l-7 7 7 7"/>',
  chevR: '<path d="M9 5l7 7-7 7"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  dots: '<circle cx="5" cy="12" r="1.7" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.7" fill="currentColor" stroke="none"/><circle cx="19" cy="12" r="1.7" fill="currentColor" stroke="none"/>',
  flame: '<path d="M12 2.5c1 3.6 5.5 5.6 5.5 10.5a5.5 5.5 0 0 1-11 0c0-2.5 1.3-4.2 2.7-5.4.3 2 1.3 3 2.5 3.4C11.2 8.6 11 5.7 12 2.5z" fill="currentColor" stroke="none"/>',
  trophy: '<path d="M7.5 3.5h9v5.5a4.5 4.5 0 0 1-9 0z" fill="currentColor" stroke="none"/><path d="M7.5 5.5H4.5a3.5 3.5 0 0 0 3.5 4.5M16.5 5.5h3a3.5 3.5 0 0 1-3.5 4.5M12 14v4M8 20.5h8"/>',
  timer: '<circle cx="12" cy="13.5" r="7.5"/><path d="M12 13.5V9.5M9.5 2.5h5M18.8 6.2l-1.4 1.4"/>',
  dumbbell: '<path d="M6.5 6.5v11M17.5 6.5v11M3.5 9.5v5M20.5 9.5v5M6.5 12h11"/>',
  chart: '<path d="M4 20h16"/><path d="M5 15.5l4.5-4.5 3.5 3.5 6.5-7"/><path d="M15 7.5h4.5V12"/>',
  scale: '<rect x="3.5" y="3.5" width="17" height="17" rx="4.5"/><path d="M8.5 9.5a5 5 0 0 1 7 0M12 12.5l1.8-2.8"/>',
  sliders: '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2.2"/><circle cx="9" cy="17" r="2.2"/>',
  trash: '<path d="M4 7h16M9 7V4.5h6V7M6.5 7l1 12.5h9l1-12.5M10 11v5M14 11v5"/>',
  repeat: '<path d="M17 2.5l3 3-3 3"/><path d="M4 11.5V10a4.5 4.5 0 0 1 4.5-4.5H20"/><path d="M7 21.5l-3-3 3-3"/><path d="M20 12.5V14a4.5 4.5 0 0 1-4.5 4.5H4"/>',
  seal: '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7 5.3-5.7"/>',
  sealOn: '<circle cx="12" cy="12" r="10" fill="currentColor" stroke="none"/><path d="M7.8 12.5l2.9 2.9 5.6-6" stroke="#000" stroke-width="2.6"/>',
  play: '<path d="M8 5.2v13.6l11-6.8z" fill="currentColor"/>',
  pause: '<path d="M8.5 5v14M15.5 5v14" stroke-width="3.4"/>',
  reset: '<path d="M4.5 12a7.5 7.5 0 1 0 2.3-5.4"/><path d="M4.5 3.5v4.5H9"/>',
  skip: '<path d="M5.5 5.5v13l9-6.5z" fill="currentColor"/><path d="M18 5v14" stroke-width="2.8"/>',
  calendar: '<rect x="3.5" y="5" width="17" height="15.5" rx="3.5"/><path d="M3.5 10h17M8.5 3v4M15.5 3v4"/>',
  pencil: '<path d="M4 20l4.5-1 10.2-10.2a2.1 2.1 0 0 0-3-3L5.5 16 4 20z"/>',
  upload: '<path d="M12 15V4M7.5 8.5L12 4l4.5 4.5M5 14v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4"/>',
  download: '<path d="M12 4v11M7.5 10.5L12 15l4.5-4.5M5 14v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4"/>',
  search: '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4 4"/>',
  sparkles: '<path d="M11 2.5l1.9 5.6 5.6 1.9-5.6 1.9L11 17.5l-1.9-5.6L3.5 10l5.6-1.9z" fill="currentColor" stroke="none"/><path d="M18.5 14.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z" fill="currentColor" stroke="none"/>',
  moon: '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"/>',
  up: '<path d="M7 17L17 7M9 7h8v8"/>',
  down: '<path d="M7 7l10 10M17 9v8H9"/>',
  list: '<path d="M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01"/>',
  layers: '<path d="M12 3.5l8.5 4.3L12 12 3.5 7.8z"/><path d="M3.5 12.2L12 16.5l8.5-4.3M3.5 16.4L12 20.7l8.5-4.3"/>',
  share: '<path d="M12 3v12M8 7l4-4 4 4"/><path d="M7 10.5H5.5v10h13v-10H17"/>',
  wand: '<path d="M4 20L15 9"/><path d="M15 3v3M18.5 5.5l2-2M18 9h3"/>',
  book: '<path d="M5 4.5h10a3 3 0 0 1 3 3v13H8a3 3 0 0 1-3-3z"/><path d="M5 17.5a3 3 0 0 1 3-3h10"/>',
  history: '<path d="M4.5 12a7.5 7.5 0 1 0 2.3-5.4"/><path d="M4.5 3.5v4.5H9M12 8v4.2l3 1.8"/>',
  form: '<circle cx="12" cy="4.6" r="2.1"/><path d="M3.5 9.5h17M4.8 7v5M19.2 7v5M12 9.5v5.2M12 14.7l-3.2 6M12 14.7l3.2 6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.7h.01"/>',
  stopwatch: '<circle cx="12" cy="13.5" r="7"/><path d="M12 13.5V10M10 3h4"/>',
}

export function Icon({ n, s = 20, w = 2.2, color }) {
  return html`<svg width=${s} height=${s} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width=${w}
    stroke-linecap="round" stroke-linejoin="round" style=${color ? `color:${color}` : ''}
    dangerouslySetInnerHTML=${{ __html: PATHS[n] || '' }} />`
}

export function haptic() {
  try {
    if (navigator.vibrate) {
      navigator.vibrate(10)
      return
    }
    const label = document.createElement('label')
    label.ariaHidden = 'true'
    label.style.display = 'none'
    const input = document.createElement('input')
    input.type = 'checkbox'
    input.setAttribute('switch', '')
    label.appendChild(input)
    document.head.appendChild(label)
    label.click()
    document.head.removeChild(label)
  } catch {}
}

export function useWidth() {
  const ref = useRef(null)
  const [width, setWidth] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    setWidth(el.clientWidth)
    const observer = new ResizeObserver(() => setWidth(el.clientWidth))
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  return [ref, width]
}

let gradientCounter = 0
export function Ring({ p = 0, size = 92, w = 11, colors = ['#c4a46c', '#c4a46c'], glow = false, children }) {
  const id = useMemo(() => `ring${++gradientCounter}`, [])
  const r = (size - w) / 2
  const circumference = 2 * Math.PI * r
  const clamped = Math.max(0, Math.min(1, p || 0))
  return html`<div class="ring-wrap" style=${`width:${size}px;height:${size}px`}>
    <svg width=${size} height=${size} style=${glow ? `filter:drop-shadow(0 0 ${w * 0.6}px ${colors[1]}55)` : ''}>
      <defs><linearGradient id=${id} x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color=${colors[0]} /><stop offset="1" stop-color=${colors[1]} />
      </linearGradient></defs>
      <circle cx=${size / 2} cy=${size / 2} r=${r} fill="none" stroke="rgba(236,231,220,0.1)" stroke-width=${w} />
      <circle class="ring-arc" cx=${size / 2} cy=${size / 2} r=${r} fill="none" stroke=${`url(#${id})`} stroke-width=${w}
        stroke-linecap="round" stroke-dasharray=${circumference} stroke-dashoffset=${circumference * (1 - clamped)}
        opacity=${clamped > 0 ? 1 : 0} />
    </svg>
    ${children ? html`<div class="ring-label">${children}</div>` : null}
  </div>`
}

export function Seg({ items, value, onChange, tint }) {
  const index = items.findIndex(([v]) => v === value)
  return html`<div class="seg" style=${`--n:${items.length};--i:${Math.max(0, index)};${tint ? `--tint:${tint}` : ''}`}>
    <div class="seg-ind" style=${index < 0 ? 'opacity:0' : ''} />
    ${items.map(([v, label]) => html`<button key=${v} class=${v === value ? 'on' : ''}
      onClick=${() => { if (v !== value) { haptic(); onChange(v) } }}>${label}</button>`)}
  </div>`
}

export function Badge({ muscle, sm }) {
  const key = MUSCLES[muscle] ? muscle : 'fullBody'
  return html`<img class=${`badge ${sm ? 'sm' : ''}`} src=${`icons/muscles/${key}.webp`} alt=${MUSCLES[key].title} />`
}

export function Trend({ text, good, up = true }) {
  const cls = good === true ? 'good' : good === false ? 'bad' : ''
  return html`<span class=${`trend ${cls}`}>
    ${good !== null && good !== undefined ? html`<${Icon} n=${up ? 'up' : 'down'} s=${11} w=${3.2} />` : null}${text}
  </span>`
}

export function StatTile({ label, value, unit, icon, tint, foot, footColor }) {
  return html`<div class="card tint tile" style=${`--tint:${tint}`}>
    <div class="tile-icon"><${Icon} n=${icon} s=${15} w=${2.6} /></div>
    <div>
      <div class="tile-value">${value}${unit ? html`<small>${unit}</small>` : null}</div>
      <div class="tile-label">${label}</div>
      ${foot ? html`<div class="tile-foot" style=${footColor ? `color:${footColor}` : ''}>${foot}</div>` : null}
    </div>
  </div>`
}

export function Empty({ icon, title, text }) {
  return html`<div class="empty">
    <div class="empty-icon"><${Icon} n=${icon} s=${32} w=${2} /></div>
    <h3>${title}</h3>
    <p>${text}</p>
  </div>`
}

export function SectionTitle({ title, aside }) {
  return html`<div class="section-title"><h2>${title}</h2>${aside ? html`<span>${aside}</span>` : null}</div>`
}

export function Sheet({ title, onClose, leftLabel = 'Cancel', right, body, foot, tall }) {
  const [closing, setClosing] = useState(false)
  const [drag, setDrag] = useState(0)
  const start = useRef(null)

  useEffect(() => {
    document.body.classList.add('locked')
    return () => document.body.classList.remove('locked')
  }, [])

  const close = () => {
    if (closing) return
    setClosing(true)
    setTimeout(onClose, 260)
  }
  const onTouchStart = e => { start.current = e.touches[0].clientY }
  const onTouchMove = e => {
    if (start.current === null) return
    setDrag(Math.max(0, e.touches[0].clientY - start.current))
  }
  const onTouchEnd = () => {
    if (drag > 110) close()
    else setDrag(0)
    start.current = null
  }

  return html`
    <div class=${`backdrop ${closing ? 'out' : ''}`} onClick=${close} />
    <div class=${`sheet ${tall ? 'tall' : ''} ${closing ? 'out' : ''}`}
      style=${drag ? `transform:translateY(${drag}px);transition:none` : 'transition:transform .3s var(--ease)'}>
      <div onTouchStart=${onTouchStart} onTouchMove=${onTouchMove} onTouchEnd=${onTouchEnd}>
        <div class="sheet-grab" />
        <div class="sheet-head">
          <button class="link" onClick=${close}>${leftLabel}</button>
          <h3>${title}</h3>
          ${right ? right(close) : html`<span class="link" />`}
        </div>
      </div>
      <div class="sheet-body">${body(close)}</div>
      ${foot ? html`<div class="sheet-foot">${foot(close)}</div>` : null}
    </div>`
}

export function Switch({ on, onChange }) {
  return html`<button class=${`switch ${on ? 'on' : ''}`} role="switch" aria-checked=${on}
    onClick=${() => { haptic(); onChange(!on) }} />`
}
