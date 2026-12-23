import { html, render, useEffect, useReducer, useState } from './vendor/preact-htm.js'
import { dayKey, fmtDuration } from './lib.js'
import {
  closeSheet, getState, getUI, isDemo, openDetail, openGuide, openSheet, params, setUI, showToast, startRest, subscribe,
} from './store.js'
import { saveGuides } from './guides.js'
import { Icon, Ring, Sheet, haptic } from './ui.js'
import { WorkoutScreen } from './screens/workout.js'
import { CopyWorkoutSheet, DurationSheet, ExercisePicker, NewExerciseSheet } from './screens/workout-sheets.js'
import { ExerciseDetail, ProgressScreen } from './screens/progress.js'
import { BodyScreen, LogWeightSheet } from './screens/body.js'
import { EditExerciseSheet, LibrarySheet, SettingsScreen } from './screens/settings.js'

const TABS = [
  ['workout', 'Workout', 'dumbbell', ['#c4a46c', '#c4a46c']],
  ['progress', 'Progress', 'chart', ['#c4a46c', '#c4a46c']],
  ['body', 'Body', 'scale', ['#c4a46c', '#c4a46c']],
  ['settings', 'Settings', 'sliders', ['#c4a46c', '#c4a46c']],
]

function ActionSheet({ title, actions }) {
  return html`<${Sheet} title=${title} onClose=${closeSheet} leftLabel="Close" body=${close => html`
    <div class="action-list">
      ${actions.map(a => html`<button class=${`action ${a.danger ? 'danger' : ''}`}
        onClick=${() => { close(); setTimeout(a.run, 280) }}>
        <${Icon} n=${a.icon} s=${20} />${a.label}
      </button>`)}
    </div>`} />`
}

function ConfirmSheet({ title, message, confirm, danger = true, onConfirm }) {
  return html`<${Sheet} title=${title} onClose=${closeSheet} body=${close => html`
    <p class="muted" style="margin:0 4px;line-height:1.45">${message}</p>
    <button class=${`btn ${danger ? 'danger' : 'primary'} press`} onClick=${() => { onConfirm(); close() }}>${confirm}</button>`} />`
}

const SHEETS = {
  actions: ActionSheet,
  confirm: ConfirmSheet,
  picker: ExercisePicker,
  newExercise: NewExerciseSheet,
  copy: CopyWorkoutSheet,
  duration: DurationSheet,
  weight: LogWeightSheet,
  library: LibrarySheet,
  editExercise: EditExerciseSheet,
}

/** A form guide over the whole screen. Its code and the 3D lifter only load when the first one is opened. */
function GuideScreen({ guide }) {
  const [form, setForm] = useState(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    document.body.classList.add('locked')
    import('../form/guide.js').then(m => setForm(() => m.FormGuide)).catch(() => setFailed(true))
    return () => document.body.classList.remove('locked')
  }, [])
  const close = () => { haptic(); setUI({ guide: null }) }
  return html`<div class="guide-screen">
    ${form ? html`<${form} id=${guide.id} mode=${guide.mode} back=${{ onClick: close, label: 'Back' }} />` : html`<main class="fg">
      <header class="fg-head"><button class="back press" onClick=${close}><${Icon} n="chevL" s=${22} w=${2.6} />Back</button></header>
      ${failed ? html`<p class="muted" style="padding:40px 24px;text-align:center;line-height:1.5">This guide is not saved on your phone yet.<br />Open it once with a connection.</p>` : null}
    </main>`}
  </div>`
}

function RestBar() {
  const rest = getUI().rest
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const timer = setInterval(() => {
      const t = Date.now()
      setNow(t)
      if (getUI().rest && t >= getUI().rest.end) {
        haptic()
        setTimeout(haptic, 180)
        setUI({ rest: null })
      }
    }, 250)
    return () => clearInterval(timer)
  }, [])
  if (!rest) return null
  const remaining = Math.max(0, (rest.end - now) / 1000)
  const adjust = delta => {
    haptic()
    const end = Math.max(Date.now() + 1000, rest.end + delta * 1000)
    setUI({ rest: { end, total: Math.max(rest.total + delta, (end - Date.now()) / 1000) } })
  }
  return html`<div class="restbar glass">
    <${Ring} p=${remaining / rest.total} size=${36} w=${3} colors=${['#c4a46c', '#c4a46c']} glow=${false}>
      <${Icon} n="timer" s=${14} w=${2.6} color="#c4a46c" />
    <//>
    <div class="grow">
      <div class="rest-label">REST</div>
      <div class="rest-time">${fmtDuration(Math.ceil(remaining))}</div>
    </div>
    <button class="rest-pill press" onClick=${() => adjust(-15)}>−15</button>
    <button class="rest-pill press" onClick=${() => adjust(15)}>+15</button>
    <button class="rest-skip press" onClick=${() => { haptic(); setUI({ rest: null }) }}><${Icon} n="skip" s=${16} /></button>
  </div>`
}

function Toast({ toast }) {
  return html`<div class="toast glass" key=${toast.id} onClick=${() => setUI({ toast: null })}>
    <span style="color:var(--gold)"><${Icon} n="trophy" s=${26} /></span>
    <div class="grow"><b>${toast.title}</b><span>${toast.detail}</span></div>
  </div>`
}

const scrollMemory = {}

function App() {
  const [, force] = useReducer(x => x + 1, 0)
  useEffect(() => {
    const unsubscribe = subscribe(force)
    applyLaunchParams()
    return unsubscribe
  }, [])
  const ui = getUI()
  const state = getState()
  const tabIndex = Math.max(0, TABS.findIndex(t => t[0] === ui.tab))
  const glow = TABS[tabIndex][3]
  const detail = ui.detail && state.exercises[ui.detail]
  const view = `${ui.tab}:${ui.detail || ''}`

  useEffect(() => {
    window.scrollTo(0, scrollMemory[view] || 0)
    const onScroll = () => { scrollMemory[view] = window.scrollY }
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [view])

  const selectTab = id => {
    haptic()
    if (id === ui.tab) {
      if (ui.detail) setUI({ detail: null })
      else window.scrollTo({ top: 0, behavior: 'smooth' })
      return
    }
    setUI({ tab: id, detail: null })
  }

  const SheetView = ui.sheet && SHEETS[ui.sheet.type]
  let screen
  if (detail) screen = html`<${ExerciseDetail} key=${ui.detail} exercise=${detail} />`
  else if (ui.tab === 'progress') screen = html`<${ProgressScreen} />`
  else if (ui.tab === 'body') screen = html`<${BodyScreen} />`
  else if (ui.tab === 'settings') screen = html`<${SettingsScreen} />`
  else screen = html`<${WorkoutScreen} />`

  return html`
    <div class="glow" style=${`--g1:${glow[0]};--g2:${glow[1]}`} />
    ${screen}
    ${ui.tab === 'workout' && !detail && ui.rest ? html`<${RestBar} />` : null}
    <nav class="tabbar glass" style=${`--i:${tabIndex}`}>
      <div class="tab-ind" />
      ${TABS.map(([id, label, icon]) => html`<button key=${id} class=${`tab ${id === ui.tab ? 'on' : ''}`} onClick=${() => selectTab(id)}>
        <${Icon} n=${icon} s=${23} w=${2.1} /><span>${label}</span>
      </button>`)}
    </nav>
    ${ui.toast ? html`<${Toast} toast=${ui.toast} />` : null}
    ${SheetView ? html`<${SheetView} key=${ui.sheet.id} ...${ui.sheet.props} />` : null}
    ${ui.guide ? html`<${GuideScreen} key=${ui.guide.id} guide=${ui.guide} />` : null}
  `
}

function applyLaunchParams() {
  if (!isDemo) return
  const state = getState()
  const name = params.get('exercise')
  const exercise = name && Object.values(state.exercises).find(e => e.name.toLowerCase() === name.toLowerCase())
  if (exercise) openDetail(exercise.id)
  if (params.get('guide')) openGuide(params.get('guide'), params.get('mode') || '')
  switch (params.get('sheet')) {
    case 'picker': openSheet('picker', { day: dayKey() }); break
    case 'weight': openSheet('weight', {}); break
    case 'copy': openSheet('copy', { day: dayKey() }); break
    case 'duration': openSheet('duration', { name: 'Plank', initial: 75, target: 90, onSave: () => {} }); break
    case 'celebration': showToast({ title: 'New PR · Bench Press', detail: '80 × 8 kg · e1RM 101.3 kg' }); break
    case 'rest': startRest(90); break
  }
}

render(html`<${App} />`, document.getElementById('app'))

if ('serviceWorker' in navigator && !isDemo && location.protocol === 'https:') {
  const updating = Boolean(navigator.serviceWorker.controller)
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (updating) location.reload()
  })
  navigator.serviceWorker.register('./sw.js').then(() => navigator.serviceWorker.ready).then(() => setTimeout(saveGuides, 5000)).catch(() => {})
}
