import { html, useRef, useState } from '../vendor/preact-htm.js'
import { KINDS, KIND_ORDER, MUSCLES, MUSCLE_ORDER, dayKey, dispW, fmtDuration, fmtPlain, newState, sessionsFor, storeW, units } from '../lib.js'
import { heightLimits, savedHeight } from '../bmi.js'
import { buildDemoState } from '../demo.js'
import { closeSheet, getState, openSheet, replaceState, setUI, showToast, update } from '../store.js'
import { Badge, Icon, Seg, Sheet, Switch, haptic } from '../ui.js'
import { HeightInput } from './body.js'
import { NewExerciseForm } from './workout-sheets.js'

const REST_OPTIONS = [30, 45, 60, 75, 90, 120, 150, 180, 240, 300]

function Row({ label, children, onClick }) {
  const Tag = onClick ? 'button' : 'div'
  return html`<${Tag} class=${`list-row ${onClick ? 'press' : ''}`} onClick=${onClick}>
    <span class="grow">${label}</span>${children}
  <//>`
}

async function exportBackup() {
  const data = JSON.stringify({ app: 'Forge', exportedAt: new Date().toISOString(), ...getState() }, null, 2)
  const name = `forge-backup-${dayKey()}.json`
  const file = new File([data], name, { type: 'application/json' })
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: 'Forge backup' })
      return
    } catch (error) {
      if (error.name === 'AbortError') return
    }
  }
  const url = URL.createObjectURL(file)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 2000)
}

export function SettingsScreen() {
  const state = getState()
  const settings = state.settings
  const unit = settings.unit
  const fileInput = useRef(null)
  const [goalText, setGoalText] = useState(settings.goalKg ? fmtPlain(dispW(settings.goalKg, unit), 1) : '')
  const [oddHeight, setOddHeight] = useState(false)
  const empty = !Object.keys(state.days).length && !Object.keys(state.weights).length
  const standalone = window.matchMedia('(display-mode: standalone)').matches || navigator.standalone
  const set = patch => update(s => Object.assign(s.settings, patch))

  const changeUnit = next => {
    set({ unit: next })
    setGoalText(settings.goalKg ? fmtPlain(dispW(settings.goalKg, next), 1) : '')
    setOddHeight(false)
  }
  const changeHeight = cm => {
    setOddHeight(cm === null)
    if (cm !== null) set({ heightCm: cm })
  }
  const onImport = async e => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    try {
      const parsed = JSON.parse(await file.text())
      if (!parsed || typeof parsed !== 'object' || !parsed.exercises || !parsed.days) throw new Error('not a Forge backup')
      openSheet('confirm', {
        title: 'Replace all data?',
        message: `This backup has ${Object.keys(parsed.days).length} workout days and ${Object.keys(parsed.weights || {}).length} weigh-ins. Everything currently in Forge will be replaced.`,
        confirm: 'Restore Backup',
        onConfirm: () => {
          replaceState(parsed)
          showToast({ title: 'Backup restored', detail: 'All your workouts are back.' })
        },
      })
    } catch {
      showToast({ title: "Couldn't read that file", detail: 'Choose a backup exported from Forge.' })
    }
  }

  return html`<main class="page">
    <header class="head"><div class="head-text">
      <div class="eyebrow" style="--c:var(--indigo)">Preferences</div>
      <h1 class="title">Settings</h1>
    </div></header>

    ${standalone ? null : html`<div class="card tint stack" style="--tint:#c4a46c;gap:8px">
      <div class="row"><span style="color:var(--volt)"><${Icon} n="share" s=${22} /></span><b>Install on your iPhone</b></div>
      <div class="small muted" style="line-height:1.5">Open this page in Safari, tap <b style="color:#fff">Share</b>, then <b style="color:#fff">Add to Home Screen</b>. Forge then opens full-screen from its own icon and works offline. Anything logged in a browser tab stays in that browser; use Export and Restore below to move it into the app.</div>
    </div>`}

    <div class="label">Units</div>
    <${Seg} items=${[['metric', 'kg · km'], ['imperial', 'lb · mi']]} value=${unit} onChange=${changeUnit} tint="#c4a46c" />

    <div class="label">Training</div>
    <div class="card flush list-card">
      <${Row} label="Week starts on">
        <div style="width:150px"><${Seg} items=${[[true, 'Mon'], [false, 'Sun']]} value=${settings.mondayFirst} onChange=${v => set({ mondayFirst: v })} tint="#c4a46c" /></div>
      <//>
      <${Row} label="Rest timer after each set"><${Switch} on=${settings.restOn} onChange=${v => set({ restOn: v })} /><//>
      ${settings.restOn ? html`<${Row} label="Rest duration">
        <select value=${settings.restSec} onChange=${e => set({ restSec: Number(e.target.value) })}>
          ${REST_OPTIONS.map(s => html`<option key=${s} value=${s}>${fmtDuration(s)}</option>`)}
        </select>
      <//>` : null}
      <${Row} label="Exercise library" onClick=${() => openSheet('library')}>
        <span class="muted small">${Object.keys(state.exercises).length}</span><span class="faint"><${Icon} n="chevR" s=${14} w=${2.8} /></span>
      <//>
      <${Row} label="Form guides">
        <span class="muted small">${localStorage.getItem('forge.guides') ? 'Saved for offline use' : navigator.onLine === false ? 'Need a connection to save' : 'Saving for offline use'}</span>
      <//>
    </div>

    <div class="label">Body</div>
    <div class="card flush list-card">
      <${Row} label="Goal weight">
        <input inputmode="decimal" placeholder="None" value=${goalText} style="width:90px"
          onInput=${e => {
            setGoalText(e.target.value)
            const v = parseFloat(e.target.value.replace(',', '.'))
            set({ goalKg: Number.isFinite(v) && v > 0 ? storeW(v, unit) : 0 })
          }} />
        <span class="muted">${units(unit).w}</span>
      <//>
      <${Row} label="Height"><${HeightInput} key=${unit} cm=${savedHeight(settings)} unit=${unit} onChange=${changeHeight} empty="None" /><//>
    </div>
    <div class="small faint" style="margin:-6px 6px 0;line-height:1.45">${oddHeight ? `Enter a height between ${heightLimits(unit)}.`
      : 'Height is only used for the BMI on your Body tab.'}</div>

    <div class="label">Backup</div>
    <div class="card flush list-card">
      <${Row} label="Export backup" onClick=${exportBackup}><span style="color:var(--volt)"><${Icon} n="upload" s=${18} /></span><//>
      <${Row} label="Restore from backup" onClick=${() => fileInput.current?.click()}><span style="color:var(--volt)"><${Icon} n="download" s=${18} /></span><//>
    </div>
    <input ref=${fileInput} type="file" accept="application/json,.json" style="display:none" onChange=${onImport} />
    <div class="small faint" style="margin:-6px 6px 0;line-height:1.45">Your data is stored only here, in this app on this device. Browsers and the installed app don't share it, so to move it, export a backup here and restore it in the other one. Exporting now and then also keeps a safe copy, for example in iCloud Drive.</div>

    <div class="label">Data</div>
    <div class="card flush list-card">
      ${empty ? html`<${Row} label="Load sample data" onClick=${() => {
        replaceState(buildDemoState(dayKey(), getState()))
        setUI({ tab: 'workout', day: null })
        showToast({ title: 'Sample data loaded', detail: 'Erase it here when you start for real.' })
      }}><span style="color:var(--volt)"><${Icon} n="wand" s=${18} /></span><//>` : null}
      <${Row} label=${html`<span style="color:var(--danger)">Erase all data</span>`} onClick=${() => openSheet('confirm', {
        title: 'Erase everything?',
        message: 'Deletes all workouts, body weights and custom exercises. This cannot be undone.',
        confirm: 'Erase All Data',
        onConfirm: () => { setUI({ rest: null, day: null }); replaceState(newState()) },
      })}><span style="color:var(--danger)"><${Icon} n="trash" s=${18} /></span><//>
    </div>

    <div class="small faint" style="text-align:center;margin-top:6px">Forge 1.0 · made for lifting, not for clicking</div>
  </main>`
}

export function EditExerciseForm({ id, onDone }) {
  const state = getState()
  const exercise = state.exercises[id]
  const [armed, setArmed] = useState(false)
  if (!exercise) return null
  const sessions = sessionsFor(state, id).length
  const edit = patch => update(s => Object.assign(s.exercises[id], patch))
  const remove = () => {
    if (!armed) {
      haptic()
      setArmed(true)
      return
    }
    update(s => {
      delete s.exercises[id]
      for (const day of Object.values(s.days)) day.entries = day.entries.filter(e => e.ex !== id)
    })
    onDone()
  }
  return html`
    <div class="label">Name</div>
    <input class="field" value=${exercise.name} onInput=${e => edit({ name: e.target.value })} />
    <div class="label">Muscle group</div>
    <div class="muscle-grid">${MUSCLE_ORDER.map(m => html`<button key=${m} class=${`chip press ${exercise.muscle === m ? 'on' : ''}`}
      style=${`--c:${MUSCLES[m].color}`} onClick=${() => edit({ muscle: m })}>${MUSCLES[m].title}</button>`)}</div>
    <div class="label">Tracking</div>
    <${Seg} items=${KIND_ORDER.slice(0, 3).map(k => [k, KINDS[k].title.replace(' only', '')])} value=${KIND_ORDER.slice(0, 3).includes(exercise.kind) ? exercise.kind : null}
      onChange=${k => edit({ kind: k })} />
    <${Seg} items=${KIND_ORDER.slice(3).map(k => [k, KINDS[k].title])} value=${KIND_ORDER.slice(3).includes(exercise.kind) ? exercise.kind : null}
      onChange=${k => edit({ kind: k })} />
    ${sessions ? html`<div class="small faint" style="margin:0 4px">Logged in ${sessions} session${sessions === 1 ? '' : 's'}. Changing how it's tracked keeps old numbers but may hide some of them.</div>` : null}
    <button class="btn danger press" onClick=${remove}>
      <${Icon} n="trash" s=${17} />${armed ? `Tap again to delete${sessions ? ' with its history' : ''}` : 'Delete Exercise'}
    </button>`
}

export function EditExerciseSheet({ id }) {
  return html`<${Sheet} tall title="Edit Exercise" onClose=${closeSheet} leftLabel="Done"
    body=${close => html`<${EditExerciseForm} id=${id} onDone=${close} />`} />`
}

export function LibrarySheet() {
  const state = getState()
  const [editing, setEditing] = useState(null)
  const [creating, setCreating] = useState(false)
  const list = Object.values(state.exercises).sort((a, b) => a.name.localeCompare(b.name))
  const title = creating ? 'New Exercise' : editing ? 'Edit Exercise' : 'Exercise Library'
  return html`<${Sheet} tall title=${title} onClose=${closeSheet} leftLabel="Done"
    right=${() => html`<button class="link" onClick=${() => { setEditing(null); setCreating(!(creating || editing)) }}>${creating || editing ? 'Back' : 'New'}</button>`}
    body=${() => creating ? html`<${NewExerciseForm} onCreate=${() => setCreating(false)} />`
      : editing ? html`<${EditExerciseForm} id=${editing} onDone=${() => setEditing(null)} />`
      : MUSCLE_ORDER.map(m => {
        const items = list.filter(e => e.muscle === m)
        return items.length ? html`<div key=${m} class="stack" style="gap:8px">
          <div class="group-title" style=${`--c:${MUSCLES[m].color}`}>${MUSCLES[m].title}</div>
          <div class="card flush" style="border-radius:20px">${items.map(ex => html`<button key=${ex.id} class="pick-row" onClick=${() => setEditing(ex.id)}>
            <${Badge} muscle=${ex.muscle} sm />
            <span class="grow"><div class="pick-name">${ex.name}</div><div class="pick-sub">${KINDS[ex.kind].title}</div></span>
            <span class="faint"><${Icon} n="chevR" s=${14} w=${2.8} /></span>
          </button>`)}</div>
        </div>` : null
      })} />`
}
