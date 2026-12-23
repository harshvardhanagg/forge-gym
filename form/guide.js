import { html, useEffect, useRef, useState } from '../js/vendor/preact-htm.js'
import { Icon, Seg, haptic } from '../js/ui.js'
import { MUSCLES } from './anatomy.js'
import { FormViewer } from './viewer.js'

const VIEW_NAMES = { front: 'Front', quarter: 'Angle', side: 'Side', back: 'Back' }
const TRACK_NAMES = { ready: 'Ready', lift: 'Lift', lower: 'Lower', hold: 'Hold', top: '', bottom: '', depth: '' }
const here = new URL('.', import.meta.url).href

/** The full guide for one exercise: a 3D lifter, named muscles, steps, mistakes and sources. `mode` can start it in "muscles". */
export function FormGuide({ id, mode, back }) {
  const host = useRef(null)
  const ui = useRef({})
  const viewer = useRef(null)
  const latest = useRef({})
  const [content, setContent] = useState(null)
  const [progress, setProgress] = useState(0)
  const [ready, setReady] = useState(false)
  const [failed, setFailed] = useState(null)
  const [state, setState] = useState({ view: null, playing: false, muscles: false, guides: false, speed: 1, phase: null })
  const [mistake, setMistake] = useState(null)
  const [showing, setShowing] = useState('mistake')
  const [info, setInfo] = useState(null)
  const [step, setStep] = useState(null)
  latest.current = { info, muscles: state.muscles }
  if (viewer.current?.overlay) viewer.current.overlay.floor = info ? 92 : 10

  useEffect(() => {
    const v = new FormViewer(host.current)
    viewer.current = v
    window.formViewer = v
    let gone = false
    const text = fetch(`${here}content/${id}.json`).then(r => {
      if (!r.ok) throw new Error(`No guide for ${id}`)
      return r.json()
    })
    text.then(c => !gone && setContent(c)).catch(error => !gone && setFailed(error))
    Promise.all([text, v.load(id, setProgress)]).then(([c]) => {
      if (gone) return
      v.setTargets(['main', 'support'].flatMap(kind => c.muscles[kind].map(([key, level]) => ({ id: key, level, main: kind === 'main' }))))
      let last = null
      v.on((_, frame) => {
        draw(v)
        const phase = v.phase()[0]
        if (frame && phase === last) return
        last = phase
        setState({ view: v.view, playing: v.playing, muscles: v.muscle.target > 0, guides: v.showGuides, speed: v.speed, phase })
      })
      v.onTap = (x, y) => tap(x, y, c)
      v.onName = key => name(key, c)
      setReady(true)
      if (mode === 'muscles') v.setMuscles(true)
      v.play(!matchMedia('(prefers-reduced-motion: reduce)').matches)
    }).catch(error => {
      console.error(error)
      if (!gone) setFailed(error)
    })
    return () => { gone = true; v.dispose() }
  }, [id])

  const v = () => viewer.current
  const draw = v => {
    const { track, fill, knob } = ui.current
    const at = (v.time / v.duration) * 100
    track?.setAttribute('aria-valuenow', Math.round(at))
    if (fill) fill.style.width = `${at}%`
    if (knob) knob.style.left = `${at}%`
  }

  // Muscles

  const describe = (key, c) => {
    const main = c.muscles.main.find(m => m[0] === key)
    const row = main || c.muscles.support.find(m => m[0] === key)
    const [title, latin, general] = MUSCLES[key]
    return { key, title, latin, kind: main ? 'Main muscle' : row ? 'Supporting' : 'Not a target here', main: Boolean(main), text: row ? row[2] : general }
  }
  const name = (key, c) => {
    if (latest.current.info?.key === key) { v().choose(null); setInfo(null); return }
    haptic()
    if (v().targets.find(t => t.id === key)?.hidden) v().showMuscle(key)
    v().choose(key)
    setInfo(describe(key, c))
  }
  const tap = (x, y, c) => {
    if (!latest.current.muscles) { setStep(null); v().play(); return }
    const hit = v().pick(x, y)
    if (hit?.target) name(hit.target.id, c)
    else if (hit?.part) {
      haptic()
      v().choose(null, hit.part)
      setInfo({ ...describe(hit.part, c), key: `part:${hit.part}` })
    } else if (latest.current.info) { v().choose(null); setInfo(null) }
    else v().play()
  }
  const findMuscle = key => {
    if (mistake) clear()
    v().setGuides(false)
    v().setMuscles(true)
    if (info?.key !== key) v().showMuscle(key)
    name(key, content)
    toStage()
  }
  const toggleMuscles = () => {
    haptic()
    if (mistake) clear()
    setInfo(null)
    if (!state.muscles) v().setGuides(false)
    v().setMuscles(!state.muscles)
  }
  const toggleGuides = () => {
    haptic()
    setInfo(null)
    if (!state.guides) v().setMuscles(false)
    v().setGuides(!state.guides)
  }

  // Steps and mistakes

  const toStage = () => host.current?.closest('.fg-stage')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  const clear = () => { setMistake(null); v().setTake('good') }
  const goTo = i => {
    haptic()
    clear()
    setStep(i)
    v().setView(moments[i].view)
    v().play(false)
    glide(v(), moments[i].at)
    toStage()
  }
  const pickMistake = m => {
    haptic()
    if (mistake?.id === m.id) {
      clear()
      v().setGuides(false)
      return
    }
    const where = v().motion.header.mistakes[m.id]
    if (!where) return
    setStep(null)
    setInfo(null)
    setMistake(m)
    setShowing('mistake')
    v().setMuscles(false)
    v().setTake(m.id)
    v().setView(where.view)
    v().setGuides(true)
    v().seek(Math.max(0, where.at - 1.4))
    v().play(true)
    toStage()
  }
  const compare = which => {
    setShowing(which)
    v().setTake(which === 'mistake' ? mistake.id : 'good')
  }

  const header = ready ? v().motion.header : null
  const phases = header?.phases || []
  const duration = header?.duration || 1
  const moments = content && ready ? plan(content.steps, phases, header.first) : []
  const scrub = e => {
    const rect = e.currentTarget.getBoundingClientRect()
    v().seek(Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 0.999) * duration)
  }
  const onTrack = {
    onPointerDown: e => { e.currentTarget.setPointerCapture(e.pointerId); setStep(null); v().play(false); scrub(e) },
    onPointerMove: e => e.buttons && scrub(e),
    onKeyDown: e => { const d = { ArrowRight: 0.1, ArrowLeft: -0.1 }[e.key]; if (d) { v().play(false); v().seek(v().time + d) } },
  }

  const [title, cue] = content?.captions[state.phase] || ['', '']
  const activeStep = step ?? (mistake || !content ? -1 : content.steps.findIndex(s => s.phase === state.phase))
  const wrong = mistake && showing === 'mistake'
  const views = header ? header.order.map(key => [key, header.labels?.[key] || VIEW_NAMES[key]]) : Object.entries(VIEW_NAMES)
  const numbers = header?.numbers.length ? header.numbers : content?.numbers || []

  return html`<main class="fg">
    <header class="fg-head">
      ${back ? html`<${back.href ? 'a' : 'button'} class="back press" href=${back.href} onClick=${back.onClick}><${Icon} n="chevL" s=${22} w=${2.6} />${back.label}<//>` : null}
      <div class="eyebrow">${content?.kicker || '\u00a0'}</div>
      <h1 class="title">${content?.name || '\u00a0'}</h1>
    </header>

    <div class="fg-live">
    <section class="fg-stage">
      <div class="fg-canvas" ref=${host}>
        ${!ready && html`<div class="fg-load">
          ${failed ? html`<p>${navigator.onLine === false ? html`This guide is not saved on your phone yet.<br />Open it once with a connection.` : html`The 3D view could not start.<br />The steps below still apply.`}</p>`
            : html`<div class="fg-bar"><i style=${`width:${Math.round(progress * 100)}%`} /></div><p>Loading your lifter</p>`}
        </div>`}
        ${ready && html`
          <div class=${`fg-caption ${wrong ? 'wrong' : ''}`} key=${wrong ? mistake.id : state.muscles ? 'muscles' : state.phase}>
            <b>${wrong ? mistake.title : state.muscles ? 'Muscles' : title}</b>
            <span>${wrong ? 'Common mistake' : state.muscles ? 'Tap one to see what it does.' : cue}</span>
          </div>
          <div class="fg-tools">
            <button class=${`fg-tool press ${state.muscles ? 'on' : ''}`} aria-pressed=${state.muscles} onClick=${toggleMuscles}>Muscles</button>
            <button class=${`fg-tool press ${state.guides ? 'on' : ''}`} aria-pressed=${state.guides} onClick=${toggleGuides}>Guides</button>
          </div>
          ${info && state.muscles ? html`<div class=${`fg-info ${info.main ? 'main' : ''}`} key=${info.key} role="status">
            <div><b>${info.title}</b><em>${info.kind}</em></div>
            ${info.latin !== info.title ? html`<i>${info.latin}</i>` : null}
            <p>${info.text}</p>
          </div>` : null}`}
      </div>

      <div class=${`fg-controls ${ready ? '' : 'waiting'}`}>
        <div class="fg-transport">
          <button class="fg-play press" onClick=${() => { setStep(null); v().play() }} aria-label=${state.playing ? 'Pause' : 'Play'}>
            <${Icon} n=${state.playing ? 'pause' : 'play'} s=${20} />
          </button>
          <div class="fg-track" role="slider" aria-label="Position in the rep" aria-valuemin="0" aria-valuemax="100" tabindex="0" ref=${el => { ui.current.track = el }} ...${onTrack}>
            <div class="fg-rail"><i ref=${el => { ui.current.fill = el }} /></div>
            ${phases.slice(1).map(([key, start]) => html`<em key=${key} style=${`left:${(start / duration) * 100}%`} />`)}
            <div class="fg-knob" ref=${el => { ui.current.knob = el }} />
            ${phases.map(([key, a, b]) => html`<span key=${key} class=${key === state.phase ? 'on' : ''} style=${`left:${((a + b) / 2 / duration) * 100}%`}>${trackName(key, content)}</span>`)}
          </div>
          <button class="fg-speed press" onClick=${() => v().setSpeed(state.speed === 1 ? 0.35 : 1)} aria-label="Playback speed">${state.speed === 1 ? '1×' : 'Slow'}</button>
        </div>
        ${mistake ? html`<${Seg} items=${[['mistake', mistake.title], ['good', 'Correct form']]} value=${showing} onChange=${compare} />`
          : html`<${Seg} items=${views} value=${state.view} onChange=${key => v().setView(key)} />`}
      </div>
    </section>

    ${content ? html`<div class="fg-body">
      <section>
        <div class="section-title"><h2>How to do it</h2></div>
        <ol class="fg-steps">${content.steps.map((s, i) => html`<li key=${s.title} class=${i === activeStep ? 'on' : ''}>
          <button class="press" onClick=${() => ready && goTo(i)}>
            <span class="fg-no">${i + 1}</span>
            <span><b>${s.title}</b><p>${s.text}</p></span>
          </button></li>`)}</ol>
      </section>

      <section>
        <div class="section-title"><h2>Muscles worked</h2><span>Tap to find it</span></div>
        <div class="card flush fg-muscles">
          ${['main', 'support'].map(kind => html`
            <div class="label" key=${kind}>${kind === 'main' ? 'Main' : 'Supporting'}</div>
            ${content.muscles[kind].map(([key, , does]) => html`<button key=${key} class=${`fg-muscle ${kind} ${info?.key === key ? 'on' : ''}`} onClick=${() => ready && findMuscle(key)}>
              <i /><span><b>${MUSCLES[key][0]}</b><span>${does}</span></span></button>`)}`)}
        </div>
        <p class="fg-note">${content.muscles.note}</p>
      </section>

      <section>
        <div class="section-title"><h2>Common mistakes</h2><span>Tap to see it</span></div>
        <div class="fg-mistakes">${content.mistakes.map(m => html`<button key=${m.id} class=${`card press ${mistake?.id === m.id ? 'on' : ''}`} onClick=${() => ready && pickMistake(m)}>
          <b>${m.title}</b><p>${m.why}</p><p class="fg-fix"><em>Fix</em>${m.fix}</p>
        </button>`)}</div>
      </section>
    </div>` : null}
    </div>

    ${content ? html`<div class="fg-body fg-more">
      <section>
        <div class="section-title"><h2>The numbers</h2></div>
        <div class="card flush stat-row fg-numbers">${numbers.map(([value, what]) => html`<div key=${what}><b>${value}</b><span>${what}</span></div>`)}</div>
        ${content.numbersNote ? html`<p class="fg-note">${content.numbersNote}</p>` : null}
      </section>

      <section>
        <div class="section-title"><h2>Sources</h2></div>
        <div class="card flush">${content.sources.map(([name, href, what]) => html`<a key=${href} class="fg-source" href=${href} target="_blank" rel="noopener">
          <span><b>${name}</b><span>${what}</span></span><${Icon} n="up" s=${14} w=${2.2} /></a>`)}</div>
        <p class="fg-note">General technique guidance, not medical advice. Stop if something hurts, and see a professional about any injury. The muscle glow shows which muscles work and roughly when; it is not a measurement. The lifter is built from MakeHuman's public-domain (CC0) model.</p>
      </section>
    </div>` : null}
  </main>`
}

/** The moment and camera angle that show each step, spread out when several share a phase. A step can name its own: `at` is how far into the phase. */
function plan(steps, phases, first) {
  const seen = {}
  return steps.map(s => {
    const [key, a, b] = phases.find(([key]) => key === s.phase) || phases[0]
    const total = steps.filter(o => o.phase === s.phase).length
    const k = (seen[s.phase] = (seen[s.phase] || 0) + 1)
    const still = key === 'ready' || key === 'brace'          // getting set up: show him from a few sides
    const view = s.view || (still ? ['quarter', 'front', 'side'][(k - 1) % 3] : first || 'quarter')
    return { at: s.phase || still ? a + (b - a) * (s.at ?? (k - 0.5) / total) : 0, view }
  })
}

function trackName(key, content) {
  if (key in TRACK_NAMES) return TRACK_NAMES[key]
  const title = content?.captions[key]?.[0] || ''
  return title.length > 10 ? title.split(' ')[0] : title
}

/** Moves smoothly to a moment in the rep instead of jumping. */
function glide(viewer, to) {
  const from = viewer.time
  const start = performance.now()
  const length = Math.min(900, 250 + Math.abs(to - from) * 260)
  const tick = now => {
    if (viewer.playing || viewer.disposed) return
    const k = Math.min((now - start) / length, 1)
    viewer.seek(from + (to - from) * (k * k * (3 - 2 * k)))
    if (k < 1) requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
}
