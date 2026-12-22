import { html, useEffect, useRef, useState } from '../js/vendor/preact-htm.js'
import { Icon, Seg } from '../js/ui.js'
import { FormViewer } from './viewer.js'

const VIEWS = [['front', 'Front'], ['quarter', 'Angle'], ['side', 'Side'], ['back', 'Back']]

export function FormGuide({ content, back }) {
  const host = useRef(null)
  const ui = useRef({})
  const viewer = useRef(null)
  const [progress, setProgress] = useState(0)
  const [ready, setReady] = useState(false)
  const [failed, setFailed] = useState(null)
  const [state, setState] = useState({ view: 'quarter', playing: false, muscles: false, guides: false, speed: 1, phase: 'brace' })
  const [mistake, setMistake] = useState(null)
  const [showing, setShowing] = useState('mistake')
  const [focus, setFocus] = useState(null)
  const [step, setStep] = useState(null)

  const levels = only => {
    const all = [...content.muscles.main, ...content.muscles.support]
    return all.filter(([id]) => !only || id === only).map(([id, , level]) => [id, only ? 1 : level])
  }

  useEffect(() => {
    const v = new FormViewer(host.current)
    viewer.current = v
    window.formViewer = v
    v.onTap = () => { setStep(null); v.play() }
    v.load(content.animation, setProgress).then(() => {
      v.setMuscleLevels(levels(null))
      let last = ''
      v.on((_, frame) => {
        draw(v)
        if (frame) {
          const phase = v.phase()[0]
          if (phase !== last) {
            last = phase
            setState(s => ({ ...s, phase }))
          }
          return
        }
        setState({ view: v.view, playing: v.playing, muscles: v.muscle.target > 0, guides: v.guides, speed: v.speed, phase: v.phase()[0] })
      })
      setReady(true)
      v.play(!matchMedia('(prefers-reduced-motion: reduce)').matches)
      draw(v)
    }).catch(error => {
      console.error(error)
      setFailed(error)
    })
    return () => v.dispose()
  }, [])

  const draw = v => {
    const { track, fill, knob, knee, torso, depth, marks } = ui.current
    const at = `${(v.time / v.duration) * 100}%`
    if (track) track.setAttribute('aria-valuenow', Math.round((v.time / v.duration) * 100))
    if (fill) fill.style.width = at
    if (knob) knob.style.left = at
    if (v.guides && v.points) {
      const bent = v.metric('knee') > 60
      const below = v.points.hip.y < v.points.knee.y + 0.004
      if (v.sideOn) {
        place(knee, v.project(v.points.knee), v, `Knee ${Math.round(v.metric('knee'))}°`, v.faces)
        place(torso, v.project(v.points.elbow), v, `Torso ${Math.round(v.metric('trunk'))}°`, -v.faces)
        place(depth, v.project(v.points.hip), v, below ? 'Below parallel' : '', -v.faces, 30)
      } else {
        place(knee, v.project(v.points.knee), v, !bent ? '' : v.caving ? 'Knees inside toes' : 'Knees over toes')
        place(torso, v.project(v.points.neck), v, '')
        place(depth, v.project(v.points.hip), v, '')
      }
      knee?.classList.toggle('hit', !v.sideOn && !v.caving)
      knee?.classList.toggle('miss', !v.sideOn && v.caving)
      depth?.classList.toggle('hit', below)
    }
    if (marks) {
      const names = marks.dataset.bones ? marks.dataset.bones.split(',') : []
      const on = v.take !== 'good' && v.metric('depth') > 0.3
      ;[...marks.children].forEach((ring, i) => {
        ring.hidden = !on || !names[i]
        if (!ring.hidden) {
          const p = v.project(names[i])
          ring.style.transform = `translate(${p.x}px, ${p.y}px)`
        }
      })
    }
  }

  const v = () => viewer.current
  const clear = () => { setMistake(null); v().setTake('good') }

  const goTo = (s, i) => {
    clear()
    setStep(i)
    v().setView(s.view)
    v().play(false)
    glide(v(), s.at)
  }
  const pickMistake = m => {
    if (mistake?.id === m.id) {
      clear()
      v().setGuides(false)
      return
    }
    setStep(null)
    setMistake(m)
    setShowing('mistake')
    if (state.muscles) v().setMuscles(false)
    v().setTake(m.id)
    v().setView(m.view)
    v().setGuides(true)
    v().seek(m.from)
    v().play(true)
    document.querySelector('.fg-stage')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }
  const compare = which => {
    setShowing(which)
    v().setTake(which === 'mistake' ? mistake.id : 'good')
  }
  const pickMuscle = ([id, , , view]) => {
    const next = focus === id ? null : id
    setFocus(next)
    if (mistake) clear()
    v().setMuscleLevels(levels(next))
    v().setMuscles(true)
    if (next) v().setView(view)
  }
  const toggleMuscles = () => {
    setFocus(null)
    v().setMuscleLevels(levels(null))
    v().setMuscles(!state.muscles)
  }
  const togglePlay = () => {
    setStep(null)
    v().play()
  }

  const phases = v()?.phases || []
  const duration = v()?.duration || 1
  const scrub = e => {
    const rect = e.currentTarget.getBoundingClientRect()
    v().seek(Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 0.999) * duration)
  }
  const [title, cue] = content.captions[state.phase] || ['', '']
  const activeStep = step ?? (mistake ? -1 : content.steps.findIndex(s => s.phase === state.phase))
  const wrong = mistake && showing === 'mistake'

  return html`<main class="fg">
    <header class="fg-head">
      ${back ? html`<a class="back press" href=${back.href}><${Icon} n="chevL" s=${22} w=${2.6} />${back.label}</a>` : null}
      <div class="eyebrow">${content.kicker}</div>
      <h1 class="title">${content.name}</h1>
    </header>

    <div class="fg-live">
    <section class="fg-stage">
      <div class="fg-canvas" ref=${host}>
        ${!ready && html`<div class="fg-load">
          ${failed ? html`<p>The 3D view could not start on this device.<br />The steps below still apply.</p>`
            : html`<div class="fg-bar"><i style=${`width:${Math.round(progress * 100)}%`} /></div><p>Loading your lifter</p>`}
        </div>`}
        ${ready && html`
          <div class=${`fg-caption ${wrong ? 'wrong' : ''}`} key=${wrong ? mistake.id : state.phase}>
            <b>${wrong ? mistake.title : title}</b>
            <span>${wrong ? 'Common mistake' : cue}</span>
          </div>
          <div class="fg-tools">
            <button class=${`fg-tool press ${state.muscles ? 'on' : ''}`} aria-pressed=${state.muscles} onClick=${toggleMuscles}>Muscles</button>
            <button class=${`fg-tool press ${state.guides ? 'on' : ''}`} aria-pressed=${state.guides} onClick=${() => v().setGuides(!state.guides)}>Guides</button>
          </div>
          <div class=${`fg-labels ${state.guides ? '' : 'off'}`}>
            <span ref=${el => { ui.current.knee = el }} /><span ref=${el => { ui.current.torso = el }} /><span ref=${el => { ui.current.depth = el }} />
          </div>
          <div class="fg-marks" ref=${el => { ui.current.marks = el }} data-bones=${wrong ? mistake.mark.join(',') : ''}><i hidden /><i hidden /></div>`}
      </div>

      <div class=${`fg-controls ${ready ? '' : 'waiting'}`}>
        <div class="fg-transport">
          <button class="fg-play press" onClick=${togglePlay} aria-label=${state.playing ? 'Pause' : 'Play'}>
            <${Icon} n=${state.playing ? 'pause' : 'play'} s=${20} />
          </button>
          <div class="fg-track" role="slider" aria-label="Position in the rep" aria-valuemin="0" aria-valuemax="100" tabindex="0" ref=${el => { ui.current.track = el }}
            onPointerDown=${e => { e.currentTarget.setPointerCapture(e.pointerId); setStep(null); v().play(false); scrub(e) }}
            onPointerMove=${e => e.buttons && scrub(e)}
            onKeyDown=${e => { const d = { ArrowRight: 0.1, ArrowLeft: -0.1 }[e.key]; if (d) { v().play(false); v().seek(v().time + d) } }}>
            <div class="fg-rail"><i ref=${el => { ui.current.fill = el }} /></div>
            ${phases.slice(1).map(([name, start]) => html`<em key=${name} style=${`left:${(start / duration) * 100}%`} />`)}
            <div class="fg-knob" ref=${el => { ui.current.knob = el }} />
            ${phases.map(([name, a, b]) => html`<span key=${name} class=${name === state.phase ? 'on' : ''} style=${`left:${((a + b) / 2 / duration) * 100}%`}>${content.labels[name]}</span>`)}
          </div>
          <button class="fg-speed press" onClick=${() => v().setSpeed(state.speed === 1 ? 0.4 : 1)} aria-label="Playback speed">${state.speed === 1 ? '1×' : 'Slow'}</button>
        </div>
        ${mistake ? html`<${Seg} items=${[['mistake', mistake.title], ['good', 'Correct form']]} value=${showing} onChange=${compare} />`
          : html`<${Seg} items=${VIEWS} value=${state.view} onChange=${name => v().setView(name)} />`}
      </div>
    </section>

    <div class="fg-body">
      <section>
        <div class="section-title"><h2>How to do it</h2></div>
        <ol class="fg-steps">${content.steps.map((s, i) => html`<li key=${s.title} class=${i === activeStep ? 'on' : ''}>
          <button class="press" onClick=${() => goTo(s, i)}>
            <span class="fg-no">${i + 1}</span>
            <span><b>${s.title}</b><p>${s.text}</p></span>
          </button></li>`)}</ol>
      </section>

      <section>
        <div class="section-title"><h2>Common mistakes</h2><span>Tap to see it</span></div>
        <div class="fg-mistakes">${content.mistakes.map(m => html`<button key=${m.id} class=${`card press ${mistake?.id === m.id ? 'on' : ''}`} onClick=${() => pickMistake(m)}>
          <b>${m.title}</b><p>${m.why}</p><p class="fg-fix"><em>Fix</em>${m.fix}</p>
        </button>`)}</div>
      </section>

      <section>
        <div class="section-title"><h2>Muscles worked</h2><span>Tap to find it</span></div>
        <div class="card stack">
          <div class="label">Main</div>
          <div class="fg-muscles">${content.muscles.main.map(m => html`<button key=${m[0]} class=${`chip press ${focus === m[0] ? 'on' : ''}`} onClick=${() => pickMuscle(m)}>${m[1]}</button>`)}</div>
          <div class="label">Supporting</div>
          <div class="fg-muscles">${content.muscles.support.map(m => html`<button key=${m[0]} class=${`chip soft press ${focus === m[0] ? 'on' : ''}`} onClick=${() => pickMuscle(m)}>${m[1]}</button>`)}</div>
          <p class="small muted" style="margin:2px 0 0;line-height:1.5">${content.muscles.note}</p>
        </div>
      </section>

    </div>
    </div>

    <div class="fg-body fg-more">
      <section>
        <div class="section-title"><h2>The numbers</h2></div>
        <div class="card flush stat-row">${content.numbers.map(([value, label]) => html`<div key=${label}><b>${value}</b><span>${label}</span></div>`)}</div>
        <p class="small faint" style="margin:10px 2px 0;line-height:1.5">${content.numbersNote}</p>
      </section>

      <section>
        <div class="section-title"><h2>Sources</h2></div>
        <div class="card flush">${content.sources.map(([name, href, what]) => html`<a key=${href} class="fg-source" href=${href} target="_blank" rel="noopener">
          <span><b>${name}</b><span>${what}</span></span><${Icon} n="up" s=${14} w=${2.2} /></a>`)}</div>
        <p class="small faint" style="margin:10px 2px 0;line-height:1.5">General technique guidance, not medical advice. Stop if something hurts, and see a professional about any injury. The lifter is built from MakeHuman's public-domain (CC0) model.</p>
      </section>
    </div>
  </main>`
}

/** Side -1 puts the label to the left of the point, 1 to the right. */
function place(label, at, viewer, text, side = at.x < viewer.size.x * 0.5 ? -1 : 1, gap = 18) {
  if (!label) return
  if (label.textContent !== text) label.textContent = text
  const width = label.offsetWidth
  const x = Math.min(Math.max(side < 0 ? at.x - width - gap : at.x + gap, 8), viewer.size.x - width - 8)
  label.style.transform = `translate(${x}px, ${at.y - 12}px)`
}

/** Moves smoothly to a moment in the rep instead of jumping. */
function glide(viewer, to) {
  const from = viewer.time
  const start = performance.now()
  const length = Math.min(900, 250 + Math.abs(to - from) * 260)
  const tick = now => {
    if (viewer.playing) return
    const k = Math.min((now - start) / length, 1)
    viewer.seek(from + (to - from) * (k * k * (3 - 2 * k)))
    if (k < 1) requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
}
