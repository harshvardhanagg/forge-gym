import {
  ACESFilmicToneMapping, CanvasTexture, CircleGeometry, DirectionalLight, DoubleSide, HemisphereLight, LinearFilter, MathUtils, Mesh,
  MeshPhysicalMaterial, MeshStandardMaterial, NoColorSpace, OrbitControls, PCFShadowMap, PMREMGenerator, PerspectiveCamera, Quaternion,
  Raycaster, RoomEnvironment, SRGBColorSpace, Scene, TextureLoader, Vector2, Vector3, WebGLRenderer,
} from '../js/vendor/three.js'
import { Anatomy, MUSCLES, pickMuscle } from './anatomy.js'
import { Gear, sharedFocus } from './gear.js'
import { PARTS, bodyMaterial, clothMaterial } from './materials.js'
import { buildSkeleton, fetchBin, skinned } from './model.js'
import { Motion } from './motion.js'
import { Overlay } from './overlay.js'

const VIEWS = {
  front: { azimuth: 0, polar: 84 },
  quarter: { azimuth: 38, polar: 80 },
  side: { azimuth: 90, polar: 87 },
  back: { azimuth: 180, polar: 82 },
}
const TEXTURES = ['skin', 'relief', 'relief-skin', 'muscles', 'muscle-id', 'shoes', 'hair', 'eyes', 'brows', 'lashes']
const FOV = 27
const NEAREST = 1.5
const DEG = Math.PI / 180
const ROUND = 2 * Math.PI
const ease = x => (x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x))

/** Joints the cutaway keeps in view, with how wide a window each one needs. */
const WINDOWS = [
  ['head', 0.17], ['spine01', 0.25], ['spine03', 0.21], ['root', 0.23],
  ...['L', 'R'].flatMap(s => [[`lowerarm01.${s}`, 0.15], [`wrist.${s}`, 0.14], [`lowerleg01.${s}`, 0.17], [`foot.${s}`, 0.15]]),
]

/** Keeps downloaded files for the life of the page, so opening another exercise only fetches its motion. */
const files = new Map()
const once = (url, get) => {
  if (!files.has(url)) files.set(url, get(url).catch(error => { files.delete(url); throw error }))
  return files.get(url)
}

export class FormViewer {
  constructor(host, base = new URL('./data/', import.meta.url).href) {
    this.host = host
    this.base = base
    this.time = 0
    this.speed = 1
    this.playing = false
    this.take = 'good'
    this.blend = null
    this.listeners = new Set()
    this.muscle = { value: 0, target: 0 }
    this.showGuides = false
    this.levels = new Float32Array(PARTS)
    this.targets = []
    this.owner = {}
    this.chosen = null
    this.blinkAt = 1.2
    this.frame = this.frame.bind(this)
  }

  async load(id, onProgress = () => {}) {
    const loader = new TextureLoader()
    const total = TEXTURES.length + 2
    let done = 0
    const tick = promise => promise.then(value => { onProgress(++done / total); return value })
    const [human, move, ...images] = await Promise.all([
      tick(once(`${this.base}human.bin`, fetchBin)),
      tick(once(`${this.base}moves/${id}.bin`, fetchBin)),
      ...TEXTURES.map(n => tick(once(`${this.base}${n}.webp`, url => loader.loadAsync(url)))),
    ])
    if (this.disposed) return
    if (!this.renderer) {
      this.textures = Object.fromEntries(TEXTURES.map((n, i) => [n, images[i].clone()]))
      this.setupStage()
      this.setupHuman(human)
      this.observer = new ResizeObserver(() => this.resize())
      this.observer.observe(this.host)
    }
    this.setMove(new Motion(move))
    if (!this.raf) {
      this.last = performance.now()
      this.raf = requestAnimationFrame(this.frame)
    }
  }

  setMove(motion) {
    this.motion = motion
    this.duration = motion.header.duration
    this.phases = motion.header.phases
    this.take = 'good'
    this.blend = null
    this.time = 0
    motion.settle(this.rig.bones)
    this.gear?.dispose()
    this.gear = new Gear(motion.header.gear, this.focus)
    this.scene.add(this.gear.root)
    this.fitPoints = motion.header.fit.map(p => new Vector3(...p))
    this.resize()
    this.apply(0)
    this.setView(motion.header.first || 'quarter', true)
    this.renderer.compile(this.scene, this.camera)
  }

  // Stage

  setupStage() {
    const renderer = new WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2))
    renderer.toneMapping = ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.12
    renderer.shadowMap.enabled = true
    renderer.shadowMap.type = PCFShadowMap
    this.host.prepend(renderer.domElement)
    this.renderer = renderer

    const scene = new Scene()
    const pmrem = new PMREMGenerator(renderer)
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.05).texture
    scene.environmentIntensity = 0.22
    pmrem.dispose()

    const key = new DirectionalLight('#fff1df', 3.1)
    key.position.set(2.4, 4.2, 2.6)
    key.castShadow = true
    key.shadow.mapSize.set(2048, 2048)
    Object.assign(key.shadow.camera, { left: -1.9, right: 1.9, top: 2.1, bottom: -1.6, near: 0.5, far: 10 })
    key.shadow.bias = -0.0004
    key.shadow.normalBias = 0.014
    key.shadow.radius = 5
    key.target.position.set(0, 0.8, 0)
    const rim = new DirectionalLight('#f3efe6', 1.9)
    rim.position.set(-2.8, 2.6, -3)
    const kick = new DirectionalLight('#ffd9ad', 0.8)
    kick.position.set(-3, 1.2, 2.2)
    scene.add(key, key.target, rim, kick, new HemisphereLight('#d9d5cb', '#2a2823', 0.55))
    this.lights = { key, rim, kick }

    const floor = new Mesh(new CircleGeometry(2.5, 96), new MeshStandardMaterial({
      map: platformTexture(), color: '#a89c8c', roughness: 0.74, metalness: 0, transparent: true, envMapIntensity: 0.5,
    }))
    floor.rotation.x = -Math.PI / 2
    floor.receiveShadow = true
    floor.renderOrder = -2
    scene.add(floor)

    this.scene = scene
    this.camera = new PerspectiveCamera(FOV, 1, 0.1, 40)
    this.home = { target: new Vector3(0, 0.96, 0.03), distance: 4.5 }
    this.focus = sharedFocus()
    const controls = new OrbitControls(this.camera, renderer.domElement)
    Object.assign(controls, {
      enableDamping: true, dampingFactor: 0.08, minDistance: NEAREST, maxDistance: 7.5, zoomToCursor: true,
      minPolarAngle: 12 * DEG, maxPolarAngle: 91 * DEG, rotateSpeed: 0.75,
    })
    this.controls = controls
    this.overlay = new Overlay(this.host, id => this.onName?.(id))
    this.setupTouch(renderer.domElement)
  }

  /** Dragging sideways turns the lifter, swiping up or down scrolls the page, and a tap names a muscle or plays and pauses. */
  setupTouch(canvas) {
    let press = null
    const release = () => {
      this.turnedFrom = null
      if (!this.view && !this.tween) return
      this.view = this.tween = null
      this.emit()
    }
    canvas.style.touchAction = 'pan-y'
    canvas.addEventListener('pointerdown', e => {
      press = e.isPrimary ? { x: e.clientX, y: e.clientY, at: e.timeStamp, view: this.view, from: this.tween?.to || this.spherical() } : null
      if (!press) release()
    })
    canvas.addEventListener('pointermove', e => {
      if (!press || press.moved) return
      const across = Math.abs(e.clientX - press.x)
      const along = Math.abs(e.clientY - press.y)
      press.moved = (across > 6 && across > along) || along > 24
      if (press.moved) release()
    })
    canvas.addEventListener('pointerup', e => {
      if (press && !press.moved && e.timeStamp - press.at < 350) {
        const box = canvas.getBoundingClientRect()
        this.onTap?.(e.clientX - box.left, e.clientY - box.top)
      }
      press = null
    })
    // The browser took the touch for scrolling, so undo the little turn it caused.
    canvas.addEventListener('pointercancel', () => {
      if (!press) return
      this.view = press.view
      this.tween = { from: this.spherical(), to: press.from, start: performance.now(), length: 400 }
      press = null
      this.emit()
    })
    canvas.addEventListener('wheel', release, { passive: true })
  }

  // Lifter

  setupHuman(file) {
    const t = this.textures
    for (const name of ['skin', 'shoes', 'hair', 'eyes', 'brows', 'lashes']) t[name].colorSpace = SRGBColorSpace
    for (const name of ['relief', 'relief-skin', 'muscles', 'muscle-id']) t[name].colorSpace = NoColorSpace
    t['muscle-id'].generateMipmaps = false
    t['muscle-id'].minFilter = t['muscle-id'].magFilter = 1003
    for (const name in t) {
      t[name].anisotropy = 8
      t[name].needsUpdate = true
    }

    const shared = {
      uWipe: { value: 0 }, uBreath: { value: 0 }, uLevels: { value: this.levels }, uPicked: { value: 0 }, uGlow: { value: 0 },
      tMuscles: { value: t.muscles }, tMuscleId: { value: t['muscle-id'] }, tSkinRelief: { value: t['relief-skin'] },
    }
    this.shared = shared
    const rig = buildSkeleton(file.header)
    rig.byName = Object.fromEntries(rig.bones.map(b => [b.name, b]))
    this.rig = rig
    this.bone = rig.byName
    this.scene.add(rig.root)

    const skin = bodyMaterial(t, shared)
    const parts = {
      body: skin, under: skin, shorts: clothMaterial(shared),
      shoes: new MeshStandardMaterial({ map: t.shoes, roughness: 0.8 }),
      hair: new MeshStandardMaterial({ map: t.hair, roughness: 0.72, alphaTest: 0.42, side: DoubleSide, alphaToCoverage: true }),
      eyes: new MeshPhysicalMaterial({ map: t.eyes, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.06 }),
      brows: new MeshStandardMaterial({ map: t.brows, roughness: 0.9, transparent: true, depthWrite: false }),
      lashes: new MeshStandardMaterial({ map: t.lashes, roughness: 0.9, transparent: true, depthWrite: false, side: DoubleSide }),
    }
    this.parts = {}
    for (const [name, material] of Object.entries(parts)) {
      const mesh = skinned(file, name, material, rig)
      if (['brows', 'lashes', 'eyes'].includes(name)) mesh.castShadow = false
      this.parts[name] = mesh
      this.scene.add(mesh)
    }
    this.parts.under.visible = false
    this.anatomy = new Anatomy(file.header.muscles, rig)
  }

  // Controls used by the page

  play(on = !this.playing) { this.playing = on; this.last = performance.now(); this.emit() }
  seek(time) { this.time = MathUtils.clamp(time, 0, this.duration); this.apply(this.time); this.emit() }
  setSpeed(speed) { this.speed = speed; this.emit() }
  setGuides(on) { this.showGuides = on; this.emit() }

  /** Turns to the main muscles if they are hidden from here, and back again afterwards unless the camera was moved by hand. */
  setMuscles(on) {
    if (on === this.muscle.target > 0) return
    this.muscle.target = on ? 1 : 0
    if (on) {
      const main = this.targets.filter(t => t.main)
      const best = this.bestAngle(main)
      if (this.seen(main, this.camera.position) < best.score * 0.4) {
        this.turnedFrom = this.view
        this.turnTo(best, 1)
      }
    } else {
      this.choose(null)
      if (this.turnedFrom && !this.view) this.setView(this.turnedFrom)
      this.turnedFrom = null
    }
    this.emit()
  }

  setTake(name) {
    if (name === this.take || !this.motion.takes[name]) return
    this.blend = { from: this.take, start: performance.now() }
    this.take = name
    this.emit()
  }

  viewAngles(name) { return { ...VIEWS[name], ...this.motion.header.views?.[name] } }

  setView(name, instant = false) {
    const view = typeof name === 'string' ? this.viewAngles(name) : name
    this.view = typeof name === 'string' ? name : null
    const to = { azimuth: view.azimuth * DEG, polar: view.polar * DEG }
    Object.assign(to, this.fit(to, view.zoom || 1))
    this.home = { target: to.target.clone(), distance: to.distance }
    this.glideTo(to, instant)
  }

  glideTo(to, instant = false) {
    const now = this.spherical()
    const turn = ((to.azimuth - now.azimuth + Math.PI) % ROUND + ROUND) % ROUND - Math.PI
    const goal = { ...to, azimuth: now.azimuth + turn }
    if (instant) this.place(goal)
    else this.tween = { from: now, to: goal, start: performance.now(), length: 900 }
    this.emit()
  }

  // Muscles

  /** The muscles this exercise trains: [{ id, level, main }]. Ids are groups ("quads") or single parts ("upperChest"). */
  setTargets(list) {
    this.overlay.resetNames()
    this.targets = list.map(t => {
      const parts = this.anatomy.parts(t.id)
      return { ...t, name: MUSCLES[t.id][0], parts, spots: parts.flatMap(p => this.anatomy.spots[p]) }
    })
    this.owner = {}
    for (const t of this.targets) for (const p of t.parts) if (!this.owner[p] || t.parts.length === 1) this.owner[p] = t
    this.choose(null)
  }

  /** Singles out one muscle, by target id or by the part that was tapped. */
  choose(id, part = null) {
    this.chosen = id
    for (const t of this.targets) {
      t.chosen = t.id === id
      t.dimmed = Boolean(id || part) && !t.chosen
    }
    if (this.shared) this.shared.uPicked.value = part ? this.anatomy.ids.indexOf(part) : 0
    this.emit()
  }

  /** Turns the camera to the best angle for a muscle, if there is one. */
  showMuscle(id) {
    const target = this.targets.find(t => t.id === id)
    const best = target && this.bestAngle([target])
    if (best?.score > 0.02) this.turnTo(best, 1.12)
  }

  turnTo({ azimuth, polar }, zoom) {
    this.view = null
    this.glideTo({ azimuth, polar, ...this.fit({ azimuth, polar }, zoom) })
  }

  /** The angle that shows some muscles best, with a small preference for turning as little as possible. */
  bestAngle(targets) {
    const here = this.spherical()
    let best = null
    for (let i = 0; i < 24; i++) {
      for (const polar of [84, 64]) {
        const view = { azimuth: i * 15 * DEG, polar: polar * DEG }
        const eye = this.controls.target.clone().add(new Vector3().setFromSphericalCoords(5, view.polar, view.azimuth))
        const turn = Math.abs(((view.azimuth - here.azimuth + Math.PI) % ROUND + ROUND) % ROUND - Math.PI)
        const score = this.seen(targets, eye) * (1 - turn * 0.06 - (polar < 80 ? 0.12 : 0))
        if (!best || score > best.score) best = { ...view, score }
      }
    }
    return best
  }

  /** How well some muscles show from a place; 0 when all of them are hidden. Each counts, however small it is. */
  seen(targets, eye) {
    const joints = this.anatomy.joints()
    return targets.reduce((sum, t) => sum + Math.sqrt(t.spots.reduce((s, spot) => s + this.anatomy.visible(this.anatomy.locate(spot), eye, joints) * (0.3 + spot.size * 12), 0)), 0)
  }

  /** The muscle under a point on screen: { part, target }, with nulls for bare skin, or null when it misses the body. */
  pick(x, y) {
    if (!this.idMap) {
      const { image } = this.textures['muscle-id']
      const c = document.createElement('canvas')
      c.width = c.height = image.width
      const g = c.getContext('2d', { willReadFrequently: true })
      g.drawImage(image, 0, 0)
      this.idMap = g.getImageData(0, 0, c.width, c.height)
    }
    const caster = new Raycaster()
    caster.setFromCamera(new Vector2((x / this.size.x) * 2 - 1, 1 - (y / this.size.y) * 2), this.camera)
    this.rig.skeleton.update()
    const hits = [this.parts.body, this.parts.under].map(m => pickMuscle(m, caster.ray, this.idMap)).filter(Boolean).sort((p, q) => p.t - q.t)
    if (!hits.length) return null
    const part = hits[0].id ? this.anatomy.ids[hits[0].id] : null
    return { part, target: (part && this.owner[part]) || null }
  }

  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn) }
  emit() { this.listeners.forEach(fn => fn(this)) }

  phase() {
    return this.phases.find(([, a, b]) => this.time >= a && this.time < b) || this.phases.at(-1)
  }

  metric(name) { return this.motion.metric(this.take, name, this.time) }

  dispose() {
    this.disposed = true
    cancelAnimationFrame(this.raf)
    this.observer?.disconnect()
    this.gear?.dispose()
    this.overlay?.dispose()
    this.controls?.dispose()
    if (!this.renderer) return
    Object.values(this.textures).forEach(t => t.dispose())
    Object.values(this.parts).forEach(m => { m.geometry.dispose(); m.material.dispose() })
    this.scene.environment?.dispose()
    this.renderer.dispose()
    this.renderer.forceContextLoss()
    this.renderer.domElement.remove()
  }

  // Frame loop

  frame(now) {
    this.raf = requestAnimationFrame(this.frame)
    const dt = Math.min((now - this.last) / 1000, 0.1)
    this.last = now
    if (this.playing) {
      this.time += dt * this.speed
      if (this.time >= this.duration) this.time -= this.duration
    }
    this.apply(this.time, now)

    const step = dt / 0.9
    const { muscle } = this
    muscle.value = muscle.value < muscle.target ? Math.min(muscle.value + step, muscle.target) : Math.max(muscle.value - step, muscle.target)
    this.dress()

    if (this.tween) {
      const { from, to, start, length } = this.tween
      const k = ease((now - start) / length)
      const mix = key => MathUtils.lerp(from[key], to[key], k)
      this.place({ azimuth: mix('azimuth'), polar: mix('polar'), distance: mix('distance'), target: from.target.clone().lerp(to.target, k) })
      if (k >= 1) this.tween = null
    } else {
      // The closer you are, the further you can wander from the middle of the lifter.
      const { home, controls } = this
      controls.cursor.copy(home.target)
      controls.maxTargetRadius = 1.1 * MathUtils.clamp((home.distance - controls.getDistance()) / (home.distance - NEAREST), 0, 1)
      controls.update()
    }
    this.render(dt, now)
    if (this.playing) this.listeners.forEach(fn => fn(this, true))
  }

  /** Skin or muscle, depending on how far the change has got. */
  dress() {
    const { value } = this.muscle
    this.shared.uWipe.value = value
    this.parts.under.visible = value > 0
    this.parts.shorts.visible = value < 1
    this.lights.key.intensity = 3.1 * (1 - value * 0.42)
    this.lights.rim.intensity = 1.9 + value * 0.6
  }

  /** Draws the current moment. Also used on its own by the contact sheets. */
  render(dt = 0.016, now = performance.now()) {
    this.camera.updateMatrixWorld()
    WINDOWS.forEach(([name, r], i) => {
      const p = this.bone[name].getWorldPosition(new Vector3()).applyMatrix4(this.camera.matrixWorldInverse)
      this.focus.uFocus.value[i].set(p.x, p.y, p.z, r)
    })
    this.shared.uGlow.value = 0.6 + 0.4 * Math.sin(now / 260)
    this.heat(dt, now)
    this.renderer.render(this.scene, this.camera)
    this.overlay.clear()
    if (this.muscle.value > 0.6 && this.muscle.target) this.overlay.muscles(this, dt)
    else this.overlay.hideNames()
    if (this.showGuides) this.overlay.guides(this, dt)
    this.overlay.rings(this, now)
  }

  heat(dt, now) {
    if (!this.targets.length) return
    const effort = this.motion.metric(this.take, 'effort', this.time)
    const want = {}
    for (const t of this.targets) {
      const level = t.chosen ? (0.8 + 0.2 * effort) * (0.88 + 0.12 * Math.sin(now / 230))
        : t.level * (t.main ? 0.52 + 0.48 * effort : 0.7 + 0.3 * effort) * (t.dimmed ? 0.12 : 1)
      for (const p of t.parts) if (t.chosen || (this.owner[p] === t && !this.owner[p].chosen)) want[p] = t.chosen ? level : want[p] ?? level
    }
    this.anatomy.ids.forEach((id, i) => { this.levels[i] += ((want[id] || 0) - this.levels[i]) * Math.min(1, dt * 9) })
  }

  apply(time, now = performance.now()) {
    const { motion, rig, take } = this
    motion.pose(take, time, rig.bones)
    let from = null
    let amount = 0
    if (this.blend) {
      const k = ease((now - this.blend.start) / 450)
      if (k < 1) {
        from = this.blend.from
        amount = 1 - k
        motion.blend(from, time, rig.bones, amount)
      } else this.blend = null
    }
    for (const key of motion.header.tracks) {
      const group = this.gear.groups[key]
      if (group) motion.track(take, key, time, group.position, group.quaternion, from, amount)
    }
    this.shared.uBreath.value = motion.metric(take, 'breath', time)
    this.animateEyes(now / 1000)
    rig.root.updateMatrixWorld(true)
    this.gear.update(time, key => motion.metric(take, key, time))
  }

  animateEyes(seconds) {
    if (seconds > this.blinkAt + 0.16) this.blinkAt = seconds + 2.4 + Math.random() * 3.2
    const closing = Math.max(0, 1 - Math.abs(seconds - this.blinkAt - 0.08) / 0.08)
    const head = this.bone.head.getWorldQuaternion(new Quaternion())
    const forward = new Vector3(0, 0, 1).applyQuaternion(head)
    const upright = new Vector3(0, 1, 0).applyQuaternion(head).y
    const pitch = Math.asin(MathUtils.clamp(-forward.y, -1, 1))
    const look = upright > 0.35 ? MathUtils.clamp(-(pitch + 0.02), -0.40, 0.2) : 0
    for (const side of ['L', 'R']) {
      this.bone[`eye.${side}`].rotation.set(look, 0, 0)
      this.bone[`orbicularis03.${side}`].rotation.set(look * 0.45 + closing * 0.62, 0, 0)
      this.bone[`orbicularis04.${side}`].rotation.set(look * 0.2 - closing * 0.1, 0, 0)
    }
  }

  /**
   * A guide's reference to a place: [x, y, z], a joint name (with * for the near side), a point carried by a joint
   * or a piece of gear, or a point between two others.
   */
  point(ref, side = 'L') {
    if (Array.isArray(ref)) return new Vector3(side === 'R' ? -ref[0] : ref[0], ref[1], ref[2])
    if (typeof ref === 'string') return this.bone[ref.replace('*', side)].getWorldPosition(new Vector3())
    if (ref.mid) return this.point(ref.mid[0], side).lerp(this.point(ref.mid[1], side), ref.k ?? 0.5)
    if (ref.bone) {
      const bone = this.bone[ref.bone.replace('*', side)]
      const p = new Vector3(...ref.p)
      if (side === 'R') p.x *= -1
      if (!ref.world) p.applyQuaternion(bone.getWorldQuaternion(new Quaternion()))
      return p.add(bone.getWorldPosition(new Vector3()))
    }
    const group = this.gear.groups[ref.group.replace('*', side)]
    return new Vector3(...(ref.p || [0, 0, 0])).applyQuaternion(group.quaternion).add(group.position)
  }

  /** Screen position of a world point or joint, in CSS pixels. */
  project(point) {
    const v = typeof point === 'string' ? this.point(point) : point.clone()
    v.project(this.camera)
    return { x: (v.x * 0.5 + 0.5) * this.size.x, y: (0.5 - v.y * 0.5) * this.size.y }
  }

  // Camera

  /** Distance and centre that keep the whole movement in the picture, clear of the caption. */
  fit({ azimuth, polar }, zoom = 1) {
    const back = new Vector3().setFromSphericalCoords(1, polar, azimuth)
    const right = new Vector3(Math.cos(azimuth), 0, -Math.sin(azimuth))
    const up = back.clone().cross(right)
    const { x: w, y: h } = this.size || { x: 390, y: 340 }
    const tall = Math.tan(FOV * DEG / 2)
    const wide = tall * w / h
    // The usable part of the picture, from -1 to 1.
    const box = { left: -1 + 22 / w, right: 1 - 22 / w, top: 1 - 2 * Math.min(46, h * 0.13) / h, bottom: -1 + 24 / h }
    const points = this.fitPoints.map(p => ({ x: p.dot(right), y: p.dot(up), z: p.dot(back) }))
    const mean = points.reduce((s, p) => s + p.z, 0) / points.length
    let cx = 0
    let cy = 0
    let distance = 5
    for (let round = 0; round < 30; round++) {
      let l = Infinity
      let r = -Infinity
      let b = Infinity
      let t = -Infinity
      for (const p of points) {
        const depth = Math.max(distance - (p.z - mean), 0.2)
        const X = (p.x - cx) / depth / wide
        const Y = (p.y - cy) / depth / tall
        l = Math.min(l, X)
        r = Math.max(r, X)
        b = Math.min(b, Y)
        t = Math.max(t, Y)
      }
      cx += ((l + r) / 2 - (box.left + box.right) / 2) * distance * wide
      cy += ((b + t) / 2 - (box.bottom + box.top) / 2) * distance * tall
      distance *= 1 + (Math.max((r - l) / (box.right - box.left), (t - b) / (box.top - box.bottom)) - 1) * 0.8
    }
    const target = right.multiplyScalar(cx).addScaledVector(up, cy).addScaledVector(back, mean)
    return { distance: MathUtils.clamp(distance / zoom, 2.2, 7.2), target }
  }

  spherical() {
    const target = this.controls.target.clone()
    const v = this.camera.position.clone().sub(target)
    const distance = v.length() || 5
    return { azimuth: Math.atan2(v.x, v.z), polar: Math.acos(MathUtils.clamp(v.y / distance, -1, 1)), distance, target }
  }

  place({ azimuth, polar, distance, target = this.home.target }) {
    const { controls, camera } = this
    // Updating without damping first spends any spin left over from a drag.
    controls.enableDamping = false
    controls.maxTargetRadius = Infinity
    controls.update()
    camera.position.setFromSphericalCoords(distance, polar, azimuth).add(target)
    camera.lookAt(target)
    controls.target.copy(target)
    controls.update()
    controls.enableDamping = true
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.host
    if (!w || !h) return
    if (this.size && this.size.x === w && this.size.y === h) return
    this.size = new Vector2(w, h)
    this.camera.aspect = w / h
    this.camera.updateProjectionMatrix()
    this.renderer.setSize(w, h)
    this.overlay.resize(w, h, Math.min(devicePixelRatio || 1, 3))
    if (this.view && this.fitPoints) this.setView(this.view, true)
  }
}

function platformTexture() {
  let seed = 7
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  const c = document.createElement('canvas')
  const w = 2048
  c.width = c.height = w
  const g = c.getContext('2d')
  g.fillStyle = '#1b1b19'
  g.fillRect(0, 0, w, w)
  for (let i = 0; i < 26000; i++) {
    const tone = rand()
    g.fillStyle = tone > 0.86 ? `rgba(196,164,108,${0.10 + rand() * 0.2})` : `rgba(236,231,220,${0.03 + rand() * 0.09})`
    const size = 0.8 + rand() * 2.2
    g.fillRect(rand() * w, rand() * w, size, size)
  }
  const left = w * 0.27
  const width = w * 0.46
  const plank = width / 9
  for (let i = 0; i < 9; i++) {
    const x = left + i * plank
    const light = 17 + rand() * 6
    g.fillStyle = `hsl(31 ${26 + rand() * 6}% ${light}%)`
    g.fillRect(x, 0, plank, w)
    for (let k = 0; k < 46; k++) {
      const gx = x + rand() * plank
      g.strokeStyle = rand() > 0.5 ? `rgba(0,0,0,${0.06 + rand() * 0.12})` : `rgba(226,190,132,${0.02 + rand() * 0.055})`
      g.lineWidth = 0.6 + rand() * 1.6
      g.beginPath()
      g.moveTo(gx, 0)
      const bend = (rand() - 0.5) * 10
      g.bezierCurveTo(gx + bend, w * 0.3, gx - bend, w * 0.6, gx + bend * 0.4, w)
      g.stroke()
    }
    g.fillStyle = 'rgba(0,0,0,0.5)'
    g.fillRect(x - 0.8, 0, 1.6, w)
    g.fillRect(x, (0.15 + ((i * 0.37) % 0.7)) * w, plank, 1.6)
  }
  g.fillStyle = 'rgba(196,164,108,0.55)'
  g.fillRect(left - 3, 0, 3, w)
  g.fillRect(left + width, 0, 3, w)
  const fade = g.createRadialGradient(w / 2, w / 2, w * 0.17, w / 2, w / 2, w * 0.5)
  fade.addColorStop(0, 'rgba(0,0,0,1)')
  fade.addColorStop(0.55, 'rgba(0,0,0,0.75)')
  fade.addColorStop(1, 'rgba(0,0,0,0)')
  g.globalCompositeOperation = 'destination-in'
  g.fillStyle = fade
  g.fillRect(0, 0, w, w)
  const texture = new CanvasTexture(c)
  texture.colorSpace = SRGBColorSpace
  texture.anisotropy = 8
  return texture
}
